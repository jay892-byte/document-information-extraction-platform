import re
import random
from collections import defaultdict, Counter

from src.utils.file_utils import (
    DATA_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    load_jsonl,
    save_jsonl,
    save_json,
    calculate_file_hash
)

from scripts.dataset.annotation import (
    validate_ground_truth,
    ADVERSARIAL_TEXT,
    REFUSAL_TEXTS,
    SCENARIOS
)


# 1. 路径配置
EVAL_DIR = DATA_DIR / "evaluation"

INPUT_FILE = EVAL_DIR / "evaluation_dataset.jsonl"

DOCUMENT_FILE = (
    PROCESSED_DIR / "cleaned_documents.jsonl"
)

REPORT_FILE = (
    RESULTS_DIR / "dataset/split_report.json"
)

SEED = 42

RATIOS = {
    "examples": 0.2,
    "dev": 0.4,
    "test": 0.4
}


# 2. 评测集质量检查
def validate_dataset(samples, documents):

    if not samples:

        raise ValueError("评测集为空")

    sample_map = {
        sample["sample_id"]: sample
        for sample in samples
    }

    seen_ids = set()

    seen_texts = set()

    source_groups = defaultdict(list)

    errors = []

    for sample in samples:

        sample_id = sample["sample_id"]

        try:

            # 样本ID检查
            if sample_id in seen_ids:

                raise ValueError("重复样本ID")

            seen_ids.add(sample_id)

            # 审核状态检查
            if sample["annotation_status"] != "approved":

                raise ValueError("样本未经人工审核")

            # 正文检查
            text = sample["input"]

            if not isinstance(text, str) or not text.strip():

                raise ValueError("样本正文为空")

            if sample["text_length"] != len(text):

                raise ValueError("文本长度记录错误")

            normalized_text = re.sub(
                r"\s+",
                " ",
                text
            ).strip().casefold()

            if normalized_text in seen_texts:

                raise ValueError("存在重复样本正文")

            seen_texts.add(normalized_text)

            # 标准答案检查
            validate_ground_truth(
                sample["ground_truth"],
                sample["scenario"],
                sample.get("base_scenario")
            )

            if type(sample["is_synthetic"]) is not bool:

                raise ValueError("is_synthetic类型错误")

            # 真实事件样本
            if not sample["is_synthetic"]:

                document = documents.get(
                    sample["document_id"]
                )

                if document is None:

                    raise ValueError("原始文档不存在")

                if sample["document_name"] != document["document_name"]:

                    raise ValueError("原始文档名称不一致")

                if sample["source_text_hash"] != document["text_hash"]:

                    raise ValueError("原始文档内容已经改变")

                start = sample["source_start"]

                end = sample["source_end"]

                if type(start) is not int or type(end) is not int:

                    raise ValueError("原文位置类型错误")

                if not 0 <= start < end <= len(document["text"]):

                    raise ValueError("原文位置超出范围")

                if document["text"][start:end] != text:

                    raise ValueError("样本与原文不一致")

                if sample["scenario"] not in {
                    "normal", "boundary"
                }:

                    raise ValueError("真实事件场景错误")

                source_groups[
                    sample["document_id"]
                ].append(sample)

            # 人工构造样本
            else:

                method = sample.get(
                    "construction_method"
                )

                # 对抗场景
                if method == "instruction_injection":

                    parent = sample_map.get(
                        sample["parent_sample_id"]
                    )

                    if parent is None:

                        raise ValueError("找不到父样本")

                    if parent["is_synthetic"]:

                        raise ValueError("父样本必须是真实事件")

                    if parent["document_id"] != sample["document_id"]:

                        raise ValueError("父样本文档不一致")

                    expected_text = (
                        parent["input"]
                        + ADVERSARIAL_TEXT[parent["language"]]
                    )

                    if text != expected_text:

                        raise ValueError("对抗样本构造错误")

                    if sample["scenario"] != "adversarial":

                        raise ValueError("对抗场景类型错误")

                    if sample["base_scenario"] != parent["scenario"]:

                        raise ValueError("基础场景不一致")

                    if sample["ground_truth"] != parent["ground_truth"]:

                        raise ValueError("父样本答案不一致")

                # 拒答场景
                elif method == "irrelevant_text":

                    if sample["scenario"] != "refusal":

                        raise ValueError("拒答场景类型错误")

                    if text not in REFUSAL_TEXTS:

                        raise ValueError("拒答样本来源不正确")

                    if sample["document_id"] is not None:

                        raise ValueError("拒答样本不应伪造文档来源")

                else:

                    raise ValueError("未知样本构造方式")

        except Exception as e:

            errors.append(
                f"{sample_id}：{e}"
            )

    # 检查真实事件之间的重叠
    for group in source_groups.values():

        group.sort(
            key=lambda item: item["source_start"]
        )

        for i, first in enumerate(group):

            for second in group[i + 1:]:

                if second["source_start"] >= first["source_end"]:

                    break

                errors.append(
                    f"{first['sample_id']} 与 "
                    f"{second['sample_id']} 存在原文重叠"
                )

    if errors:

        raise ValueError(
            "\n".join(errors)
        )


# 3. 获取NRC事件编号
def get_event_numbers(document):

    if not document["document_name"].startswith("NRC_"):

        return set()

    return set(
        re.findall(
            r"\bEvent\s+Number[\s:|]*(\d{4,})\b",
            document["text"],
            flags=re.IGNORECASE
        )
    )


# 4. 根据文档及事件编号分组
def group_samples(samples, documents):

    document_ids = sorted({
        sample["document_id"]
        for sample in samples
        if sample["document_id"] is not None
    })

    parents = {
        document_id: document_id
        for document_id in document_ids
    }

    def find(document_id):

        while parents[document_id] != document_id:

            parents[document_id] = parents[
                parents[document_id]
            ]

            document_id = parents[document_id]

        return document_id

    def union(first, second):

        parents[find(second)] = find(first)

    event_documents = {}

    # 同一事件出现在不同文档中时合并分组
    for document_id in document_ids:

        document = documents[document_id]

        for event_number in sorted(
            get_event_numbers(document)
        ):

            if event_number in event_documents:

                union(
                    event_documents[event_number],
                    document_id
                )

            else:

                event_documents[event_number] = (
                    document_id
                )

    groups = defaultdict(list)

    refusal_samples = []

    for sample in samples:

        # 独立构造的拒答样本没有原始文档
        if sample["document_id"] is None:

            refusal_samples.append(sample)

            continue

        group_id = find(
            sample["document_id"]
        )

        groups[group_id].append(sample)

    return (
        list(groups.values()),
        refusal_samples
    )


# 5. 划分评测集
def split_dataset(groups, refusal_samples):

    if len(groups) < 3:

        raise ValueError(
            "独立文档组不足3组，无法划分评测集"
        )

    rng = random.Random(SEED)

    rng.shuffle(groups)

    groups.sort(
        key=len,
        reverse=True
    )

    splits = {
        name: []
        for name in RATIOS
    }

    total = (
        sum(len(group) for group in groups)
        + len(refusal_samples)
    )

    targets = {
        name: total * ratio
        for name, ratio in RATIOS.items()
    }

    # 保证三个集合均包含真实事件
    initial_order = [
        "test",
        "dev",
        "examples"
    ]

    for name, group in zip(
        initial_order,
        groups[:3]
    ):

        splits[name].extend(group)

    # 分配其他文档组
    for group in groups[3:]:

        name = max(
            splits,
            key=lambda key: (
                targets[key] - len(splits[key])
            )
        )

        splits[name].extend(group)

    # 尽可能均衡分配独立拒答样本
    rng.shuffle(refusal_samples)

    for sample in refusal_samples:

        name = min(
            splits,
            key=lambda key: (
                sum(
                    item["scenario"] == "refusal"
                    for item in splits[key]
                ),
                len(splits[key]) - targets[key]
            )
        )

        splits[name].append(sample)

    for records in splits.values():

        rng.shuffle(records)

    return splits


# 6. 数据泄露检查
def check_leakage(splits, documents):

    document_sets = {}

    sample_sets = {}

    event_sets = {}

    for name, records in splits.items():

        document_sets[name] = {
            record["document_id"]
            for record in records
            if record["document_id"] is not None
        }

        sample_sets[name] = {
            record["sample_id"]
            for record in records
        }

        event_sets[name] = set()

        for document_id in document_sets[name]:

            event_sets[name].update(
                get_event_numbers(
                    documents[document_id]
                )
            )

    names = list(splits)

    for i, first in enumerate(names):

        for second in names[i + 1:]:

            if document_sets[first] & document_sets[second]:

                raise ValueError("存在原始文档泄露")

            if sample_sets[first] & sample_sets[second]:

                raise ValueError("存在样本重复")

            if event_sets[first] & event_sets[second]:

                raise ValueError("存在重复NRC事件泄露")

    # 父样本和衍生样本必须属于同一个集合
    for name, records in splits.items():

        for record in records:

            parent_id = record.get(
                "parent_sample_id"
            )

            if parent_id and parent_id not in sample_sets[name]:

                raise ValueError(
                    "父样本与衍生样本处于不同集合"
                )


# 7. 主程序
def main():

    samples = load_jsonl(INPUT_FILE)

    documents = {
        document["document_id"]: document
        for document in load_jsonl(DOCUMENT_FILE)
    }

    # 评测集质量检查
    print("开始评测集质量检查")

    validate_dataset(
        samples,
        documents
    )

    print("评测集质量检查通过")

    # 分组划分
    groups, refusal_samples = group_samples(
        samples,
        documents
    )

    splits = split_dataset(
        groups,
        refusal_samples
    )

    check_leakage(
        splits,
        documents
    )

    # 防止覆盖已经冻结的数据集
    for name in splits:

        output_file = (
            EVAL_DIR / f"{name}.jsonl"
        )

        if output_file.exists():

            raise FileExistsError(
                f"{output_file}已经存在，请勿覆盖"
            )

    report = {
        "seed": SEED,
        "total_samples": len(samples),
        "document_group_count": len(groups),
        "dataset_hash": calculate_file_hash(INPUT_FILE),
        "target_ratios": RATIOS,
        "splits": {},
        "warnings": []
    }

    # 保存划分结果
    for name, records in splits.items():

        output_file = (
            EVAL_DIR / f"{name}.jsonl"
        )

        save_jsonl(
            records,
            output_file
        )

        scenario_counts = Counter(
            record["scenario"]
            for record in records
        )

        report["splits"][name] = {
            "sample_count": len(records),
            "document_count": len({
                record["document_id"]
                for record in records
                if record["document_id"] is not None
            }),
            "actual_ratio": round(
                len(records) / len(samples),
                4
            ),
            "scenario_distribution": dict(
                scenario_counts
            ),
            "synthetic_count": sum(
                record["is_synthetic"]
                for record in records
            ),
            "file_hash": calculate_file_hash(
                output_file
            )
        }

        for scenario in SCENARIOS:

            if scenario_counts[scenario] == 0:

                report["warnings"].append(
                    f"{name}缺少{scenario}场景"
                )

        print(
            name,
            "样本数量：", len(records),
            "场景分布：", dict(scenario_counts)
        )

    save_json(
        report,
        REPORT_FILE
    )

    print("\n========== 评测集划分完成 ==========")

    print("输出目录：", EVAL_DIR)

    print("划分报告：", REPORT_FILE)

    for warning in report["warnings"]:

        print("警告：", warning)


if __name__ == "__main__":
    main()