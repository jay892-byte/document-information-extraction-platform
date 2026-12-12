import json
import argparse

from pathlib import Path

from tqdm import tqdm

from src.utils.file_utils import (
    load_jsonl,
    save_jsonl,
    save_json
)

from evaluation.metrics import (
    evaluate_all
)


# 1. 构建单条评测记录
def create_record(sample):

    return {
        "sample_id": sample["sample_id"],

        "document_id": sample.get(
            "document_id"
        ),

        "document_name": sample.get(
            "document_name"
        ),

        "scenario": sample["scenario"],

        "base_scenario": sample.get(
            "base_scenario"
        ),

        "is_synthetic": sample["is_synthetic"],

        "input": sample["input"],

        "ground_truth": sample["ground_truth"]
    }


# 2. 批量调用模型
def run_predictions(
    samples,
    extractor,
    output_file,
    message_builder=None,
    resume=False
):

    output_file = Path(output_file)

    if not samples:

        raise ValueError("评测样本为空")

    sample_map = {
        sample["sample_id"]: sample
        for sample in samples
    }

    if len(sample_map) != len(samples):

        raise ValueError("评测数据存在重复样本ID")

    # 检查是否已经存在预测结果
    if output_file.exists():

        if not resume:

            raise FileExistsError(
                "预测结果已存在，如需继续请使用resume模式"
            )

        predictions = load_jsonl(
            output_file
        )

    else:

        predictions = []

    completed_ids = set()

    # 检查已有预测记录与本次数据是否匹配
    for record in predictions:

        sample_id = record["sample_id"]

        if sample_id in completed_ids:

            raise ValueError("已有预测结果存在重复ID")

        if sample_id not in sample_map:

            raise ValueError("预测结果与当前数据集不匹配")

        sample = sample_map[sample_id]

        if (
            record["input"] != sample["input"]
            or record["ground_truth"] != sample["ground_truth"]
        ):

            raise ValueError("评测数据已经发生变化")

        completed_ids.add(sample_id)

    # 筛选尚未评测的样本
    pending_samples = [
        sample
        for sample in samples
        if sample["sample_id"] not in completed_ids
    ]

    print("评测样本总数：", len(samples))

    print("已经完成：", len(predictions))

    print("本次待评测：", len(pending_samples))

    # 逐条进行模型预测
    for sample in tqdm(
        pending_samples,
        desc="模型评测"
    ):

        record = create_record(sample)

        try:

            # 基础Prompt或自定义Prompt
            messages = (
                message_builder(sample["input"])
                if message_builder is not None
                else None
            )

            result = extractor.extract(
                sample["input"],
                messages=messages
            )

            record.update({
                "status": "success",
                **result
            })

        except Exception as e:

            record.update({
                "status": "inference_error",

                "raw_output": None,

                "prediction": None,

                "json_valid": False,

                "schema_valid": False,

                "valid": False,

                "input_tokens": None,

                "output_tokens": None,

                "latency_seconds": None,

                "reached_token_limit": False,

                "errors": [
                    f"{type(e).__name__}: {e}"
                ]
            })

            tqdm.write(
                f"{sample['sample_id']} 推理失败：{e}"
            )

        predictions.append(record)

        # 每处理完一条样本就保存结果
        save_jsonl(
            predictions,
            output_file
        )

    print("预测结果保存至：", output_file)

    return predictions


# 3. 根据预测结果计算指标
def score_predictions(
    prediction_file,
    metrics_file
):

    records = load_jsonl(
        prediction_file
    )

    report = evaluate_all(
        records
    )

    save_json(
        report,
        metrics_file
    )

    return report


# 4. 打印核心评测指标
def print_metrics(report):

    metrics = report["overall"]

    print("\n========== 模型评测结果 ==========")

    print(
        "样本数量：",
        metrics["sample_count"]
    )

    print(
        "推理异常：",
        metrics["inference_error_count"]
    )

    percent_fields = [
        "exact_match",
        "precision",
        "recall",
        "f1_score",
        "field_accuracy",
        "invalid_json_rate",
        "invalid_schema_rate",
        "invalid_output_rate",
        "valid_output_rate"
    ]

    for field in percent_fields:

        value = metrics[field]

        if value is None:

            print(f"{field}: N/A")

        else:

            print(
                f"{field}: {value * 100:.2f}%"
            )

    print(
        "平均推理耗时：",
        metrics["average_latency_seconds"],
        "秒"
    )

    print(
        "P95推理耗时：",
        metrics["p95_latency_seconds"],
        "秒"
    )

    print("\n========== 不同场景表现 ==========")

    for scenario, result in report[
        "scenario_metrics"
    ].items():

        exact_match = result["exact_match"]

        f1 = result["f1_score"]

        print(
            scenario,
            "| 样本数：", result["sample_count"],
            "| EM：", exact_match,
            "| F1：", f1
        )


# 5. 独立离线评分入口
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--predictions",
        required=True
    )

    parser.add_argument(
        "--output",
        required=True
    )

    args = parser.parse_args()

    report = score_predictions(
        args.predictions,
        args.output
    )

    print_metrics(report)


if __name__ == "__main__":

    main()