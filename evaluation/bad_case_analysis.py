import argparse

from pathlib import Path

from collections import Counter

from src.utils.file_utils import (
    RESULTS_DIR,
    load_jsonl,
    save_jsonl,
    save_json
)

from evaluation.metrics import (
    FIELDS,
    safe_divide
)


# 1. 默认路径
DEFAULT_INPUT_FILE = (
    RESULTS_DIR / "baseline/predictions.jsonl"
)

DEFAULT_OUTPUT_DIR = (
    RESULTS_DIR / "baseline"
)


# 2. 判断字段是否可能混淆
def find_confused_fields(
    field,
    predicted,
    ground_truth
):

    if predicted is None:

        return []

    return [
        other_field
        for other_field in FIELDS
        if (
            other_field != field
            and ground_truth[other_field] is not None
            and ground_truth[other_field] == predicted
        )
    ]


# 3. 分析单个样本
def analyze_sample(record):

    ground_truth = record["ground_truth"]

    prediction = record.get(
        "prediction"
    )

    errors = []

    # 模型推理异常
    if record.get("status") != "success":

        errors.append({
            "error_type": "inference_error",

            "field": None,

            "details": record.get(
                "errors", []
            )
        })

        return errors

    # JSON格式错误
    if not record.get("json_valid"):

        errors.append({
            "error_type": "invalid_json",

            "field": None,

            "details": record.get(
                "errors", []
            )
        })

        return errors

    # Schema错误
    if not record.get("schema_valid"):

        errors.append({
            "error_type": "invalid_schema",

            "field": None,

            "details": record.get(
                "errors", []
            )
        })

        return errors

    # 其他字段格式错误
    if not record.get("valid"):

        errors.append({
            "error_type": "invalid_field_value",

            "field": None,

            "details": record.get(
                "errors", []
            )
        })

        return errors

    # 逐字段分析错误
    for field in FIELDS:

        expected = ground_truth[field]

        predicted = prediction[field]

        # 正确字段
        if expected == predicted:

            continue

        # 字段遗漏
        if (
            expected is not None
            and predicted is None
        ):

            error_type = "missing_field"

        # 多余抽取或疑似幻觉
        elif (
            expected is None
            and predicted is not None
        ):

            error_type = "unexpected_extraction"

        # 字段内容不正确
        else:

            error_type = "wrong_value"

        confused_fields = find_confused_fields(
            field,
            predicted,
            ground_truth
        )

        errors.append({
            "error_type": error_type,

            "field": field,

            "expected": expected,

            "predicted": predicted,

            "possible_field_confusion": bool(
                confused_fields
            ),

            "confused_with": confused_fields
        })

    return errors


# 4. 批量Bad Case分析
def analyze_bad_cases(records):

    bad_cases = []

    error_counts = Counter()

    sample_error_counts = Counter()

    field_error_counts = Counter()

    scenario_error_counts = Counter()

    scenario_total_counts = Counter()

    confusion_count = 0

    for record in records:

        scenario = record["scenario"]

        scenario_total_counts[
            scenario
        ] += 1

        errors = analyze_sample(
            record
        )

        # 正确样本不进入Bad Case
        if not errors:

            continue

        scenario_error_counts[
            scenario
        ] += 1

        # 保存完整错误样本
        bad_cases.append({
            "sample_id": record["sample_id"],

            "document_id": record.get(
                "document_id"
            ),

            "document_name": record.get(
                "document_name"
            ),

            "scenario": scenario,

            "is_synthetic": record["is_synthetic"],

            "input": record["input"],

            "ground_truth": record["ground_truth"],

            "prediction": record.get(
                "prediction"
            ),

            "raw_output": record.get(
                "raw_output"
            ),

            "reached_token_limit": record.get(
                "reached_token_limit"
            ),

            "error_count": len(errors),

            "error_details": errors,

            "review_status": "pending"
        })

        # 统计同一错误类型影响多少个样本
        sample_error_counts.update({
            error["error_type"]
            for error in errors
        })

        # 统计具体错误次数
        for error in errors:

            error_counts[
                error["error_type"]
            ] += 1

            if error.get("field"):

                field_error_counts[
                    error["field"]
                ] += 1

            if error.get(
                "possible_field_confusion"
            ):

                confusion_count += 1

    # 按场景统计错误率
    scenario_error_rates = {}

    for scenario, total in scenario_total_counts.items():

        scenario_error_rates[scenario] = {

            "sample_count": total,

            "bad_case_count": scenario_error_counts[
                scenario
            ],

            "bad_case_rate": safe_divide(
                scenario_error_counts[scenario],
                total
            )
        }

    summary = {
        "total_samples": len(records),

        "correct_samples": (
            len(records) - len(bad_cases)
        ),

        "bad_case_count": len(bad_cases),

        "bad_case_rate": safe_divide(
            len(bad_cases),
            len(records)
        ),

        "total_error_count": sum(
            error_counts.values()
        ),

        "error_type_distribution": dict(
            error_counts.most_common()
        ),

        "affected_samples_by_error_type": dict(
            sample_error_counts.most_common()
        ),

        "field_error_distribution": dict(
            field_error_counts.most_common()
        ),

        "possible_field_confusion_count": confusion_count,

        "scenario_error_rates": scenario_error_rates
    }

    return bad_cases, summary


# 5. 主程序
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--predictions",

        default=str(
            DEFAULT_INPUT_FILE
        )
    )

    parser.add_argument(
        "--output-dir",

        default=str(
            DEFAULT_OUTPUT_DIR
        )
    )

    args = parser.parse_args()

    input_file = Path(
        args.predictions
    )

    output_dir = Path(
        args.output_dir
    )

    records = load_jsonl(
        input_file
    )

    if not records:

        raise ValueError("预测结果为空")

    bad_cases, summary = analyze_bad_cases(
        records
    )

    # 保存错误样本
    save_jsonl(
        bad_cases,

        output_dir / "bad_cases.jsonl"
    )

    # 保存统计报告
    save_json(
        summary,

        output_dir / "bad_case_summary.json"
    )

    print("\n========== Bad Case分析 ==========")

    print("评测样本：", summary["total_samples"])

    print("正确样本：", summary["correct_samples"])

    print("错误样本：", summary["bad_case_count"])

    print("错误率：", summary["bad_case_rate"])

    print("\n错误类型分布：")

    for error_type, count in summary[
        "error_type_distribution"
    ].items():

        print(
            error_type,
            count
        )

    print("\n字段错误分布：")

    for field, count in summary[
        "field_error_distribution"
    ].items():

        print(
            field,
            count
        )

    print("\n不同场景错误率：")

    for scenario, result in summary[
        "scenario_error_rates"
    ].items():

        print(
            scenario,
            result
        )

    print("\n分析结果：", output_dir)


if __name__ == "__main__":

    main()