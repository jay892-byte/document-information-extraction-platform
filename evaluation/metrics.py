#公共指标计算模块
import math
from collections import Counter

from src.utils.file_utils import (
    CONFIG_DIR,
    load_json
)

# 1. 加载抽取字段
SCHEMA = load_json(CONFIG_DIR / "extraction_schema.json")
FIELDS = SCHEMA["required"]


# 2. 安全除法
def safe_divide(numerator, denominator):
    if denominator == 0:
        return None
    return round(numerator / denominator, 6)


# 3. 计算Precision、Recall和F1
def calculate_prf(tp, fp, fn):

    precision = safe_divide(
        tp,
        tp + fp
    )

    recall = safe_divide(
        tp,
        tp + fn
    )

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }


# 4. 计算百分位数
def percentile(values, p):

    if not values:
        return None

    values = sorted(values)

    index = max(
        0,
        math.ceil(
            len(values) * p / 100
        ) - 1
    )

    return round(
        values[index],
        4
    )


# 5. 初始化字段统计
def initialize_field_stats():

    return {
        field: {
            "correct": 0,
            "total": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0
        }
        for field in FIELDS
    }


# 6. 计算整体评测指标
def calculate_metrics(records):

    total = len(records)

    if total == 0:
        raise ValueError("评测数据为空")

    exact_match_count = 0

    generated_count = 0

    inference_error_count = 0

    invalid_json_count = 0

    invalid_schema_count = 0

    invalid_output_count = 0

    token_limit_count = 0

    field_stats = initialize_field_stats()

    latencies = []

    input_tokens = []

    output_tokens = []

    # 逐条样本计算
    for record in records:

        ground_truth = record["ground_truth"]

        prediction = record.get("prediction")

        inference_success = (
            record.get("status") == "success"
        )

        valid = (
            inference_success
            and record.get("valid") is True
            and isinstance(prediction, dict)
        )

        # 推理状态及格式统计
        if not inference_success:

            inference_error_count += 1

        else:

            generated_count += 1

            if not record.get("json_valid"):

                invalid_json_count += 1

            elif not record.get("schema_valid"):

                invalid_schema_count += 1

            if not valid:

                invalid_output_count += 1

            if record.get("reached_token_limit"):

                token_limit_count += 1

            if record.get("latency_seconds") is not None:

                latencies.append(
                    record["latency_seconds"]
                )

            if record.get("input_tokens") is not None:

                input_tokens.append(
                    record["input_tokens"]
                )

            if record.get("output_tokens") is not None:

                output_tokens.append(
                    record["output_tokens"]
                )

        # Exact Match
        if valid and prediction == ground_truth:

            exact_match_count += 1

        # 字段级评测
        for field in FIELDS:

            stats = field_stats[field]

            stats["total"] += 1

            expected = ground_truth[field]

            # 格式不合格的输出不作为有效业务结果
            if not valid:

                if expected is not None:

                    stats["fn"] += 1

                continue

            predicted = prediction[field]

            # 字段准确率
            if predicted == expected:

                stats["correct"] += 1

            # 正确抽取非空字段
            if (
                expected is not None
                and predicted == expected
            ):

                stats["tp"] += 1

            else:

                # 错误抽取或多抽取
                if predicted is not None:

                    stats["fp"] += 1

                # 漏抽取或抽取错误
                if expected is not None:

                    stats["fn"] += 1

    # 汇总所有字段
    total_tp = sum(
        item["tp"]
        for item in field_stats.values()
    )

    total_fp = sum(
        item["fp"]
        for item in field_stats.values()
    )

    total_fn = sum(
        item["fn"]
        for item in field_stats.values()
    )

    total_correct = sum(
        item["correct"]
        for item in field_stats.values()
    )

    total_fields = sum(
        item["total"]
        for item in field_stats.values()
    )

    # Micro Precision、Recall、F1
    prf = calculate_prf(
        total_tp,
        total_fp,
        total_fn
    )

    # 每个字段单独计算指标
    field_metrics = {}

    for field, stats in field_stats.items():

        field_metrics[field] = {
            **stats,

            "accuracy": safe_divide(
                stats["correct"],
                stats["total"]
            ),

            **calculate_prf(
                stats["tp"],
                stats["fp"],
                stats["fn"]
            )
        }

    result = {
        "sample_count": total,

        "generated_count": generated_count,

        "inference_error_count": inference_error_count,

        "inference_error_rate": safe_divide(
            inference_error_count,
            total
        ),

        "exact_match_count": exact_match_count,

        "exact_match": safe_divide(
            exact_match_count,
            total
        ),

        **prf,

        "tp": total_tp,

        "fp": total_fp,

        "fn": total_fn,

        "field_accuracy": safe_divide(
            total_correct,
            total_fields
        ),

        "invalid_json_count": invalid_json_count,

        "invalid_json_rate": safe_divide(
            invalid_json_count,
            generated_count
        ),

        "invalid_schema_count": invalid_schema_count,

        "invalid_schema_rate": safe_divide(
            invalid_schema_count,
            generated_count
        ),

        "invalid_output_count": invalid_output_count,

        "invalid_output_rate": safe_divide(
            invalid_output_count,
            generated_count
        ),

        "valid_output_rate": safe_divide(
            generated_count - invalid_output_count,
            total
        ),

        "token_limit_count": token_limit_count,

        "average_latency_seconds": safe_divide(
            sum(latencies),
            len(latencies)
        ),

        "p95_latency_seconds": percentile(
            latencies,
            95
        ),

        "average_input_tokens": safe_divide(
            sum(input_tokens),
            len(input_tokens)
        ),

        "average_output_tokens": safe_divide(
            sum(output_tokens),
            len(output_tokens)
        ),

        "field_metrics": field_metrics
    }

    return result


# 7. 按不同场景计算指标
def evaluate_all(records):

    scenarios = sorted({
        record["scenario"]
        for record in records
    })

    scenario_metrics = {}

    for scenario in scenarios:

        subset = [
            record
            for record in records
            if record["scenario"] == scenario
        ]

        scenario_metrics[scenario] = (
            calculate_metrics(subset)
        )

    # 真实样本和人工构造样本分别统计
    source_metrics = {}

    for name, is_synthetic in [
        ("real", False),
        ("synthetic", True)
    ]:

        subset = [
            record
            for record in records
            if record["is_synthetic"] == is_synthetic
        ]

        if subset:

            source_metrics[name] = (
                calculate_metrics(subset)
            )

    return {
        "overall": calculate_metrics(records),

        "scenario_distribution": dict(
            Counter(
                record["scenario"]
                for record in records
            )
        ),

        "scenario_metrics": scenario_metrics,

        "source_metrics": source_metrics
    }