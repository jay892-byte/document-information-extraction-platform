import os
import argparse

from src.utils.file_utils import (
    BASE_DIR,
    DATA_DIR,
    CONFIG_DIR,
    RESULTS_DIR,
    load_json,
    load_jsonl,
    save_json,
    calculate_file_hash,
    calculate_text_hash
)

from src.models.model_loader import (
    MODEL_NAME,
    CONFIG
)

from src.extraction.prompting import (
    build_messages
)

from src.extraction.extractor import (
    InformationExtractor
)

from evaluation.evaluate import (
    run_predictions,
    score_predictions,
    print_metrics
)


# 1. 路径配置
DATASET_FILE = (
    DATA_DIR / "evaluation/dev.jsonl"
)

OUTPUT_DIR = (
    RESULTS_DIR / "baseline"
)

PREDICTION_FILE = (
    OUTPUT_DIR / "predictions.jsonl"
)

METRICS_FILE = (
    OUTPUT_DIR / "metrics.json"
)

RUN_CONFIG_FILE = (
    OUTPUT_DIR / "run_config.json"
)


# 2. 记录实验配置
def build_run_config():

    messages = build_messages(
        "[DOCUMENT]"
    )

    return {
        "experiment_name": "baseline",

        "model_name": MODEL_NAME,

        "model_path": os.getenv(
            "QWEN_MODEL_PATH",
            MODEL_NAME
        ),

        "prompt_type": "baseline",

        "few_shot_count": 0,

        "use_finetuned_model": False,

        "dataset": str(
            DATASET_FILE.relative_to(BASE_DIR)
        ),

        "dataset_hash": calculate_file_hash(
            DATASET_FILE
        ),

        "schema_hash": calculate_file_hash(
            CONFIG_DIR / "extraction_schema.json"
        ),

        "prompt_hash": calculate_file_hash(
            BASE_DIR / "src/extraction/prompting.py"
        ),

        "extractor_hash": calculate_file_hash(
            BASE_DIR / "src/extraction/extractor.py"
        ),

        "validator_hash": calculate_file_hash(
            BASE_DIR / "src/extraction/validator.py"
        ),

        "system_prompt": messages[0]["content"],

        "base_model_config": CONFIG["base_model"],

        "quantization_config": CONFIG["quantization"],

        "generation_config": CONFIG["generation"]
    }


# 3. 主程序
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    args = parser.parse_args()

    # 读取开发集
    samples = load_jsonl(
        DATASET_FILE
    )

    if not samples:

        raise ValueError("开发集为空")

    for sample in samples:

        if sample.get(
            "annotation_status"
        ) != "approved":

            raise ValueError("存在未经人工审核的样本")

    # 创建实验目录
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 保存实验配置
    run_config = build_run_config()

    if RUN_CONFIG_FILE.exists():

        if not args.resume:

            raise FileExistsError(
                "Baseline实验已经存在，"
                "如需继续运行请添加--resume"
            )

        previous_config = load_json(
            RUN_CONFIG_FILE
        )

        if previous_config != run_config:

            raise ValueError(
                "实验配置已经发生变化，"
                "不能继续使用旧预测结果"
            )

    else:

        if PREDICTION_FILE.exists():

            raise ValueError(
                "存在旧预测结果，但缺少实验配置"
            )

        save_json(
            run_config,
            RUN_CONFIG_FILE
        )

    print("========== Baseline实验 ==========")

    print("基础模型：", MODEL_NAME)

    print("实验数据：", DATASET_FILE)

    print("样本数量：", len(samples))

    print("Prompt类型：Baseline")

    # 检查是否已经完成全部预测
    completed = []

    if args.resume and PREDICTION_FILE.exists():

        completed = load_jsonl(
            PREDICTION_FILE
        )

    if (
        len(completed) == len(samples)
        and {
            item["sample_id"]
            for item in completed
        } == {
            item["sample_id"]
            for item in samples
        }
    ):

        sample_map = {
            sample["sample_id"]: sample
            for sample in samples
        }

        for record in completed:

            sample = sample_map[
                record["sample_id"]
            ]

            if (
                record["input"] != sample["input"]
                or record["ground_truth"] != sample["ground_truth"]
            ):

                raise ValueError("已有预测与开发集不匹配")

        print("预测已经完成，直接计算指标")

    else:

        # 加载基础模型
        extractor = InformationExtractor()

        # 执行批量预测
        run_predictions(
            samples=samples,

            extractor=extractor,

            output_file=PREDICTION_FILE,

            message_builder=build_messages,

            resume=args.resume
        )

    # 计算评测指标
    report = score_predictions(
        PREDICTION_FILE,
        METRICS_FILE
    )

    # 打印结果
    print_metrics(report)

    print("\n实验配置：", RUN_CONFIG_FILE)

    print("预测结果：", PREDICTION_FILE)

    print("评测指标：", METRICS_FILE)


if __name__ == "__main__":

    main()