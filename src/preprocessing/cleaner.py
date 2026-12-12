
import re
import unicodedata
from collections import Counter

from tqdm import tqdm

from src.utils.file_utils import (
    PROCESSED_DIR,
    load_jsonl,
    save_jsonl,
    save_json,
    calculate_text_hash
)


# 1. 路径配置
INPUT_FILE = (
    PROCESSED_DIR / "parsed_documents.jsonl"
)

OUTPUT_FILE = (
    PROCESSED_DIR / "cleaned_documents.jsonl"
)

REPORT_FILE = (
    PROCESSED_DIR / "quality_report.json"
)


# 2. 质量检查配置
MIN_TEXT_LENGTH = 100

MAX_ABNORMAL_RATIO = 0.02

MIN_RETENTION_RATIO = 0.5

ERROR_MARKERS = [
    "403 forbidden",
    "404 not found",
    "access denied",
    "service unavailable",
    "verify you are human"
]


# 3. 文本清洗
def clean_text(text):

    # Unicode规范化
    text = unicodedata.normalize(
        "NFC",
        text
    )

    # 统一换行符
    text = text.replace(
        "\r\n", "\n"
    ).replace(
        "\r", "\n"
    )

    # 删除零宽空格及BOM
    text = re.sub(
        r"[\u200b\ufeff]",
        "",
        text
    )

    # 删除控制字符
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]",
        "",
        text
    )

    # 统一特殊空格
    text = text.replace(
        "\u00a0", " "
    )

    # 合并连续空格和制表符
    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    # 清理每行首尾空格
    text = "\n".join(
        line.strip()
        for line in text.split("\n")
    )

    # 合并多余空行
    # 保留段落之间的边界
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )

    return text.strip()


# 4. 计算异常字符比例
def abnormal_ratio(text):

    count = sum(
        char == "\ufffd"
        or (
            not char.isprintable()
            and char not in "\n\t"
        )
        for char in text
    )

    return count / max(len(text), 1)


# 5. 文档质量检查
def check_quality(document, cleaned_text):

    issues = []

    original_text = document["text"]

    if not cleaned_text:

        issues.append("文档正文为空")

        return "failed", issues

    # 文档元数据检查
    for field in [
        "document_id",
        "document_name",
        "file_format",
        "file_hash"
    ]:

        if not document.get(field):

            issues.append(
                f"缺少必要字段：{field}"
            )

    # 文本长度检查
    if len(cleaned_text) < MIN_TEXT_LENGTH:

        issues.append(
            "正文过短，需要人工检查"
        )

    # 异常字符检查
    if abnormal_ratio(cleaned_text) > MAX_ABNORMAL_RATIO:

        issues.append(
            "异常字符比例过高"
        )

    # 清洗文本保留比例
    retention_ratio = (
        len(cleaned_text)
        / max(len(original_text), 1)
    )

    if retention_ratio < MIN_RETENTION_RATIO:

        issues.append(
            "清洗后文本保留比例过低"
        )

    # Docling部分解析检查
    if document.get("parse_status") == "partial_success":

        issues.append(
            "原始文档仅部分解析成功"
        )

    # HTML错误页面检查
    if document.get("file_format") in {
        ".html", ".htm"
    }:

        header = cleaned_text[:1000].lower()

        if any(
            marker in header
            for marker in ERROR_MARKERS
        ):

            issues.append(
                "疑似网页错误内容"
            )

    if issues:

        return "review_required", issues

    return "passed", []


# 6. 主程序
def main():

    documents = load_jsonl(
        INPUT_FILE
    )

    cleaned_documents = []

    quality_records = []

    seen_hashes = {}

    # 批量清洗
    for document in tqdm(
        documents,
        desc="清洗及质量检查"
    ):

        original_text = document["text"]

        cleaned_text = clean_text(
            original_text
        )

        status, issues = check_quality(
            document,
            cleaned_text
        )

        text_hash = calculate_text_hash(
            cleaned_text
        )

        duplicate_of = None

        if status != "failed":

            if text_hash in seen_hashes:

                status = "duplicate"

                duplicate_of = seen_hashes[
                    text_hash
                ]

                issues.append(
                    "存在完全重复的清洗文本"
                )

            else:

                seen_hashes[text_hash] = (
                    document["document_id"]
                )

        # 记录质量信息
        quality_record = {
            "document_id": document["document_id"],
            "filename": document["document_name"],
            "original_length": len(original_text),
            "cleaned_length": len(cleaned_text),
            "quality_status": status,
            "issues": issues,
            "duplicate_of": duplicate_of
        }

        quality_records.append(
            quality_record
        )

        # 空文档及重复文档不进入后续数据
        if status in {"failed", "duplicate"}:

            continue

        # 保留原始元数据和质量状态
        cleaned_document = {
            **document,
            "text": cleaned_text,
            "original_text_length": len(original_text),
            "text_length": len(cleaned_text),
            "text_hash": text_hash,
            "quality_status": status,
            "quality_issues": issues
        }

        cleaned_documents.append(
            cleaned_document
        )

    # 保存清洗后的文档
    save_jsonl(
        cleaned_documents,
        OUTPUT_FILE
    )

    # 统计质量状态
    status_counts = Counter(
        record["quality_status"]
        for record in quality_records
    )

    report = {
        "summary": {
            "total_documents": len(documents),
            "passed_count": status_counts["passed"],
            "review_required_count": status_counts["review_required"],
            "duplicate_count": status_counts["duplicate"],
            "failed_count": status_counts["failed"],
            "output_count": len(cleaned_documents)
        },
        "documents": quality_records
    }

    save_json(
        report,
        REPORT_FILE
    )

    print("\n========== 文本清洗完成 ==========")

    for key, value in report["summary"].items():

        print(f"{key}：{value}")

    print("清洗结果：", OUTPUT_FILE)

    print("质量报告：", REPORT_FILE)


if __name__ == "__main__":
    main()
