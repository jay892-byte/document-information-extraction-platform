import re
from pathlib import Path
from bs4 import (
    BeautifulSoup,
    NavigableString,
    Comment,
    Tag
)
from docling.document_converter import DocumentConverter
from tqdm import tqdm
from src.utils.file_utils import (
    RAW_DIR,
    PROCESSED_DIR,
    load_json,
    save_jsonl,
    calculate_file_hash
)


# 1. 路径配置
MANIFEST_FILE = RAW_DIR / "source_manifest.json"

OUTPUT_FILE = (
    PROCESSED_DIR / "parsed_documents.jsonl"
)

converter = None


# 2. 解析PDF和Word
def parse_office_document(file_path):

    global converter

    if converter is None:

        converter = DocumentConverter()

    result = converter.convert(file_path)

    document = result.document

    text = document.export_to_markdown()

    status = getattr(
        result.status,
        "value",
        str(result.status)
    )

    if status not in {
        "success", "partial_success"
    }:

        raise ValueError(
            f"Docling解析状态异常：{status}"
        )

    return {
        "text": text,
        "page_numbers": sorted(
            document.pages.keys()
        ),
        "parse_status": status
    }


# 3. 按照HTML结构提取文本
def extract_html_text(content):

    block_tags = {
        "p", "div", "section",
        "article", "h1", "h2",
        "h3", "h4", "h5", "h6",
        "li", "ul", "ol",
        "table", "tr",
        "blockquote", "pre",
        "dt", "dd"
    }

    heading_tags = {
        "h1", "h2", "h3",
        "h4", "h5", "h6"
    }

    parts = []

    def walk(node):

        if isinstance(node, Comment):
            return

        if isinstance(node, NavigableString):

            # 合并HTML源码中的排版空白
            # 保留行内文字的正常连接
            text = re.sub(
                r"\s+",
                " ",
                str(node)
            )

            parts.append(text)

            return

        if not isinstance(node, Tag):
            return

        tag_name = node.name

        if tag_name == "br":

            parts.append("\n")

            return

        if tag_name in block_tags:

            parts.append("\n\n")

        # 保留章节标题标记
        if tag_name in heading_tags:

            level = int(tag_name[1])

            parts.append(
                "#" * level + " "
            )

        for child in node.children:

            walk(child)

        # 保留表格单元格之间的边界
        if tag_name in {"td", "th"}:

            parts.append(" | ")

        if tag_name in block_tags:

            parts.append("\n\n")

    walk(content)

    return "".join(parts)


# 4. 解析HTML
def parse_html(file_path):

    soup = BeautifulSoup(
        file_path.read_bytes(),
        "html.parser"
    )

    # 删除非正文元素
    for element in soup.select(
        "script, style, nav, footer, "
        "noscript, iframe, form, "
        ".breadcrumb, .sidebar"
    ):
        element.decompose()

    # NRC事件报告识别规则
    def event_coverage(text):

        event_numbers = re.findall(
            r"\bEvent\s+Number[\s:|]*(\d+)",
            text,
            flags=re.IGNORECASE
        )

        event_text_count = len(
            re.findall(
                r"\bEvent\s+Text\b",
                text,
                flags=re.IGNORECASE
            )
        )

        return (
            len(set(event_numbers)),
            event_text_count
        )

    # NRC网页采用专门的解析策略
    if file_path.name.startswith("NRC_"):

        candidates = soup.select(
            ".field--name-body, "
            "#main-content, "
            "#content, "
            "main, "
            "article"
        )

        # 正文选择器失效时允许检查完整网页
        candidates.append(soup.body or soup)

        valid_candidates = []

        for candidate in candidates:

            text = candidate.get_text(
                " ",
                strip=True
            )

            event_count, text_count = event_coverage(
                text
            )

            if event_count == 0 or text_count == 0:
                continue

            valid_candidates.append({
                "element": candidate,
                "event_count": event_count,
                "text_count": text_count,
                "length": len(text)
            })

        if not valid_candidates:

            raise ValueError(
                "NRC网页中未找到有效的事件报告正文"
            )

        # 优先保留事件数量最多的正文区域
        best = max(
            valid_candidates,
            key=lambda item: (
                item["event_count"],
                item["text_count"],
                -item["length"]
            )
        )

        content = best["element"]

    # 普通HTML网页
    else:

        content = (
            soup.select_one("main")
            or soup.select_one("article")
            or soup.select_one("#main-content")
            or soup.select_one("#content")
            or soup.body
            or soup
        )

    # 保留标题、段落、表格结构
    text = extract_html_text(content)

    # 再次验证NRC解析结果
    if file_path.name.startswith("NRC_"):

        event_count, text_count = event_coverage(text)

        if event_count == 0 or text_count == 0:

            raise ValueError(
                "解析后的正文缺少有效事件信息"
            )

        if event_count < best["event_count"]:

            raise ValueError(
                "解析过程丢失部分事件记录"
            )

    return {
        "text": text,
        "page_numbers": [],
        "parse_status": "success"
    }


# 5. 解析TXT
def parse_txt(file_path):

    return {
        "text": file_path.read_text(
            encoding="utf-8-sig"
        ),
        "page_numbers": [],
        "parse_status": "success"
    }


# 6. 统一文档解析入口
def parse_document(file_path):

    file_path = Path(file_path)

    suffix = file_path.suffix.lower()

    if suffix in {".pdf", ".docx"}:

        return parse_office_document(
            file_path
        )

    if suffix in {".html", ".htm"}:

        return parse_html(
            file_path
        )

    if suffix == ".txt":

        return parse_txt(
            file_path
        )

    raise ValueError(
        f"不支持的文件格式：{suffix}"
    )


# 7. 构建结构化文档记录
def build_document(file_path, metadata):

    file_hash = calculate_file_hash(
        file_path
    )

    result = parse_document(
        file_path
    )

    text = result["text"]

    if not text.strip():

        raise ValueError(
            "解析结果为空"
        )

    return {
        "document_id": f"doc_{file_hash[:20]}",
        "document_name": file_path.name,
        "equipment_category": metadata.get(
            "category", "unknown"
        ),
        "source_url": metadata.get("url"),
        "source_type": metadata.get("source_type"),
        "file_format": file_path.suffix.lower(),
        "file_hash": file_hash,
        "page_numbers": result["page_numbers"],
        "parse_status": result["parse_status"],
        "text": text,
        "text_length": len(text)
    }


# 8. 主程序
def main():
    manifest = load_json(
        MANIFEST_FILE
    )

    documents = []

    errors = []

    for metadata in tqdm(
        manifest,
        desc="文档解析"
    ):

        filename = metadata["filename"]

        if metadata.get("status") != "success":

            errors.append({
                "filename": filename,
                "stage": "download",
                "error": metadata.get("error")
            })

            continue

        file_path = RAW_DIR / filename

        try:

            document = build_document(
                file_path,
                metadata
            )

            documents.append(document)

        except Exception as e:

            errors.append({
                "filename": filename,
                "stage": "parse",
                "error": str(e)
            })

            tqdm.write(
                f"{filename} 解析失败：{e}"
            )

    save_jsonl(
        documents,
        OUTPUT_FILE
    )

    # 记录下载及解析失败的文件
    save_jsonl(
        errors,
        PROCESSED_DIR / "parse_errors.jsonl"
    )

    print("\n========== 文档解析完成 ==========")

    print("成功解析：", len(documents))

    print("失败或跳过：", len(errors))

    print("输出文件：", OUTPUT_FILE)


if __name__ == "__main__":
    main()
