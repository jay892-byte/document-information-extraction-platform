
from datetime import datetime, timezone

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm





from src.utils.file_utils import (
    RAW_DIR,
    SUPPORTED_FORMATS,
    load_json,
    save_json,
    calculate_file_hash
)


# 1. 路径配置
RAW_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MANIFEST_FILE = RAW_DIR / "source_manifest.json"


# 2. 数据来源
OLD_BASE_URL = (
    "https://www.nrc.gov/reading-rm/"
    "doc-collections/event-status/event"
)

NEW_BASE_URL = (
    "https://www.nrc.gov/documents-reports/"
    "document-collections/events-reports-associated-with/"
    "event-notification-reports"
)

OLD_DATES = [
    "20220827",
    "20231120",
    "20240118",
    "20240219",
    "20240224",
    "20240321",
    "20240708",
    "20241010",
    "20241028",
    "20241029",
    "20241205"
]

# 仅使用本次已核对的旧地址
OLD_DATES.remove("20231120")

NEW_DATES = [
    "20240324",
    "20241126",
    "20250219",
    "20250603",
    "20250622",
    "20250728",
    "20250809",
    "20251112",
    "20251119"
]

DOCUMENTS = {
    f"NRC_{day}.html":
        f"{OLD_BASE_URL}/{day[:4]}/{day}en"
    for day in OLD_DATES
}

DOCUMENTS.update({
    f"NRC_{day}.html":
        f"{NEW_BASE_URL}/{day[:4]}/{day}en"
    for day in NEW_DATES
})


# 3. 检查NRC网页内容
def validate_html(content):

    soup = BeautifulSoup(
        content,
        "html.parser"
    )

    text = soup.get_text(
        " ",
        strip=True
    ).lower()

    if "event notification" not in text:

        raise ValueError(
            "未找到预期的事件报告"
        )

    if "event text" not in text and "event number" not in text:

        raise ValueError(
            "网页可能缺少实际事件内容"
        )


# 4. 下载文档
def download_document(url, file_path):

    response = requests.get(
        url,
        timeout=(15, 120),
        headers={
            "User-Agent": "Mozilla/5.0"
        }
    )

    response.raise_for_status()

    validate_html(response.content)

    temp_file = file_path.with_suffix(".tmp")

    temp_file.write_bytes(
        response.content
    )

    temp_file.replace(file_path)


# 5. 加载已有登记表
def load_manifest():

    if not MANIFEST_FILE.exists():
        return {}

    return {
        record["filename"]: record
        for record in load_json(MANIFEST_FILE)
    }


# 6. 生成文档登记信息
def create_metadata(file_path, previous):

    return {
        "filename": file_path.name,
        "category": previous.get(
            "category", "unknown"
        ),
        "source_type": previous.get(
            "source_type", "local_file"
        ),
        "url": previous.get("url"),
        "format": file_path.suffix.lower().lstrip("."),
        "file_size": file_path.stat().st_size,
        "file_hash": calculate_file_hash(file_path),
        "download_time": previous.get("download_time"),
        "status": "success",
        "error": None
    }


# 7. 主程序
def main():

    manifest = load_manifest()

    # 下载公开文档
    for filename, url in tqdm(
        DOCUMENTS.items(),
        desc="下载公开文档"
    ):

        file_path = RAW_DIR / filename

        previous = {
            **manifest.get(filename, {}),
            "category": "mixed",
            "source_type": "public_website",
            "url": url
        }

        try:

            needs_download = not file_path.exists()

            if not needs_download:

                try:

                    validate_html(
                        file_path.read_bytes()
                    )

                except ValueError:

                    needs_download = True

            if needs_download:

                download_document(
                    url,
                    file_path
                )

                previous["download_time"] = (
                    datetime.now(timezone.utc).isoformat()
                )

            manifest[filename] = create_metadata(
                file_path,
                previous
            )

        except Exception as e:

            manifest[filename] = {
                **previous,
                "filename": filename,
                "format": "html",
                "status": "failed",
                "error": str(e)
            }

            tqdm.write(
                f"{filename} 下载失败：{e}"
            )

    # 登记已有的PDF、Word、HTML等文件
    for file_path in sorted(RAW_DIR.iterdir()):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_FORMATS:
            continue

        if file_path.name in DOCUMENTS:
            continue

        previous = manifest.get(
            file_path.name, {}
        )

        try:

            if file_path.stat().st_size == 0:
                raise ValueError("文件为空")

            if (
                file_path.name.startswith("NRC_")
                and file_path.suffix.lower() in {".html", ".htm"}
            ):

                validate_html(
                    file_path.read_bytes()
                )

            manifest[file_path.name] = create_metadata(
                file_path,
                previous
            )

        except Exception as e:

            manifest[file_path.name] = {
                **previous,
                "filename": file_path.name,
                "status": "failed",
                "error": str(e)
            }

    # 检查登记表中已不存在的文件
    for filename, record in manifest.items():

        if not (RAW_DIR / filename).is_file():

            record["status"] = "failed"

            record["error"] = "原始文件不存在"

    # 保存统一登记表
    records = list(
        manifest.values()
    )

    save_json(
        records,
        MANIFEST_FILE
    )

    print("\n========== 数据收集完成 ==========")

    print("登记文档：", len(records))

    print("下载或登记成功：", sum(
        record["status"] == "success"
        for record in records
    ))

    print("失败数量：", sum(
        record["status"] == "failed"
        for record in records
    ))

    print("登记表：", MANIFEST_FILE)


if __name__ == "__main__":
    main()
