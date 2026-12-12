import json
import hashlib
from pathlib import Path


# 1. 项目路径
BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CONFIG_DIR = BASE_DIR / "configs"
RESULTS_DIR = BASE_DIR / "results"
SUPPORTED_FORMATS = {
    ".pdf", ".docx", ".html", ".htm", ".txt"
}


# 2. 读取JSON
def load_json(file_path):
    with open(file_path, encoding="utf-8") as f:
        return json.load(f)


# 3. 保存JSON
def save_json(data, file_path):

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    temp_file = file_path.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )

    temp_file.replace(file_path)


# 4. 读取JSONL
def load_jsonl(file_path):

    with open(file_path, encoding="utf-8") as f:

        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


# 5. 保存JSONL
def save_jsonl(records, file_path):

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    temp_file = file_path.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as f:

        for record in records:

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    temp_file.replace(file_path)


# 6. 计算文件哈希值
def calculate_file_hash(file_path):

    return hashlib.sha256(
        Path(file_path).read_bytes()
    ).hexdigest()


# 7. 计算文本哈希值
def calculate_text_hash(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()
