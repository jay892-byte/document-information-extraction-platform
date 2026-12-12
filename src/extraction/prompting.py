
import json

from src.utils.file_utils import (
    CONFIG_DIR,
    load_json
)


# 1. 加载抽取Schema
SCHEMA = load_json(CONFIG_DIR / "extraction_schema.json")
FIELDS = SCHEMA["required"]


# 2. 基础System Prompt
def build_system_prompt():
    field_descriptions = []
    for field in FIELDS:

        description = SCHEMA["properties"][
            field
        ]["description"]

        field_descriptions.append(
            f"- {field}: {description}"
        )

    field_text = "\n".join(
        field_descriptions
    )

    output_template = {
        field: None
        for field in FIELDS
    }

    system_prompt = (
        "你是一名设备运维信息抽取助手。\n"
        "请根据用户提供的文档抽取以下字段：\n\n"

        f"{field_text}\n\n"

        "缺失的信息返回null。\n"
        "请按照原文语言抽取信息。\n"
        "只输出JSON对象，不要输出其他内容。\n\n"

        "JSON输出格式：\n"

        + json.dumps(
            output_template,
            ensure_ascii=False,
            indent=4
        )
    )

    return system_prompt


# 3. 构建User Prompt
def build_user_prompt(text):

    return (
        "请从以下设备运维文档中抽取信息：\n\n"
        f"{text}"
    )


# 4. 构建完整Messages
def build_messages(text):

    return [
        {
            "role": "system",
            "content": build_system_prompt()
        },
        {
            "role": "user",
            "content": build_user_prompt(text)
        }
    ]


# 5. 测试Prompt
if __name__ == "__main__":

    text = (
        "2025年7月15日，冷却水泵出现异常振动。"
        "经检查确认轴承磨损，"
        "当天更换轴承后恢复正常运行。"
    )

    messages = build_messages(text)

    print(
        json.dumps(
            messages,
            ensure_ascii=False,
            indent=4
        )
    )
