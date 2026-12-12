import os
import re
import json
import time

import yaml
from dotenv import load_dotenv
from openai import OpenAI, APIStatusError, APIConnectionError

from src.utils.file_utils import BASE_DIR, CONFIG_DIR


# 1. 加载配置
load_dotenv(BASE_DIR / ".env")
with open(CONFIG_DIR / "model_config.yaml", encoding="utf-8") as f: 
    CONFIG = yaml.safe_load(f)

MODEL_CONFIG = CONFIG["annotation_model"]
MODEL_NAME = MODEL_CONFIG["model_name"]

client = None


# 2. 创建客户端
def get_client():
    global client
    if client is None:
        api_key = os.getenv(
            MODEL_CONFIG["api_key_env"]
        )

        if not api_key:
            raise ValueError("未配置API Key")

        client = OpenAI(
            api_key=api_key,
            base_url=os.getenv(
                MODEL_CONFIG["base_url_env"],
                MODEL_CONFIG["default_base_url"]
            ),
            timeout=MODEL_CONFIG["timeout"],
            max_retries=0
        )

    return client


# 3. 解析JSON
def parse_json_output(output):

    if not output:
        raise ValueError("模型输出为空")

    output = output.strip()

    output = re.sub(
        r"^```(?:json)?\s*",
        "",
        output,
        flags=re.IGNORECASE
    )

    output = re.sub(
        r"\s*```$",
        "",
        output
    )

    result = json.loads(output)

    if not isinstance(result, dict):
        raise ValueError("输出必须是JSON对象")

    return result


# 4. 调用大模型
def call_llm(system_prompt, user_prompt):

    max_retries = MODEL_CONFIG["max_retries"]

    for attempt in range(max_retries + 1):

        try:

            response = get_client().chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],
                temperature=MODEL_CONFIG["temperature"],
                max_tokens=MODEL_CONFIG["max_tokens"]
            )

            choice = response.choices[0]

            if choice.finish_reason == "length":
                raise ValueError("模型输出被截断")

            time.sleep(
                MODEL_CONFIG["request_interval"]
            )

            return parse_json_output(
                choice.message.content
            )

        except APIStatusError as e:

            if e.status_code != 429 and e.status_code < 500:
                raise

            if attempt == max_retries:
                raise

            delay = min(
                MODEL_CONFIG["retry_base_delay"] * 2 ** attempt,
                MODEL_CONFIG["retry_max_delay"]
            )

            print(f"API繁忙，{delay}秒后重试")

            time.sleep(delay)

        except (APIConnectionError, ValueError) as e:

            if attempt == max_retries:
                raise

            print(f"模型调用失败：{e}")

            time.sleep(5 * (attempt + 1))