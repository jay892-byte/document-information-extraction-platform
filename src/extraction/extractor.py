import json
import time
from copy import deepcopy

import torch

from src.models.model_loader import (
    load_model,
    CONFIG,
    MODEL_NAME
)

from src.extraction.prompting import (
    build_messages
)

from src.extraction.validator import (
    validate_output
)


# 1. 加载推理配置
GENERATION_CONFIG = CONFIG["generation"]


# 2. 信息抽取类
class InformationExtractor:

    def __init__(self):

        self.model, self.tokenizer = load_model()

        self.device = (
            self.model.get_input_embeddings()
            .weight.device
        )

        self.max_input_tokens = (
            GENERATION_CONFIG["max_input_tokens"]
        )

        self.max_new_tokens = (
            GENERATION_CONFIG["max_new_tokens"]
        )


    # 3. 构建模型输入
    def prepare_inputs(self, messages):

        # 将Messages转换为Qwen聊天模板
        prompt = self.tokenizer.apply_chat_template(
            messages,

            tokenize=False,

            add_generation_prompt=True
        )

        # 将文本转换为Token ID
        inputs = self.tokenizer(
            prompt,

            return_tensors="pt",

            add_special_tokens=False,

            truncation=False
        )

        input_tokens = inputs[
            "input_ids"
        ].shape[1]

        # 防止输入过长
        if input_tokens > self.max_input_tokens:

            raise ValueError(
                f"输入长度为{input_tokens} tokens，"
                f"超过限制{self.max_input_tokens}"
            )

        inputs = inputs.to(
            self.device
        )

        return inputs, input_tokens


    # 4. 模型推理
    @torch.inference_mode()
    def generate(self, messages):

        inputs, input_tokens = (
            self.prepare_inputs(messages)
        )

        generation_config = deepcopy(
            self.model.generation_config
        )

        generation_config.max_new_tokens = (
            self.max_new_tokens
        )

        generation_config.do_sample = (
            GENERATION_CONFIG["do_sample"]
        )

        generation_config.pad_token_id = (
            self.tokenizer.pad_token_id
        )

        # Baseline采用贪心解码
        if not generation_config.do_sample:

            generation_config.temperature = None

            generation_config.top_p = None

            generation_config.top_k = None

        # 准确统计GPU推理耗时
        torch.cuda.synchronize()

        start_time = time.perf_counter()

        output_ids = self.model.generate(
            **inputs,

            generation_config=generation_config,

            use_cache=True
        )

        torch.cuda.synchronize()

        latency = time.perf_counter() - start_time

        # 只保留模型新生成的Token
        generated_ids = output_ids[
            0, input_tokens:
        ]

        # 将Token ID转换回文本
        raw_output = self.tokenizer.decode(
            generated_ids,

            skip_special_tokens=True
        )

        output_tokens = len(
            generated_ids
        )

        return {
            "raw_output": raw_output,

            "input_tokens": input_tokens,

            "output_tokens": output_tokens,

            "latency_seconds": round(
                latency, 4
            ),

            "reached_token_limit": (
                output_tokens >= self.max_new_tokens
            )
        }


    # 5. 完整信息抽取流程
    def extract(self, text, messages=None):

        if not isinstance(text, str):

            raise ValueError("输入必须为字符串")

        if not text.strip():

            raise ValueError("输入文本为空")

        # 构建基础Prompt
        # 后续Prompt实验也可以传入自定义Messages
        if messages is None:

            messages = build_messages(
                text
            )

        # 模型生成
        generation_result = self.generate(
            messages
        )

        # 校验模型输出
        validation_result = validate_output(
            generation_result["raw_output"]
        )

        # 返回完整抽取结果
        return {
            "model_name": MODEL_NAME,

            **generation_result,

            **validation_result
        }


# 6. 单条文本推理测试
def main():

    text = (
        "2025年7月15日，冷却水泵出现异常振动。"
        "经检查确认故障原因为轴承磨损。"
        "维修人员于当天更换了轴承，"
        "处理完成后设备恢复正常运行。"
    )

    extractor = InformationExtractor()

    result = extractor.extract(
        text
    )

    print("\n========== 输入文档 ==========")

    print(text)

    print("\n========== 模型抽取结果 ==========")

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=4
        )
    )


if __name__ == "__main__":
    main()
