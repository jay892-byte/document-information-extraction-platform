import os
from functools import lru_cache

import yaml
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from src.utils.file_utils import (
    BASE_DIR,
    CONFIG_DIR
)


# 1. 加载模型配置
with open(
    CONFIG_DIR / "model_config.yaml",
    encoding="utf-8"
) as f:
    CONFIG = yaml.safe_load(f)


BASE_MODEL_CONFIG = CONFIG["base_model"]

QUANTIZATION_CONFIG = CONFIG["quantization"]

MODEL_NAME = BASE_MODEL_CONFIG["model_name"]

CACHE_DIR = (
    BASE_DIR / BASE_MODEL_CONFIG["cache_dir"]
)


# 2. 获取数据类型
def get_torch_dtype(dtype_name):

    dtype_mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16
    }

    if dtype_name not in dtype_mapping:

        raise ValueError(
            f"不支持的数据类型：{dtype_name}"
        )

    return dtype_mapping[dtype_name]


# 3. 构建量化配置
def build_quantization_config():

    if not QUANTIZATION_CONFIG["enabled"]:
        return None

    compute_dtype = get_torch_dtype(
        QUANTIZATION_CONFIG["bnb_4bit_compute_dtype"]
    )

    return BitsAndBytesConfig(

        load_in_4bit=QUANTIZATION_CONFIG[
            "load_in_4bit"
        ],

        bnb_4bit_quant_type=QUANTIZATION_CONFIG[
            "bnb_4bit_quant_type"
        ],

        bnb_4bit_compute_dtype=compute_dtype,

        bnb_4bit_use_double_quant=QUANTIZATION_CONFIG[
            "bnb_4bit_use_double_quant"
        ]
    )


# 4. 加载模型和Tokenizer
@lru_cache(maxsize=1)
def load_model():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA不可用，请检查GPU和PyTorch环境"
        )

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 支持已经下载好的本地模型
    model_path = os.getenv(
        "QWEN_MODEL_PATH",
        MODEL_NAME
    )

    print("正在加载模型：", model_path)

    dtype = get_torch_dtype(
        BASE_MODEL_CONFIG["torch_dtype"]
    )

    quantization_config = (
        build_quantization_config()
    )

    # 加载Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,

        cache_dir=CACHE_DIR,

        trust_remote_code=BASE_MODEL_CONFIG[
            "trust_remote_code"
        ]
    )

    if tokenizer.pad_token_id is None:

        tokenizer.pad_token = tokenizer.eos_token

    # 模型加载参数
    model_kwargs = {
        "cache_dir": CACHE_DIR,

        "dtype": dtype,

        "device_map": BASE_MODEL_CONFIG[
            "device_map"
        ],

        "trust_remote_code": BASE_MODEL_CONFIG[
            "trust_remote_code"
        ]
    }

    if quantization_config is not None:

        model_kwargs["quantization_config"] = (
            quantization_config
        )

    # 加载Qwen模型
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        **model_kwargs
    )

    # 切换为推理模式
    model.eval()

    print("模型加载完成")

    print("模型类型：", model.config.model_type)

    print("显卡：", torch.cuda.get_device_name(0))

    print(
        "当前显存占用：",
        round(
            torch.cuda.memory_allocated() / 1024 ** 3,
            2
        ),
        "GB"
    )

    return model, tokenizer


# 5. 模型加载测试
if __name__ == "__main__":

    model, tokenizer = load_model()

    print("Tokenizer词表大小：", len(tokenizer))

    print("模型设备分布：", model.hf_device_map)
