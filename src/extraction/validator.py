import json
from jsonschema import (
    Draft202012Validator,
    FormatChecker
)

from src.utils.file_utils import (
    CONFIG_DIR,
    load_json
)


# 1. 加载JSON Schema
SCHEMA = load_json(
    CONFIG_DIR / "extraction_schema.json"
)

VALIDATOR = Draft202012Validator(
    SCHEMA,
    format_checker=FormatChecker()
)


# 2. 检查重复JSON字段
def check_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:

            raise ValueError(
                f"存在重复JSON字段：{key}"
            )

        result[key] = value

    return result


# 3. 禁止非标准JSON常量
def reject_constant(value):

    raise ValueError(
        f"非法JSON常量：{value}"
    )


# 4. 解析模型输出
def parse_output(raw_output):

    if not isinstance(raw_output, str):

        raise ValueError("模型输出不是字符串")

    if not raw_output.strip():

        raise ValueError("模型输出为空")

    return json.loads(
        raw_output.strip(),

        object_pairs_hook=check_duplicate_keys,

        parse_constant=reject_constant
    )


# 5. 校验模型输出
def validate_output(raw_output):

    result = {
        "json_valid": False,
        "schema_valid": False,
        "valid": False,
        "prediction": None,
        "errors": []
    }

    # JSON语法检查
    try:

        prediction = parse_output(
            raw_output
        )

    except (ValueError, TypeError) as e:

        result["errors"].append(
            f"JSON解析失败：{e}"
        )

        return result

    result["json_valid"] = True

    result["prediction"] = prediction

    # JSON Schema检查
    schema_errors = list(
        VALIDATOR.iter_errors(
            prediction
        )
    )

    for error in schema_errors:

        field = ".".join(
            str(item)
            for item in error.path
        )

        result["errors"].append(
            f"{field or 'root'}：{error.message}"
        )

    if schema_errors:

        return result

    result["schema_valid"] = True

    # 额外字段值检查
    for field, value in prediction.items():

        if isinstance(value, str):

            if value.strip().lower() in {
                "", "null", "none"
            }:

                result["errors"].append(
                    f"{field}存在非法空值字符串"
                )

    result["valid"] = (
        len(result["errors"]) == 0
    )

    return result


# 6. 测试输出校验
if __name__ == "__main__":

    raw_output = """
    {
        "equipment_name": "冷却水泵",
        "fault_phenomenon": "异常振动",
        "fault_cause": "轴承磨损",
        "treatment": "更换轴承",
        "treatment_time": "2025-07-15",
        "treatment_result": "恢复正常运行"
    }
    """

    result = validate_output(
        raw_output
    )

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=4
        )
    )
