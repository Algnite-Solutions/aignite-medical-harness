"""Production checks for a real, single-call medical tool test session.

Checks inspect the recorded Agent exchange; generated claims alone cannot make
a test pass. This module neither calls providers nor imports the test suite.
"""
from __future__ import annotations

import json
import math
import re

from .medical_tools import make_tools
from .image_analysis_tools import SII_IMAGE_TOOL
from .image_service import SII_VERSION, DESCRIPTION_QUALITY_TARGET


SYSTEM = (
    "You are testing a real medical tool integration. Respond in English by default. Follow the requested tool name and JSON "
    "arguments exactly. Invoke that tool exactly once through structured tool_calls before "
    "answering. Do not substitute a written description for an actual call. After the result, "
    "base your concise final answer only on the returned content and copy the requested source "
    "identifiers and titles exactly. If the tool fails or returns no results, report that honestly. "
    "Do not fabricate results, change arguments, call another tool, or retry."
)

CASES = [{
    "tool": SII_IMAGE_TOOL, "title": "通用影像专家＋SII",
    "description": "上传一张图片，验证 Agent 能收到图像描述及其 SII 质量分。",
    "arguments": {"query": "Describe the visible findings and limitations.", "image_ids": ["image-1"]},
    "summary_instruction": "Copy the image evidence ID and the returned SII score. If unavailable, "
        "state the returned reason. Copy one continuous passage of at least 20 characters "
        "from the description inside <evidence_quote>...</evidence_quote>.",
}]


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _schema_check(value, schema, path):
    expected = schema.get("type")
    types = {"object": dict, "array": list, "string": str, "integer": int, "boolean": bool}
    if expected == "number":
        _require(type(value) in {int, float} and math.isfinite(value), f"{path} 必须是有限数字")
    elif expected in types:
        labels = {"object": "JSON 对象", "array": "数组", "string": "字符串",
                  "integer": "整数（不能用布尔值代替）", "boolean": "布尔值 true 或 false"}
        _require(type(value) is types[expected], f"{path} 必须是{labels[expected]}")
    if "enum" in schema:
        _require(value in schema["enum"], f"{path} 必须是以下值之一：{json.dumps(schema['enum'], ensure_ascii=False)}")
    if expected == "object":
        _require(all(isinstance(key, str) for key in value), f"{path} 的字段名必须是字符串")
        properties = schema.get("properties", {})
        missing = set(schema.get("required", [])) - value.keys()
        _require(not missing, f"{path} 缺少必填字段：{', '.join(sorted(missing))}")
        unknown = value.keys() - properties.keys()
        if schema.get("additionalProperties") is False:
            _require(not unknown, f"{path} 包含未知字段：{', '.join(sorted(unknown))}")
        for key, item in value.items():
            if key in properties:
                _schema_check(item, properties[key], f"{path}.{key}")
    if expected == "array":
        _require(len(value) >= schema.get("minItems", 0), f"{path} 至少需要 {schema.get('minItems')} 个元素")
        _require(len(value) <= schema.get("maxItems", len(value)), f"{path} 最多允许 {schema.get('maxItems')} 个元素")
        for index, item in enumerate(value):
            _schema_check(item, schema.get("items", {}), f"{path}[{index}]")
    if expected == "string":
        _require(len(value) >= schema.get("minLength", 0), f"{path} 太短，至少需要 {schema.get('minLength')} 个字符")
        _require(len(value) <= schema.get("maxLength", len(value)), f"{path} 太长，最多允许 {schema.get('maxLength')} 个字符")
    if expected in {"integer", "number"}:
        if "minimum" in schema:
            _require(value >= schema["minimum"], f"{path} 不能小于 {schema['minimum']}")
        if "maximum" in schema:
            _require(value <= schema["maximum"], f"{path} 不能大于 {schema['maximum']}")


def validate_arguments(tool, args):
    """Validate actual registered schemas without performing a tool request."""
    _require(isinstance(tool, str), "工具名必须是字符串")
    available = {item.name: item for item in make_tools()}
    _require(tool in available, f"未知医学工具：{tool}")
    _schema_check(args, available[tool].parameters, "参数")
    _require(bool(args["query"].strip()), "参数.query 不能是空白字符串")
    _require(bool(args["image_ids"][0].strip()), "参数.image_ids 不能包含空白图片 ID")


def _summary_instruction(tool, args):
    return CASES[0]["summary_instruction"]


def make_prompt(tool, args):
    validate_arguments(tool, args)
    return (
        f"Actually call {tool} exactly once using these exact JSON arguments: "
        f"{json.dumps(args, ensure_ascii=False)}. Use structured tool_calls; do not merely describe a call. "
        "After its actual result arrives, give a concise final answer. "
        f"{_summary_instruction(tool, args)} "
        "If there is an error or no result, report it honestly. Do not fabricate results, silently "
        "switch parameters, call any other tool, or retry the request."
    )


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _normalized(value):
    return " ".join(value.split()) if isinstance(value, str) else ""


def _same_json(left, right):
    # Python considers True == 1 and 1 == 1.0; exact JSON arguments must not.
    return json.dumps(left, sort_keys=True, ensure_ascii=False, allow_nan=False) == json.dumps(
        right, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _arguments(value):
    _require(isinstance(value, str), "工具调用 arguments 必须是 JSON 字符串")
    try:
        result = json.loads(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"工具调用参数不是有效 JSON：{exc}") from None
    _require(isinstance(result, dict), "工具调用参数必须解析为 JSON 对象")
    return result


def _payload(result):
    _require(_text(result.get("content")), "没有工具返回内容，不能只凭模型回答判定成功")
    try:
        payload = json.loads(result["content"].split("\nCiteable evidence IDs:", 1)[0])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"工具结果不是有效 JSON：{exc}") from None
    _require(isinstance(payload, (dict, list)) and bool(payload), "工具返回为空，未取得可核验结果")
    if isinstance(payload, dict):
        _require("error" not in payload, f"工具报告错误：{payload.get('error')}")
    else:
        _require(all(isinstance(row, dict) and "error" not in row for row in payload), "工具结果列表含无效条目或错误")
    return payload


def _result_rows(tool, args, payload):
    _require(tool == SII_IMAGE_TOOL, "不支持该工具的结果检查")
    _require(isinstance(payload, dict) and _text(payload.get("analysis")), "没有返回图像描述")
    _require(payload.get("image_ids") == args["image_ids"], "图片 ID 与请求不一致")
    details = payload.get("confidence_details") or {}
    _require(details.get("version") == SII_VERSION and details.get("target") == DESCRIPTION_QUALITY_TARGET,
             "未返回稳定 SII 单图描述质量分的来源")
    score = payload.get("confidence")
    _require((type(score) in {float, int} and math.isfinite(score) and 0 <= score <= 1)
             or (score is None and _text(details.get("reason"))), "需要 0–1 的分数或缺失原因")
    return [payload]


def evaluate(tool, args, exported_session):
    """Return independent, Chinese-readable checks, including on malformed exports."""
    checks = []

    def check(name, operation):
        try:
            detail = operation()
            checks.append({"name": name, "passed": True, "detail": str(detail or "检查通过")})
        except Exception as exc:
            checks.append({"name": name, "passed": False, "detail": str(exc) or type(exc).__name__})

    exported = exported_session if isinstance(exported_session, dict) else {}
    raw_trace = exported.get("trace")
    events = [row for row in raw_trace if isinstance(row, dict)] if isinstance(raw_trace, list) else []
    chain = [row for row in events if row.get("kind") not in {"user_message", "turn_end", "model_request", "gpu_preparation", "gpu_restoration"}]
    raw_messages = exported.get("messages")
    messages = raw_messages.get("session") if isinstance(raw_messages, dict) else raw_messages
    history = [row for row in messages if isinstance(row, dict)] if isinstance(messages, list) else []
    responses = [row for row in chain if row.get("kind") == "model_response"]
    requests = [row for row in chain if row.get("kind") == "tool_call"]
    results = [row for row in chain if row.get("kind") == "tool_result"]
    first, last = (responses[0], responses[-1]) if responses else ({}, {})
    requested = requests[0] if requests else {}
    returned = results[0] if results else {}
    final = last.get("content", "")
    tool_messages = [row for row in history if row.get("role") == "tool"]
    assistant_messages = [row for row in history if row.get("role") == "assistant"]

    def valid_input():
        validate_arguments(tool, args)
        return "参数符合当前真实工具 schema，类型、必填字段及取值范围有效"

    def valid_export():
        _require(isinstance(exported_session, dict), "会话导出必须是 JSON 对象")
        _require(isinstance(raw_trace, list) and all(isinstance(row, dict) for row in raw_trace), "trace 缺失或包含无效事件")
        _require(isinstance(messages, list) and all(isinstance(row, dict) for row in messages), "messages.session 缺失或格式无效")
        manifest = exported.get("manifest")
        _require(isinstance(manifest, dict), "manifest 缺失或格式无效")
        _require(manifest.get("termination") in {"idle", "completed", "quit", "eof"},
                 f"会话未正常完成，状态为 {manifest.get('termination')!r}")
        ends = [row for row in events if row.get("kind") == "turn_end"]
        _require(len(ends) == 1, f"必须有且仅有一个 turn_end，实际为 {len(ends)} 个；缺少结束事件不能确认会话完成")
        _require(all(row.get("status") in {"idle", "completed"} and not row.get("error") for row in ends),
                 "turn_end 记录显示会话失败或尚未完成")
        return "会话已结束，原始消息和事件记录可读取"

    def complete_chain():
        expected = ["model_start", "model_response", "tool_call", "tool_result", "model_start", "model_response"]
        observed = [row.get("kind") for row in chain]
        _require(observed == expected, f"需要一次真实工具调用及随后回答；实际事件顺序：{observed}")
        _require([row.get("step") for row in chain] == [1, 1, 1, 1, 2, 2], "事件 step 不对应第 1 次请求、工具执行和第 2 次请求")
        logged_requests = [row for row in events if row.get('kind') == 'model_request']
        if logged_requests:
            _require([row.get('step') for row in logged_requests] == [1, 2],
                     '原始请求记录必须对应工具调用前后各一次模型请求')
        _require(_text(final) and not last.get("tool_calls"), "第二次模型返回不是完整最终回答")
        for end in (row for row in events if row.get("kind") == "turn_end"):
            _require(end.get("answer") == final, "turn_end 的最终回答与模型响应不一致")
        return "两次模型请求之间恰好执行一次工具，顺序完整，无重试或替代调用"

    def exact_call():
        _require(len(requests) == len(results) == 1, "必须恰好有一个工具请求和一个工具结果")
        _require(requested.get("name") == returned.get("name") == tool, "实际调用的工具名与测试工具不一致")
        observed = _arguments(requested.get("arguments"))
        validate_arguments(tool, observed)
        _require(_same_json(observed, args), f"实际工具参数与请求不一致：{json.dumps(observed, ensure_ascii=False)}")
        recorded_calls = first.get("tool_calls")
        _require(isinstance(recorded_calls, list) and len(recorded_calls) == 1, "模型未返回恰好一个结构化 tool_calls")
        item = recorded_calls[0]
        _require(isinstance(item, dict) and item.get("type") == "function", "模型工具调用不是 function 类型")
        function = item.get("function")
        _require(isinstance(function, dict) and function.get("name") == tool, "模型响应中的函数名与执行事件不一致")
        _require(_same_json(_arguments(function.get("arguments")), args), "模型 tool_calls 参数与测试请求不一致")
        return "实际结构化调用的名称、参数和 JSON 类型与本次请求完全一致"

    def linked_id():
        identifier = requested.get("tool_call_id")
        _require(_text(identifier), "工具请求缺少有效 tool_call_id")
        _require(returned.get("tool_call_id") == identifier, "工具结果的 call ID 不对应工具请求")
        recorded = first.get("tool_calls") or []
        _require(len(recorded) == 1 and isinstance(recorded[0], dict) and recorded[0].get("id") == identifier,
                 "模型响应的 tool call ID 与执行事件不一致")
        _require(len(tool_messages) == 1 and tool_messages[0].get("tool_call_id") == identifier,
                 "历史记录中没有且仅有一条对应 call ID 的 tool 消息")
        return f"模型请求、工具执行、工具结果与历史消息使用同一 ID：{identifier}"

    def matching_history():
        _require(len(assistant_messages) == 2 and len(tool_messages) == 1, "历史记录必须包含两次 assistant 响应和一次 tool 结果")
        _require([row.get("role") for row in history if row.get("role") in {"assistant", "tool"}]
                 == ["assistant", "tool", "assistant"], "历史记录中的模型与工具消息顺序错误")
        _require(tool_messages[0].get("content") == returned.get("content"), "历史 tool 内容与实际工具结果事件不一致")
        for message, response in zip(assistant_messages, responses):
            for key in ("content", "reasoning_content"):
                _require(message.get(key) == response.get(key), f"历史 assistant 的 {key} 与事件记录不一致")
            _require((message.get("tool_calls") or []) == (response.get("tool_calls") or []), "历史 assistant 工具调用与事件记录不一致")
        return "原始模型响应和工具结果完整保存在会话历史中，内容与 trace 一致"

    def reasoning():
        _require(len(responses) == 2, "未取得工具调用前后两次模型响应")
        for index, response in enumerate(responses, 1):
            _require(_text(response.get("reasoning_content")) and response.get("reasoning_status") == "provided",
                     f"第 {index} 次模型响应未提供非空 reasoning_content")
            _require(response.get("finish_reason") in {"stop", "tool_calls"},
                     f"第 {index} 次响应的结束原因不能确认完整生成：{response.get('finish_reason')!r}")
            _require(not response.get("error"), f"第 {index} 次模型响应记录了错误：{response.get('error')}")
        _require(last.get("finish_reason") == "stop", "最终回答未正常 stop，可能不完整")
        return "工具调用前和收到结果后均有真实 reasoning，且生成正常结束"

    def successful_tool():
        _require(len(results) == 1 and returned.get("status") == "returned", f"工具未成功返回，执行状态为 {returned.get('status')!r}")
        payload = _payload(returned)
        return f"工具返回有效、非空且不含 error 的 JSON {'列表' if isinstance(payload, list) else '对象'}"

    def result_content():
        validate_arguments(tool, args)
        rows = _result_rows(tool, args, _payload(returned))
        return f"取得 {len(rows)} 条符合本次参数要求、包含可核验内容的候选结果"

    def uses_result():
        _require(_text(final), "未取得最终模型回答")
        validate_arguments(tool, args)
        payload = _payload(returned)
        _result_rows(tool, args, payload)
        _require(args["image_ids"][0] in final, "最终回答未引用本次图片 ID")
        quotes = re.findall(r"<evidence_quote>(.*?)</evidence_quote>", final, flags=re.DOTALL)
        _require(len(quotes) == 1, "最终回答必须包含一个 <evidence_quote> 原文引用")
        quote = _normalized(quotes[0])
        _require(len(quote.replace(args["image_ids"][0], "").strip()) >= 20, "影像原文引用不足 20 个字符")
        _require(quote in _normalized(payload["analysis"]), "引用并非本次工具返回的描述原文")
        return f"最终回答引用了图片 ID 及其描述原文：{quote[:160]}"

    check("参数校验", valid_input)
    check("会话完成与导出", valid_export)
    check("完整调用顺序", complete_chain)
    check("工具名称与精确参数", exact_call)
    check("工具调用 ID 对应", linked_id)
    check("原始历史一致性", matching_history)
    check("每步 reasoning 与完整生成", reasoning)
    check("工具成功返回", successful_tool)
    check("本次结果内容", result_content)
    check("最终回答使用真实结果", uses_result)

    def isolated_expert():
        metadata = returned.get("metadata") or {}
        payload = _payload(returned)
        _require(metadata.get("status") == "completed" and metadata.get("finish_reason") == "stop"
                 and metadata.get("cached") is False, "需要一次完整的现场视觉推理")
        _require(isinstance(payload, dict) and "reasoning_content" not in payload,
                 "专家 CoT 出现在主 Agent 的工具结果中")
        reasoning_text = metadata.get("reasoning_content")
        if payload.get("confidence") is not None:
            _require(_text(reasoning_text), "已有分数，但缺少可核对的原始 CoT")
        _require(not reasoning_text or reasoning_text not in returned["content"],
                 "专家 CoT 原文泄入了主 Agent 的工具消息")
        return "专家 CoT 仅保存在轨迹，工具返回描述和质量分"

    check("专家推理与上下文隔离", isolated_expert)
    return checks
