"""Production checks for a real, single-call medical tool test session.

Checks inspect the recorded Agent exchange; generated claims alone cannot make
a test pass. This module neither calls providers nor imports the test suite.
"""
from __future__ import annotations

import json
import math
import re

from .medical_tools import make_tools
from .domain_expert_tools import EXPERTS, is_domain_expert


SYSTEM = (
    "You are testing a real medical tool integration. Respond in English by default. Follow the requested tool name and JSON "
    "arguments exactly. Invoke that tool exactly once through structured tool_calls before "
    "answering. Do not substitute a written description for an actual call. After the result, "
    "base your concise final answer only on the returned content and copy the requested source "
    "identifiers and titles exactly. If the tool fails or returns no results, report that honestly. "
    "Do not fabricate results, change arguments, call another tool, or retry."
)

LEGACY_CASES = [
    {"tool": "pubmed_search", "title": "PubMed 文献检索",
     "description": "让 Agent 检索真实文献，并在回答中引用本次返回的 PMID 和标题。",
     "arguments": {"query": "psoriasis", "retmax": 1, "abstract": True},
     "summary_instruction": "Copy the first returned article's exact PMID and title, then summarize its abstract briefly."},
    {"tool": "paper_fulltext", "title": "开放论文全文",
     "description": "读取指定论文的章节，核对真实正文、PMCID 与标题。",
     "arguments": {"pmcid": "PMC7092803", "section": "abstract", "max_chars": 2000},
     "summary_instruction": "Copy the returned PMCID and exact article title, then briefly summarize the returned section text."},
    {"tool": "clinical_trial_search", "title": "临床试验检索",
     "description": "按注册疾病字段检索并按相关性排序；核对编号、标题、疾病、状态与更新日期，不判断个人入组资格。",
     "arguments": {"condition": "diabetes", "max_results": 1},
     "summary_instruction": "Copy the first returned study's exact NCT ID, title, recruitment status, at least one registered condition, and last_update date. Do not claim individual eligibility or current site availability."},
    {"tool": "analyze_images", "title": "图片分析工具",
     "description": "上传一张图片，由 Agent 调用远端视觉专家，再引用实际分析结果。",
     "arguments": {
         "query": "Briefly describe visible structures and uncertainties in this image. "
                  "Identify the image by its exact supplied Image ID; do not give a definitive diagnosis.",
         "image_ids": ["image-1"],
     },
     "summary_instruction": "Copy the exact image evidence ID and summarize the tool's observations and uncertainty. "
                            "Quote one continuous verbatim prose passage from the returned analysis, at least "
                            "20 characters excluding image IDs, inside <evidence_quote>...</evidence_quote>."},
]
CASES = [{
    'tool': domain+'_expert_with_confidence', 'title': label+'领域专家＋置信度',
    'description': '上传一张对应领域图片，验证 Agent→远端领域专家→答案和置信度→Agent 的完整链路；不评价医学准确率。',
    'arguments': {'query':'Describe the visible findings and limitations in this image.','image_ids':['image-1']},
    'summary_instruction': 'Copy the exact image evidence ID and report the returned confidence and domain. '
        'If confidence is null, explain the returned reason. Quote one continuous passage from the returned '
        'analysis, at least 20 characters excluding image IDs, inside <evidence_quote>...</evidence_quote>.'
} for domain, (label, _) in EXPERTS.items()]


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
    for key in ("query", "condition"):
        if key in args:
            _require(bool(args[key].strip()), f"参数.{key} 不能是空白字符串")
    if tool == "paper_fulltext":
        _require(re.fullmatch(r"PMC[1-9]\d*", args["pmcid"].strip(), flags=re.IGNORECASE) is not None,
                 "参数.pmcid 必须是 PMC 编号，例如 PMC7092803；不能填写 PMID、DOI 或网址")
    if tool == "analyze_images" or is_domain_expert(tool):
        _require(all(item.strip() for item in args["image_ids"]), "参数.image_ids 不能包含空白图片 ID")
        _require(len(set(args["image_ids"])) == len(args["image_ids"]), "参数.image_ids 不能重复")


def _summary_instruction(tool, args):
    if tool == "pubmed_search":
        tail = " Then briefly summarize its returned abstract." if args.get("abstract", True) else " No abstract is requested."
        return "Copy the first returned article's exact PMID and title." + tail
    if tool == "guideline_search":
        source = "europepmc" if args.get("live", True) else "local_index"
        return (f"Select a returned row whose source is {source}. Copy its exact URL and title together "
                "and state that source. Do not replace a missing requested source with another source.")
    return next(case["summary_instruction"] for case in CASES if case["tool"] == tool)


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
    """Validate content, returning rows whose identifiers must appear in the answer."""
    if tool in {"pubmed_search", "guideline_search", "clinical_trial_search"}:
        _require(isinstance(payload, list) and payload, "检索未返回非空结果列表")
        _require(all(isinstance(row, dict) for row in payload), "检索结果条目必须是 JSON 对象")
    if tool == "pubmed_search":
        row = payload[0]
        _require(isinstance(row.get("pmid"), str) and re.fullmatch(r"[1-9]\d*", row["pmid"]), "首条文献缺少有效 PMID")
        _require(_text(row.get("title")), "首条文献没有标题")
        _require(isinstance(row.get("url"), str) and row["url"].startswith("https://pubmed.ncbi.nlm.nih.gov/"), "文献来源不是 PubMed URL")
        if args.get("abstract", True):
            _require(_text(row.get("abstract")), "本次请求了摘要，但首条返回摘要为空；仅元数据不能通过摘要检查")
        _require(len(payload) <= args.get("retmax", 5), "返回文献数量超过请求的 retmax")
        return [row]
    if tool == "guideline_search":
        source = "europepmc" if args.get("live", True) else "local_index"
        selected = [row for row in payload if row.get("source") == source]
        _require(bool(selected), "未返回 Europe PMC 在线结果；只有本地条目不能通过联网检查" if source == "europepmc"
                 else "未返回本地指南索引结果")
        _require(all(_text(row.get("title")) and isinstance(row.get("url"), str)
                     and row["url"].startswith("https://") for row in selected), "指南结果缺少有效标题或 HTTPS 来源链接")
        return selected
    if tool == "paper_fulltext":
        _require(isinstance(payload, dict), "论文全文结果必须是 JSON 对象")
        _require(payload.get("pmcid") == args["pmcid"].strip().upper(), "返回 PMCID 与本次请求不一致")
        _require(_text(payload.get("title")), "全文结果没有论文标题")
        sections = payload.get("sections")
        _require(isinstance(sections, list) and sections and all(isinstance(section, dict) for section in sections),
                 "全文结果没有有效章节列表")
        _require(any(_text(section.get("text")) for section in sections), "章节列表存在，但没有正文文字")
        _require(all(isinstance(section.get("text"), str) for section in sections), "章节正文类型无效")
        _require(sum(len(section["text"]) for section in sections) <= args.get("max_chars", 20000),
                 "返回正文超过本次 max_chars 限制")
        requested = args.get("section", "").strip().casefold()
        if requested:
            available = payload.get("available_sections", [])
            exact_id = any(isinstance(section, dict) and str(section.get("id", "")).casefold() == requested
                           for section in available) if isinstance(available, list) else False
            _require(all(str(section.get("id", "")).casefold() == requested if exact_id else
                         (str(section.get("id", "")).casefold() == requested
                          or requested in str(section.get("title", "")).casefold()) for section in sections),
                     f"返回章节不符合本次 section={args['section']!r}")
        return [payload]
    if tool == "clinical_trial_search":
        row = payload[0]
        _require(isinstance(row.get("nct_id"), str) and re.fullmatch(r"NCT\d{8}", row["nct_id"]), "首条试验缺少有效 NCT 编号")
        _require(_text(row.get("title")) and _text(row.get("status")), "首条试验缺少标题或招募状态")
        _require(isinstance(row.get("conditions"), list) and row["conditions"]
                 and all(_text(condition) for condition in row["conditions"]), "首条试验缺少可核对的注册疾病字段")
        _require(isinstance(row.get("url"), str) and row["url"].startswith("https://clinicaltrials.gov/study/"),
                 "试验来源不是 ClinicalTrials.gov URL")
        requested_status = args.get("status", "").strip().upper()
        if requested_status:
            _require(all(row.get("status") == requested_status for row in payload), "返回试验状态不符合本次筛选条件")
        _require(len(payload) <= args.get("max_results", 5), "返回试验数量超过请求的 max_results")
        return [row]
    _require(tool == "analyze_images" or is_domain_expert(tool), "不支持该工具的结果检查")
    _require(isinstance(payload, dict) and _text(payload.get("analysis")), "视觉工具没有返回非空分析文字")
    _require(payload.get("image_ids") == args["image_ids"], "视觉结果中的图片 ID 与本次请求不一致")
    if is_domain_expert(tool):
        _require(payload.get('model') == 'Qwen3.5-9B', '领域专家返回的模型身份不符')
        details = payload.get('confidence_details') or {}
        _require(details.get('modality') == tool.removesuffix('_expert_with_confidence')
                 and details.get('routing_source') == 'agent_selected_expert', '返回的领域专家与调用不一致')
        score = payload.get('confidence')
        _require((type(score) in {float,int} and math.isfinite(score) and 0 <= score <= 1)
                 or (score is None and _text(details.get('reason'))), '置信度必须为0–1有限数或带原因的null')
    else:
        _require(payload.get("model") == "qwen35-b", "视觉结果未标明配置的 qwen35-b 专家")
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
    chain = [row for row in events if row.get("kind") not in {"user_message", "turn_end", "model_request"}]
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
        rows = _result_rows(tool, args, payload)
        answer = _normalized(final)
        if tool == "analyze_images" or is_domain_expert(tool):
            _require(all(identifier in final for identifier in args["image_ids"]), "最终回答未引用本次图片证据 ID")
            quotes = re.findall(r"<evidence_quote>(.*?)</evidence_quote>", final, flags=re.DOTALL)
            _require(len(quotes) == 1, "最终回答必须提供恰好一个 <evidence_quote> 原文引用")
            quote = _normalized(quotes[0])
            prose = quote
            for identifier in args["image_ids"]:
                prose = prose.replace(identifier, "")
            _require(len(prose.strip()) >= 20, "影像引用去掉图片 ID 后不足 20 个字符，不能证明读取了分析正文")
            _require(quote in _normalized(payload["analysis"]), "影像引用不是本次工具分析中连续出现的原文")
            return f"最终回答引用了图片 ID，并摘录本次分析原文：{quote[:160]}"
        keys = {"pubmed_search": ("pmid", "title"), "guideline_search": ("url", "title"),
                "paper_fulltext": ("pmcid", "title"), "clinical_trial_search": ("nct_id", "title", "status")}[tool]
        matched = [row for row in rows if all(_text(row.get(key)) and _normalized(row[key]) in answer for key in keys)]
        _require(bool(matched), f"最终回答未同时准确引用同一条本次结果的 {'、'.join(keys)}；仅说调用成功不能通过")
        if tool == "clinical_trial_search":
            _require(any(_normalized(condition) in answer for condition in matched[0]["conditions"]),
                     "最终回答没有引用该试验的注册疾病，无法判断是否偏题")
            if matched[0].get("last_update"):
                _require(matched[0]["last_update"] in answer, "最终回答没有披露注册记录的更新日期")
        return "最终回答引用本次返回的 " + "；".join(f"{key}={matched[0][key]}" for key in keys)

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

    if tool == "analyze_images" or is_domain_expert(tool):
        def expert_reasoning():
            metadata = returned.get("metadata")
            _require(isinstance(metadata, dict), "工具结果缺少视觉专家 metadata")
            expected_model = 'Qwen3.5-9B' if is_domain_expert(tool) else 'qwen35-b'
            _require(metadata.get("model") == expected_model and metadata.get("status") == "completed",
                     "视觉专家未完成对应模型的分析")
            _require(metadata.get("cached") is False, "本次命中了缓存，未实际调用视觉专家，不能通过真实调用检查")
            _require(metadata.get("finish_reason") == "stop", f"视觉专家未完整结束：{metadata.get('finish_reason')!r}")
            _require(_text(metadata.get("reasoning_content")), "视觉专家没有返回非空 reasoning_content")
            return "视觉专家本次实际完成推理，reasoning 已保存，未使用缓存或截断回答"

        def isolated_expert():
            metadata = returned.get("metadata") or {}
            _require(isinstance(metadata, dict) and _text(metadata.get("reasoning_content")), "缺少专家 reasoning，无法检查隔离")
            payload = _payload(returned)
            _require(isinstance(payload, dict) and "reasoning_content" not in payload, "专家 reasoning 被放入了主 Agent 的工具结果 JSON")
            _require(len(tool_messages) == 1 and isinstance(tool_messages[0].get("content"), str), "缺少可核对的主 Agent tool 消息")
            _require(metadata["reasoning_content"] not in tool_messages[0]["content"], "专家 reasoning 原文泄入了主 Agent 的 tool 消息")
            _require("metadata" not in tool_messages[0], "专家 metadata 被写入主 Agent tool 消息")
            return "专家 reasoning 保存在 trace.metadata，主 Agent tool 消息只包含分析结果"

        check("视觉专家真实 reasoning", expert_reasoning)
        check("视觉专家 reasoning 隔离", isolated_expert)
    return checks
