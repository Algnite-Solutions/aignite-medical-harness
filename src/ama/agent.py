"""最小循环：输入 → 模型 → 可选工具 → 最终回复。与数据集和评分无关。"""
from __future__ import annotations

import copy
import json
import time

from .model import ModelError, content, image
from .tools import Tool


class CallLimitExceeded(RuntimeError):
    pass


class Agent:
    def __init__(self, model, system: str = "", tools: list[Tool] | None = None, max_calls: int = 8,
                 on_event=None, stop_after_tool=None, on_response=None, on_model_error=None, *, on_trace=None):
        if max_calls < 1:
            raise ValueError("max_calls must be positive")
        self.model, self.max_calls = model, max_calls
        self.tools = {tool.name: tool for tool in (tools or [])}
        if len(self.tools) != len(tools or []):
            raise ValueError("duplicate tool names")
        self.history = [{"role": "system", "content": system}] if system else []
        self.calls: list[dict] = []
        self.failed = False
        self.on_event = on_event
        self.on_trace = on_trace
        self.on_response = on_response
        # Opt-in request recovery, after the failed attempt is accounted for.
        # The callback receives (error, consecutive_failures, calls_remaining).
        self.on_model_error = on_model_error
        self.stop_after_tool = stop_after_tool
        self.terminated = False
        self.evidence_ids: set[str] = set()
        self.evidence_releases: list[dict] = []
        self.tool_events: list[dict] = []
        self.tool_call_ids: set[str] = set()

    def _emit(self, kind: str, value=None) -> None:
        if self.on_event is not None:
            self.on_event(kind, value)

    def _trace(self, kind: str, value: dict) -> None:
        # Local research capture is separate from public progress observers.
        if self.on_trace is not None:
            self.on_trace(kind, value)

    def chat(self, message: str | list) -> str:
        if self.failed or self.terminated:
            raise RuntimeError("session has stopped; create a new Agent")
        self.history.append({"role": "user", "content": content(message)})
        definitions = [tool.definition() for tool in self.tools.values()]
        consecutive_failures = 0
        try:
            for attempt in range(self.max_calls):
                # 1. 原样发出历史；记录每次调用，包括失败和中断。
                started = time.monotonic()
                step = len(self.calls) + 1
                call = {"message_index": len(self.history), "usage": None, "error": None}
                request_error = None
                try:
                    self._emit("model_start")
                    self._trace("model_start", {"step": step, "message_index": call["message_index"]})
                    reply = self.model.complete(self.history, tools=definitions or None)
                    if not isinstance(reply, dict):
                        raise ModelError("assistant message must be an object")
                    reply = copy.deepcopy(reply)
                    reply.setdefault("role", "assistant")
                    self.history.append(reply)
                except BaseException as exc:
                    call["error"] = f"{type(exc).__name__}: {exc}"
                    if isinstance(exc, ModelError) and exc.http_status is not None:
                        call["http_status"] = exc.http_status
                        if exc.rate_limit_headers:
                            call["rate_limit_headers"] = exc.rate_limit_headers
                    if not isinstance(exc, ModelError):
                        raise
                    call['retryable'] = exc.retryable
                    if exc.transport_error:
                        call['transport_error'] = exc.transport_error
                    request_error = exc
                finally:
                    call["duration_ms"] = int((time.monotonic() - started) * 1000)
                    call["usage"] = getattr(self.model, "last_usage", None)
                    metadata = getattr(self.model, 'last_response_metadata', None)
                    if metadata is not None:
                        call['response_metadata'] = metadata
                    finish_reason = getattr(self.model, "last_finish_reason", None)
                    if self.on_trace is not None:
                        call["step"] = step
                        call["finish_reason"] = finish_reason
                    self.calls.append(call)

                if request_error is not None:
                    consecutive_failures += 1
                    remaining = self.max_calls - attempt - 1
                    if self.on_model_error is not None:
                        retry = self.on_model_error(request_error, consecutive_failures, remaining)
                        if retry and remaining > 0:
                            continue
                    raise request_error
                consecutive_failures = 0
                if self.on_trace is not None:
                    reasoning = reply.get("reasoning_content")
                    self._trace("model_response", {
                        **call, "model": getattr(self.model, "name", None),
                        "reasoning_content": reasoning,
                        "reasoning_status": ("provided" if isinstance(reasoning, str) and reasoning.strip()
                                             else "not_returned"),
                        "content": reply.get("content"), "tool_calls": reply.get("tool_calls") or [],
                    })
                    if finish_reason in {"length", "max_tokens"}:
                        raise ModelError("model output was truncated at the token limit; partial reasoning/output recorded")

                # 2. 没有工具调用，就是本次 chat 的最终回答。
                if reply["role"] != "assistant":
                    raise ModelError("expected assistant role")
                if self.on_response is not None and isinstance(reply.get("content"), str):
                    try:
                        # Public assistant content only; never forward reasoning
                        # fields or the raw provider response to this observer.
                        self.on_response(reply['content'])
                    except Exception:
                        self.on_response = None
                requests = reply.get("tool_calls") or []
                if not requests:
                    if not isinstance(reply.get("content"), str):
                        if self.on_trace is None:
                            raise ModelError("final reply must contain text")
                        raise ModelError("final reply must contain nonempty text; reasoning alone is not a final answer")
                    if self.on_trace is not None and not reply["content"].strip():
                        raise ModelError("final reply must contain nonempty text; reasoning alone is not a final answer")
                    return reply["content"]
                if not isinstance(requests, list):
                    raise ModelError("tool_calls must be a list")
                ids = [r.get("id") if isinstance(r, dict) else None for r in requests]
                if (any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids)
                        or self.tool_call_ids.intersection(ids)):
                    raise ModelError("tool calls require unique non-empty IDs throughout the Agent session")
                self.tool_call_ids.update(ids)

                # 3. 每个调用都先有对应 tool 消息，再附图像，最后回到模型。
                attachments = []
                for request in requests:
                    function = request.get("function") or {}
                    self._emit("tool_call", function)
                    event = {"tool_call_id": request["id"], "name": function.get("name"), "status": "error"}
                    self._trace("tool_call", {**function, "step": step, "tool_call_id": request["id"]})
                    tool_started = time.monotonic()
                    tool_metadata = {}
                    pending = None
                    try:
                        if request.get("type") != "function":
                            raise ValueError("unsupported tool call type")
                        name = function["name"]
                        if name not in self.tools:
                            raise ValueError(f"unknown tool: {name}")
                        result = self.tools[name].invoke_call(function.get("arguments", "{}"), request["id"])
                        tool_metadata = result.metadata
                        text = result.text or "Image result attached."
                        if result.status != "ok":
                            text = json.dumps({"status": result.status, "error": result.error, "text": text}, ensure_ascii=False)
                        call_attachments = []
                        for path in result.images:
                            call_attachments.extend([f"Tool image: call_id={request['id']}, name={name}", image(path)])
                        if result.evidence_ids:
                            text += "\nCiteable evidence IDs: " + json.dumps(result.evidence_ids)
                            self.evidence_ids.update(result.evidence_ids)
                            self.evidence_releases.append({"source": "tool", "tool_call_id": request["id"],
                                                           "name": name, "evidence_ids": result.evidence_ids})
                        attachments.extend(call_attachments)
                        event.update(status=result.status, error=result.error)
                    except BaseException as exc:
                        event.update(status="error", error="interrupted" if isinstance(exc, KeyboardInterrupt) else f"{type(exc).__name__}: {exc}")
                        text = json.dumps({"error": event["error"]}, ensure_ascii=False)
                        if not isinstance(exc, Exception):
                            pending = exc
                    self.history.append({"role": "tool", "tool_call_id": request["id"], "content": text})
                    self.tool_events.append(event)
                    self._emit("tool_result", text)
                    self._trace("tool_result", {
                        **event, "step": step, "content": text, "metadata": tool_metadata,
                        "status": "returned" if event["status"] == "ok" else event["status"],
                        "duration_ms": int((time.monotonic() - tool_started) * 1000),
                    })
                    if pending is not None:
                        raise pending
                    if self.stop_after_tool is not None and self.stop_after_tool():
                        # Terminal tools finish without another model request. Preserve
                        # call/result pairing while refusing later actions in this batch.
                        self.terminated = True
                        for skipped in requests[requests.index(request) + 1:]:
                            self.history.append({"role": "tool", "tool_call_id": skipped["id"],
                                                 "content": '{"status":"error","error":"session_terminated"}'})
                            self.tool_events.append({"tool_call_id": skipped["id"],
                                "name": (skipped.get("function") or {}).get("name"),
                                "status": "error", "error": "session_terminated"})
                        return text
                if attachments:
                    self.history.append({"role": "user", "content": content(attachments)})
            raise CallLimitExceeded(f"maximum model calls per chat reached: {self.max_calls}")
        except BaseException as exc:
            self.failed = True
            if self.on_trace is not None:
                error = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, ModelError) and self.calls and self.calls[-1]["error"] is None:
                    self.calls[-1]["error"] = error
                self._trace("agent_error", {"step": len(self.calls), "error": error})
            raise
