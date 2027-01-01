"""One feedback turn from a completed single-observation AMA snapshot."""
from __future__ import annotations

from copy import deepcopy

from .agent import Agent
from .decisions import normalize_decision
from .recorder import Recorder
from .runner import exchange
from .tools import Tool, ToolResult
from .trajectory import Trajectory


class _Budget:
    """Count submitted requests, including parallel and invalid ones."""

    def __init__(self, model, requests, rounds):
        self.model = model
        self.remaining = requests
        self.rounds = rounds
        self.allowed = set()

    def __getattr__(self, name):
        return getattr(self.model, name)

    def complete(self, history, tools=None):
        if not self.remaining or not self.rounds:
            tools = None
        reply = self.model.complete(history, tools=tools)
        self.rounds -= 1
        # Let Agent record and validate malformed replies before any tool is invoked.
        requests = reply.get("tool_calls") if isinstance(reply, dict) else None
        if tools and isinstance(requests, list):
            for request in requests[:self.remaining]:
                if isinstance(request, dict) and isinstance(request.get("id"), str):
                    self.allowed.add(request["id"])
            self.remaining = max(0, self.remaining - len(requests))
        return reply


class _LimitedTool:
    def __init__(self, tool, budget):
        self.tool, self.name, self.budget = tool, tool.name, budget

    def definition(self):
        return self.tool.definition()

    def invoke_call(self, arguments, call_id):
        if call_id not in self.budget.allowed:
            return ToolResult(text="No additional tool calls available. Please submit your decision.",
                              status="error", error="budget_exhausted")
        return self.tool.invoke_call(arguments, call_id)


def intervene(snapshot: Trajectory, feedback: str, *, model, tools: list[Tool],
              recorder: Recorder, tool_budget: int, max_tool_rounds: int = 4) -> dict:
    """Fork a single completed decision into a fresh AMA recorder.

    Supply fresh tools bound to the same case. The caller owns any external tool
    state. The saved row spans the full conversation. The return value describes
    only the additional calls. Neither the original trajectory nor its run changes.
    """
    if any(type(v) is not int or v < 0 for v in (tool_budget, max_tool_rounds)):
        raise ValueError("budgets must be non-negative integers")
    if not feedback.strip():
        raise ValueError("feedback is required")
    eid = snapshot.episode_id
    obs = snapshot.metadata.get("observations", {})
    if len(obs) != 1 or len(snapshot.decisions) != 1 or not snapshot.messages:
        raise ValueError("expected one completed observation with messages")
    turn_id, prior = next(iter(obs.items()))
    last = snapshot.messages[-1]
    if (prior.get("termination") != "completed" or snapshot.decisions[0].turn_id != turn_id
            or last.get("role") != "assistant" or last.get("tool_calls")
            or prior.get("message_range", [0, 0])[1] != len(snapshot.messages)):
        raise ValueError("snapshot must end with its completed decision")
    manifest = recorder.manifest
    if (manifest.get("mode") != "run" or manifest["expected_turns"] != {eid: [turn_id]}
            or recorder.messages or manifest["termination"] != "running"
            or manifest["model_config"] != model.config or manifest["model"] != model.name):
        raise ValueError("expected a fresh matching run recorder")

    budget = _Budget(model, tool_budget, max_tool_rounds)
    agent = Agent(budget, tools=[_LimitedTool(t, budget) for t in tools],
                  max_calls=max_tool_rounds + 1)
    agent.history = deepcopy(snapshot.messages)
    agent.tool_call_ids.update(c["id"] for m in agent.history for c in m.get("tool_calls") or [])
    for event in snapshot.events:
        if event["kind"] == "evidence_release":
            agent.evidence_ids.update(event["evidence_ids"])
        recorder.append("diagnostics.jsonl", {k: v for k, v in event.items() if k != "attempt_source"})
    manifest["intervention"] = dict(parent_run_id=snapshot.run_id, prefix_length=len(agent.history),
                                    tool_budget=tool_budget, max_tool_rounds=max_tool_rounds)
    recorder.event("intervention", episode_id=eid, turn_id=turn_id,
                   tools=[t.definition() for t in tools], **manifest["intervention"])
    row = exchange(agent, recorder, feedback, episode_id=eid, turn_id=turn_id)
    if row["termination"] == "completed":
        try:
            row["decision"], row["output_validation"] = normalize_decision(
                row["reply"], turn_id, agent.evidence_ids, version=manifest["output_contract_version"])
        except (TypeError, ValueError) as exc:
            row.update(termination="invalid_decision", error=str(exc))
    full = {k: v for k, v in row.items() if k != "reply"}
    full["message_range"] = [prior["message_range"][0], len(agent.history)]
    for key in ("model_calls", "duration_ms", "tool_failures"):
        full[key] += prior.get(key, 0)
    full["tool_status"] = "error" if full["tool_failures"] else "ok"
    if prior.get("usage") or row["usage"]:
        full["usage"] = {k: sum((r.get("usage") or {}).get(k, 0) for r in (prior, row))
                         for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
    recorder.append("decisions.jsonl", full)
    recorder.finish("completed" if row["termination"] == "completed" else "completed_with_errors")
    return row
