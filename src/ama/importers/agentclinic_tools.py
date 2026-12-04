"""Episode-scoped patient, measurement, and image actions for AgentClinic."""
from __future__ import annotations

import json
import re
from pathlib import Path

from ama.importers.agentclinic import ROLE_FILE, research_tool, role_model
from ama.tools import Tool, ToolResult

PATIENT = ("Play the patient or caregiver in an OSCE. Answer only the doctor's current question "
           "in one to three sentences, using only patient facts. Do not disclose the diagnosis or invent details. "
           "Reply UNAVAILABLE if the facts do not answer the question.")
MEASUREMENT = ("Play the simulated examination and test reader. Return only recorded results relevant to "
               "the requested test, quoting their source values. If unsupported, reply UNAVAILABLE. "
               "Do not invent normal or abnormal findings or provide a new clinical interpretation.")


def _key(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def _exact_result(request, fields):
    """Offline lookup for the standard runner and deterministic lifecycle checks."""
    key = _key(request)
    matches = []

    def visit(mapping):
        for name, value in mapping.items():
            if _key(name) == key:
                matches.append(value)
            if isinstance(value, dict):
                visit(value)

    for field in fields.values():
        visit(field)
    return json.dumps(matches[0], ensure_ascii=False) if len(matches) == 1 else "UNAVAILABLE"


def _case(folder, episode_id):
    with (Path(folder) / ROLE_FILE).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] == episode_id:
                return row
    raise ValueError(f"AgentClinic role data missing for {episode_id}")


def make_tools(dataset_dir, episode_id):
    case = _case(dataset_dir, episode_id)
    model = role_model.get()
    history = []

    def request(role, prompt, value, facts):
        if not value.strip():
            return ToolResult(status="error", error="empty_request")
        if model is None:
            reply = _exact_result(value, facts)
        else:
            if "language" in case:
                prompt += f" Respond in {case['language']}, preserving source values and units."
            payload = {"facts": facts, "prior_interactions": [item for item in history if item["role"] == role],
                       "request": value}
            answer = model.complete([{"role": "system", "content": prompt},
                                     {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}])
            reply = answer.get("content")
            if not isinstance(reply, str) or not reply.strip():
                return ToolResult(status="error", error="empty_simulator_response")
            reply = reply.strip()
        if reply.casefold().rstrip(".") == "unavailable":
            history.append({"role": role, "request": value, "response": "Information unavailable."})
            return ToolResult(text="Information unavailable.")
        history.append({"role": role, "request": value, "response": reply})
        return ToolResult(text=reply, evidence_ids=[f"{role}-{len(history)}"])

    def ask_patient(question: str):
        return request("patient", PATIENT, question, {"patient": case["patient"]})

    def request_test(test: str):
        if not case["exams"] and _key(test) in {"exam", "physical exam", "physical examination"}:
            return ToolResult(text="Information unavailable.")
        return request("measurement", MEASUREMENT, test, {"exams": case["exams"], "tests": case["tests"]})

    def request_image():
        root = Path(dataset_dir).resolve() / "artifacts"
        path = Path(dataset_dir) / case["image"]
        if path.is_symlink() or path.resolve().parent != root or not path.is_file():
            return ToolResult(status="error", error="image_not_available")
        return ToolResult(text="Recorded clinical figure.", images=[path], evidence_ids=["case-image"])

    def parameters(name):
        return {"type": "object", "properties": {name: {"type": "string"}},
                "required": [name], "additionalProperties": False}

    patient_help = "Ask one focused question about the patient's history or symptoms."
    test_help = "Request a single named physical examination or diagnostic test."
    if model is None:
        patient_help += " Offline mode uses source field names, such as History or Symptoms."
        test_help += " Offline mode matches the source name exactly, ignoring punctuation and case."
        if "image" in case:
            test_help += " Use Findings to read the recorded written exam and test findings."
    tools = [Tool("ask_patient", patient_help, parameters("question"), ask_patient),
             Tool("request_test", test_help, parameters("test"), request_test)]
    if "image" in case:
        tools.append(Tool("request_image", "View the recorded clinical figure.",
                          {"type": "object", "properties": {}, "additionalProperties": False}, request_image))
    search = research_tool.get()
    if search is not None:
        tools.append(Tool(search.name, search.description, parameters("query"), search.lookup))
    return tools
