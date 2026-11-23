"""Run-local records for claims, evidence versions, and their delivery."""

import base64
from collections import defaultdict
from hashlib import sha256
import json
import mimetypes
from pathlib import Path

from .sources import BlobStore, canonical, image_size, material, stable_id
from .transport import logical_request
from ..tools import Tool, ToolResult


CLAIMS_PROMPT = ("Return a claims array. Each item must contain claim (a user-visible factual judgment) "
                 "and evidence_ids (the exact IDs shown to you for that judgment, or [] if none). "
                 "Use record_claims to submit intermediate judgments when relevant.")
DECISION_PROMPT = ('Return one JSON object with exactly answer, reasoning_summary, and claims. '
                   'Use the dataset-defined answer or null. ' + CLAIMS_PROMPT)
CLAIM_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {"claim": {"type": "string"},
                       "evidence_ids": {"type": "array", "items": {"type": "string"}}},
        "required": ["claim", "evidence_ids"],
        "additionalProperties": False,
    },
}


def claims_from(value):
    if not isinstance(value, list):
        raise ValueError("claims must be an array")
    for item in value:
        if (not isinstance(item, dict) or set(item) != {"claim", "evidence_ids"}
                or not isinstance(item["claim"], str) or not item["claim"].strip()
                or not isinstance(item["evidence_ids"], list)
                or any(not isinstance(eid, str) or not eid.strip() for eid in item["evidence_ids"])):
            raise ValueError("each claim requires text and an evidence_ids array")
    return value


class EvidenceLog:
    def __init__(self, run_dir, run_id):
        self.root = Path(run_dir) / "grounding"
        self.root.mkdir(mode=0o700)
        self.store = BlobStore(self.root)
        self.path = self.root / "events.jsonl"
        self.path.touch(exist_ok=False)
        self.fingerprint = sha256()
        self.run_id = run_id
        self.sequence = 0

    def append(self, episode_id, turn_id, agent_id, kind, **fields):
        self.sequence += 1
        event_id = f"evt_{self.sequence}"
        event = dict(run_id=self.run_id, episode_id=episode_id, turn_id=turn_id, agent_id=agent_id,
                     kind=kind, seq=self.sequence, event_id=event_id, **fields)
        line = canonical(event) + b"\n"
        with self.path.open("ab") as stream:
            stream.write(line)
        self.fingerprint.update(line)
        return event_id

    def lane(self, episode_id, agent_id, turn_id=None):
        return EvidenceLane(self, episode_id, agent_id, turn_id)


class EvidenceLane:
    def __init__(self, log, episode_id, agent_id, turn_id):
        self.log, self.episode_id, self.agent_id, self.turn_id = log, episode_id, agent_id, turn_id
        self.store = log.store
        self.bindings = []
        self.last_request = None
        self.last_tool_call_id = None
        self.last_tool_request_id = None
        self.visible = {}
        self.releases = {}

    def event(self, kind, **fields):
        event_id = self.log.append(self.episode_id, self.turn_id, self.agent_id, kind, **fields)
        if kind == "tool_request":
            self.last_tool_call_id = fields["tool_call_id"]
            self.last_tool_request_id = event_id
        return event_id

    def observation(self, turn, folder, history_index, message):
        self.turn_id = turn.id
        position = 1 + bool(turn.available_at) + bool(turn.observation)
        for evidence in turn.evidence:
            path = Path(folder) / evidence.file if evidence.file else None
            media = (mimetypes.guess_type(path.name)[0] or "text/plain") if path else "text/plain"
            end = position + 1 + bool(evidence.text) + bool(path)
            contents = message[position + 1:end]
            data = path.read_bytes() if media.startswith("image/") else contents[-1].encode()
            selector = {"kind": "whole"}
            if media.startswith("image/"):
                selector = {"kind": "image", "size": image_size(data)}
            source = material(self.store, data, identity=f"episode:{self.episode_id}:{evidence.id}",
                              selector=selector, media=media)
            self.release(evidence.id, source, history_index, marker=message[position], part_index=position,
                         parts=[part for part in contents if isinstance(part, str)],
                         image_digest=source["sha256"] if media.startswith("image/") else None)
            position = end

    def release(self, evidence_id, source, history_index, **binding):
        event_id = self.event("release", evidence_id=evidence_id, source=source,
                              message_index=history_index, **binding)
        self.releases[event_id] = (self.turn_id, source)
        self.bindings.append((event_id, evidence_id, history_index, binding))

    def visible_sources(self, evidence_ids):
        return {eid: [self._inherited(event_id) for event_id in self.visible[eid]]
                for eid in dict.fromkeys(evidence_ids)}

    def _inherited(self, event_id):
        return {"upstream_release_id": event_id, "source": self.releases[event_id][1]}

    def context_sources(self, context):
        """Use the turn or call that supplied each entry in the staged child input."""
        observations = {}
        results = {}
        for row in context["released"]:
            if "tool_request_id" in row:
                results[row["tool_request_id"]] = set(row["evidence_ids"])
            elif "turn_id" in row:
                observations[row["turn_id"]] = {
                    item["id"]: sha256(item["text"].encode()).hexdigest()
                    for item in row["evidence"] if item.get("text")
                }
        sources = defaultdict(list)
        for event_id, eid, _, binding in self.bindings:
            turn_id, source = self.releases[event_id]
            request_id = binding.get("tool_request_id")
            if source["media"].startswith("image/"):
                continue
            matched = (eid in results.get(request_id, ()) if binding.get("tool_call_id")
                       else observations.get(turn_id, {}).get(eid) == source["sha256"])
            if matched:
                sources[eid].append(self._inherited(event_id))
        return dict(sources)

    def annotate_tool(self, name, result):
        if result.status != "ok":
            return result
        try:
            value = json.loads(result.text)
        except ValueError:
            value = None
        specs = _record_selectors(value)
        sources = dict(result.evidence_sources)
        ids = list(result.evidence_ids)
        if not ids:
            source = material(self.store, result.text.encode(), identity=f"tool:{name}",
                              selector={"kind": "json", "pointer": ""} if value is not None else {"kind": "whole"},
                              resolution="response_only")
            eid = stable_id(source)
            sources[eid] = source
            ids.append(eid)
        for eid in ids:
            if eid not in sources and eid in specs:
                sources[eid] = material(self.store, result.text.encode(), identity=f"tool:{name}:{eid}",
                                        selector=specs[eid], media="application/json", resolution="response_only")
        for path in result.images:
            raw = Path(path).read_bytes()
            media = mimetypes.guess_type(str(path))[0]
            source = material(self.store, raw, identity=f"tool:{name}:image",
                              selector={"kind": "image", "size": image_size(raw)}, media=media)
            eid = stable_id(source)
            if eid not in sources:
                ids.append(eid)
                sources[eid] = source
        return ToolResult(result.text, result.images, ids, result.status, result.error, sources)

    def tool_result(self, name, call_id, status, text, result, history_index):
        response = self.store.put(text.encode())
        handoff = None
        if status == "ok" and result and result.handoff:
            handoff = self.event("handoff", tool_call_id=call_id, response_sha256=response,
                                 evidence_ids=result.evidence_ids, **result.handoff)
        self.event("tool_result", tool_call_id=call_id, name=name, status=status,
                   response_sha256=response, message_index=history_index, handoff_id=handoff)
        if status == "ok" and result:
            try:
                wrapped = json.loads(text)
            except ValueError:
                wrapped = None
            if isinstance(wrapped, dict) and wrapped.get("result_truncated"):
                return
            for evidence_id in result.evidence_ids:
                tag = json.dumps(evidence_id, ensure_ascii=True)
                if tag not in text:
                    continue
                source = result.evidence_sources.get(evidence_id)
                if source is None:
                    source = material(self.store, result.text.encode(), identity=f"tool:{name}:{evidence_id}",
                                      selector={"kind": "whole"}, resolution="response_only")
                versions = source if isinstance(source, list) else [{"source": source}]
                for version in versions:
                    item = version["source"]
                    self.release(evidence_id, item, history_index, message_sha256=response,
                                 handoff_id=handoff, tool_call_id=call_id,
                                 tool_request_id=self.last_tool_request_id,
                                 upstream_release_id=version.get("upstream_release_id"),
                                 attachment_sha256=(item["sha256"] if not handoff
                                                    and item["media"].startswith("image/") else None))

    def request(self, history, definitions, capture, response_index, error):
        if capture:
            protocol, payload = capture
        else:
            protocol, payload = "logical", logical_request(history[:response_index], definitions)
        replay = payload.get("messages", payload.get("input", []))
        if protocol == "responses":
            indices, offset = [], 0
            for message in history[:response_index]:
                indices.append(offset)
                offset += len(message.get("_responses_output", [None])) if message["role"] == "assistant" else 1
        else:
            indices = list(range(response_index))
        visible = defaultdict(list)
        positions = {}
        for event_id, evidence_id, index, binding in self.bindings:
            if index < len(indices) and _sent_at(replay, indices[index], binding):
                visible[evidence_id].append(event_id)
                positions[event_id] = indices[index]
        self.visible = dict(visible) if error is None else {}
        self.last_request = self.event("model_request", protocol=protocol,
                                       status="received" if error is None else "delivery_unknown",
                                       payload_sha256=self.store.json(payload), response_index=response_index,
                                       releases=dict(visible), positions=positions)

    def claims(self, value, *, stage, **location):
        try:
            claims = claims_from(value)
        except ValueError:
            self.event("invalid_claims", stage=stage, raw_sha256=self.store.json(value),
                       request_id=self.last_request, **location)
            raise
        for index, claim in enumerate(claims):
            self.event("claim", claim=claim["claim"], evidence_ids=claim["evidence_ids"],
                       request_id=self.last_request, stage=stage, index=index, **location)
        return claims

    def record_claims_tool(self):
        def record_claims(claims):
            self.claims(claims, stage="process")
            return ToolResult(json.dumps({"recorded": len(claims)}))

        return Tool("record_claims", "Record claims and evidence IDs for the current step.",
                    {"type": "object", "properties": {"claims": CLAIM_SCHEMA}, "required": ["claims"],
                     "additionalProperties": False}, record_claims)

    def final(self, reply, *, decision):
        try:
            value = json.loads(reply)
        except (ValueError, TypeError):
            self.event("invalid_claims", stage="final", raw_sha256=self.store.put(reply.encode()),
                       request_id=self.last_request)
            return reply, None
        if not isinstance(value, dict):
            self.event("invalid_claims", stage="final", raw_sha256=self.store.json(value),
                       request_id=self.last_request)
            return reply, None
        try:
            claims = self.claims(value.pop("claims", None), stage="final")
        except ValueError:
            claims = None
        if decision:
            if claims is not None:
                value["citations"] = list(dict.fromkeys(eid for claim in claims for eid in claim["evidence_ids"]))
            return json.dumps(value, ensure_ascii=False), claims
        return reply, claims


def _sent(message, binding):
    if binding.get("tool_call_id"):
        call_id = message.get("call_id", message.get("tool_call_id"))
        body = message.get("output", message.get("content"))
        return (call_id == binding["tool_call_id"] and isinstance(body, str)
                and sha256(body.encode()).hexdigest() == binding["message_sha256"])
    parts = message.get("content")
    if not isinstance(parts, list):
        return False
    index = binding.get("part_index", 0)
    expected = [binding["marker"], *binding.get("parts", ())]
    if [part.get("text") for part in parts[index:index + len(expected)]] != expected:
        return False
    digest = binding.get("image_digest")
    image_index = index + len(expected)
    return not digest or (image_index < len(parts) and _image_digest(parts[image_index]) == digest)


def _sent_at(replay, position, binding):
    if not 0 <= position < len(replay) or not _sent(replay[position], binding):
        return False
    digest = binding.get("attachment_sha256")
    if not digest:
        return True
    call_id = binding["tool_call_id"]
    for item in replay[position + 1:]:
        if item.get("role") != "user" or not isinstance(item.get("content"), list):
            continue
        for marker, image in zip(item["content"], item["content"][1:]):
            if marker.get("text", "").startswith(f"Tool image: call_id={call_id}, ") and _image_digest(image) == digest:
                return True
    return False


def _image_digest(part):
    if part.get("type") not in {"input_image", "image_url"}:
        return None
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str) or not url.startswith("data:") or ";base64," not in url:
        return None
    try:
        return sha256(base64.b64decode(url.split(";base64,", 1)[1], validate=True)).hexdigest()
    except ValueError:
        return None


def _record_selectors(value):
    if not isinstance(value, dict):
        return {}
    selectors = {}
    for key, rows in value.items():
        pointer = "/" + key.replace("~", "~0").replace("/", "~1")
        if isinstance(rows, list):
            for row in rows:
                if not isinstance(row, dict) or not isinstance(row.get("evidence_id"), str):
                    continue
                eid = row["evidence_id"]
                selectors[eid] = {"kind": "record", "records": pointer, "id_field": "evidence_id",
                                  "record_id": eid, "pointer": ""}
        elif isinstance(rows, dict) and isinstance(rows.get("evidence_id"), str):
            selectors[rows["evidence_id"]] = {"kind": "json", "pointer": pointer}
    if isinstance(value.get("submission_id"), str):
        selectors[value["submission_id"]] = {"kind": "json", "pointer": ""}
    return selectors
