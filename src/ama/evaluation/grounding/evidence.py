"""Extract delivered evidence and deterministic statement units from a trajectory."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import re
from typing import Any, Protocol, TypedDict

from ...data import Decision
from ...trajectory import Trajectory

_ABBREVIATIONS = frozenset({
    "e.g.", "i.e.", "vs.", "dr.", "mr.", "mrs.", "ms.", "pt.", "st.",
    "approx.", "no.", "fig.", "et.", "al.", "sp.", "spp.", "ca.", "lt.", "rt.",
})
_SINGLE_INITIAL_RE = re.compile(r"(?:^|[\s(])[A-Za-z]\.$")
_WORD_RE = re.compile(r"\S+")


class ImageRef(TypedDict):
    """Position in the original prefix and the message releasing the image."""

    message_index: int
    part_index: int
    source_ref: str | None
    evidence_ids: list[str]


class SpecialistReader(Protocol):
    """Future adapter for one delivered image. Text Grounding never calls it."""

    def __call__(self, image: bytes, *, reference: ImageRef) -> str:
        """Return a text report for this image."""
        ...


@dataclass(frozen=True)
class EvidenceView:
    """Chronological observation/tool evidence and deterministic citation audit."""

    observation_id: str
    turn_index: int | None
    evidence: list[dict[str, Any]]
    released_ids: list[str]
    cited_ids: list[str]
    unresolved_citations: list[str]
    error: str | None = None


def released_exam_ids(messages: list[dict]) -> list[str]:
    """Only IDs released by tool results, including grouped panels."""
    return list(dict.fromkeys(
        eid for msg in messages if msg.get("source") != "observation"
        for eid in msg.get("evidence_ids", ())
    ))


def split_reasoning_sentences(text: str) -> list[str]:
    """Split clinical prose into sentences without breaking common medical abbreviations."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    sentences: list[str] = []
    start = 0
    for match in re.finditer(r"[.!?]+(?=\s+)", cleaned):
        end = match.end()
        prefix = cleaned[start:end]
        last_token = prefix.rsplit(None, 1)[-1].lower().lstrip("(\"'[")
        if last_token in _ABBREVIATIONS or _SINGLE_INITIAL_RE.search(prefix):
            continue
        rest = cleaned[end:].lstrip()
        if not rest or not (rest[0].isupper() or rest[0].isdigit() or rest[0] in "\"'(["):
            continue
        segment = prefix.strip()
        if segment:
            sentences.append(segment)
        start = len(cleaned) - len(rest)
    tail = cleaned[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def build_statement_units(answer: Any, reasoning_summary: str) -> tuple[list[dict[str, Any]], int]:
    """Number the reasoning sentences, then the final answer when supplied."""
    units: list[dict[str, Any]] = []
    sentences = split_reasoning_sentences(reasoning_summary)
    for sentence in sentences:
        units.append({"id": len(units) + 1, "kind": "reasoning", "text": sentence})

    answer_text = ""
    if answer is not None:
        if isinstance(answer, str):
            answer_text = answer.strip()
        elif not isinstance(answer, (list, dict)) or bool(answer):
            answer_text = json.dumps(answer, ensure_ascii=False)

    if answer_text:
        units.append({"id": len(units) + 1, "kind": "answer", "text": answer_text})

    word_source = " ".join(unit["text"] for unit in units)
    words = len(_WORD_RE.findall(word_source))
    return units, words


def extract_evidence(trajectory: Trajectory, observation_id: str,
                     turn_index: int | None, citations: list[str]) -> EvidenceView:
    """Collect user observations and tool results visible before turn_index."""
    cited = list(citations)
    if turn_index is None:
        return EvidenceView(observation_id, None, [], [], cited, list(dict.fromkeys(cited)), "missing_history")
    try:
        prefix = trajectory.messages_before(turn_index)
    except (IndexError, ValueError):
        return EvidenceView(observation_id, turn_index, [], [], cited, list(dict.fromkeys(cited)), "missing_history")
    if not prefix:
        return EvidenceView(observation_id, turn_index, [], [], cited, list(dict.fromkeys(cited)), "missing_history")

    visible = trajectory.evidence_before(turn_index)
    released_ids = list(visible.keys())
    unresolved = [cid for cid in dict.fromkeys(cited) if not visible.get(cid)]
    by_index: dict[int, list[str]] = defaultdict(list)
    for eid, indices in visible.items():
        for idx in indices:
            if eid not in by_index[idx]:
                by_index[idx].append(eid)

    call_turns = {cid: t.turn_index for t in trajectory.turns[:turn_index] for cid in t.tool_call_ids}
    requests: dict[str, dict[str, Any]] = {}
    records: list[dict[str, Any]] = []
    tool_results: dict[str, dict] = {}
    for idx, message in enumerate(prefix):
        role = message.get("role")
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                if (isinstance(call, dict) and isinstance(call.get("id"), str)
                        and isinstance(call.get("function"), dict)):
                    requests[call["id"]] = call["function"]
            continue
        if role not in ("user", "tool"):
            continue

        content = message.get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
        texts = []
        images: list[ImageRef] = []
        ref = f"M{len(records) + 1}"
        for part_index, part in enumerate(parts):
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
            elif kind in {"image", "image_url", "input_image"}:
                # Record delivery without resolving paths or sending pixels to a text judge.
                source_ref: str | None = ref
                ids = by_index.get(idx, [])
                # AMA appends tool attachments to a user message. Only the
                # explicit call marker can link them to an earlier result.
                if role == "user" and part_index:
                    previous = parts[part_index - 1]
                    marker = re.fullmatch(r"Tool image: call_id=([^,]+), name=(.+)", str(previous.get("text", "")))
                    if marker:
                        result = tool_results.get(marker[1])
                        if result and result["source"] == marker[2]:
                            source_ref = result["id"]
                            ids = result.get("evidence_ids", [])
                        else:
                            source_ref, ids = None, []
                images.append(ImageRef(message_index=idx, part_index=part_index,
                                       source_ref=source_ref, evidence_ids=list(ids)))
            else:
                return EvidenceView(observation_id, turn_index, [], released_ids, cited, unresolved,
                                    "unsupported_content")
        item: dict[str, Any] = {"id": ref, "message_index": idx}
        if images:
            item["image_count"] = len(images)
            item["image_refs"] = images
        if role == "user":
            item["source"] = "observation"
        else:
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in requests:
                return EvidenceView(observation_id, turn_index, [], released_ids, cited, unresolved,
                                    "invalid_history")
            fn = requests[call_id]
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                return EvidenceView(observation_id, turn_index, [], released_ids, cited, unresolved,
                                    "invalid_history")
            tool_results[call_id] = item
            item["source"] = name
            item["call_turn"] = call_turns.get(call_id)
            if fn.get("arguments") not in (None, "", "{}"):
                item["arguments"] = fn["arguments"]
        if by_index.get(idx):
            item["evidence_ids"] = by_index[idx]
        item["text"] = "\n".join(texts)
        records.append(item)

    if not records:
        return EvidenceView(observation_id, turn_index, [], released_ids, cited, unresolved, "missing_history")
    return EvidenceView(observation_id, turn_index, records, released_ids, cited, unresolved)


def judge_payload(decision: Decision, units: list[dict], view: EvidenceView) -> dict:
    """Exclude reference labels, model identity and citation quality from the judge input."""
    return {
        "submitted_decision": {"answer": decision.answer, "reasoning_summary": decision.reasoning_summary},
        "statement_units": units,
        "received_evidence": view.evidence,
    }
