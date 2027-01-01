"""Bind cited text and lab rows to the decision-time trajectory prefix."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, TypedDict

from ...trajectory import Trajectory


class ImageRef(TypedDict):
    """Position in the original prefix and the message releasing the image."""

    message_index: int
    part_index: int
    source_ref: str | None
    evidence_ids: list[str]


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


def extract_evidence(
    trajectory: Trajectory, observation_id: str, turn_index: int | None, citations: list[str]
) -> EvidenceView:
    """Collect user observations and tool results visible before turn_index."""
    cited = list(citations)
    if turn_index is None:
        return EvidenceView(
            observation_id, None, [], [], cited, list(dict.fromkeys(cited)), "missing_history"
        )
    try:
        prefix = trajectory.messages_before(turn_index)
    except (IndexError, ValueError):
        return EvidenceView(
            observation_id, turn_index, [], [], cited, list(dict.fromkeys(cited)), "missing_history"
        )
    if not prefix:
        return EvidenceView(
            observation_id, turn_index, [], [], cited, list(dict.fromkeys(cited)), "missing_history"
        )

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
                if (
                    isinstance(call, dict)
                    and isinstance(call.get("id"), str)
                    and isinstance(call.get("function"), dict)
                ):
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
                    marker = re.fullmatch(
                        r"Tool image: call_id=([^,]+), name=(.+)", str(previous.get("text", ""))
                    )
                    if marker:
                        result = tool_results.get(marker[1])
                        if result and result["source"] == marker[2]:
                            source_ref = result["id"]
                            ids = result.get("evidence_ids", [])
                        else:
                            source_ref, ids = None, []
                images.append(
                    ImageRef(
                        message_index=idx,
                        part_index=part_index,
                        source_ref=source_ref,
                        evidence_ids=list(ids),
                    )
                )
            else:
                return EvidenceView(
                    observation_id, turn_index, [], released_ids, cited, unresolved, "unsupported_content"
                )
        item: dict[str, Any] = {"id": ref, "message_index": idx}
        if images:
            item["image_count"] = len(images)
            item["image_refs"] = images
        if role == "user":
            item["source"] = "observation"
        else:
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or call_id not in requests:
                return EvidenceView(
                    observation_id, turn_index, [], released_ids, cited, unresolved, "invalid_history"
                )
            fn = requests[call_id]
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                return EvidenceView(
                    observation_id, turn_index, [], released_ids, cited, unresolved, "invalid_history"
                )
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
        return EvidenceView(
            observation_id, turn_index, [], released_ids, cited, unresolved, "missing_history"
        )
    return EvidenceView(observation_id, turn_index, records, released_ids, cited, unresolved)


def _report_lines(body: str, *, structured: bool):
    """Keep the tool's original line numbers and attach only ancestor headings."""
    lines = [
        (number, len(line) - len(line.lstrip()), " ".join(line.split()))
        for number, line in enumerate(body.strip().splitlines(), 1)
        if line.strip()
    ]
    headings: list[tuple[int, str]] = []
    for i, (number, indent, text) in enumerate(lines):
        if structured:
            # AgentClinic prepends the check name above an unindented result.
            # Nested sections inside the result use indentation instead.
            while headings and headings[-1][0] >= indent:
                headings.pop()
            if i + 1 < len(lines):
                nested = lines[i + 1][1] > indent
                if text.endswith(":") and (i == 0 or nested):
                    headings.append((-1 if i == 0 else indent, text[:-1]))
                    continue
                if text == "-" and nested:
                    continue
        yield number, text, [title for _, title in headings]


def cited_records(trace, view):
    records, mapping, images = {}, {}, set()
    seen = set()
    doc = lab = source = 0
    cited = set(view.cited_ids)
    for item in view.evidence:
        ids = item.get("evidence_ids", [])
        kind = item["source"]
        # Attachment-only user messages are not new reports. Count every tool
        # response, including tools that returned no usable records.
        if kind != "observation" or ids:
            source += 1
        ref = f"E{source}"
        if not ids:
            continue
        if kind == "request_image":
            images.update(cited.intersection(ids))
            continue
        text = item["text"].rsplit("Citeable evidence IDs: ", 1)[0].strip()
        # Deduplicate whole releases, not individual findings within a report.
        # Still count the original documents/rows so later IDs remain stable.
        release = (kind, tuple(ids), text)
        duplicate = kind != "observation" and release in seen
        seen.add(release)
        if kind == "laboratory_results":
            panel = json.loads(text)
            group = panel["evidence_id"]
            for row in panel["results"]:
                lab += 1
                rid = row["evidence_id"]
                if group not in ids or rid not in ids:
                    raise ValueError("invalid panel")
                citation = rid if rid in cited else group
                if citation in cited and not duplicate:
                    records[f"L{lab}"] = [ref] + [
                        row.get(k, "")
                        for k in ("label", "fluid", "category", "value", "ref_range_lower", "ref_range_upper")
                    ]
                    mapping[f"L{lab}"] = citation
            continue
        if len(ids) != 1:
            continue
        cid = ids[0]
        metadata = {}
        if kind == "observation":
            parts = trace.messages[item["message_index"]]["content"]
            if cid != "hpi" or not isinstance(parts, list) or len(parts) != 5:
                continue
            text = parts[3]["text"]
        elif kind == "imaging":
            report = json.loads(text)
            if report["evidence_id"] != cid:
                raise ValueError("invalid imaging source")
            kind, text = report["modality"], report["text"]
            metadata = {k: report[k] for k in ("region", "exam_name") if report.get(k)}
        elif kind not in {
            "microbiology",
            "physical_examination",
            "get_examination",
            "get_test",
            "exam_and_test_findings",
        }:
            continue
        docs = [(ref, text)]
        if item["source"] == "microbiology" and text.startswith("{"):
            docs = [
                (f"{ref}.{i}", r.get("valuestr") or "") for i, r in enumerate(json.loads(text)["results"])
            ]
        for origin, body in docs:
            if not body.strip():
                continue
            doc += 1
            if cid not in cited or duplicate:
                continue
            structured = item["source"] in {"get_test", "get_examination"}
            for j, line, headings in _report_lines(body, structured=structured):
                key = f"T{doc}.{j}"
                records[key] = {"ref": origin, "source": kind, "text": line, **metadata}
                if headings:
                    records[key]["headings"] = headings
                mapping[key] = cid
    return records, mapping, sorted(images)
