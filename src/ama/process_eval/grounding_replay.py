"""Reconstruct the evidence available for one AMA assertion from a saved run."""

from dataclasses import dataclass
import json
from pathlib import Path

from ..evidence.lookup import GROUNDING_SCHEMA_VERSION, Resolver
from .trace import IMAGE_SUFFIX

RESOLVED = {"resolved", "response_only"}


@dataclass(frozen=True)
class Evidence:
    binding: dict
    data: dict
    image: Path | None = None


def _message_text(value):
    if isinstance(value, str):
        return [value]
    if not isinstance(value, list):
        return []
    return [item if isinstance(item, str) else item["text"] for item in value
            if isinstance(item, str) or isinstance(item, dict) and isinstance(item.get("text"), str)]


def _turn_context(messages, turn_id):
    marker = f"Turn: {turn_id}"
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        parts = _message_text(message.get("content"))
        if not parts or parts[0] != marker:
            continue
        context = []
        is_task_context = True
        for part in parts[1:]:
            if part.startswith("Evidence: "):
                evidence_name = part.removeprefix("Evidence: ").split(" (", 1)[0]
                is_task_context = evidence_name.casefold() in {"question", "task", "options", "choices", "answer_choices"}
                continue
            if part.startswith(("Currently citeable evidence IDs:", "Final Decision turn_id:")):
                break
            if is_task_context:
                context.append(part)
        return "\n".join(context)
    return ""


class GroundingReplay:
    def __init__(self, run_dir, work_dir, *, source_root=None):
        self.resolver = Resolver(run_dir, source_root=source_root)
        self.manifest = json.loads((Path(run_dir) / "manifest.json").read_bytes())
        self.work_dir = Path(work_dir)
        if self.resolver.incomplete_reason:
            raise ValueError(self.resolver.incomplete_reason)
        if self.resolver.schema != GROUNDING_SCHEMA_VERSION:
            raise ValueError("final unit replay requires a Grounding schema 2 run")

    def task_context(self, claim, request_id):
        """Use task text from the actual turn, never the answer key or a later turn."""
        if claim["agent_id"] != "parent":
            return next((event["question"] for event in self.resolver.events.values()
                         if event["kind"] == "delegation" and event["episode_id"] == claim["episode_id"]
                         and event.get("job_id") == claim["agent_id"] and event["seq"] < claim["seq"]), "")
        request = self.resolver.events.get(request_id)
        if request is None:
            return ""
        data = json.loads(self.resolver.store.get(request["payload_sha256"]))
        return _turn_context(data.get("messages", data.get("input", [])), claim["turn_id"])

    def material(self, binding):
        source = binding["source"]
        handoff = binding["handoff"]
        if binding["visibility"] != "visible" or source.get("status") not in RESOLVED:
            return None
        if handoff["status"] not in {"direct", "handoff"}:
            return None
        selector = source["selector"]
        kind = selector["kind"]
        if kind == "claim" and source.get("chain", {}).get("status") != "recorded":
            return None
        derived = source.get("derivation")
        if derived is not None and derived.get("status") != "verified":
            return None
        data = {"evidence_id": binding["evidence_id"], "kind": kind}
        data.update({key: selector[key] for key in ("page", "row", "pointer", "record_id") if key in selector})
        if derived is not None:
            data["execution_id"] = derived["execution_id"]
        value = source["value"]
        if kind == "image":
            extension = IMAGE_SUFFIX.get(source.get("media"))
            if extension is None:
                return None
            if (source.get("access") == "image_read" and handoff["status"] == "direct"
                    and binding.get("image_read", {}).get("status") != "verified"):
                return None
            data.update(size=value["size"], region=value["region"])
            if "original_region" in value:
                data["original_region"] = value["original_region"]
            self.work_dir.mkdir(parents=True, exist_ok=True)
            path = self.work_dir / (source["sha256"] + extension)
            raw = self.resolver.store.get(source["sha256"])
            if not path.exists():
                path.write_bytes(raw)
            if path.read_bytes() != raw:
                raise ValueError("review image bytes differ from the recorded source")
            return Evidence(binding, data, path)
        if kind == "claim":
            data["text"] = value["claim"]
        elif kind in {"text", "pdf_text", "pdf_ocr", "whole"}:
            if not isinstance(value, str):
                return None
            data["text"] = value
        else:
            data["value"] = value
        return Evidence(binding, data)

    def children(self, binding, *, quote=None):
        source = binding["source"]
        chain = source.get("chain")
        if chain and chain.get("status") == "recorded":
            return [chain]
        handoff = binding["handoff"]
        if handoff["status"] != "handoff" or not binding["evidence_id"].startswith("research:"):
            return []
        result = self.resolver.lookup_submission(handoff["episode_id"], binding["evidence_id"])
        children = result.get("claims", [])
        if quote is not None:
            children = [child for child in children if quote in child["claim"]["claim"]]
        return children

    def upstream_is_cited(self, binding):
        """A derived assertion must retain at least one traceable citation path."""
        children = self.children(binding)
        if not children:
            return not self.needs_upstream(binding)
        return any(child["references"] and all(
            self.material(parent) is not None and self.upstream_is_cited(parent)
            for parent in child["references"]
        ) for child in children)

    @staticmethod
    def needs_upstream(binding):
        return (binding["source"]["selector"]["kind"] == "claim"
                or binding["evidence_id"].startswith("research:"))

    def roots(self, bindings):
        """Flatten explicit cited claim or delivery references to original recorded evidence."""
        found = {}
        unavailable = False

        def visit(binding):
            nonlocal unavailable
            if (material := self.material(binding)) is None:
                unavailable |= binding["visibility"] == "visible"
                return
            if self.needs_upstream(binding):
                for child in self.children(binding):
                    for parent in child["references"]:
                        visit(parent)
            else:
                found.setdefault((binding["evidence_id"], binding["source"]["sha256"]), material)

        for binding in bindings:
            visit(binding)
        return list(found.values()), unavailable
