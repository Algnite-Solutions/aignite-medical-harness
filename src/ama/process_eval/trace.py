"""Read one recorded run: decisions, conversations, grounding events and sealed jobs."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

from ..evidence.lookup import GROUNDING_SCHEMA_VERSION, Resolver

IMAGE_SUFFIX = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/gif": ".gif"}
CHILD_TOOLS = ("sandbox_exec", "sandbox_read_file", "sandbox_write_file", "research_submit", "research_read_fields",
               "research_read_pdf", "research_read_image", "record_claims")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def question_from_history(history: list[dict] | None) -> str | None:
    """The observation of the first turn as it was rendered to the main agent."""
    for message in history or []:
        if message.get("role") != "user" or not isinstance(message.get("content"), list):
            continue
        texts = [part for part in message["content"] if isinstance(part, str)]
        for index, text in enumerate(texts[:-1]):
            if text.startswith("Turn: "):
                return texts[index + 1]
    return None


@dataclass
class EpisodeTrace:
    episode_id: str
    question: str | None
    target: dict
    history: list[dict] | None = None
    row: dict | None = None
    job: dict | None = None
    claims: list[dict] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)

    @property
    def judged_claims(self) -> list[dict]:
        """A submission attempt repeats its sealed twin and is not judged twice."""
        return [claim for claim in self.claims if claim["stage"] != "submission_attempt"]

    def role(self, claim: dict) -> str:
        return "main" if claim["agent_id"] == "parent" else "sub"


class RunTrace:
    """Everything the evaluator may read of one run, in the order the manifest lists episodes."""

    def __init__(self, run_dir: Path, dataset=None):
        self.run_dir = Path(run_dir)
        self.manifest = read_json(self.run_dir / "manifest.json")
        self.resolver = Resolver(self.run_dir)
        if self.resolver.incomplete_reason or not self.resolver.recorded:
            raise ValueError(f"run has no readable grounding events: {self.run_dir}: {self.resolver.incomplete_reason}")
        if self.resolver.schema != GROUNDING_SCHEMA_VERSION:
            # A reply of the earlier protocol has no answer and sentence claims to follow.
            raise ValueError(f"run was recorded under grounding schema {self.resolver.schema}, not "
                             f"{GROUNDING_SCHEMA_VERSION}; evaluate it with the code of that protocol: {self.run_dir}")
        rows: dict[str, list[dict]] = {}
        decisions = self.run_dir / "decisions.jsonl"
        for row in read_lines(decisions) if decisions.exists() else []:
            rows.setdefault(row["episode_id"], []).append(row)
        messages = self.run_dir / "messages.json"
        histories = read_json(messages) if messages.exists() else {}
        self.episode_traces: list[EpisodeTrace] = []
        for episode_id in self.manifest["episode_ids"]:
            events = [event for event in self.resolver.events.values() if event["episode_id"] == episode_id]
            row = (rows.get(episode_id) or [None])[0]
            episode = next((item for item in (dataset.episodes if dataset else []) if item.id == episode_id), None)
            target = (dataset.targets[episode_id].turns[row["turn_id"]]
                      if dataset and row and episode_id in dataset.targets else {})
            trace = EpisodeTrace(
                episode_id, episode.turns[0].observation if episode else question_from_history(histories.get(episode_id)),
                target, histories.get(episode_id), row, claims=self.resolver.claims(episode_id)["claims"], events=events)
            trace.job = self._job(trace)
            self.episode_traces.append(trace)

    def _job(self, trace: EpisodeTrace) -> dict | None:
        """The single research job of an episode, or None when none was delegated."""
        delegation = next((event for event in trace.events if event["kind"] == "delegation"), None)
        if delegation is None:
            return None
        job = {"job_id": delegation["job_id"], "question": delegation["question"], "delegation_id": delegation["event_id"],
               "handoff_id": None, "sealed": False, "bundle": None, "identity": None, "submission": None,
               "submission_sha256": None, "events": []}
        root = self.run_dir / "research" / job["job_id"]
        if (root / "input" / "bundle.json").exists():
            job["bundle"] = read_json(root / "input" / "bundle.json")
        if (root / "events.jsonl").exists():
            job["events"] = read_lines(root / "events.jsonl")
        handoff = next((event for event in trace.events
                        if event["kind"] == "handoff" and event["job_id"] == job["job_id"]), None)
        if handoff is not None:
            sealed = root / "sealed"
            job.update(handoff_id=handoff["event_id"], sealed=True, identity=read_json(sealed / "identity.json"),
                       submission=read_json(sealed / "submission.json"),
                       submission_sha256=sha256((sealed / "submission.json").read_bytes()).hexdigest())
        return job

    def lookup(self, episode_id: str, claim_id: str, evidence_id: str | None = None) -> dict:
        return self.resolver.lookup(episode_id, claim_id, evidence_id)

    def child_tools(self, job_id: str) -> list[str]:
        """Grounding tools offered to the sub-agent in its first model request."""
        request = next((event for event in self.resolver.events.values()
                        if event["kind"] == "model_request" and event["agent_id"] == job_id), None)
        if request is None:
            return []
        payload = self.resolver.store.get(request["payload_sha256"]).decode("utf-8")
        listed = [tool.get("name") or tool.get("function", {}).get("name") for tool in json.loads(payload).get("tools") or []]
        return sorted({name for name in listed if name} or {name for name in CHILD_TOOLS if f'"{name}"' in payload})

    def evidence_file(self, source: dict, folder: Path) -> Path:
        """Write one registered image to `folder` so a judge can be shown the cited pixels."""
        suffix = IMAGE_SUFFIX.get(source.get("media"))
        if source.get("selector", {}).get("kind") != "image" or suffix is None:
            raise ValueError("only registered images can be shown to a judge")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (source["sha256"] + suffix)
        if not path.exists():
            path.write_bytes(self.resolver.store.get(source["sha256"]))
        return path
