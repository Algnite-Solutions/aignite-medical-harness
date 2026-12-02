"""Offline AMA Grounding metrics for recorded schema 2 runs."""

from collections import Counter
import tempfile
from pathlib import Path

from .grounding_prompts import PROMPTS, VERSION, prompt_digest
from .grounding_replay import GroundingReplay
from .grounding_review import GroundingJudge

ERRORS = ("hallucination", "uncited_input_reliance", "uncited_output", "insufficient_citations")
SCORES = {"full": 1, "partial": 0.5, "none": 0}
REPLAY_MISSING = {"upstream_missing", "upstream_inaccessible", "version_mismatch",
                  "selector_mismatch", "missing_or_invalid_release"}


def _key(item):
    return item.binding["evidence_id"], item.binding["source"]["sha256"]


class GroundingEvaluation:
    def __init__(self, replay, judge=None):
        self.replay = replay
        self.judge = judge
        self.rows = {}
        self.support_cache = {}

    def _support(self, row, context, evidence, stage, *, verify=False):
        if not evidence:
            return {"support": "none", "locations": [], "contradicts_key_fact": False}
        key = row["claim_id"], tuple(_key(item) for item in evidence), verify
        if key not in self.support_cache:
            found = self.judge.support(context, evidence)
            verified = self.judge.support(context, evidence, candidate={
                field: found[field] for field in ("support", "locations", "contradicts_key_fact")
            }) if verify and found["valid"] else None
            self.support_cache[key] = {"found": found, "verified": verified}
        record = self.support_cache[key]
        row["review"][stage] = record
        judgment = record["verified"] or record["found"]
        return judgment if judgment["valid"] else {"support": "uncertain", "locations": []}

    def _process(self, row, context, received, cited, all_material, cited_material):
        needs_evidence = row.get("needs_evidence")
        if needs_evidence is None:
            return "unjudged"
        if needs_evidence == "No":
            return "not_required"
        if received["status"] != "recorded":
            return "unjudged"
        unavailable = (received.get("unconfirmed") or received.get("unregistered_tool_results")
                       or len(received["references"]) != len(all_material))
        full = self._support(row, context, all_material, "received", verify=True)
        if full["support"] == "uncertain":
            return "unjudged"
        if full["support"] != "full":
            return "unjudged" if unavailable else ERRORS[0]
        with_lineage = [item for item in all_material if self.replay.upstream_is_cited(item.binding)]
        if len(with_lineage) != len(all_material):
            qualified = self._support(row, context, with_lineage, "traceable_inputs")
            if qualified["support"] == "uncertain":
                return "unjudged"
            if qualified["support"] != "full":
                return "unjudged" if unavailable else ERRORS[1]
        if not cited:
            return ERRORS[2]
        supported = self._support(row, context, cited_material, "actual_citations")
        if supported["support"] == "uncertain":
            return "unjudged"
        if supported["support"] != "full":
            return "unjudged" if any(_missing(binding) for binding in cited) else ERRORS[3]
        row["local_support_locations"] = supported["locations"]
        return "pass"

    def _final(self, row, context, received, cited):
        if received["status"] != "recorded" or row.get("needs_evidence") is None:
            return None
        if not cited:
            return int(row["needs_evidence"] == "No")
        roots, unavailable = self.replay.roots(cited)
        result = self._support(row, context, roots, "original_cited_materials")
        score = SCORES.get(result["support"])
        if unavailable and score != 1:
            return None
        return score

    def measure(self, claim):
        claim_id = claim["event_id"]
        if claim_id in self.rows:
            return self.rows[claim_id]
        episode = claim["episode_id"]
        received = self.replay.resolver.received(episode, claim_id)
        cited = self.replay.resolver.lookup(episode, claim_id)["references"]
        all_material = [item for binding in received["references"] if (item := self.replay.material(binding))]
        cited_material = [item for binding in cited if (item := self.replay.material(binding))]
        role = "main" if claim["agent_id"] == "parent" else "sub"
        context = {"task": self.replay.task_context(claim, received.get("request_id")),
                   "assertion": claim["claim"], "role": role, "part": claim.get("part") or claim["stage"]}
        row = {"episode_id": episode, "turn_id": claim["turn_id"], "claim_id": claim_id, "role": role,
               "stage": claim["stage"], "part": claim.get("part"), "sentence": claim.get("sentence"),
               "claim": claim["claim"], "task": context["task"], "request_id": received.get("request_id"),
               "replay_status": received["status"], "replay_reason": received.get("reason"),
               "unregistered_tool_result_ids": received.get("unregistered_tool_results", []),
               "received_evidence_ids": [item.data["evidence_id"] for item in all_material],
               "confirmed_cited_ids": [item.data["evidence_id"] for item in cited_material],
               "evidence_ids": claim["evidence_ids"], "references": [_reference(binding) for binding in cited],
               "review": {}, "role_outcome": "unjudged"}
        if self.judge is not None:
            check = self.judge.screen(context)
            row["review"]["needs_evidence"] = check
            row["needs_evidence"] = check.get("needs_evidence") if check["valid"] else None
            row["role_outcome"] = self._process(row, context, received, cited, all_material, cited_material)
        if claim["stage"] == "final" and role == "main":
            row["citation_score"] = self._final(row, context, received, cited) if self.judge else None
        self.rows[claim_id] = row
        return row

    def origins(self, row):
        outcome = row["role_outcome"]
        if outcome in ERRORS:
            return {row["claim_id"]: row["role"]}
        if outcome != "pass":
            return {}
        refs = self.replay.resolver.lookup(row["episode_id"], row["claim_id"])["references"]
        origins = {}
        for location in row.get("local_support_locations", []):
            if location["relation"] != "supports":
                continue
            for binding in refs:
                if binding["evidence_id"] != location["evidence_id"]:
                    continue
                children = self.replay.children(binding, quote=location.get("quote", ""))
                for child in children:
                    origins.update(self.origins(self.measure(child["claim"])))
        return origins


def _reference(binding):
    source = binding["source"]
    return {"evidence_id": binding["evidence_id"], "visibility": binding["visibility"],
            "release_ids": binding["release_ids"], "status": source.get("status"), "sha256": source.get("sha256"),
            "selector": source.get("selector"), "handoff_status": binding["handoff"]["status"],
            "upstream_claim_id": source.get("claim_event_id")}


def _missing(binding):
    return binding["visibility"] == "visible" and binding["source"].get("status") in REPLAY_MISSING


def _rate(rows, role):
    count = Counter(row["role_outcome"] for row in rows if row["role"] == role)
    numerator = sum(count[label] for label in ERRORS)
    denominator = count["pass"] + numerator
    return {"errors": numerator, "eligible": denominator,
            "value": numerator / denominator if denominator else None}


def evaluate(run_dir, *, model=None, episodes=(), source_root=None, capture=False):
    """Score the selected run, keeping abstained or unavailable views out of metric denominators."""
    with tempfile.TemporaryDirectory(prefix="ama-grounding-eval-") as folder:
        replay = GroundingReplay(run_dir, folder, source_root=source_root)
        judge = GroundingJudge(model, capture=capture) if model else None
        evaluation = GroundingEvaluation(replay, judge)
        ids = list(dict.fromkeys(episodes or replay.manifest["episode_ids"]))
        rows, unavailable = [], []
        for episode in ids:
            claims = replay.resolver.claims(episode)["claims"]
            rows.extend(evaluation.measure(claim) for claim in claims if claim["stage"] != "submission_attempt")
            for event in replay.resolver.events.values():
                if event["episode_id"] == episode and event["kind"] == "invalid_claims" and event["stage"] == "final":
                    unavailable.append({"episode_id": episode, "turn_id": event["turn_id"],
                                        "event_id": event["event_id"], "reason": "invalid_final_claims",
                                        "raw_sha256": event.get("raw_sha256")})
        for row in rows:
            if row.get("citation_score") in (0, 0.5):
                origins = evaluation.origins(row)
                roles = set(origins.values())
                row["error_origin"] = roles.pop() if len(roles) == 1 else "unlocated"
                row["error_origin_claims"] = origins
        final = [row["citation_score"] for row in rows if row.get("citation_score") is not None]
        origin_counts = Counter(row["error_origin"] for row in rows if "error_origin" in row)
        return {"run_id": replay.manifest["run_id"], "episodes": ids, "prompt_version": VERSION,
                "prompt_sha256": {name: prompt_digest(name) for name in PROMPTS},
                "judge": model.name if model else None,
                "judge_requests": {"total": judge.requests, "invalid": judge.invalid_requests} if judge else None,
                "claims": rows, "unavailable_final_replies": unavailable,
                "aggregate": {"role_mistake_rate": {role: _rate(rows, role) for role in ("main", "sub")},
                              "global_citation_recall": {"units": len(final), "points": sum(final),
                                                         "value": sum(final) / len(final) if final else None},
                              "error_origins": {role: origin_counts[role] for role in ("main", "sub", "unlocated")}}}
