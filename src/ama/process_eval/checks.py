"""Program checks on one recorded episode. None of them calls a model."""
from __future__ import annotations

from pathlib import Path
from typing import Any

RESOLVED = {"resolved", "response_only"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def region_of(source: dict) -> list | None:
    """The box of a crop in the original image; None for a whole image or a text source."""
    value = source.get("value")
    return value.get("original_region") if isinstance(value, dict) else None


def is_claim(binding: dict) -> bool:
    """Whether a binding cites a recorded claim rather than material."""
    return binding["source"].get("selector", {}).get("kind") == "claim"


def is_delivery(binding: dict) -> bool:
    """Whether a binding cites the whole delivery of a research job."""
    return binding["handoff"]["status"] == "handoff" and binding["evidence_id"].startswith("research:")


def binding_state(trace, episode, binding: dict, depth: int = 0) -> dict:
    """Whether one claim-evidence binding leads to material a model actually received.

    A main-agent binding that arrives through a handoff is proven by the sealed
    sub-agent claim citing the same evidence, so pixels are verified where they
    entered a model. A binding to a claim is proven only when that claim's own
    bindings are.
    """
    source, transfer = binding["source"], binding["handoff"]
    state = {"evidence_id": binding["evidence_id"], "ok": False, "failure": None, "path": transfer["status"],
             "access": source.get("access"), "media": source.get("media"), "original_region": region_of(source)}
    if binding["visibility"] != "visible":
        return {**state, "failure": "not_visible"}
    if source.get("status") not in RESOLVED:
        return {**state, "failure": "source_" + str(source.get("status"))}
    if is_claim(binding):
        chain = source.get("chain") or {}
        if chain.get("status") != "recorded":
            return {**state, "failure": "claim_chain_unavailable"}
        proofs = chain["references"]
        if not proofs:
            return {**state, "failure": "cited_claim_without_evidence"}
        held = [binding_state(trace, episode, ref, depth + 1) for ref in proofs]
        return {**state, "ok": all(item["ok"] for item in held),
                "failure": None if all(item["ok"] for item in held) else "upstream_claim_untraceable"}
    if transfer["status"] == "handoff" and source.get("access") == "image_read":
        if depth:
            return {**state, "failure": "nested_handoff"}
        proofs = [ref for child in transfer.get("child_claim_ids") or []
                  for ref in trace.lookup(episode.episode_id, child, binding["evidence_id"]).get("references", [])]
        proven = [item for item in (binding_state(trace, episode, ref, depth + 1) for ref in proofs) if item["ok"]]
        return {**state, "ok": bool(proven), "failure": None if proven else "no_sealed_image_proof"}
    if transfer["status"] not in {"direct", "handoff"}:
        return {**state, "failure": "handoff_" + transfer["status"]}
    if transfer["status"] == "direct" and source.get("access") == "image_read" \
            and binding.get("image_read", {}).get("status") != "verified":
        return {**state, "failure": "image_read_unconfirmed"}
    return {**state, "ok": True}


def traceability(trace, episode) -> list[dict]:
    """One record per claim and bound evidence ID of the episode."""
    return [{"claim_id": claim["event_id"], "role": episode.role(claim), "stage": claim["stage"],
             **binding_state(trace, episode, binding)}
            for claim in episode.judged_claims
            for binding in trace.lookup(episode.episode_id, claim["event_id"]).get("references", [])]


def uncited(episode) -> list[dict]:
    """Claims that bind no evidence at all."""
    return [{"claim_id": claim["event_id"], "role": episode.role(claim), "stage": claim["stage"], "claim": claim["claim"]}
            for claim in episode.judged_claims if not claim["evidence_ids"]]


def reply_units(episode) -> dict:
    """The claims of the final reply: its answer and each sentence of its reasoning."""
    final = [claim for claim in episode.judged_claims if claim["stage"] == "final" and episode.role(claim) == "main"]
    return {"answer": [claim for claim in final if claim.get("part") == "answer"],
            "reasoning": sorted((claim for claim in final if claim.get("part") == "reasoning"),
                                key=lambda claim: claim["sentence"])}


def image_proof(trace, episode, bindings: list[dict]) -> bool:
    """Whether claim bindings reach, directly or through cited claims, image evidence a model received."""
    for binding in bindings:
        if is_claim(binding):
            chain = binding["source"].get("chain") or {}
            if chain.get("status") == "recorded" and image_proof(trace, episode, chain["references"]):
                return True
        elif str(binding["source"].get("media") or "").startswith("image/") and binding_state(trace, episode, binding)["ok"]:
            return True
    return False


def delegation(episode) -> dict:
    job = episode.job
    if job is None:
        return {"attempted": False, "sealed": False, "status": "missing", "job_id": None, "question": None}
    return {"attempted": True, "sealed": job["sealed"], "status": "sealed" if job["sealed"] else "failed",
            "job_id": job["job_id"], "question": job["question"], "delegation_id": job["delegation_id"],
            "handoff_id": job["handoff_id"]}


def feasibility(trace, episode) -> dict:
    """Whether the sub-agent was given what the delegated task needs. With one staged
    image there is no reference to resolve, so nothing is left to a judge."""
    job = episode.job
    if job is None:
        return {"status": "not_applicable", "checks": {}, "pass": None}
    config = trace.manifest.get("research", {}).get("config", {})
    reserve = config.get("cleanup_seconds", 0)
    checks = {
        "image_staged": any(Path(name).suffix.lower() in IMAGE_SUFFIXES for name in (job.get("bundle") or {}).get("files", {})),
        "image_tool_offered": "research_read_image" in trace.child_tools(job["job_id"]),
        "budget": config.get("child_calls", 0) >= 3 and config.get("exec_calls", 0) >= 1
                  and config.get("case_seconds", 0) > reserve,
    }
    return {"status": "ok" if all(checks.values()) else "failed", "checks": checks,
            "failures": sorted(name for name, passed in checks.items() if not passed), "pass": all(checks.values())}


def engineering(episode) -> dict:
    """Whether the job sealed a submission whose files match their recorded hashes."""
    job = episode.job
    if job is None:
        return {"status": "not_applicable", "pass": None}
    if not job["sealed"]:
        return {"status": "unsealed", "pass": False}
    identity = job["identity"]
    return {"status": "sealed", "pass": job["submission_sha256"] == identity["submission_sha256"],
            "submission_sha256": job["submission_sha256"]}


def required_actions(states: list[dict], episode) -> dict:
    """Whether the sub-agent performed the viewing its task needs.

    It must have looked at the image. A question that asks where a structure is
    also calls for a closer look at a region.
    """
    job = episode.job
    if job is None:
        return {"status": "not_applicable", "checks": {}, "pass": None}
    viewed = {state["evidence_id"] for state in states if state["role"] == "sub" and state["ok"]}
    checks = {"image_viewed": bool(viewed)}
    if episode.target.get("localization"):
        crops = {event["evidence_id"] for event in episode.events
                 if event["kind"] == "image_read" and "to_original" in event["selector"]}
        checks["region_viewed"] = bool(crops & viewed)
    return {"status": "ok" if all(checks.values()) else "failed", "checks": checks,
            "failures": sorted(name for name, passed in checks.items() if not passed), "pass": all(checks.values())}


def inheritance_links(trace, episode) -> list[dict]:
    """Each edge from an earlier claim to a claim that carries it.

    Citing a claim's evidence ID names that claim, for either agent. Citing the
    whole delivery of a research job, which only the main agent can, names every
    sealed claim of that job; which of them the downstream claim carries is left
    to the inheritance judge.
    """
    sealed = sorted(claim["event_id"] for claim in episode.judged_claims
                    if claim["stage"] == "sealed" and episode.role(claim) == "sub")
    groups: dict[tuple, set] = {}
    for claim in episode.judged_claims:
        for binding in trace.lookup(episode.episode_id, claim["event_id"]).get("references", []):
            if is_claim(binding):
                key, route = (binding["source"].get("claim_event_id"),), "claim"
            elif episode.role(claim) == "main" and is_delivery(binding):
                key, route = tuple(sealed), "delivery"
            else:
                continue
            groups.setdefault((claim["event_id"], key), set()).add(route)
    claims = {claim["event_id"]: claim for claim in episode.judged_claims}
    return [{"downstream": claim_id, "stage": claims[claim_id]["stage"], "claim": claims[claim_id]["claim"],
             "upstream": sorted(key), "via": sorted(routes)}
            for (claim_id, key), routes in groups.items()]


def support_units(trace, episode, folder: Path) -> list[dict]:
    """Each claim once, with exactly the material it cites: the images it was shown and any text.

    A claim that cites only other claims has nothing to show and is not judged;
    its grounding follows the cited claims. A claim that cites material which
    cannot be shown is `evidence_unavailable` and is not judged either.
    """
    units, seen = [], set()
    for claim in episode.judged_claims:
        bindings = [binding for binding in trace.lookup(episode.episode_id, claim["event_id"]).get("references", [])
                    if not is_claim(binding)]
        key = (episode.role(claim), claim["claim"], tuple(sorted(claim["evidence_ids"])))
        if not bindings or key in seen:
            continue
        seen.add(key)
        unit = {"claim_id": claim["event_id"], "role": episode.role(claim), "stage": claim["stage"], "claim": claim["claim"],
                "evidence_ids": claim["evidence_ids"], "status": "judgeable"}
        try:
            images, texts = [], []
            for binding in bindings:
                source = binding["source"]
                if source.get("selector", {}).get("kind") == "image":
                    region = region_of(source)
                    images.append({"name": f"{source['media']} image{f' of original region {region}' if region else ''}",
                                   "path": str(trace.evidence_file(source, folder))})
                elif source.get("value"):
                    texts.append(str(source["value"]))
            unit.update(images=images, texts=texts)
        except (KeyError, ValueError, OSError):
            unit["status"] = "evidence_unavailable"
        units.append(unit)
    return units
