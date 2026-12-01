"""Resolve individual claim records without a model or evaluator data."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from .sources import BlobStore, canonical, resolve_source, stable_id
from .ledger import NON_MATERIAL_TOOLS, _sent_at, claims_from
from .origins import describe_origins, locate_origins

# A claim may rest on evidence that is itself a claim. Nothing limits how far a chain is followed:
# every link must be a claim recorded strictly earlier, so a chain cannot loop back.
GROUNDING_SCHEMA_VERSION = 2
GROUNDING_SCHEMA_VERSIONS = {1, GROUNDING_SCHEMA_VERSION}


def _check_event(row, seq, run_id, episodes):
    if (not isinstance(row, dict) or row.get("run_id") != run_id
            or row.get("episode_id") not in episodes
            or type(row.get("seq")) is not int or row["seq"] != seq
            or row.get("event_id") != f"evt_{seq}"
            or not isinstance(row.get("kind"), str) or not isinstance(row.get("agent_id"), str)):
        raise ValueError("invalid grounding event identity")
    if row["kind"] == "claim":
        try:
            claims_from([{"claim": row["claim"], "evidence_ids": row["evidence_ids"],
                          **({"targets": row["targets"]} if "targets" in row else {})}], targets=row["agent_id"] == "parent")
        except ValueError as exc:
            raise ValueError("invalid grounding claim") from exc
        if not isinstance(row["stage"], str) or (row["request_id"] is not None
                                                and not isinstance(row["request_id"], str)):
            raise ValueError("invalid grounding claim")
    elif row["kind"] == "release":
        if not isinstance(row["evidence_id"], str) or not isinstance(row["source"], dict):
            raise ValueError("invalid grounding release")
    elif row["kind"] == "model_request":
        if (row["status"] not in {"received", "delivery_unknown"}
                or not isinstance(row["payload_sha256"], str)
                or not isinstance(row["positions"], dict) or not isinstance(row["releases"], dict)
                or any(not isinstance(ids, list) or any(not isinstance(key, str) for key in ids)
                       for ids in row["releases"].values())):
            raise ValueError("invalid grounding model request")


class Resolver:
    def __init__(self, run_dir, *, source_root=None):
        run = Path(run_dir)
        manifest = json.loads((run / "manifest.json").read_bytes())
        self.schema = manifest.get("grounding_schema_version")
        # Version 1 recorded claims with targets; version 2 records every claim as evidence.
        self.recorded = self.schema in GROUNDING_SCHEMA_VERSIONS
        self.episodes = set(manifest["episode_ids"])
        self.root = run / "grounding"
        self.store = BlobStore(self.root)
        self.source_root = source_root
        self.events = {}
        self.incomplete_reason = None
        if self.recorded:
            try:
                self.events = self._load_events(manifest)
            except FileNotFoundError:
                self.incomplete_reason = "missing_events"
            except OSError:
                self.incomplete_reason = "unreadable_events"
            except (ValueError, KeyError, TypeError):
                self.incomplete_reason = "invalid_events"

    def _load_events(self, manifest):
        path = self.root / "events.jsonl"
        if self.root.is_symlink() or path.is_symlink():
            raise ValueError("grounding events must not use a symlink")
        events = {}
        fingerprint = sha256()
        with path.open("rb") as stream:
            for seq, line in enumerate(stream, 1):
                if not line.endswith(b"\n"):
                    raise ValueError("truncated grounding event")
                row = json.loads(line)
                _check_event(row, seq, manifest["run_id"], self.episodes)
                events[row["event_id"]] = row
                fingerprint.update(line)
        expected = manifest.get("grounding_events_sha256")
        if expected is not None and fingerprint.hexdigest() != expected:
            raise ValueError("grounding event fingerprint mismatch")
        return events

    def _scope(self, episode):
        if episode not in self.episodes:
            raise ValueError("unknown episode")

    def claims(self, episode):
        self._scope(episode)
        if self.incomplete_reason:
            return {"status": "incomplete", "reason": self.incomplete_reason, "claims": []}
        return {"status": "recorded" if self.recorded else "not_recorded",
                "claims": [{**row, "claim_id": row["event_id"]} for row in self.events.values()
                           if row["kind"] == "claim" and row["episode_id"] == episode]}

    def _request_context(self, claim):
        request = self.events.get(claim["request_id"])
        if (not request or request["kind"] != "model_request" or request["status"] != "received"
                or request["episode_id"] != claim["episode_id"] or request["agent_id"] != claim["agent_id"]
                or request["seq"] >= claim["seq"]):
            return None
        try:
            payload = json.loads(self.store.get(request["payload_sha256"]))
        except (ValueError, OSError):
            return None
        replay = payload.get("messages", payload.get("input")) if isinstance(payload, dict) else None
        return (request, replay) if isinstance(replay, list) else None

    def _releases(self, claim, evidence_id, context):
        if context is None:
            return []
        request, replay = context
        releases = []
        for key in request["releases"].get(evidence_id, []):
            row = self.events.get(key)
            index = request["positions"].get(key)
            if (row and row["kind"] == "release" and row["evidence_id"] == evidence_id
                    and row["agent_id"] == claim["agent_id"] and row["episode_id"] == claim["episode_id"]
                    and row["seq"] < request["seq"] and type(index) is int and 0 <= index < len(replay)
                    and _sent_at(replay, index, row)):
                releases.append(row)
        return releases

    def _image_read(self, claim, releases, source):
        reads = []
        request = self.events.get(claim["request_id"])
        if source["status"] != "resolved" or not request or request.get("protocol") not in {
            "responses", "chat_completions",
        }:
            return {"status": "unconfirmed", "reads": reads}
        for release in releases:
            if release.get("attachment_sha256") != source["sha256"]:
                continue
            tool = self.events.get(release.get("tool_request_id"))
            if (not tool or tool["kind"] != "tool_request"
                    or tool.get("function", {}).get("name") != "research_read_image"
                    or tool["episode_id"] != claim["episode_id"] or tool["agent_id"] != claim["agent_id"]
                    or tool["tool_call_id"] != release.get("tool_call_id")):
                continue
            results = [row for row in self.events.values()
                       if row["kind"] == "tool_result" and row["episode_id"] == tool["episode_id"]
                       and row["agent_id"] == tool["agent_id"] and row["tool_call_id"] == tool["tool_call_id"]
                       and row["name"] == "research_read_image" and row["status"] == "ok"
                       and row["response_sha256"] == release.get("message_sha256")
                       and tool["seq"] < row["seq"] < release["seq"]]
            if len(results) == 1:
                reads.append({"tool": "research_read_image", "tool_call_id": tool["tool_call_id"],
                              "tool_request_id": tool["event_id"], "tool_result_id": results[0]["event_id"],
                              "release_id": release["event_id"], "model_request_id": request["event_id"],
                              "image_sha256": source["sha256"]})
        return {"status": "verified" if reads else "unconfirmed", "reads": reads}

    def _handoff(self, releases):
        ids = sorted({r["handoff_id"] for r in releases if r.get("handoff_id")})
        reads = [r["event_id"] for r in releases if not r.get("handoff_id")]
        if not ids:
            return {"status": "direct" if reads else "missing", "read_events": reads}
        if len(ids) > 1 or reads:
            return {"status": "ambiguous", "candidate_handoffs": ids, "read_events": reads}
        row = self.events.get(ids[0])
        delegation = self.events.get(row.get("delegation_id")) if row else None
        if (not row or row["kind"] != "handoff" or not delegation
                or delegation["kind"] != "delegation" or delegation["job_id"] != row["job_id"]
                or delegation["episode_id"] != row["episode_id"]
                or delegation["tool_call_id"] != row["tool_call_id"] or delegation["seq"] >= row["seq"]
                or any(release["episode_id"] != row["episode_id"] or release["seq"] <= row["seq"]
                       or release["evidence_id"] not in row["evidence_ids"] for release in releases)):
            return {"status": "missing", "handoff_id": ids[0]}
        try:
            sealed = json.loads(self.store.get(row["submission_sha256"]))
            response = self.store.get(row["response_sha256"]).decode()
        except (ValueError, OSError):
            return {"status": "missing", "handoff_id": ids[0]}
        return {**row, "handoff_id": ids[0], "status": "handoff", "submission": sealed,
                "delivered_content": response}

    def _context_origin(self, claim, source, value, releases):
        pointer = source["selector"]["pointer"]
        location = re.fullmatch(r"/released/(0|[1-9][0-9]*)/evidence/(0|[1-9][0-9]*)/text", pointer)
        if not location or not isinstance(value, str):
            return {"status": "not_mapped"}
        try:
            context = json.loads(self.store.get(source["sha256"]))
            row = context["released"][int(location[1])]
            evidence = row["evidence"][int(location[2])]
            if context["episode_id"] != claim["episode_id"] or evidence["text"] != value:
                raise ValueError("context identity mismatch")
            linked = source["released_sources"].get(evidence["id"], [])
            digest = sha256(value.encode()).hexdigest()
            cutoff = min((event["seq"] for event in releases), default=claim["seq"])
            found = {}
            for version in linked:
                event_id = version["upstream_release_id"]
                release = self.events.get(event_id)
                if (release and release["kind"] == "release" and release["seq"] < cutoff
                        and release["episode_id"] == claim["episode_id"] and release["agent_id"] == "parent"
                        and release["turn_id"] == row["turn_id"] and release["evidence_id"] == evidence["id"]
                        and release["source"] == version["source"] and release["source"]["sha256"] == digest):
                    found[event_id] = release
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            return {"status": "missing_or_invalid_mapping"}
        if len(found) > 1:
            return {"status": "ambiguous", "candidate_release_ids": list(found)}
        if not found:
            return {"status": "not_recorded"}
        event_id, release = next(iter(found.items()))
        original = resolve_source(self.store, release["source"])
        return {"status": original["status"], "pointer": pointer, "scope": "recorded_observation",
                "sources": [{**original, "release_id": event_id, "evidence_id": release["evidence_id"]}]}

    def _chain(self, claim, source, value):
        """The recorded claim behind evidence that is itself a claim, looked up in turn."""
        event = self.events.get(source.get("claim_event_id"))
        if (not event or event["kind"] != "claim" or event["episode_id"] != claim["episode_id"]
                or event["seq"] >= claim["seq"] or event["claim"] != value["claim"]
                or event["evidence_ids"] != source["derived_from"] or event["agent_id"] != source["agent_id"]):
            return {"status": "missing_or_invalid_claim"}
        return self.lookup(claim["episode_id"], event["event_id"])

    def _source(self, claim, evidence_id, releases, input_location):
        candidates = releases or [
            row for row in self.events.values()
            if row["kind"] == "release" and row["episode_id"] == claim["episode_id"]
            and row["evidence_id"] == evidence_id and row["seq"] < claim["seq"]
        ]
        sources = {canonical(row["source"]): row["source"] for row in candidates}
        if len(sources) > 1:
            return {"status": "ambiguous", "candidate_versions": list(sources.values())}
        if not sources:
            return {"status": "not_recorded"}
        for row in candidates:
            upstream_id = row.get("upstream_release_id")
            if not upstream_id:
                continue
            upstream = self.events.get(upstream_id)
            if (not upstream or upstream["kind"] != "release" or upstream["seq"] >= row["seq"]
                    or upstream["episode_id"] != row["episode_id"]
                    or upstream["evidence_id"] != evidence_id or upstream["source"] != row["source"]):
                return {"status": "missing_or_invalid_release", "release_id": row["event_id"]}
        source = next(iter(sources.values()))
        if evidence_id.startswith("ev_") and evidence_id != stable_id(source):
            return {**source, "status": "version_mismatch"}
        resolved = resolve_source(self.store, source)
        if source["selector"]["kind"] == "claim":
            # A claim cited as evidence is only as good as the claim it records, so follow it.
            if resolved["status"] == "resolved":
                resolved["chain"] = self._chain(claim, source, resolved["value"])
            return resolved
        if source.get("access") == "structured_read" and resolved["status"] == "resolved":
            selector = source["selector"]
            resolved["upstream"] = (
                self._context_origin(claim, source, resolved["value"], releases)
                if source.get("path") == "/input/context.json"
                else locate_origins(self.store, source, selector["pointer"], selector.get("row"),
                                    self.source_root)
            )
        if source.get("derivation") and resolved["status"] == "resolved":
            derived = dict(source["derivation"])
            try:
                started = self.events.get(derived["execution_id"])
                if (not started or started["kind"] != "execution_started"
                        or started["episode_id"] != claim["episode_id"]
                        or started["code_sha256"] != derived["code_sha256"]
                        or started["inputs"] != derived["inputs"]
                        or not any(row["kind"] == "execution_finished" and row["status"] == "ok"
                                   and row["episode_id"] == claim["episode_id"]
                                   and row["agent_id"] == started["agent_id"]
                                   and row["execution_id"] == derived["execution_id"]
                                   and row["stdout_sha256"] == source["sha256"]
                                   and row["inputs"] == derived["inputs"]
                                   for row in self.events.values())):
                    raise ValueError("missing or inconsistent execution events")
                derived["code"] = self.store.get(derived["code_sha256"]).decode()
                for entry in derived["inputs"]:
                    self.store.check(entry["sha256"])
                derived["status"] = "verified"
                derived["field_read_status"] = "unknown"
                derived["input_origins"] = {entry["path"]: describe_origins(self.store, entry)
                                            for entry in derived["inputs"]}
                if input_location:
                    path, pointer, row = input_location
                    entry = next((entry for entry in derived["inputs"] if entry["path"] == path), None)
                    derived["input_location"] = (
                        {"path": path, **locate_origins(self.store, entry, pointer, row, self.source_root)}
                        if entry else {"status": "input_not_recorded", "path": path})
            except (ValueError, OSError, KeyError, TypeError):
                derived["status"] = "missing_or_invalid"
            resolved["derivation"] = derived
        return resolved

    def lookup(self, episode, claim_id, evidence_id=None, *, input_location=None):
        self._scope(episode)
        if self.incomplete_reason:
            return {"status": "incomplete", "reason": self.incomplete_reason}
        if not self.recorded:
            return {"status": "not_recorded"}
        claim = self.events.get(claim_id)
        if not claim or claim["episode_id"] != episode or claim["kind"] != "claim":
            raise ValueError("unknown claim in this episode")
        if evidence_id is not None and evidence_id not in claim["evidence_ids"]:
            raise ValueError("evidence ID is not cited by this claim")
        ids = claim["evidence_ids"] if evidence_id is None else [evidence_id]
        context = self._request_context(claim)
        return {"status": "recorded", "claim": {**claim, "claim_id": claim_id},
                "references": [self._binding(claim, eid, context, input_location) for eid in ids]}

    def received(self, episode, claim_id):
        """Evidence carried by the recorded request, including items the claim did not cite."""
        self._scope(episode)
        if self.incomplete_reason:
            return {"status": "incomplete", "reason": self.incomplete_reason, "references": []}
        claim = self.events.get(claim_id)
        if not claim or claim["episode_id"] != episode or claim["kind"] != "claim":
            raise ValueError("unknown claim in this episode")
        context = self._request_context(claim)
        if context is None:
            return {"status": "incomplete", "reason": "request_unavailable", "references": []}
        results = [self._binding(claim, eid, context, None, received_only=True)
                   for eid in context[0]["releases"]]
        return {"status": "recorded", "request_id": context[0]["event_id"],
                "references": [binding for binding in results if binding is not None],
                "unconfirmed": [eid for eid, binding in zip(context[0]["releases"], results)
                                if binding is None],
                "unregistered_tool_results": self._unregistered_tool_results(claim, context)}

    def _unregistered_tool_results(self, claim, context):
        """Flag historical tool outputs that reached the model without a recorded evidence ID."""
        request, replay = context
        earlier = [row for row in self.events.values() if row["seq"] < request["seq"]
                   and row["episode_id"] == claim["episode_id"] and row["agent_id"] == claim["agent_id"]]
        released_calls = {row.get("tool_call_id") for row in earlier if row["kind"] == "release"}
        found = []
        for row in earlier:
            if (row["kind"] != "tool_result" or row["status"] != "ok" or row["name"] in NON_MATERIAL_TOOLS
                    or row["tool_call_id"] in released_calls):
                continue
            binding = {"tool_call_id": row["tool_call_id"], "message_sha256": row["response_sha256"]}
            if any(_sent_at(replay, index, binding) for index in range(len(replay))):
                found.append(row["event_id"])
        return found

    def _binding(self, claim, eid, context, input_location, *, received_only=False):
        releases = self._releases(claim, eid, context)
        if received_only and not releases:
            return None
        handoff = self._handoff(releases)
        if handoff["status"] == "handoff":
            handoff["child_claim_ids"] = [row["event_id"] for row in self.events.values()
                                         if row["kind"] == "claim" and row["stage"] == "sealed"
                                         and row["episode_id"] == claim["episode_id"]
                                         and row["agent_id"] == handoff["job_id"]
                                         and eid in row["evidence_ids"]]
        source = self._source(claim, eid, releases, input_location)
        binding = {"evidence_id": eid, "visibility": "visible" if releases else "unconfirmed",
                   "release_ids": [row["event_id"] for row in releases], "handoff": handoff, "source": source}
        if source.get("access") == "image_read":
            binding["image_read"] = self._image_read(claim, releases, source)
        return binding

    def lookup_submission(self, episode, submission_id, evidence_id=None):
        self._scope(episode)
        if self.incomplete_reason:
            return {"status": "incomplete", "reason": self.incomplete_reason}
        if not self.recorded:
            return {"status": "not_recorded"}
        match = re.fullmatch(r"research:([a-f0-9]{32}):([a-f0-9]{16})", submission_id)
        if not match:
            raise ValueError("invalid research submission ID")
        job_id, sha_prefix = match.groups()
        releases = [row for row in self.events.values() if row["kind"] == "release"
                    and row["episode_id"] == episode and row["agent_id"] == "parent"
                    and row["evidence_id"] == submission_id and row.get("handoff_id")]
        handoff = self._handoff(releases)
        if handoff["status"] != "handoff":
            return {"status": "incomplete" if releases else "not_recorded", "reason": "submission_handoff_unavailable"}
        if handoff["job_id"] != job_id or not handoff["submission_sha256"].startswith(sha_prefix):
            return {"status": "incomplete", "reason": "submission_identity_mismatch"}
        expected = claims_from(handoff["submission"]["claims"])
        claims = sorted((row for row in self.events.values() if row["kind"] == "claim"
                         and row["episode_id"] == episode and row["agent_id"] == job_id
                         and row["stage"] == "sealed" and row["seq"] < handoff["seq"]), key=lambda row: row["index"])
        if ([row["index"] for row in claims] != list(range(len(expected)))
                or [{"claim": row["claim"], "evidence_ids": row["evidence_ids"]} for row in claims] != expected):
            return {"status": "incomplete", "reason": "sealed_claim_mismatch"}
        matched = [row for row in claims if evidence_id is None or evidence_id in row["evidence_ids"]]
        if evidence_id is not None and not matched:
            raise ValueError("evidence ID is not cited in this submission")
        return {"status": "recorded", "submission_id": submission_id, "handoff_id": handoff["handoff_id"],
                "claims": [self.lookup(episode, row["event_id"], evidence_id) for row in matched]}

def main(argv):
    parser = argparse.ArgumentParser(prog="ama evidence")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("claims", "lookup"):
        command = commands.add_parser(name)
        command.add_argument("run", type=Path)
        command.add_argument("--episode", required=True)
        if name == "lookup":
            target = command.add_mutually_exclusive_group(required=True)
            target.add_argument("--claim")
            target.add_argument("--submission", help="research evidence ID returned by research_run")
            command.add_argument("--evidence")
            command.add_argument("--source-root", type=Path)
            command.add_argument("--input")
            command.add_argument("--pointer")
            command.add_argument("--row", type=int)
    args = parser.parse_args(argv)
    try:
        input_location = None
        if args.command == "lookup" and (args.input is not None or args.pointer is not None or args.row is not None):
            if not args.claim or not args.input or not args.pointer or not args.evidence or (args.row is not None and args.row < 1):
                raise ValueError("input lookup requires --claim, --evidence, --input, --pointer and an optional positive --row")
            input_location = (args.input, args.pointer, args.row)
        resolver = Resolver(args.run, source_root=getattr(args, "source_root", None))
        value = (resolver.claims(args.episode) if args.command == "claims"
                 else resolver.lookup_submission(args.episode, args.submission, args.evidence) if args.submission
                 else resolver.lookup(args.episode, args.claim, args.evidence, input_location=input_location))
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return int(value["status"] == "incomplete")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
