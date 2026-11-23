"""Resolve individual claim records without a model or evaluator data."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from .sources import BlobStore, canonical, resolve_source, stable_id
from .ledger import _sent_at, claims_from
from .origins import describe_origins, locate_origins


def _check_event(row, seq, run_id, episodes):
    if (not isinstance(row, dict) or row.get("run_id") != run_id
            or row.get("episode_id") not in episodes
            or type(row.get("seq")) is not int or row["seq"] != seq
            or row.get("event_id") != f"evt_{seq}"
            or not isinstance(row.get("kind"), str) or not isinstance(row.get("agent_id"), str)):
        raise ValueError("invalid grounding event identity")
    if row["kind"] == "claim":
        claims_from([{"claim": row["claim"], "evidence_ids": row["evidence_ids"]}])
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
    def __init__(self, run_dir, *, source_root=None, origin_transform=None):
        run = Path(run_dir)
        manifest = json.loads((run / "manifest.json").read_bytes())
        self.recorded = manifest.get("grounding_schema_version") == 1
        self.episodes = set(manifest["episode_ids"])
        self.root = run / "grounding"
        self.store = BlobStore(self.root)
        self.source_root = source_root
        self.origin_transform = origin_transform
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

    def _releases(self, claim, evidence_id):
        request = self.events.get(claim["request_id"])
        if (not request or request["kind"] != "model_request" or request["status"] != "received"
                or request["episode_id"] != claim["episode_id"] or request["agent_id"] != claim["agent_id"]
                or request["seq"] >= claim["seq"]):
            return []
        try:
            payload = json.loads(self.store.get(request["payload_sha256"]))
        except (ValueError, OSError):
            return []
        replay = payload.get("messages", payload.get("input", []))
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
        if source.get("access") == "structured_read" and resolved["status"] == "resolved":
            selector = source["selector"]
            resolved["upstream"] = (
                self._context_origin(claim, source, resolved["value"], releases)
                if source.get("path") == "/input/context.json"
                else locate_origins(self.store, source, selector["pointer"], selector.get("row"),
                                    self.source_root, transform=self.origin_transform)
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
                        {"path": path, **locate_origins(self.store, entry, pointer, row, self.source_root,
                                                        transform=self.origin_transform)}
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
        bindings = []
        for eid in claim["evidence_ids"]:
            if evidence_id is not None and eid != evidence_id:
                continue
            releases = self._releases(claim, eid)
            handoff = self._handoff(releases)
            if handoff["status"] == "handoff":
                handoff["child_claim_ids"] = [row["event_id"] for row in self.events.values()
                                             if row["kind"] == "claim" and row["stage"] == "sealed"
                                             and row["episode_id"] == episode
                                             and row["agent_id"] == handoff["job_id"]
                                             and eid in row["evidence_ids"]]
            bindings.append({"evidence_id": eid, "visibility": "visible" if releases else "unconfirmed",
                             "release_ids": [row["event_id"] for row in releases],
                             "handoff": handoff, "source": self._source(claim, eid, releases, input_location)})
        return {"status": "recorded", "claim": {**claim, "claim_id": claim_id}, "references": bindings}


def main(argv):
    parser = argparse.ArgumentParser(prog="ama evidence")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("claims", "lookup"):
        command = commands.add_parser(name)
        command.add_argument("run", type=Path)
        command.add_argument("--episode", required=True)
        if name == "lookup":
            command.add_argument("--claim", required=True)
            command.add_argument("--evidence")
            command.add_argument("--source-root", type=Path)
            command.add_argument("--input")
            command.add_argument("--pointer")
            command.add_argument("--row", type=int)
    args = parser.parse_args(argv)
    try:
        input_location = None
        if args.command == "lookup" and (args.input is not None or args.pointer is not None or args.row is not None):
            if not args.input or not args.pointer or not args.evidence or (args.row is not None and args.row < 1):
                raise ValueError("input lookup requires --evidence, --input, --pointer and an optional positive --row")
            input_location = (args.input, args.pointer, args.row)
        resolver = Resolver(args.run, source_root=getattr(args, "source_root", None))
        value = (resolver.claims(args.episode) if args.command == "claims"
                 else resolver.lookup(args.episode, args.claim, args.evidence, input_location=input_location))
        print(json.dumps(value, ensure_ascii=False, indent=2))
        return int(value["status"] == "incomplete")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
