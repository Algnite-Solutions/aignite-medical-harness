"""Dataset boundary: observations, decisions and exploration; the Agent knows none of these."""
from __future__ import annotations

import json
import hashlib
import mimetypes
from pathlib import Path
from contextlib import nullcontext, ExitStack

from .agent import Agent, CallLimitExceeded
from .data import Decision, load_dataset, resolve_dataset_dir, validate_visible_files
from .decisions import CURRENT_OUTPUT_CONTRACT_VERSION, normalize_decision
from .model import IMAGE_TYPES, ModelError, image
from .recorder import Recorder, write_json
from .retrieval import configure_retrieval, load_retrieval_config, prefetch_references, retrieval_policy
from .tools import load_tools

LEGACY_DECISION_PROMPT = '''After reviewing the evidence and using tools as needed, return one JSON object:
{"turn_id": "current turn ID", "answer": {}, "citations": ["exact evidence IDs"],
 "reasoning_summary": "A concise evidence-based explanation of the conclusion."}
Replace answer with the task answer using the fields described by the dataset. Use exactly the four
envelope fields shown. Use the actual turn ID and evidence IDs provided in the conversation.
Write a 2–4 sentence reasoning summary connecting the conclusion to cited findings, not an internal
reasoning transcript. Put it inside reasoning_summary, with no prose or code fences outside JSON.
Cite only exact IDs released in observations or listed as citeable by successful tool results.
An imaging catalog does not release report findings. Do not guess or abbreviate IDs.
For abstention use answer=null, citations=[], and explain the uncertainty in reasoning_summary.
The turn_id field identifies the dataset observation, not a model/tool exchange. Copy the value after 'Final Decision turn_id:' in the most recent dataset observation unchanged until another dataset observation provides a new value; tool calls and their results do not change it.'''


DECISION_PROMPT = '''After reviewing the evidence and using tools as needed, return one JSON object with exactly
three envelope fields: answer, citations, reasoning_summary.
Set answer to the JSON type and structure required by the dataset instructions.
Set citations to an array of exact evidence ID strings, and reasoning_summary to a concise
evidence-based explanation of the conclusion.
The runtime binds this response to the current dataset observation; do not return a turn_id or
other routing field. Tool exchanges do not advance the dataset observation.
Write a 2–4 sentence reasoning summary connecting the conclusion to cited findings, not an internal
reasoning transcript. Put it inside reasoning_summary, with no prose or code fences outside JSON.
Cite only exact IDs released in observations or listed as citeable by successful tool results.
An imaging catalog does not release report findings. Do not guess or abbreviate IDs.
For abstention use answer=null, citations=[], and explain the uncertainty in reasoning_summary.'''


def run_protocol(dataset, instruction_file=None, version=CURRENT_OUTPUT_CONTRACT_VERSION,
                 decision_prompt=None):
    """One shared protocol builder for serial, concurrent and recovery manifests."""
    if type(version) is not int or version not in {2, 3}:
        raise ValueError("unsupported output contract version")
    path = Path(instruction_file) if instruction_file else dataset.folder / "instructions.txt"
    instruction = path.read_text(encoding="utf-8")
    prompt = decision_prompt if decision_prompt is not None else (
        DECISION_PROMPT if version == 3 else LEGACY_DECISION_PROMPT)
    system = instruction + "\n\n" + prompt
    hashes = {key: hashlib.sha256(text.encode("utf-8")).hexdigest()
              for key, text in {"instructions": instruction, "decision_prompt": prompt,
                                "system_prompt": system}.items()}
    return system, {"name": "ama-decision-v" + str(version), "version": version,
                    "turn_id_binding": "runtime_current_observation" if version == 3 else "model_validated",
                    "prompt_sha256": hashes}


def render(turn, folder: Path) -> list:
    parts = [f"Turn: {turn.id}"]
    if turn.available_at:
        parts.append(f"Available at: {turn.available_at.isoformat()}")
    if turn.observation:
        parts.append(turn.observation)
    for evidence in turn.evidence:
        parts.append(f"Evidence: {evidence.id}" + (f" ({evidence.type})" if evidence.type else ""))
        if evidence.text:
            parts.append(evidence.text)
        if evidence.file:
            path = folder / evidence.file
            if mimetypes.guess_type(path.name)[0] in IMAGE_TYPES:
                parts.append(image(path))
            else:
                # Unsupported binary files must not silently become invisible evidence.
                parts.append(path.read_text(encoding="utf-8"))
    return parts


def parse_decision(reply: str, turn_id: str, visible: set[str]) -> dict:
    decision = Decision.model_validate(json.loads(reply))
    if decision.turn_id != turn_id:
        raise ValueError("decision turn_id does not match current observation")
    if set(decision.citations) - visible:
        raise ValueError("citations reference unreleased or unknown evidence")
    if decision.answer is None and decision.citations:
        raise ValueError("abstention requires empty citations")
    return decision.model_dump(mode="json")


def exchange(agent, recorder, message, *, episode_id, turn_id):
    """Always persist the history produced so far, including on API error or Ctrl-C."""
    start, calls = len(agent.history), len(agent.calls)
    releases = len(agent.evidence_releases)
    tool_events = len(agent.tool_events)
    reply, reason, error = None, "completed", None
    try:
        reply = agent.chat(message)
    except KeyboardInterrupt:
        reason, error = "interrupted", "KeyboardInterrupt"
    except CallLimitExceeded as exc:
        reason, error = "call_limit", str(exc)
    except ModelError as exc:
        reason, error = "api_error", str(exc)
    except Exception as exc:
        reason, error = "error", f"{type(exc).__name__}: {exc}"
    finally:
        recorder.history(agent, episode_id=episode_id)
        for release in agent.evidence_releases[releases:]:
            recorder.event("evidence_release", episode_id=episode_id, turn_id=turn_id, **release)
        for event in agent.tool_events[tool_events:]:
            recorder.event("tool_call", episode_id=episode_id, turn_id=turn_id, **event)
        for call in agent.calls[calls:]:
            recorder.event("model_call", episode_id=episode_id, turn_id=turn_id, **call)
    new_calls = agent.calls[calls:]
    usage = [c["usage"] for c in new_calls if isinstance(c["usage"], dict)]
    row = {"episode_id": episode_id, "turn_id": turn_id, "reply": reply, "decision": None,
           "termination": reason, "error": error, "model_calls": len(new_calls),
           "duration_ms": sum(c["duration_ms"] for c in new_calls),
           "usage": {k: sum(u.get(k, 0) for u in usage) for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
           if usage else None}
    row["message_range"] = [start, len(agent.history)]
    row["tool_failures"] = sum(e["status"] != "ok" for e in agent.tool_events[tool_events:])
    if error:
        recorder.event("error", episode_id=episode_id, turn_id=turn_id,
                       termination=reason, error=error)
    return row


def decision_exchange(agent, recorder, message, *, episode_id, turn_id, visible, retries,
                      version=CURRENT_OUTPUT_CONTRACT_VERSION):
    """Optional, audited model correction; all attempts share one max_calls budget."""
    limit = agent.max_calls
    attempts, exchanges = [], []
    try:
        for attempt in range(retries + 1):
            agent.max_calls = limit - sum(row["model_calls"] for row in exchanges)
            row = exchange(agent, recorder, message, episode_id=episode_id, turn_id=turn_id)
            exchanges.append(row)
            if row["termination"] == "completed":
                try:
                    row["decision"], row["output_validation"] = normalize_decision(
                        row["reply"], turn_id, visible | agent.evidence_ids, version=version)
                except (ValueError, TypeError) as exc:
                    row.update(termination="invalid_decision", error=str(exc))
            checks = row.get("output_validation") or {}
            valid = row["termination"] == "completed" and checks.get("strict_compliance") is True \
                and checks.get("citations") in {"valid", "empty"}
            record = {"attempt": attempt + 1, "termination": row["termination"],
                      "strict_compliance": valid, "error": row["error"],
                      "message_range": row["message_range"], "model_calls": row["model_calls"]}
            attempts.append(record)
            if retries:
                recorder.event("decision_validation", episode_id=episode_id, turn_id=turn_id, **record)
            remaining = limit - sum(item["model_calls"] for item in exchanges)
            if (valid or attempt == retries or remaining <= 0
                    or row["termination"] not in {"completed", "invalid_decision"}):
                break
            message = ("Your last answer did not satisfy the required final Decision format. "
                       "Correct the format using only evidence already released; preserve your clinical conclusion. "
                       "Do not invent new findings or citations. Return exactly one JSON object, without prose, "
                       "using the fields shown below. Put task fields such as findings inside answer.\n"
                       + json.dumps({**({"turn_id": turn_id} if version == 2 else {}),
                                     "answer": {"<task field>": "<your answer>"},
                                     "citations": [], "reasoning_summary": "<brief evidence-based summary>"})
                       + "\nUse only these exact citation IDs if relevant: "
                       + json.dumps(sorted(visible | agent.evidence_ids)))
    finally:
        agent.max_calls = limit
    result = dict(exchanges[-1])
    result["message_range"] = [exchanges[0]["message_range"][0], exchanges[-1]["message_range"][1]]
    result["model_calls"] = sum(row["model_calls"] for row in exchanges)
    result["duration_ms"] = sum(row["duration_ms"] for row in exchanges)
    usage = [row["usage"] for row in exchanges if row["usage"] is not None]
    result["usage"] = {key: sum(row.get(key, 0) for row in usage)
                       for key in ("prompt_tokens", "completion_tokens", "total_tokens")} if usage else None
    result["tool_failures"] = sum(row["tool_failures"] for row in exchanges)
    if retries:
        result["decision_attempts"] = attempts
    return result


def execute(dataset_dir, model, *, mode="run", episode_ids=None, split=None, runs_root=Path("runs"),
            instruction_file=None, tools_path=None, max_calls=8, input_fn=None, remote_tools=None,
            concurrency=1, max_run_seconds=None, recovery=None, resume_runs=(), _dataset=None,
            output_contract_version=CURRENT_OUTPUT_CONTRACT_VERSION,
            decision_prompt: str | None = None, research_config=None, research_display=None,
            retrieval_config=None, retrieval_mode=None, decision_retries=0) -> Path:
    if type(decision_retries) is not int or not 0 <= decision_retries <= 2:
        raise ValueError("decision_retries must be an integer from 0 to 2")
    if mode != "run" and decision_retries:
        raise ValueError("decision retries are only available for run")
    retrieval = load_retrieval_config(retrieval_config)
    retrieval_settings = retrieval_policy(retrieval_mode, retrieval)
    if (retrieval is not None or retrieval_mode in {"tool", "prefetch"}) and tools_path is None:
        raise ValueError("--retrieval-config requires --tools with an image_search tool")
    if (retrieval_settings is not None or decision_retries) and (
            concurrency != 1 or max_run_seconds is not None or recovery is not None or resume_runs):
        raise ValueError("retrieval settings and decision retries require serial execution without recovery or run budget")
    if decision_retries and research_config is not None:
        raise ValueError("decision retries cannot be combined with delegated research")
    if research_display is not None and (mode != 'chat' or research_config is None or
                                         research_display not in {'basic', 'verbose', 'off'}):
        raise ValueError('research_display requires chat with research_config and basic, verbose, or off')
    research_options = None
    research_progress = None
    if research_config is not None:
        from .research.config import ResearchConfig, validate_mode
        validate_mode(mode=mode, concurrency=concurrency, recovery=recovery, resume_runs=resume_runs,
                      max_run_seconds=max_run_seconds, output_contract_version=output_contract_version,
                      decision_prompt=decision_prompt)
        research_options = ResearchConfig.load(research_config)
        from .research.session import EpisodeResearch
        from .research.budget import DeadlineModel
        from .research.runtime import preflight
        preflight(research_options)
        if mode == 'chat':
            from .research.display import ProgressReporter, ResearchDisplay
            research_progress = ProgressReporter(ResearchDisplay(research_display or 'basic'),
                                                  secrets=[getattr(model, '_key', None)])
    if decision_prompt is not None and (output_contract_version != 2 or concurrency != 1 or recovery is not None):
        raise ValueError("custom decision prompt requires serial legacy output contract v2")
    request_interval_seconds = 0
    if recovery is not None and concurrency != 1:
        from .recovery_run import RecoveryPolicy
        policy = recovery if isinstance(recovery, RecoveryPolicy) else RecoveryPolicy.model_validate(recovery)
        if not policy.pacing_only or resume_runs:
            raise ValueError('concurrent pacing requires no retries or resume')
        request_interval_seconds = policy.request_interval_seconds
        recovery = None
    if recovery is not None:
        if mode != 'run' or concurrency != 1:
            raise ValueError('episode recovery requires run mode and concurrency1')
        from .recovery_run import execute_recovering
        return execute_recovering(dataset_dir, model, policy=recovery, max_run_seconds=max_run_seconds,
            episode_ids=episode_ids, split=split, runs_root=runs_root, instruction_file=instruction_file,
            tools_path=tools_path, max_calls=max_calls, remote_tools=remote_tools, resume_runs=resume_runs,
            output_contract_version=output_contract_version)
    if concurrency != 1 or max_run_seconds is not None:
        if mode != 'run':
            raise ValueError('concurrency and run budget require run mode')
        from .concurrent_run import execute_concurrent
        return execute_concurrent(dataset_dir, model, concurrency=concurrency,
            max_run_seconds=max_run_seconds, episode_ids=episode_ids, split=split,
            runs_root=runs_root, instruction_file=instruction_file, tools_path=tools_path,
            max_calls=max_calls, remote_tools=remote_tools,
            request_interval_seconds=request_interval_seconds,
            output_contract_version=output_contract_version)
    remote_client = None
    if remote_tools is not None:
        if tools_path is not None:
            raise ValueError("choose local or remote tools")
        from .remote_tools.client import ClientConfig, RemoteClient
        remote_client = remote_tools if isinstance(remote_tools, RemoteClient) else RemoteClient(
            ClientConfig.model_validate(json.loads(Path(remote_tools).read_text())))
    remote_event_start = len(remote_client.events) if remote_client else 0
    remote_agent_events = []
    dataset = _dataset if _dataset is not None else load_dataset(resolve_dataset_dir(dataset_dir))
    if _dataset is None:
        validate_visible_files(dataset)
    if episode_ids and split:
        raise ValueError("choose --episode or --split, not both")
    episodes = ([dataset.select(episode_id=e)[0] for e in dict.fromkeys(episode_ids)]
                if episode_ids else dataset.select(split=split))
    if mode == "chat" and (not episode_ids or len(episodes) != 1):
        raise ValueError("chat requires exactly one explicit episode")
    if not episodes:
        raise ValueError("no episodes selected")
    if max_calls < 1:
        raise ValueError("max_calls must be positive")
    system, protocol = run_protocol(dataset, instruction_file, output_contract_version,
                                    decision_prompt=decision_prompt)
    if mode != "run":
        path = Path(instruction_file) if instruction_file else dataset.folder / "instructions.txt"
        system = path.read_text(encoding="utf-8") + "\n\n" + (
            "This is exploratory chat. Respond naturally; JSON decisions are not required. "
            "Use only observations released so far; a follow-up is not a new dataset turn.")
    recorder = Recorder(runs_root, dataset=dataset, episodes=episodes, mode=mode, model=model,
                        max_calls=max_calls, tools_path=tools_path,
                        output_contract_version=output_contract_version, output_protocol=protocol,
                        retrieval=retrieval_settings, decision_retries=decision_retries)
    print(f"records: {recorder.run_dir}", flush=True)
    termination = "completed"
    interrupted = False
    not_executed_reason = 'interrupted'
    research_episodes, parent_agents = [], []
    if research_options:
        if research_options.inherit_parent_model:
            # Freeze the effective parent configuration, not a second registry
            # lookup that could select a stale alias or a different service tier.
            child_registry = recorder.run_dir / 'research-model.json'
            write_json(child_registry, {'models': {model.name: dict(model.config)}})
            research_options = research_options.model_copy(update={
                'model': model.name, 'model_config_path': child_registry.resolve()})
        package = Path(__file__).parent
        source_paths = [*sorted((package / 'research').glob('*.py')),
                        *(package / name for name in ('runner.py', 'agent.py', 'model.py', 'responses_model.py', 'tools.py', 'recorder.py'))]
        recorder.manifest['research'] = {'config': research_options.model_dump(mode='json'),
            'source_sha256': {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in source_paths}, 'version': 1}
        write_json(recorder.run_dir / 'manifest.json', recorder.manifest)

    try:
        for episode in episodes:
            if interrupted:
                for turn in episode.turns:
                    recorder.append("decisions.jsonl", {
                        "episode_id": episode.id, "turn_id": turn.id,
                        "decision": None, "termination": "not_executed", "error": not_executed_reason,
                        "model_calls": 0, "duration_ms": 0, "usage": None})
                continue
            context = (remote_client.session(episode.id, recorder.run_dir / "remote-images")
                       if remote_client else nullcontext(None))
            with context as remote_session, ExitStack() as episode_cleanup:
                if remote_session:
                    recorder.manifest["remote_tools"] = remote_session.info.model_dump()
                diagnostic_tools = (remote_session.tools if remote_session else
                                    load_tools(tools_path, dataset_dir=dataset.folder, episode_id=episode.id,
                                               disabled_tools=frozenset({"image_search"}) if retrieval_mode == "off" else frozenset()))
                diagnostic_tools = configure_retrieval(diagnostic_tools, retrieval)
                search_tools = [tool for tool in diagnostic_tools if tool.name == "image_search"]
                if retrieval_mode in {"tool", "prefetch"} and len(search_tools) != 1:
                    raise ValueError("retrieval mode requires exactly one image_search tool")
                prefetch_tool = search_tools[0] if retrieval_mode == "prefetch" else None
                if prefetch_tool is not None and "image_id" not in prefetch_tool.parameters.get("properties", {}):
                    raise ValueError("prefetch requires an observation-bound image_search tool")
                diagnostic_tools = [tool for tool in diagnostic_tools if tool is not prefetch_tool]
                research = None
                episode_model = model
                if research_options:
                    research = EpisodeResearch(research_options, dataset.folder, episode.id, recorder, mode,
                                               on_progress=research_progress)
                    research_episodes.append(research)
                    episode_cleanup.callback(research.close)
                    diagnostic_tools = research.compose(diagnostic_tools)
                    if research.deadline is not None:
                        episode_model = DeadlineModel(model, research.deadline)
                agent = Agent(episode_model, system=system, tools=diagnostic_tools, max_calls=max_calls,
                              stop_after_tool=research.should_stop if research else None)
                parent_agents.append(agent)
                if remote_client:
                    remote_agent_events.append(agent.tool_events)
                recorder.event("episode_start", episode_id=episode.id,
                               tools=[tool.definition() for tool in agent.tools.values()])
                recorder.history(agent, episode_id=episode.id)
                if mode == "chat":
                    termination = explore(dataset, episode, agent, recorder, input_fn or input, remote_session, research,
                                          prefetch_tool=prefetch_tool, retrieval=retrieval)
                    break
                visible = set()
                stopped = None
                for turn in episode.turns:
                    if stopped:
                        row = {"episode_id": episode.id, "turn_id": turn.id,
                               "decision": None, "termination": "not_executed", "error": stopped,
                               "model_calls": 0, "duration_ms": 0, "usage": None}
                    else:
                        visible.update(e.id for e in turn.evidence)
                        if research:
                            research.provider.release(turn)
                        if remote_session:
                            remote_session.release(turn, dataset.folder)
                        message = render(turn, dataset.folder)
                        retrieval_stats = None
                        if prefetch_tool is not None:
                            references, retrieval_stats = prefetch_references(
                                prefetch_tool, turn, agent, recorder, episode_id=episode.id, fixed=retrieval)
                            message.extend(references)
                        anchor = (f"Final Decision turn_id: {turn.id}. " if output_contract_version == 2 else "")
                        message.append(anchor + "Currently citeable evidence IDs: "
                                       + json.dumps(sorted(visible | agent.evidence_ids)))
                        recorder.event("evidence_release", episode_id=episode.id, turn_id=turn.id,
                                       source="observation", evidence_ids=[e.id for e in turn.evidence])
                        row = decision_exchange(agent, recorder, message,
                                                episode_id=episode.id, turn_id=turn.id,
                                                visible=visible, retries=decision_retries,
                                                version=output_contract_version)
                        if retrieval_stats is not None:
                            row["retrieval"] = retrieval_stats
                        if research and research.annotate_stop(row):
                            interrupted = True
                            not_executed_reason = research.stop_reason
                        if row["termination"] not in {"completed", "invalid_decision"}:
                            stopped = row["termination"]
                            if research and getattr(episode_model, 'failed', False):
                                interrupted = True
                                not_executed_reason = 'ambiguous_parent_request_timeout'
                        if row["termination"] != "completed":
                            termination = "completed_with_errors"
                    row["tool_status"] = ("not_run" if row["termination"] == "not_executed"
                                          else "error" if row.get("tool_failures") else "ok")
                    if remote_client and row.get("tool_failures"):
                        termination = "completed_with_errors"
                    if research and research.session and research.session.sealed:
                        rid = research.session.sealed['evidence_id']
                        recorder.event('research_citation', episode_id=episode.id, turn_id=turn.id,
                                       evidence_id=rid, cited=rid in (row.get('decision') or {}).get('citations', []),
                                       adoption='not_inferred')
                    recorder.append("decisions.jsonl", {k: v for k, v in row.items() if k != "reply"})
                if stopped == "interrupted":
                    termination = "interrupted"
                    interrupted = True
    except KeyboardInterrupt:
        termination = "interrupted"
    except Exception as exc:
        termination = "error"
        recorder.event("error", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if remote_client:
            remote_events = remote_client.events[remote_event_start:]
            for event in remote_events:
                recorder.event(**event)
            failed = (any(e.get("status") in {"error", "partial"} for e in remote_events)
                      or any(e['status'] != 'ok' for events in remote_agent_events for e in events))
            recorder.manifest["tool_status"] = "error" if failed else "ok"
            if failed and termination in {"completed", "quit", "eof"}:
                termination = "completed_with_errors"
        if research_options:
            def totals(agents):
                calls = [c for agent in agents for c in agent.calls]
                usage = [c['usage'] for c in calls if isinstance(c.get('usage'), dict)]
                return {'calls': len(calls), 'model_duration_ms': sum(c['duration_ms'] for c in calls),
                        'usage': {k: sum(u.get(k, 0) or 0 for u in usage)
                                  for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')},
                        'usage_complete': all(c.get('usage') is not None for c in calls)}
            children = [r.session.child for r in research_episodes if r.session and r.session.child]
            recorder.manifest['research']['accounting'] = {
                'parent': totals(parent_agents), 'child': totals(children),
                'combined': totals([*parent_agents, *children]),
                'attempted': sum(r.attempted for r in research_episodes),
                'sealed': sum(bool(r.session and r.session.sealed) for r in research_episodes),
                'ambiguous_diagnostic_calls': sum(r.stop_reason == 'ambiguous_tool_timeout' for r in research_episodes),
                'diagnostic_usage_status': 'unknown' if any(r.stop_reason == 'ambiguous_tool_timeout'
                                                          for r in research_episodes) else 'not_reported'}
        recorder.finish(termination)
    return recorder.run_dir


def explore(dataset, episode, agent, recorder, input_fn, remote_session=None, research=None,
            *, prefetch_tool=None, retrieval=None):
    def show_activity(kind, value):
        if kind == "model_start":
            print("\n[model] waiting for response...", flush=True)
        elif kind == "tool_call":
            print(f"\n[tool call] {value.get('name', '?')} {value.get('arguments', '{}')}", flush=True)
        elif kind == "tool_result":
            print(f"[tool result] {value}", flush=True)

    agent.on_event = show_activity
    index = 0
    source = "dataset"
    message = render(episode.turns[index], dataset.folder)
    while True:
        turn = episode.turns[index]
        if source == "dataset" and prefetch_tool is not None:
            references, _ = prefetch_references(
                prefetch_tool, turn, agent, recorder, episode_id=episode.id, fixed=retrieval)
            message.extend(references)
        if source == "dataset":
            if research:
                research.provider.release(turn)
            if remote_session:
                remote_session.release(turn, dataset.folder)
            recorder.event("evidence_release", episode_id=episode.id, turn_id=turn.id,
                           source="observation", evidence_ids=[e.id for e in turn.evidence])
            print(f"\n[dataset] Observation {index + 1}/{len(episode.turns)}: {turn.id}")
            for part in message:
                print(part if isinstance(part, str) else f"[image] {part['path']}")
        row = exchange(agent, recorder, message, episode_id=episode.id, turn_id=turn.id)
        if research:
            research.annotate_stop(row)
        if row["termination"] != "completed":
            print(f"Stopped: {row['termination']}: {row['error']}")
            return row["termination"]
        print(f"\n[assistant]\n{row['reply']}")
        while True:
            try:
                text = input_fn("\n[human] (/next, /quit) > ").strip()
            except EOFError:
                return "eof"
            if text == "/quit":
                return "quit"
            if text == "/next":
                if index + 1 == len(episode.turns):
                    print("没有后续材料；仍可继续追问。")
                    continue
                index += 1
                message, source = render(episode.turns[index], dataset.folder), "dataset"
                break
            if text:
                message, source = text, "human"
                break
