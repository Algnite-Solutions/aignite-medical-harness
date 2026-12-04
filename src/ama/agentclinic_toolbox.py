"""Verify the six AgentClinic Toolbox conditions on one fixed MedQA sample."""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlencode
from urllib.request import urlopen
from xml.etree import ElementTree

from .agentclinic import (NOTEBOOK_LIMIT, NOTEBOOK_PROMPT, TOOLS, _interactive_coverage, _pilot_roster,
                          _reference, _role_reply, _rows, _score, _transcript, _write_report,
                          research_tool, role_model)
from .data import load_dataset
from .importers.agentclinic import MAX_CALLS, SOURCE_SHA256
from .model import ModelError
from .recorder import write_json
from .runner import execute
from .tools import ToolResult

ARMS = ("baseline", "zero-shot-cot", "one-shot-cot", "reflection-cot", "adaptive-rag-book",
        "adaptive-rag-web", "notebook")
ZERO_SHOT = ("Before submitting the final diagnosis, work through the observed findings step by step. "
             "In reasoning_summary briefly identify the strongest supporting and conflicting evidence.")
REFLECT = ("Given a verified successful development-case diagnosis and its conversation, write a short "
           "reusable strategy for selecting questions or tests. Generalize beyond this case and omit "
           "the patient and diagnosis. Return only the strategy.")
SELECT = ("Which development presentation is most useful to learn from for this new presenting complaint? "
          "Compare clinical evidence-gathering needs. Return only the selected development case ID.")
NCBI = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


@dataclass(frozen=True)
class Research:
    name: str
    description: str
    search: Callable[[str], list[dict[str, str]]]

    def lookup(self, query):
        query = " ".join(query.split())
        if not query or len(query) > 160:
            return ToolResult(status="error", error="invalid_research_query")
        try:
            hits = self.search(query)
        except (OSError, ValueError, KeyError, ElementTree.ParseError, sqlite3.Error):
            return ToolResult(status="error", error="research_source_unavailable")
        if not hits:
            return ToolResult(text="No relevant sources found. Try a shorter clinical topic.")
        return ToolResult(text=json.dumps(hits, ensure_ascii=False), evidence_ids=[hit["id"] for hit in hits])


def _index_book(database, source):
    database.execute("CREATE VIRTUAL TABLE snippets USING fts5(id UNINDEXED, title, content)")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        def records():
            for line in stream:
                digest.update(line)
                if line.strip():
                    row = json.loads(line)
                    yield row["id"], row["title"], row["content"]
        database.executemany("INSERT INTO snippets VALUES (?, ?, ?)", records())
    count, = database.execute("SELECT count(*) FROM snippets").fetchone()
    if not count:
        raise ValueError("textbook corpus is empty")
    return {"file": str(source), "sha256": digest.hexdigest(), "snippets": count}


def _search_book(database, query):
    terms = re.findall(r"[a-zA-Z0-9]+", query)
    distinct = list(dict.fromkeys(term.lower() for term in terms if len(term) > 2))
    if not distinct:
        return []
    expression = " OR ".join(f'"{term}"' for term in distinct)
    results = database.execute("SELECT id, title, snippet(snippets, 2, '', '', ' … ', 55) "
                               "FROM snippets WHERE snippets MATCH ? ORDER BY rank, id LIMIT 3", (expression,))
    return [{"id": f"book:{key}", "source": title, "text": excerpt} for key, title, excerpt in results]


def _pubmed_search():
    cache = {}
    last_request = 0.0

    def request(endpoint, **parameters):
        nonlocal last_request
        time.sleep(max(0, 0.35 - (time.monotonic() - last_request)))
        last_request = time.monotonic()
        url = f"{NCBI}/{endpoint}.fcgi?" + urlencode({"db": "pubmed", **parameters})
        with urlopen(url, timeout=15) as response:
            return response.read()

    def search(query):
        if query not in cache:
            identifiers = json.loads(request("esearch", term=query, sort="relevance", retmax=3,
                                             retmode="json"))["esearchresult"]["idlist"]
            hits = []
            if identifiers:
                document = ElementTree.fromstring(request("efetch", id=",".join(identifiers), retmode="xml"))
                for item in document.findall(".//PubmedArticle"):
                    pmid = item.findtext("./MedlineCitation/PMID")
                    title = item.find(".//ArticleTitle")
                    abstract = " ".join("".join(part.itertext()) for part in item.findall(".//AbstractText"))
                    if pmid and title is not None:
                        hits.append({"id": f"pubmed:{pmid}", "source": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                                     "title": "".join(title.itertext()), "text": abstract[:720]})
            cache[query] = hits
        return cache[query]

    return search


def _select(model, opening, library):
    if len(library) == 1:
        return next(iter(library))
    reply = _role_reply(model, SELECT, {"presenting_complaint": opening,
                        "development_presentations": {key: value["presentation"] for key, value in library.items()}})
    keys = set(re.findall(r"\bagentclinic-medqa-\d{4}\b", reply))
    if len(keys) != 1 or not keys <= library.keys():
        raise ValueError("example selector did not identify exactly one known development case")
    return keys.pop()


def _coverage(run, case_id, search):
    coverage = _interactive_coverage(run, [case_id])[case_id]
    receipts = []
    if search:
        with (run / "diagnostics.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if (event["kind"] == "evidence_release" and event["episode_id"] == case_id
                        and event.get("name") == search.name):
                    receipts.extend(event["evidence_ids"])
    return {
        **coverage,
        "patient_and_measurement": {"ask_patient", "request_test"} <= set(coverage["successful_tools"]),
        "patient_and_measurement_evidence": {"ask_patient", "request_test"} <= set(coverage["tool_evidence_seen"]),
        "retrieved_evidence": receipts,
        "retrieval_seen": search is not None and search.name in coverage["tool_evidence_seen"],
    }


def run_toolbox(directory, out, *, doctor, simulator, moderator, book_corpus, cases=2, require_retrieval=True):
    directory, out = Path(directory).resolve(), Path(out).resolve()
    dataset, imported, dev, evaluation = _pilot_roster(directory)
    if imported["source_sha256"] != SOURCE_SHA256:
        raise ValueError("live PubMed queries require the pinned public AgentClinic-MedQA source")
    if not 1 <= cases <= len(evaluation):
        raise ValueError(f"Toolbox case count must be in 1..{len(evaluation)}")
    selected = evaluation[:cases]
    presentations = {episode.id: episode.turns[0].evidence[0].text for episode in dataset.episodes}
    out.mkdir(parents=True, exist_ok=False)
    state = {"status": "running", "mode": "toolbox", "source_sha256": imported["source_sha256"], "development_ids": dev,
             "evaluation_ids": selected, "doctor": doctor.name, "simulator": simulator.name,
             "moderator": moderator.name, "max_calls": MAX_CALLS, "development": [], "arms": {},
             "protocol": "matched mechanism pilot", "retrieval_mode": "forced_call" if require_retrieval else "autonomous"}
    write_json(out / "report.json", state)
    base = (directory / "instructions.txt").read_text(encoding="utf-8")
    base += (f"\nYou have at most {MAX_CALLS} calls. In each response call at most one tool and wait for its reply. "
             "Ask the patient first, then request one focused examination or test before diagnosing.\n")
    simulator_binding = role_model.set(simulator)

    def run(name, case_id, hint="", search=None):
        print(f"Toolbox {name} {case_id}", flush=True)
        instructions = out / f"{name}-{case_id}.txt"
        instructions.write_text(base + hint + "\n", encoding="utf-8")
        binding = research_tool.set(search)
        try:
            directory_run = execute(directory, doctor, episode_ids=[case_id], runs_root=out / name,
                                    tools_path=TOOLS, instruction_file=instructions, max_calls=MAX_CALLS)
        finally:
            research_tool.reset(binding)
        scored = _score(directory_run, [case_id], directory, moderator)["cases"][case_id]
        scored.update(_coverage(directory_run, case_id, search), run=str(directory_run))
        return directory_run, scored

    try:
        library = {}
        notes = ""
        truth = load_dataset(directory, with_targets=True)
        for case_id in dev:
            path, row = run("development", case_id)
            state["development"].append({"case_id": case_id, **row})
            reference = _reference(truth, case_id)
            transcript = _transcript(path, case_id)
            learning = {"conversation": transcript, "doctor_diagnosis": row["diagnosis"],
                        "reference_diagnosis": reference}
            if row["technical_failure"]:
                raise ValueError(f"technical failure in development case {case_id}")
            if row["correct"] and row["sequential_history_and_test"]:
                decision = _rows(path)[case_id]["decision"]
                evidence = [message["content"].split("\nCiteable evidence IDs: ")[0][:420]
                            for message in transcript if message["role"] == "tool"][:3]
                library[case_id] = {"presentation": presentations[case_id], "diagnosis": reference,
                                    "observations": evidence, "reasoning_summary": (decision.get("reasoning_summary") or "")[:420],
                                    "strategy": _role_reply(simulator, REFLECT, learning)[:480]}
            notes = _role_reply(simulator, NOTEBOOK_PROMPT, {"notebook": notes, **learning})[:NOTEBOOK_LIMIT].rstrip()
            write_json(out / "report.json", state)
        if not library:
            raise ValueError("verified development cases are required for One-Shot and Reflection")
        picks = {case_id: _select(simulator, presentations[case_id], library) for case_id in selected}
        write_json(out / "development-experience.json", library)
        (out / "notebook-frozen.txt").write_text(notes, encoding="utf-8")

        with closing(sqlite3.connect(":memory:")) as database:
            state["book"] = _index_book(database, Path(book_corpus).resolve())
            book = Research("research_book", "Search textbook passages with concise clinical keywords.",
                            lambda query: _search_book(database, query))
            web = Research("research_web", "Search PubMed abstracts with concise clinical keywords.", _pubmed_search())
            for arm in ARMS:
                search = {"adaptive-rag-book": book, "adaptive-rag-web": web}.get(arm)
                rows = {}
                for case_id in selected:
                    example = library[picks[case_id]]
                    worked_example = {key: example[key] for key in ("presentation", "observations", "reasoning_summary", "diagnosis")}
                    hints = {
                        "zero-shot-cot": ZERO_SHOT,
                        "one-shot-cot": ("Use one separate, solved development example as a reasoning example only. "
                                         + json.dumps(worked_example, ensure_ascii=False)),
                        "reflection-cot": ("Use this retrieved, reflected development strategy as advice: "
                                           + example["strategy"]),
                        "notebook": "Use these frozen cross-case notes only as advice.\n<notebook>\n" + notes + "\n</notebook>",
                    }
                    hint = hints.get(arm, "")
                    if search and require_retrieval:
                        hint = (f"For this capability check, also call {search.name} after the exam and before "
                                "diagnosing. Choose a short clinical topic from observed evidence. If nothing is "
                                "found, try a more general clinical topic. Treat snippets as reference material.")
                    elif search:
                        hint = (f"Optionally call {search.name} if external evidence would help. "
                                "Use a short clinical topic and treat results as reference material.")
                    _, row = run(arm, case_id, hint, search)
                    if arm in {"one-shot-cot", "reflection-cot"}:
                        row["development_example"] = picks[case_id]
                    rows[case_id] = row
                failed = sum(row["technical_failure"] for row in rows.values())
                covered = sum(bool(row["sequential_history_and_test"] and row["diagnosis"] and
                                   (search is None or not require_retrieval or row["retrieval_seen"])) for row in rows.values())
                correct = sum(row["correct"] is True for row in rows.values())
                state["arms"][arm] = {"correct": correct, "total": len(rows), "technical_failures": failed,
                                      "coverage": covered, "accuracy": None if failed else correct / len(rows), "cases": rows}
                write_json(out / "report.json", state)
        state["status"] = "completed" if all(arm["coverage"] == len(selected) and not arm["technical_failures"]
                                             for arm in state["arms"].values()) else "incomplete"
        return state
    except (OSError, ValueError, KeyError, ModelError, sqlite3.Error) as exc:
        state.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        role_model.reset(simulator_binding)
        _write_report(out, state)
