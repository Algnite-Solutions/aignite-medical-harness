"""Trusted registration for evidence read or produced by research tools."""

import json
from pathlib import Path
import re

from .sources import canonical, json_value, material, pointer_get, stable_id
from ..research.files import RESPONSE_LIMIT, SOURCE_LIMIT, read_bytes
from ..tools import ToolResult


class ResearchSources:
    def __init__(self, session):
        self.session = session
        self.trace = session.evidence
        self.store = self.trace.store

    def _input(self, path):
        if not isinstance(path, str) or not path.startswith("/input/"):
            raise ValueError("input path must be a staged /input file")
        name = path.removeprefix("/input/")
        identity = self.session.bundle["files"].get(name)
        if not identity:
            raise ValueError("input is outside the staged manifest")
        staged = self.session.root / "input" / name
        self.store.put_file(staged, identity)
        entry = {"path": path, "sha256": identity}
        if name.startswith("cohort/"):
            for item in self.session.config.inputs:
                if name == "cohort/" + item.name and item.origins:
                    self.store.put_file(item.origins.path, item.origins.sha256)
                    entry["origins_sha256"] = item.origins.sha256
                    break
        if path == "/input/context.json":
            context = json.loads(self.store.get(identity))
            entry["released_sources"] = self.session.parent_evidence.context_sources(context)
        return entry

    def read_fields(self, path, fields):
        if not isinstance(fields, list) or not 1 <= len(fields) <= 16:
            raise ValueError("request between one and sixteen fields")
        entry = self._input(path)
        row_format = path.endswith(".jsonl")
        selectors = []
        for field in fields:
            if (not isinstance(field, dict) or set(field) - {"row", "pointer"}
                    or not isinstance(field.get("pointer"), str) or not field["pointer"].startswith("/")
                    or (row_format and (type(field.get("row")) is not int or field["row"] < 1))
                    or (not row_format and "row" in field)):
                raise ValueError("use a JSON Pointer and a one-based row only for JSONL")
            selectors.append({"kind": "jsonl" if row_format else "json", **field})
        raw = self.store.get(entry["sha256"])
        rows = raw.splitlines() if row_format else None
        sources, values = {}, []
        try:
            for selector in selectors:
                pointer = selector["pointer"]
                row = selector.get("row")
                field = json_value(rows[row - 1] if rows is not None else raw, pointer)
                if isinstance(field, (dict, list)):
                    raise ValueError("a structured read must select a scalar field")
                source = {**entry, "material_id": f"input:{entry['sha256']}",
                          "media": "application/x-ndjson" if row_format else "application/json",
                          "selector": selector, "access": "structured_read"}
                eid = stable_id(source)
                sources[eid] = source
                values.append({"evidence_id": eid, "value": field, "selector": selector})
            response = canonical({"fields": values})
            if len(response) > RESPONSE_LIMIT // 4:
                raise ValueError("structured read output is too large")
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("structured field does not exist") from exc
        self.trace.event("structured_read", input=entry, selectors=selectors)
        self.session.verified_read = True
        return ToolResult(response.decode(), evidence_ids=list(sources), evidence_sources=sources)

    def execute(self, command=None, program=None, inputs=None, pointers=None):
        if command is not None:
            if any(item is not None for item in (program, inputs, pointers)):
                raise ValueError("use command or program, not both")
            return self.session.execute(command)
        if not isinstance(program, str) or not isinstance(inputs, list) or not isinstance(pointers, list):
            raise ValueError("tracked execution requires program, inputs and pointers")
        if len(inputs) > 32 or len(pointers) > 32 or not pointers or any(not isinstance(p, str) for p in pointers):
            raise ValueError("invalid tracked input or selector list")
        declared = [self._input(name) for name in inputs]
        name = program.removeprefix("/work/")
        script, _ = read_bytes(self.session.runtime.work, name, source_limit=RESPONSE_LIMIT, limit=RESPONSE_LIMIT)
        code_sha256 = self.store.put(script)
        is_r = Path(name).suffix.lower() == ".r"
        mode = "tracked_r" if is_r else "tracked_python"
        execute = self.session.runtime.execute_r if is_r else self.session.runtime.execute_python
        execution_id = self.trace.event("execution_started", mode=mode, program=program,
                                        code_sha256=code_sha256, inputs=declared,
                                        untracked_dependencies="unknown")
        try:
            result = execute(script, inputs)
        except BaseException as exc:
            self.trace.event("execution_finished", execution_id=execution_id, status="unknown",
                             reason=type(exc).__name__)
            raise
        output = result.pop("stdout")
        stderr = result.pop("stderr")
        base = {"execution_id": execution_id, "code_sha256": code_sha256, "inputs": declared,
                "stdout_sha256": self.store.put(output), "stderr_sha256": self.store.put(stderr), **result,
                "untracked_dependencies": "unknown"}
        status = "failed" if result["exit_code"] else "ok"
        self.trace.event("execution_finished", status=status, **base)
        if result["exit_code"]:
            return ToolResult(json.dumps({"exit_code": result["exit_code"], "execution_id": execution_id}),
                              status="error", error="tracked_process_failed")
        try:
            value = json.loads(output)
            canonical(value)
            fields = {pointer: pointer_get(value, pointer) for pointer in dict.fromkeys(pointers)}
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError("tracked stdout must contain JSON and all requested fields") from exc
        sources = {}
        items = []
        for pointer, field in fields.items():
            source = material(self.store, output, identity=f"{self.trace.log.run_id}:{execution_id}",
                              selector={"kind": "json", "pointer": pointer}, media="application/json",
                              derivation=base)
            eid = stable_id(source)
            sources[eid] = source
            items.append({"evidence_id": eid, "pointer": pointer, "value": field})
        self.session.successful_commands += 1
        return ToolResult(json.dumps({"execution_id": execution_id, "fields": items}, ensure_ascii=False),
                          evidence_ids=list(sources), evidence_sources=sources)

    def read_pdf(self, path, page, start=0):
        if type(page) is not int or page < 1 or type(start) is not int or start < 0:
            raise ValueError("invalid page or sentence index")
        entry = self._input(path)
        if (self.session.root / "input" / path.removeprefix("/input/")).stat().st_size > SOURCE_LIMIT:
            raise ValueError("PDF exceeds the research file limit")
        helper = Path(__file__).with_name("pdf_input.py").read_bytes()
        result = self.session.runtime.execute_python(helper, [path, str(page)])
        if result["exit_code"]:
            return ToolResult("PDF page could not be parsed.", status="error", error="pdf_parse_failed")
        page_data = json.loads(result["stdout"])
        body = page_data["text"].replace("\r\n", "\n").replace("\r", "\n").strip()
        if not body:
            return ToolResult("No text layer found on this page.", status="error", error="pdf_mapping_unavailable")
        spans = _sentences(body)
        sources, items = {}, []
        for left, right in spans[start:start + 8]:
            quote = body[left:right]
            selector = {"kind": "pdf_text", "page": page, "start": left, "end": right,
                        "quote": quote, "prefix": body[max(0, left - 64):left], "suffix": body[right:right + 64],
                        "parser": page_data["parser"], "normalization": 1}
            source = material(self.store, body.encode(), identity=f"pdf:{entry['sha256']}",
                              selector=selector, pdf_sha256=entry["sha256"], path=path)
            eid = stable_id(source)
            sources[eid] = source
            items.append({"evidence_id": eid, "quote": quote,
                          "prefix": selector["prefix"], "suffix": selector["suffix"]})
        if not items:
            raise ValueError("sentence index outside the page")
        next_start = start + len(items)
        self.session.verified_read = True
        return ToolResult(json.dumps({"page": page, "sentences": items,
                                      "next_start": next_start if next_start < len(spans) else None},
                                     ensure_ascii=False),
                          evidence_ids=list(sources), evidence_sources=sources)


def _sentences(text):
    start = 0
    result = []
    for end in [*(item.end() for item in re.finditer(r"[.!?]+(?=\s|$)|[。！？]+", text)), len(text)]:
        span = text[start:end]
        if span.strip():
            result.append((start + len(span) - len(span.lstrip()), start + len(span.rstrip())))
        start = end
    return result
