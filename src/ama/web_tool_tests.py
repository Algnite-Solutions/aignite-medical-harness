"""Persisted, sequential end-to-end test jobs using the same web Agent sessions."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import re
import threading
import time
from uuid import uuid4

from .recorder import write_json
from .tool_test_checks import CASES, SYSTEM, evaluate, make_prompt, validate_arguments
from .domain_expert_tools import is_domain_expert


def now():
    return datetime.now(timezone.utc).isoformat()


class ToolTests:
    def __init__(self, app):
        self.app = app
        self.root = app.runs_root / "tool-tests"
        self.root.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.active = None

    def recover_interrupted(self):
        # A restarted process cannot resume an in-flight model request safely.
        # Run only after the HTTP port is bound: a failed duplicate launch must
        # not mark the still-running server's reports interrupted.
        for path in self.root.glob("*/report.json"):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
                if report.get("status") == "running":
                    report.update(status="interrupted", finished_at=now())
                    for case in report["cases"]:
                        if case["status"] in {"pending", "running"}:
                            case.update(status="failed", error="服务重启，测试中断；请重新运行。")
                            case["checks"] = [{"name": "运行完成", "passed": False, "detail": case["error"]}]
                    write_json(path, report)
            except (OSError, ValueError, KeyError, TypeError):
                continue

    def config(self):
        return {"cases": self.available_cases(), "models": self.app.get_config()["models"],
                "defaults": {"model": next(iter(self.app.models))},
                "example_available": (self.app.config_path.parent /
                    "datasets/rocov2_demo/artifacts/ROCOv2_2023_test_000001.jpg").is_file()}

    def available_cases(self):
        enabled = {tool["name"] for tool in self.app.get_config()["tools"]}
        return copy.deepcopy([case for case in CASES if case["tool"] in enabled])

    def _path(self, run_id):
        from .web import WebError

        if not isinstance(run_id, str) or not re.fullmatch(r"\d{8}T\d{6}-[a-f0-9]{8}", run_id):
            raise WebError("测试记录不存在", 404)
        path = self.root / run_id / "report.json"
        if not path.is_file():
            raise WebError("测试记录不存在", 404)
        return path

    def get(self, run_id):
        with self.lock:
            return json.loads(self._path(run_id).read_text(encoding="utf-8"))

    def list_runs(self):
        rows = []
        with self.lock:
            for path in sorted(self.root.glob("*/report.json"), reverse=True)[:100]:
                try:
                    report = json.loads(path.read_text(encoding="utf-8"))
                    rows.append({key: report[key] for key in ("id", "status", "created_at", "model", "passed", "total")})
                except (OSError, ValueError, KeyError):
                    continue
        return {"runs": rows}

    def start(self, payload):
        from .web import WebError

        if not isinstance(payload, dict):
            raise WebError("请求必须是 JSON 对象")
        model = payload.get("model", next(iter(self.app.models)))
        if not isinstance(model, str) or model not in self.app.models:
            raise WebError("未知模型")
        cases = payload.get("cases")
        available = self.available_cases()
        if not isinstance(cases, list) or not 1 <= len(cases) <= len(available):
            raise WebError(f"请选择 1 到 {len(available)} 个已启用工具测试")
        prepared, seen = [], set()
        for case in cases:
            if not isinstance(case, dict):
                raise WebError("测试用例必须是 JSON 对象")
            tool, arguments = case.get("tool"), case.get("arguments")
            if not isinstance(tool, str) or tool not in {row["tool"] for row in available}:
                raise WebError("未知或已禁用的测试工具")
            if tool in seen:
                raise WebError("同一批次中每个工具只能出现一次")
            seen.add(tool)
            if len(json.dumps(arguments, ensure_ascii=False)) > 20000:
                raise WebError("工具参数过长")
            validate_arguments(tool, arguments)
            pictures = self.app.prepare_images(case)
            if tool == "analyze_images" or is_domain_expert(tool):
                if not is_domain_expert(tool) and "qwen35-b" not in self.app.models:
                    raise WebError("图像工具需要配置 qwen35-b")
                if len(pictures) != 1:
                    raise WebError("图像工具测试需要上传一张图片或选择 ROCO 示例")
                if arguments.get("image_ids") != ["image-1"]:
                    raise WebError("本次上传图片的证据 ID 为 image-1，请使用 image_ids: [\"image-1\"]")
            elif pictures:
                raise WebError("仅图像工具测试支持图片")
            prepared.append((tool, copy.deepcopy(arguments), pictures))
        with self.lock:
            if self.active is not None:
                raise WebError("已有一批工具测试正在运行，请等待完成", 409)
            run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
            folder = self.root / run_id
            folder.mkdir()
            report = {"id": run_id, "schema_version": 1, "status": "running", "created_at": now(),
                      "model": model, "run_dir": str(folder), "passed": 0, "total": len(prepared),
                      "scope": "真实 Agent→工具→Agent 功能与证据引用验证，不评估医学结论正确性。",
                      "cases": [{"tool": tool, "arguments": args, "status": "pending", "session_id": None,
                                 "checks": [], "prompt": make_prompt(tool, args)} for tool, args, _ in prepared]}
            write_json(folder / "report.json", report)
            self.active = run_id
            threading.Thread(target=self._run, args=(report, prepared), daemon=True,
                             name=f"ama-tool-tests-{run_id}").start()
            return copy.deepcopy(report)

    def _save(self, report):
        write_json(self.root / report["id"] / "report.json", report)

    def _run(self, report, prepared):
        try:
            for index, (tool, arguments, pictures) in enumerate(prepared):
                started = time.monotonic()
                case = report["cases"][index]
                with self.lock:
                    case.update(status="running", started_at=now())
                    self._save(report)
                try:
                    snapshot = self.app.create_session({"model": report["model"], "tools": [tool],
                        "system": SYSTEM, "thinking": True, "temperature": 1.0, "max_calls": 4})
                    session = self.app.sessions[snapshot["id"]]
                    with session.lock:
                        session.recorder.manifest["tool_test_run"] = report["id"]
                        session.title = f"工具测试 · {tool}"
                        session._save_manifest()
                    with self.lock:
                        case.update(session_id=session.id, session_dir=str(session.recorder.run_dir))
                        self._save(report)
                    session.submit(case["prompt"], pictures)
                    session.completed.wait()
                    exported = self.app.export_session(session.id)
                    checks = evaluate(tool, arguments, exported)
                    end = next((e for e in reversed(exported["trace"]) if e["kind"] == "turn_end"), {})
                    with self.lock:
                        case.update(checks=checks, final=end.get("answer", ""),
                                    status="passed" if checks and all(c["passed"] for c in checks) else "failed")
                        if end.get("error"):
                            case["error"] = end["error"]
                except Exception as exc:
                    with self.lock:
                        case.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                                    checks=[{"name": "运行完成", "passed": False,
                                             "detail": f"{type(exc).__name__}: {exc}"}])
                finally:
                    with self.lock:
                        case.update(finished_at=now(), duration_seconds=round(time.monotonic() - started, 3))
                        report["passed"] = sum(row["status"] == "passed" for row in report["cases"])
                        self._save(report)
        finally:
            with self.lock:
                for case in report["cases"]:
                    if case["status"] in {"pending", "running"}:
                        case.update(status="failed", error="批次意外中断，请检查服务日志。")
                report.update(status="passed" if report["passed"] == report["total"] else "failed", finished_at=now())
                try:
                    self._save(report)
                finally:
                    self.active = None

    def export(self, run_id):
        report = self.get(run_id)
        sessions = {}
        for case in report["cases"]:
            if case.get("session_id"):
                sessions[case["session_id"]] = self.app.export_session(case["session_id"])
        return {"report": report, "sessions": sessions}
