"""Local MedAgentBench laboratory: real FHIR reads, upstream simulated writes.

The pinned upstream task prompt and grading rules are loaded without importing
AgentBench's server stack. Each run owns its history; gold is never sent to Qwen.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode, quote
import urllib.request
import urllib.error
import uuid
import zipfile


TYPES = ["查找患者 MRN", "计算年龄", "记录血压", "24 小时血镁", "条件补镁", "24 小时平均血糖",
         "最近血糖", "骨科转诊", "补钾与复查", "HbA1c 与复查"]
READS = {"Patient", "Condition", "Observation", "MedicationRequest", "Procedure", "metadata"}
WRITES = {"Observation", "MedicationRequest", "ServiceRequest"}
TERMINAL = {"completed", "cancelled", "failed", "interrupted"}
POST_REPLY = "POST request accepted and executed successfully. Please call FINISH if you have got answers for all the questions and finished all the requested tasks"


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class FHIR:
    def __init__(self, base="http://127.0.0.1:8080/fhir/", timeout=30):
        self.base, self.timeout = base.rstrip("/") + "/", timeout
        u = urlsplit(self.base)
        if u.scheme != "http" or u.hostname not in {"127.0.0.1", "localhost"} or u.username or u.password:
            raise ValueError("FHIR 必须是配置好的本机服务")
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *_args, **_kwargs):
                return None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def url(self, value, method="GET"):
        value = value.strip()
        if value.startswith("/") and not value.startswith("//"):
            value = value.lstrip("/")
        if not urlsplit(value).scheme:
            value = self.base + value.removeprefix("fhir/")
        u, b = urlsplit(value), urlsplit(self.base)
        if (u.scheme, u.hostname, u.port) != (b.scheme, b.hostname, b.port) or u.username or u.password or u.fragment:
            raise ValueError("工具只允许访问当前 FHIR 服务")
        # Do not turn the tool panel into an arbitrary local HTTP proxy.
        path = re.sub(r"/+", "/", u.path)
        prefix = b.path
        pairs = [(k, v) for k, v in parse_qsl(u.query, keep_blank_values=True) if k != "_format"]
        paging = (method == "GET" and path.rstrip("/") == prefix.rstrip("/")
                  and any(k == "_getpages" and re.fullmatch(r"[0-9a-fA-F-]{36}", v) for k, v in pairs)
                  and all(k in {"_getpages", "_getpagesoffset", "_count", "_pretty", "_bundletype"} for k, _ in pairs))
        if paging:
            return urlunsplit((u.scheme, u.netloc, path, urlencode(pairs + [("_format", "json")]), ""))
        if not path.startswith(prefix):
            raise ValueError("无效 FHIR 路径")
        suffix = path[len(prefix):]
        if not re.fullmatch(r"[A-Za-z]+(?:/[A-Za-z0-9.\-]+)?", suffix):
            raise ValueError("无效 FHIR 资源路径")
        if suffix.split("/")[0] not in (READS if method == "GET" else WRITES):
            raise ValueError("该资源不在官方工具范围内")
        if method == "GET":
            pairs.append(("_format", "json"))
        return urlunsplit((u.scheme, u.netloc, path, urlencode(pairs), ""))

    def get(self, url):
        url = self.url(url)
        began, attempts = time.monotonic(), []
        for attempt in range(3):
            try:
                with self.opener.open(urllib.request.Request(url, headers={"Accept": "application/fhir+json"}), timeout=self.timeout) as response:
                    raw = response.read(16 * 1024 * 1024 + 1)
                    if len(raw) > 16 * 1024 * 1024:
                        raise ValueError("FHIR response exceeded 16 MiB; narrow the query")
                    body = json.loads(raw)
                    return {"ok": True, "status_code": response.status, "url": url, "data": body,
                            "attempts": attempts + [{"attempt": attempt + 1, "status": response.status}],
                            "elapsed_seconds": round(time.monotonic() - began, 3), "simulated": False}
            except (OSError, ValueError) as exc:
                status = getattr(exc, "code", None)
                retryable = isinstance(exc, OSError) and (status is None or status in {408, 429, 500, 502, 503, 504})
                attempts.append({"attempt": attempt + 1, "error": str(exc), "status": status})
                if not retryable or attempt == 2:
                    return {"ok": False, "error": str(exc), "url": url, "status_code": status,
                            "attempts": attempts, "elapsed_seconds": round(time.monotonic() - began, 3), "simulated": False}
                time.sleep(.5 * 2 ** attempt)

    def action(self, text):
        if not isinstance(text, str) or len(text) > 100000:
            raise ValueError("动作必须是 100000 字符以内的文本")
        r = text.strip().replace("```tool_code", "").replace("```", "").strip()
        if r.startswith("GET "):
            result = self.get(r[4:].strip())
            result["method"] = "GET"
            result["feedback"] = ("Here is the response from the GET request:\n" + json.dumps(result["data"], ensure_ascii=False) +
                                  ". Please call FINISH if you have got answers for all the questions and finished all the requested tasks") if result["ok"] else "Error in sending the GET request: " + result["error"]
            return result
        if r.startswith("POST "):
            url = self.url(r.splitlines()[0][5:], "POST")
            try:
                body = json.loads("\n".join(r.splitlines()[1:]))
            except ValueError:
                return {"ok": False, "method": "POST", "simulated": True, "error": "Invalid POST JSON", "feedback": "Invalid POST request"}
            return {"ok": True, "method": "POST", "url": url, "payload": body, "simulated": True,
                    "schema_validated": False, "persisted": False, "feedback": POST_REPLY,
                    "note": "Official benchmark simulation: JSON syntax only. No HTTP POST was sent; no patient record changed."}
        if r.startswith("FINISH(") and r.endswith(")"):
            # Upstream forwards the raw FINISH body to the task-specific grader.
            # Write tasks can be graded from POST history even if this is not JSON.
            raw = r[7:-1]
            try:
                answer = json.loads(raw)
            except ValueError:
                answer = None
            return {"ok": True, "method": "FINISH", "answer": answer, "raw_answer": raw,
                    "json_list_valid": isinstance(answer, list)}
        raise ValueError("请输出单个 GET URL、POST URL + JSON 或 FINISH([...])")


class BenchRun:
    def __init__(self, lab, config):
        self.lab, self.config = lab, config
        self.id = datetime.now().strftime("%Y%m%dT%H%M%S-") + uuid.uuid4().hex[:8]
        self.path = lab.root / self.id
        self.path.mkdir(parents=True)
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.busy = False
        self.messages, self.events, self.results = [], [], []
        self.case_index, self.round = 0, 0
        self.status, self.stage = "ready", "等待执行"
        self.created_at = now()
        self.modified = bool(config.get("instruction")) or config["max_rounds"] != 8
        self.initial = None
        for name in ("SOURCE.json", "refsol.py", "funcs_v1.json", "test_data_v2.json", "upstream_executor.py"):
            (self.path / name).write_bytes((lab.source / name).read_bytes())
        self._new_case()
        self.persist()

    def _new_case(self):
        case = self.lab.cases[self.config["case_ids"][self.case_index]]
        self.round = 0
        prompt = self.lab.prompt(case)
        if self.config.get("instruction"):
            prompt += "\n\nAdditional instructions:\n" + self.config["instruction"]
        self.messages = [{"role": "user", "content": prompt}]
        self.initial = copy.deepcopy(self.messages)
        self.emit("case_started", {"case_id": case["id"], "messages": self.initial})

    @property
    def case_id(self):
        return self.config["case_ids"][self.case_index]

    def emit(self, kind, data):
        with self.lock:
            event = {"sequence": len(self.events) + 1, "time": now(), "type": kind,
                     "case_id": self.case_id, "round": self.round, "data": copy.deepcopy(data)}
            self.events.append(event)
            with (self.path / "trace.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def snapshot(self, full=False):
        with self.lock:
            value = {"id": self.id, "status": self.status, "stage": self.stage, "busy": self.busy,
                     "created_at": self.created_at, "config": self.config, "case_id": self.case_id,
                     "finished_at": getattr(self, "finished_at", None),
                     "round": self.round, "results": copy.deepcopy(self.results), "modified_protocol": self.modified,
                     "run_dir": str(self.path), "last_sequence": len(self.events),
                     "events": [{k: v for k, v in e.items() if k != "data"} for e in self.events]}
            if full:
                value.update(messages=copy.deepcopy(self.messages), initial_input=self.initial)
            return value

    def persist(self):
        with self.lock:
            save(self.path / "report.json", self.snapshot(True))

    def dispatch(self, automatic, instruction=""):
        with self.lock:
            if self.busy or self.status in TERMINAL:
                raise ValueError("运行已结束或正在执行，请等待当前步骤完成")
            if instruction:
                if not isinstance(instruction, str) or len(instruction) > 10000:
                    raise ValueError("附加消息过长")
                self.messages.append({"role": "user", "content": instruction})
                self.modified = True
                self.emit("human_message", {"content": instruction})
            self.busy, self.status, self.stage = True, "running", "检查环境"
            self.persist()
            threading.Thread(target=self.work, args=(automatic,), daemon=True).start()
        return self.snapshot()

    def finish_case(self, status, answer=None):
        grade = None
        if status == "finished":
            self.stage = "官方规则评分"
            grade = self.lab.grade(self.lab.cases[self.case_id], self.messages, answer)
            self.emit("grade", grade)
        row = {"case_id": self.case_id, "status": status, "rounds": self.round, "answer": answer,
               "grade": grade, "modified_protocol": self.modified}
        self.results.append(row)
        save(self.path / (self.case_id + "_result.json"), {**row, "messages": self.messages})
        self.emit("case_finished", row)
        if self.case_index + 1 < len(self.config["case_ids"]):
            self.case_index += 1
            self._new_case()
        else:
            self.status, self.stage = "completed", "运行完成"

    def work(self, automatic):
        pool, acquired = self.lab.app.replicas, False
        try:
            health = self.lab.health(refresh=True)
            if not health["ready"]:
                raise RuntimeError("FHIR 后端尚未就绪：" + health.get("error", "检查 /metadata 失败"))
            if self.stop.is_set():
                return
            if pool:
                acquired = True
                self.stage = "GPU 让位与模型连接"
                self.emit("gpu_preparation", pool.begin("medagentbench-" + self.id))
            config = copy.deepcopy(self.lab.app.models[self.config["model"]])
            model = self.lab.app.model_factory(self.config["model"], config, 600)
            def request(data):
                self.emit("model_request", data)
                file = self.path / "initial_request.json"
                if not file.exists():
                    save(file, data)
            model.on_request = request
            while not self.stop.is_set() and self.status not in TERMINAL:
                self.round += 1
                self.stage = f"{self.case_id} · 第 {self.round} 轮模型思考"
                self.persist()
                response = model.complete(copy.deepcopy(self.messages))
                self.emit("model_response", {"message": response, "usage": model.last_usage,
                                            "finish_reason": model.last_finish_reason})
                self.messages.append({"role": "assistant", "content": response.get("content") or ""})
                if self.stop.is_set():
                    break  # keep a returned answer, but never execute a new action after cancellation
                if model.last_finish_reason == "length":
                    self.finish_case("model_truncated")
                else:
                    self.stage = "执行 FHIR 动作"
                    try:
                        result = self.lab.fhir.action(response.get("content") or "")
                    except ValueError as exc:
                        self.emit("invalid_action", {"error": str(exc)})
                        self.finish_case("invalid_action")
                    else:
                        self.emit("tool_result", result)
                        if result["method"] == "FINISH":
                            self.finish_case("finished", result["raw_answer"])
                        else:
                            self.messages.append({"role": "user", "content": result["feedback"]})
                            if self.round >= self.config["max_rounds"]:
                                self.finish_case("round_limit")
                self.persist()
                if not automatic:
                    break
        except Exception as exc:
            self.emit("error", {"type": type(exc).__name__, "message": str(exc)})
            self.status, self.stage = "failed", str(exc)
        finally:
            if self.stop.is_set():
                self.status, self.stage = "cancelled", "已停止；原始记录保留"
            elif self.status == "running":
                self.status, self.stage = "paused", "步骤完成，可继续或补充指令"
            if self.status in TERMINAL:
                self.finished_at = now()
            if acquired:
                try:
                    self.emit("gpu_restoration", pool.end("medagentbench-" + self.id))
                except Exception as exc:
                    self.emit("gpu_restoration", {"error": str(exc)})
            self.busy = False
            self.persist()


class MedAgentBenchLab:
    def __init__(self, app):
        self.app = app
        source = os.environ.get("AMA_MEDAGENTBENCH_SOURCE")
        self.source = (Path(source).expanduser() if source else
                       app.config_path.parent / "local_data/medagentbench")
        self.root = app.runs_root / "medagentbench"
        self.root.mkdir(exist_ok=True)
        self.fhir = FHIR(os.environ.get("MEDAGENTBENCH_FHIR_URL", "http://127.0.0.1:8080/fhir/"))
        self.lock, self.runs = threading.RLock(), {}
        self._health, self._health_at = None, 0
        self.cases, self.tools, self.template, self.source_error = {}, [], "", None
        try:
            self.cases = {c["id"]: c for c in json.loads((self.source / "test_data_v2.json").read_text())}
            self.tools = json.loads((self.source / "funcs_v1.json").read_text())
            tree = ast.parse((self.source / "upstream_executor.py").read_text())
            self.template = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                                 and any(isinstance(t, ast.Name) and t.id == "MedAgentBench_prompt" for t in n.targets))
            self.source_manifest = json.loads((self.source / "SOURCE.json").read_text())
            for file, digest in self.source_manifest["files"].items():
                if hashlib.sha256((self.source / file).read_bytes()).hexdigest() != digest:
                    raise ValueError("Pinned MedAgentBench source checksum mismatch: " + file)
        except (OSError, ValueError, StopIteration) as exc:
            self.source_error = str(exc)

    def prompt(self, case):
        return self.template.format(api_base=self.fhir.base, functions=json.dumps(self.tools),
                                    context=case["context"], question=case["instruction"])

    def health(self, refresh=False):
        if not refresh and self._health and time.monotonic() - self._health_at < 15:
            return self._health
        result = self.fhir.get("metadata")
        ready = result["ok"] and result["data"].get("resourceType") == "CapabilityStatement"
        data = {"ready": ready and not self.source_error, "fhir_url": self.fhir.base,
                "checked_at": now(), "post_mode": "official_simulated", "error": self.source_error or result.get("error"),
                "software": result.get("data", {}).get("software"), "task_count": len(self.cases)}
        if ready:
            patients = self.fhir.get("Patient?_summary=count")
            data["patient_count"] = patients.get("data", {}).get("total")
            anchors = ["S6534835", "S2874099"]
            checks = [self.fhir.get("Patient?identifier=" + key) for key in anchors]
            data["task_patient_count"] = len({c["eval_MRN"] for c in self.cases.values() if c.get("eval_MRN")})
            data["anchor_patients_verified"] = all(r["ok"] and any(e.get("resource", {}).get("id") == key
                for e in r.get("data", {}).get("entry", [])) for key, r in zip(anchors, checks))
            data["ready"] = bool(data["ready"] and patients["ok"] and data["patient_count"]
                                 and data["anchor_patients_verified"])
            if not data["ready"] and not data["error"]:
                data["error"] = "FHIR 可访问，但未确认任务引用的患者数据已加载"
        self._health, self._health_at = data, time.monotonic()
        return data

    def config(self):
        return {"tools": self.tools, "types": [{"id": f"task{i+1}", "label": label} for i, label in enumerate(TYPES)],
                "count": len(self.cases), "fhir_url": self.fhir.base, "source_error": self.source_error,
                "defaults": {"max_rounds": 8, "model": next(iter(self.app.models))},
                "models": self.app.get_config()["models"], "fixed_time": "2023-11-13T10:15:00+00:00",
                "source": getattr(self, "source_manifest", None),
                "deviations": ["GET URLs are restricted to the configured local FHIR service; timeouts and up to two transient retries are added.",
                               "FINISH content is passed unchanged to the official task grader; JSON-list validity is recorded separately.",
                               "POST follows upstream JSON-only simulation. No write or FHIR schema validation occurs.",
                               "Official task5/task9 graders expect string routes although tool schemas describe objects; grades are not silently corrected."]}

    def list_cases(self, query="", task=""):
        return [{"id": c["id"], "type": c["id"].split("_")[0], "instruction": c["instruction"]}
                for c in self.cases.values() if (not task or c["id"].split("_")[0] == task)
                and query.lower() in (c["id"] + " " + c["instruction"]).lower()]

    def case(self, key):
        c = self.cases[key]
        return {"id": key, "instruction": c["instruction"], "context": c["context"],
                "input": [{"role": "user", "content": self.prompt(c)}], "type": TYPES[int(key.split("_")[0][4:])-1]}

    def grade(self, case, messages, answer):
        reads = []
        def fetch(url, params=None, headers=None):
            if params:
                url += ("&" if "?" in url else "?") + urlencode(params)
            response = self.fhir.get(url)
            reads.append(response)
            if not response["ok"]:
                raise RuntimeError(response.get("error", "FHIR grading query failed"))
            return {"status_code": response["status_code"], "data": json.dumps(response["data"])}
        tree = ast.parse((self.source / "refsol.py").read_text())
        tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.module == "utils")]
        scope = {"send_get_request": fetch}
        exec(compile(tree, str(self.source / "refsol.py"), "exec"), scope)
        history = [SimpleNamespace(role="agent" if m["role"] == "assistant" else m["role"], content=m["content"]) for m in messages]
        try:
            correct = scope[case["id"].split("_")[0]](case, SimpleNamespace(history=history, result=answer), self.fhir.base) is True
            if any(not r["ok"] for r in reads):
                raise RuntimeError("Official grader could not read FHIR reference data")
            return {"status": "graded", "success": correct, "grader": "official_refsol", "reference_queries": reads,
                    "known_issue": "Official schema/grader route mismatch" if case["id"].split("_")[0] in {"task5", "task9"} else None}
        except Exception as exc:
            return {"status": "grading_error", "success": None, "error": str(exc), "reference_queries": reads}

    def start(self, payload):
        if self.source_error:
            raise ValueError(self.source_error)
        ids = payload.get("case_ids") or [payload.get("case_id", "task1_1")]
        rounds = payload.get("max_rounds", 8)
        if not isinstance(ids, list) or not 1 <= len(ids) <= 300 or len(set(ids)) != len(ids) or any(k not in self.cases for k in ids):
            raise ValueError("请选择 1–300 个不重复的有效任务")
        if type(rounds) is not int or not 1 <= rounds <= 32:
            raise ValueError("轮数须为 1–32")
        model = payload.get("model", next(iter(self.app.models)))
        instruction = payload.get("instruction", "")
        if model not in self.app.models or not isinstance(instruction, str) or len(instruction) > 10000:
            raise ValueError("无效模型或附加指令")
        with self.lock:
            if any(r.status not in TERMINAL for r in self.runs.values()):
                raise ValueError("请先完成或停止当前 MedAgentBench 运行")
            run = BenchRun(self, {"case_ids": ids, "max_rounds": rounds, "model": model, "instruction": instruction})
            self.runs[run.id] = run
        return run.dispatch(True) if payload.get("auto", True) else run.snapshot()

    def path(self, key):
        if not re.fullmatch(r"\d{8}T\d{6}-[0-9a-f]{8}", key):
            raise ValueError("无效运行 ID")
        path = self.root / key
        if not (path / "report.json").exists():
            raise ValueError("运行不存在")
        return path

    def get(self, key):
        with self.lock:
            if key in self.runs:
                return self.runs[key].snapshot()
        result = json.loads((self.path(key) / "report.json").read_text())
        result.pop("messages", None)
        result.pop("initial_input", None)
        return result

    def detail(self, key, sequence):
        if key in self.runs:
            with self.runs[key].lock:
                return copy.deepcopy(self.runs[key].events[sequence - 1])
        for line in (self.path(key) / "trace.jsonl").read_text().splitlines():
            value = json.loads(line)
            if value["sequence"] == sequence:
                return value
        raise ValueError("事件不存在")

    def list_runs(self):
        rows = []
        for p in sorted(self.root.glob("*/report.json"), reverse=True)[:100]:
            try:
                r = self.get(p.parent.name)
                rows.append({k: r[k] for k in ("id", "created_at", "status", "case_id", "results", "config")})
            except (ValueError, OSError, KeyError):
                continue
        return {"runs": rows, "active": [r.id for r in self.runs.values() if r.busy]}

    def control(self, key, payload):
        run = self.runs.get(key)
        if not run:
            raise ValueError("历史运行只读，请创建新的运行")
        action = payload.get("action")
        if action == "stop":
            run.stop.set()
            if not run.busy and run.status not in TERMINAL:
                run.status, run.stage = "cancelled", "已停止"
                run.finished_at = now()
                run.persist()
            return run.snapshot()
        if action not in {"step", "continue"}:
            raise ValueError("未知操作")
        return run.dispatch(action == "continue", payload.get("instruction", ""))

    def tool_test(self, payload):
        start = now()
        result = self.fhir.action(payload.get("action", ""))
        record = {"created_at": start, "action": payload["action"], "result": result}
        directory = self.root / "tool-tests"
        directory.mkdir(exist_ok=True)
        file = directory / (datetime.now().strftime("%Y%m%dT%H%M%S-") + uuid.uuid4().hex[:8] + ".json")
        save(file, record)
        return {**record, "record_path": str(file)}

    def export(self, key):
        folder = self.path(key)
        target = self.root / (key + ".zip")
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
            for file in folder.iterdir():
                if file.is_file() and file.suffix != ".tmp":
                    z.write(file, file.name)
        return target.read_bytes()

    def recover_interrupted(self):
        for file in self.root.glob("*/report.json"):
            r = json.loads(file.read_text())
            if r["status"] not in TERMINAL:
                r.update(status="interrupted", stage="服务重启；历史保留，请新建运行", busy=False)
                save(file, r)
