"""Recorded, live single-case UI for the existing block-search engine."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import copy
import gzip
import hashlib
import importlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import threading
import uuid
import zipfile

from .model import GENERATION_OPTIONS
from .confidence_guidance import TOOL_CONFIDENCE_GUIDANCE, with_tool_confidence
from .image_analysis_tools import SII_IMAGE_TOOL
from .recorder import write_json
from .web_medthink import error, now

METRICS = [
    {"id": "semantic_concentration", "label": "语义答案集中度 · Embedding", "range": [0, 1],
     "description": "非终止状态取采样答案中最大的语义软支持；终止候选以实际最终答案为锚点，计算独立采样答案对它的平均支持。采样上下文不含终止回答，不使用标准答案。"},
    {"id": "answer_concentration", "label": "答案集中度 · 完全匹配", "range": [0, 1],
     "description": "直接作答采样中，最多出现的规范化答案次数 / 总采样数。允许答案改变，只奖励分布集中。"},
    {"id": "evidence_sufficiency", "label": "自报告证据充分度", "range": [0, 10],
     "description": "模型直接作答，并自评 0–10 分的证据充分度；取固定采样数下的均值。"},
    {"id": "oracle_similarity", "label": "Oracle · 标准答案相似度", "range": [-1, 1],
     "description": "用 MiniLM 计算直接答案与标准诊断的余弦相似度。标准答案只交给评分器，不进入 Agent 或探针输入。"},
]
ACTIVE = {"preparing", "running", "cancelling", "finishing"}


def engine():
    directory = Path(__file__).resolve().parents[2] / "search-depth"
    if not (directory / "run_metrics_v2.py").is_file():
        raise error("缺少本地 search-depth 搜索引擎", 503)
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    return importlib.import_module("run_metrics_v2")


def evaluation_summary(value):
    return {k: v for k, v in value.items() if k not in {"samples", "semantic_pairwise", "semantic_answer_support"}}


def event_summary(event):
    """Keep polling small; the exact event remains available by sequence number."""
    keys = ("sequence", "time", "kind", "label", "role", "call", "attempt", "endpoint",
            "request_path", "duration_ms", "finish_reason", "reasoning_status", "status",
            "name", "tool_call_id", "error", "retryable", "checkpoint", "horizon",
            "committed_steps", "root", "step", "terminal", "prediction", "index",
            "expected_samples", "sample", "normalized_answer", "config", "stop", "steps")
    result = {k: event[k] for k in keys if k in event}
    kind = event["kind"]
    if kind == "model_response":
        message = event.get("message") or {}
        result.update(content_preview=(message.get("content") or "")[:600],
                      content_chars=len(message.get("content") or ""),
                      reasoning_chars=len(message.get("reasoning_content") or ""),
                      tool_calls=message.get("tool_calls") or [], usage=event.get("usage"))
    elif kind == "tool_call":
        result["arguments"] = str(event.get("arguments", ""))[:2000]
    elif kind == "tool_result":
        result["content_preview"] = (event.get("content") or "")[:600]
        result["metadata"] = {k: v for k, v in (event.get("metadata") or {}).items()
                              if k in {"status", "image_ids", "model", "images_read"}}
    elif kind == "metric_evaluation":
        result["evaluation"] = evaluation_summary({k: v for k, v in event.items()
                                                   if k not in {"sequence", "time", "kind", "label"}})
    elif kind == "checkpoint_started":
        result["previous_evaluation"] = evaluation_summary(event.get("previous_evaluation") or {})
    elif kind == "checkpoint_selected":
        result.update({k: event[k] for k in ("selected", "previous_score", "selected_score", "signed_gain", "committed_actions")})
        result["candidate_endpoints"] = [
            {**{k: v for k, v in row.items() if k != "evaluation"},
             "evaluation": evaluation_summary(row["evaluation"])} for row in event["candidate_endpoints"]]
    elif kind in {"oracle_embedding_request", "semantic_embedding_request"}:
        result["input_count"] = len(event.get("payload", {}).get("input", []))
    elif kind in {"oracle_embedding_response", "semantic_embedding_response"}:
        result["vector_count"] = len(event.get("response", {}).get("data", []))
    return result


class LiveTrace:
    """Append-only raw trace plus indexed compact events, including across reloads."""
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True)
        self.lock = threading.RLock()
        self.sequence = 0
        self.request_sequence = 0

    def next_request(self):
        with self.lock:
            self.request_sequence += 1
            return self.request_sequence

    def emit(self, kind, **fields):
        with self.lock:
            sequence = self.sequence + 1
            event = {"sequence": sequence, "time": now(), "kind": kind, **fields}
            for name, value in (("trace", event), ("events", event_summary(event))):
                with (self.root / (name + ".jsonl")).open("ab") as stream:
                    offset = stream.tell()
                    stream.write((json.dumps(value, ensure_ascii=False) + "\n").encode())
                with (self.root / (name + ".idx")).open("ab") as index:
                    index.write(struct.pack("<Q", offset))
            self.sequence = sequence

    @staticmethod
    def count(root):
        path = Path(root) / "events.idx"
        return path.stat().st_size // 8 if path.exists() else 0

    @staticmethod
    def read(root, after=0, limit=100):
        root = Path(root)
        total = LiveTrace.count(root)
        if after >= total:
            return [], total
        with (root / "events.idx").open("rb") as index:
            index.seek(after * 8)
            offset = struct.unpack("<Q", index.read(8))[0]
        with (root / "events.jsonl").open("rb") as stream:
            stream.seek(offset)
            events = [json.loads(stream.readline()) for _ in range(min(limit, total - after))]
        return events, total

    @staticmethod
    def detail(root, sequence):
        root = Path(root)
        if not 1 <= sequence <= LiveTrace.count(root):
            raise error("事件不存在", 404)
        with (root / "trace.idx").open("rb") as index:
            index.seek((sequence - 1) * 8)
            offset = struct.unpack("<Q", index.read(8))[0]
        with (root / "trace.jsonl").open("rb") as stream:
            stream.seek(offset)
            event = json.loads(stream.readline())
        if event["kind"] == "model_request":
            path = (root / event["request_path"]).resolve()
            if root.resolve() not in path.parents:
                raise error("请求记录路径无效", 400)
            with gzip.open(path, "rt") as stream:
                event["request"] = json.load(stream)
        return event


class SearchLab:
    def __init__(self, app, max_active=1):
        if type(max_active) is not int or not 1 <= max_active <= 16:
            raise ValueError("search_max_active must be an integer between 1 and 16")
        self.app = app
        self.max_active = max_active
        self.root = app.runs_root / "search"
        self.root.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.active = None
        self.cancel_events = {}
        self.providers = {}
        self.gpu_lock = threading.Lock()

    def config(self):
        module = engine()
        return {"metrics": METRICS, "defaults": {"metric": "semantic_concentration", "depth": 1,
                "candidates": 8, "rollouts": 1, "eval_samples": 8, "max_steps": 32,
                "semantic_similarity_floor": .8,
                "max_inflight": min(32, self.app.replicas.limit) if self.app.replicas else 8,
                "max_api_calls": 20000, "system": module.SYSTEM,
                "question": module.QUESTION, "instruction": "", "tools": list(module.AVAILABLE_TOOLS)},
                "depth_range": [0, 32], "models": self.app.get_config()["models"],
                "tools": self.app.get_config()["tools"], "image_delivery": "tool_only",
                "answer_parser_version": module.ANSWER_PARSER_VERSION,
                "tool_confidence_guidance": TOOL_CONFIDENCE_GUIDANCE,
                "replica_pool": self.app.get_config().get("replica_pool"),
                "parallel_runs": self.max_active}

    def _folder(self, run_id):
        if not isinstance(run_id, str) or not re.fullmatch(r"\d{8}T\d{6}-[a-f0-9]{8}", run_id):
            raise error("搜索记录不存在", 404)
        folder = self.root / run_id
        if not (folder / "report.json").is_file():
            raise error("搜索记录不存在", 404)
        return folder

    def list_runs(self):
        with self.lock:
            rows = []
            for path in sorted(self.root.glob("*/report.json"), reverse=True)[:100]:
                value = json.loads(path.read_text())
                rows.append({key: value.get(key) for key in ("id", "case_id", "case_number", "created_at", "status", "metric", "depth", "prediction", "f1")})
            return {"runs": rows, "active": self.active,
                    "active_ids": list(self.cancel_events), "parallel_runs": self.max_active}

    def get(self, run_id, after=0, limit=100):
        folder = self._folder(run_id)
        with self.lock:
            report = json.loads((folder / "report.json").read_text())
            provider = self.providers.get(run_id)
            if provider:
                with provider.lock:
                    report.update(model_requests=provider.calls, usage=dict(provider.usage))
                report["replicas"] = provider.pool.snapshot()
        events, total = LiveTrace.read(folder, after, limit)
        return {"report": report, "events": events, "last_sequence": events[-1]["sequence"] if events else after,
                "total_events": total, "has_more": bool(events and events[-1]["sequence"] < total)}

    def detail(self, run_id, sequence):
        return LiveTrace.detail(self._folder(run_id), sequence)

    def initial_input(self, run_id):
        path = self._folder(run_id) / "initial_input.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def recover_interrupted(self):
        for path in self.root.glob("*/report.json"):
            value = json.loads(path.read_text())
            if value.get("status") in ACTIVE:
                value.update(status="interrupted", finished_at=now(), error="服务重启，搜索中断；已有分支与响应已保留。")
                write_json(path, value)

    def start(self, payload):
        if not isinstance(payload, dict):
            raise error("请求必须是 JSON 对象")
        module = engine()
        config = self.config()["defaults"]
        config = {**config, **{k: payload[k] for k in config if k in payload}}
        config["model"] = payload.get("model", next(iter(self.app.models)))
        if (not isinstance(config["model"], str) or config["model"] not in self.app.models
                or not isinstance(config["metric"], str) or config["metric"] not in module.METRICS):
            raise error("未知模型或 metric")
        for key, (low, high) in {"depth": (0, 32), "candidates": (1, 8), "rollouts": (1, 4),
                                "eval_samples": (1, 64), "max_steps": (1, 64),
                                "max_inflight": (1, 32), "max_api_calls": (1, 20000)}.items():
            if type(config[key]) is not int or not low <= config[key] <= high:
                raise error(f"{key} 必须是 {low}–{high} 之间的整数")
        floor = config["semantic_similarity_floor"]
        if isinstance(floor, bool) or not isinstance(floor, (float, int)) or not math.isfinite(floor) or not 0 <= floor < 1:
            raise error("语义相似度阈值必须在 0（含）与 1（不含）之间")
        if config["depth"] and config["metric"] in {"answer_concentration", "semantic_concentration"} and config["eval_samples"] < 2:
            raise error("答案集中度至少需要 2 次采样")
        for key, maximum in (("system", 20000), ("question", 10000), ("instruction", 10000)):
            if not isinstance(config[key], str) or len(config[key]) > maximum or (key != "instruction" and not config[key].strip()):
                raise error(f"{key} 必须是 {maximum} 字以内的文本")
        if not isinstance(config["tools"], list) or any(not isinstance(t, str) or t not in module.AVAILABLE_TOOLS for t in config["tools"]) or len(set(config["tools"])) != len(config["tools"]):
            raise error("工具列表无效")
        if SII_IMAGE_TOOL in config['tools']:
            config['system'] = with_tool_confidence(config['system'])
            if len(config['system'])>20000:
                raise error('系统提示词含置信度说明后不能超过20000字符')
        case = self.app.medthink.dataset.case(payload.get("case_id"))
        reference = self.app.medthink.dataset.reference(case["id"])
        if config["depth"] and config["metric"] == "oracle_similarity" and not reference.get("correct_answer_text", "").strip():
            raise error("Oracle 需要病例的标准诊断")
        with self.lock:
            if len(self.cancel_events) >= self.max_active:
                raise error(f"搜索并行数已达 {self.max_active}，请停止或等待完成", 409)
            run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-") + uuid.uuid4().hex[:8]
            folder = self.root / run_id
            folder.mkdir()
            generation = copy.deepcopy(self.app.models[config["model"]])
            # All configured replicas share Agent, vision and probe requests.
            base = generation["base_url"].rstrip("/")
            endpoints = (list(self.app.replicas.endpoints) if self.app.replicas else
                         [f"http://127.0.0.1:{port}/v1" for port in range(8000, 8004)]
                         if re.fullmatch(r"http://127\.0\.0\.1:800[01]/v1", base) else [base])
            report = {"id": run_id, "created_at": now(), "status": "preparing", "case_id": case["id"],
                      "case_number": case["number"], "metric": config["metric"], "depth": config["depth"],
                      "config": config, "generation_config": {k: generation[k] for k in ("model", *GENERATION_OPTIONS) if k in generation},
                      "endpoints": endpoints, "run_dir": str(folder), "image_delivery": "tool_only",
                      "reference_visibility": "evaluator_only", "prediction": None, "f1": None,
                      "stop": None, "model_requests": 0, "reference": reference,
                      "answer_parser_version": module.ANSWER_PARSER_VERSION}
            write_json(folder / "report.json", report)
            cancel = threading.Event()
            self.cancel_events[run_id] = cancel
            self.active = run_id
            threading.Thread(target=self._run, args=(folder, report, case, generation, cancel),
                             daemon=True, name=f"search-{run_id}").start()
            return copy.deepcopy(report)

    def cancel(self, run_id):
        folder = self._folder(run_id)
        with self.lock:
            report = json.loads((folder / "report.json").read_text())
            if report["status"] in ACTIVE and run_id in self.cancel_events:
                self.cancel_events[run_id].set()
                report["status"] = "cancelling"
                write_json(folder / "report.json", report)
            return report

    def _run(self, folder, report, case, generation, cancel):
        module = engine()
        trace = LiveTrace(folder)
        config = report["config"]
        provider = None
        managed_gpu = any(url == "http://127.0.0.1:8000/v1" for url in report["endpoints"])
        resource_prepared = False

        class CancelPool(module.ReplicaSlots):
            @contextmanager
            def reserve(pool):
                while not pool.gate.acquire(timeout=.2):
                    if cancel.is_set():
                        raise module.RequestBudgetExceeded("Search stopped by user")
                try:
                    if cancel.is_set():
                        raise module.RequestBudgetExceeded("Search stopped by user")
                    with pool.lock:
                        index = min(range(len(pool.active)), key=lambda i: (pool.active[i], (i-pool.counter) % len(pool.active)))
                        pool.counter += 1
                        pool.active[index] += 1
                        pool.total[index] += 1
                    try:
                        yield index
                    finally:
                        with pool.lock:
                            pool.active[index] -= 1
                finally:
                    pool.gate.release()

        shared = self.app.replicas

        class SharedPool:
            def __init__(pool):
                pool.gate = threading.BoundedSemaphore(config["max_inflight"])

            @contextmanager
            def reserve(pool):
                while not pool.gate.acquire(timeout=.1):
                    if cancel.is_set():
                        raise module.RequestBudgetExceeded("Search stopped by user")
                try:
                    with shared.reserve(cancel) as index:
                        yield index
                finally:
                    pool.gate.release()

            def snapshot(pool):
                return shared.snapshot()

            def failed(pool, index, error):
                shared.failed(index, error)

            def succeeded(pool, index):
                shared.succeeded(index)

        try:
            trace.emit("run_preparing", config=config)
            if shared:
                resource = shared.begin(report["id"])
                resource_prepared = True
                write_json(folder / "gpu_preparation.json", resource)
                trace.emit("gpu_preparation", result=resource)
            elif managed_gpu:
                from .web_gpu import handoff
                with self.gpu_lock:
                    resource = handoff(self.app.config_path.parent, "release")
                write_json(folder / "gpu_preparation.json", resource)
                trace.emit("gpu_preparation", result=resource)
                if resource["status"] not in {"occupancy_stopped", "occupancy_not_running"}:
                    raise RuntimeError("无法确认占卡已停止，请检查 AI Studio SSH 连接：" + resource.get("error", resource["status"]))
                resource_prepared = True
            paths = {}
            images = []
            total_bytes = 0
            for number, picture in enumerate(case["images"], 1):
                raw, suffix, _ = self.app.medthink.dataset.image(case["id"], picture["index"])
                total_bytes += len(raw)
                if total_bytes > 24 * 1024 * 1024:
                    raise ValueError("病例原图合计超过 24 MiB；未自动丢图")
                path = folder / "images" / (f"image-{number}" + suffix)
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(raw)
                paths[f"image-{number}"] = path
                images.append({"id": f"image-{number}", "source_index": picture["index"], "sha256": hashlib.sha256(raw).hexdigest(), "path": str(path.relative_to(folder))})
            history = module.build_history(case, paths)
            history[0]["content"] = config["system"]
            history[1]["content"] = history[1]["content"].replace(module.QUESTION, config["question"], 1)
            if config["instruction"].strip():
                history[1]["content"] += "\n\nAdditional instructions:\n" + config["instruction"].strip()
            pool = SharedPool() if shared else CancelPool(report["endpoints"], config["max_inflight"])
            provider = module.Provider(config["model"], generation, report["endpoints"], trace,
                                       pool=pool, max_inflight=config["max_inflight"], max_calls=config["max_api_calls"], timeout=600)
            with self.lock:
                self.providers[report["id"]] = provider
            scorer = None
            semantic = None
            if config["metric"] == "oracle_similarity" and config["depth"]:
                embeddings = module.EmbeddingCache()
                # Fail before costly LLM probes if the evaluator is unavailable.
                embeddings.vectors(["Search evaluator readiness check"], trace, "preflight")
                scorer = module.OracleScorer(report["reference"]["correct_answer_text"], embeddings, trace)
            elif config["metric"] == "semantic_concentration" and config["depth"]:
                embeddings = module.EmbeddingCache(event_prefix="semantic")
                embeddings.vectors(["Search evaluator readiness check"], trace, "preflight")
                semantic = module.SemanticScorer(embeddings, trace)
            metadata = {f"image-{i}": picture for i, picture in enumerate(case["images"], 1)}
            env = module.Environment(provider, paths, config["tools"], history,
                                     oracle_scorer=scorer, semantic_scorer=semantic,
                                     image_service_url=self.app.image_service_url, image_metadata=metadata)
            initial = {"history": history, "tools": env.definitions, "generation_config": report["generation_config"],
                       "images": images, "image_delivery": "tool_only", "reference_visibility": "evaluator_only"}
            write_json(folder / "initial_input.json", initial)
            trace.emit("input_ready", image_count=len(images))
            report.update(status="running", image_count=len(images), source_sha256=self.app.medthink.dataset.fingerprint())
            with self.lock:
                if cancel.is_set():
                    report["status"] = "cancelling"
                write_json(folder / "report.json", report)
            outcome = module.search(env, module.SearchConfig(metric=config["metric"], depth=config["depth"],
                candidates=config["candidates"], rollouts=config["rollouts"], eval_samples=config["eval_samples"],
                max_steps=config["max_steps"], branch_workers=min(config["candidates"], config["max_inflight"]),
                eval_workers=min(8, config["max_inflight"]), semantic_similarity_floor=config["semantic_similarity_floor"]))
            write_json(folder / "result.json", outcome)
            report.update(status="cancelled" if cancel.is_set() else "completed" if outcome["stop"] == "final_answer" else "failed",
                          prediction=outcome.get("prediction"), stop=outcome["stop"], steps=outcome["steps"], error=outcome.get("error"),
                          f1=module.token_f1(outcome.get("prediction"), report["reference"]["correct_answer_text"]) if outcome["stop"] == "final_answer" else 0.)
        except Exception as exc:
            report.update(status="cancelled" if cancel.is_set() else "failed", error=f"{type(exc).__name__}: {exc}")
            trace.emit("run_error", error=report["error"])
        finally:
            report.update(finished_at=now(), model_requests=provider.calls if provider else 0,
                          usage=dict(provider.usage) if provider else {}, event_count=trace.sequence)
            if shared and resource_prepared:
                with self.lock:
                    write_json(folder / "report.json", {**report, "status": "finishing"})
                trace.emit("gpu_restoring")
                try:
                    resource = shared.end(report["id"])
                except Exception as exc:
                    resource = {"status": "skipped_uncertain", "error": str(exc)}
                write_json(folder / "gpu_restoration.json", resource)
                trace.emit("gpu_restored", result=resource)
            elif managed_gpu and resource_prepared:
                from .web_gpu import handoff
                with self.lock:
                    write_json(folder / "report.json", {**report, "status": "finishing"})
                trace.emit("gpu_restoring")
                try:
                    with self.gpu_lock:
                        busy = (len(self.cancel_events) > 1 or self.app.medthink.active or self.app.tool_tests.active
                                or any(s.status == "running" for s in list(self.app.sessions.values())))
                        if not busy:
                            import subprocess
                            commands = subprocess.check_output(["ps", "-axo", "command="], text=True).splitlines()
                            busy = any(("/runner.py" in c and "--execute" in c) or ("medthink_batch.py" in c and "--execute" in c) for c in commands)
                        resource = {"status": "skipped_actual_task"} if busy else handoff(self.app.config_path.parent, "restore")
                except Exception as exc:
                    resource = {"status": "skipped_uncertain", "error": f"{type(exc).__name__}: {exc}"}
                write_json(folder / "gpu_restoration.json", resource)
                trace.emit("gpu_restored", result=resource)
            trace.emit("run_finished", status=report["status"], prediction=report.get("prediction"), error=report.get("error"))
            with self.lock:
                write_json(folder / "report.json", report)
                self.cancel_events.pop(report["id"], None)
                self.providers.pop(report["id"], None)
                if self.active == report["id"]:
                    self.active = next(reversed(self.cancel_events), None)

    def export(self, run_id):
        folder = self._folder(run_id)
        if json.loads((folder / "report.json").read_text())["status"] in ACTIVE:
            raise error("请等待搜索结束后导出；运行中已持续保存记录", 409)
        target = folder / "records.zip"
        if not target.exists():
            temp = folder / "records.zip.tmp"
            with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                for file in folder.rglob("*"):
                    if file.is_file() and file not in {target, temp}:
                        archive.write(file, file.relative_to(folder))
            temp.replace(target)
        return target
