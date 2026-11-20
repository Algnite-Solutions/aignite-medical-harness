"""Local manual testing UI around the existing Agent and Recorder.

Run with ``python -m ama.web`` or scripts/run_ui.sh. Model responses are not
token streams: the browser receives each real Agent event when it completes.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import copy
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import mimetypes
from pathlib import Path
import re
import threading
from types import SimpleNamespace
import urllib.error
import urllib.request
from urllib.parse import parse_qs, urlsplit

from .agent import Agent
from .image_analysis_tools import SII_IMAGE_TOOL, make_sii_image_tool
from .image_service import sii_service_url, SII_VERSION
from .image_catalog import safe_image_metadata, format_image_catalog
from .confidence_guidance import DIAGNOSTIC_CONFIDENCE_INSTRUCTION, TOOL_CONFIDENCE_GUIDANCE, with_tool_confidence
from .model import Model, image
from .recorder import Recorder, write_json

STATIC = Path(__file__).with_name("web_static")
TOOLS = Path(__file__).with_name("medical_tools.py")
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 24 * 1024 * 1024
MAX_BODY = 34 * 1024 * 1024
DEFAULT_SYSTEM = with_tool_confidence(
    "You are the AMA medical agent testing assistant. Respond in English by default. Analyze the user's text, "
    "available images, and actual tool results. Distinguish observations, hypotheses, and uncertainty. "
    "Do not fabricate tool results, references, medical codes, or image content. Use registered tools when "
    "external evidence or image inspection is needed, and explain the evidence and limitations in your answer. "
    + DIAGNOSTIC_CONFIDENCE_INSTRUCTION
)


class WebError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def _now():
    return datetime.now(timezone.utc).isoformat()


def _json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _image_bytes(item):
    from PIL import Image, UnidentifiedImageError

    if not isinstance(item, dict) or not isinstance(item.get("data_url"), str):
        raise WebError("图片必须包含 data_url")
    match = re.fullmatch(r"data:image/(png|jpeg);base64,([A-Za-z0-9+/=\r\n]+)", item["data_url"])
    if not match:
        raise WebError("仅支持 PNG / JPEG 图片")
    try:
        raw = base64.b64decode(match[2], validate=True)
        if not raw or len(raw) > MAX_IMAGE_BYTES:
            raise WebError("图片大小不能超过 24 MiB", 413)
        with Image.open(BytesIO(raw)) as picture:
            if picture.format not in {"PNG", "JPEG"} or picture.width * picture.height > 40_000_000:
                raise WebError("图片格式无效或超过 4000 万像素")
            actual = "png" if picture.format == "PNG" else "jpeg"
            if actual != match[1]:
                raise WebError("图片内容与声明格式不一致")
            picture.verify()
    except (binascii.Error, UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise WebError("无法解码这张图片，请使用有效的 PNG / JPEG 文件") from exc
    name = item.get("name", "image")
    if not isinstance(name, str) or len(name) > 255:
        raise WebError("图片文件名无效")
    return raw, ".png" if actual == "png" else ".jpg", Path(name).name


class WebSession:
    def __init__(self, app, config, model, tools):
        self.app = app
        self.lock = threading.RLock()
        self.completed = threading.Event()
        self.completed.set()
        self.config = config
        self.created_at = _now()
        self.status, self.title = "idle", "新会话"
        self.events, self.images = [], {}
        self.turn = 0
        self.recorder = Recorder(
            app.runs_root, dataset=SimpleNamespace(folder=app.config_path.parent),
            episodes=[SimpleNamespace(id="session", turns=[])], mode="web", model=model,
            max_calls=config["max_calls"], tools_path=TOOLS, trace_enabled=True,
        )
        self.id = self.recorder.manifest["run_id"]
        self.recorder.manifest.update(created_at=self.created_at, title=self.title,
                                      ui_config=config, termination=self.status,
                                      input_mode="freeform", images={})
        if app.replicas:
            self.recorder.manifest["replica_pool"] = {"endpoints": app.replicas.endpoints,
                                                     "max_inflight": app.replicas.limit,
                                                     "routing": "least_inflight_then_round_robin"}
        self._save_manifest()
        (self.recorder.run_dir / "uploads").mkdir()
        capabilities = ("\n\nUse only the tools defined in this request. "
                        "Report an action as successful only when its actual result supports that claim.")
        self.agent = Agent(model, system=config["system"] + capabilities, tools=tools,
                           max_calls=config["max_calls"], on_trace=self._observe)
        model.on_request = self._model_request
        self.recorder.history(self.agent, episode_id="session")

    def _model_request(self, request):
        with self.lock:
            fields = {"step": len(self.agent.calls) + 1, **request}
            if fields["step"] == 1 and not (self.recorder.run_dir / "initial_request.json").exists():
                write_json(self.recorder.run_dir / "initial_request.json", fields)
            self._record("model_request", **fields)

    def _save_manifest(self):
        self.recorder.manifest.update(title=self.title, termination=self.status, images=self.images)
        write_json(self.recorder.run_dir / "manifest.json", self.recorder.manifest)

    def _record(self, kind, **fields):
        timestamp = _now()
        self.recorder.trace(kind, time=timestamp, episode_id="session", turn_id=f"t{self.turn}", **fields)
        event = {"sequence": self.recorder.trace_sequence, "time": timestamp, "kind": kind,
                 "episode_id": "session", "turn_id": f"t{self.turn}", **copy.deepcopy(fields)}
        self.events.append(event)

    def _observe(self, kind, value):
        with self.lock:
            self._record(kind, **value)
            self.recorder.history(self.agent, episode_id="session")
            if kind == "agent_error":
                self.recorder.event("error", **value)

    def snapshot(self, after=0):
        with self.lock:
            evaluation = self.recorder.manifest.get("tool_test_run") or self.recorder.manifest.get("medthink_case")
            status = "archived" if evaluation and self.status != "running" else self.status
            return {"id": self.id, "title": self.title, "status": status,
                    "created_at": self.created_at, "model": self.config["model"],
                    "config": copy.deepcopy(self.config), "run_dir": str(self.recorder.run_dir),
                    "effective_system": self.agent.history[0]["content"],
                    "events": copy.deepcopy([event for event in self.events if event["sequence"] > after]),
                    "last_sequence": self.recorder.trace_sequence}

    def submit(self, text, prepared, *, direct_image_ids=(), image_metadata=None):
        with self.lock:
            if self.status != "idle":
                raise WebError("当前会话正在运行或已停止，请等待完成或新建会话", 409)
            image_reader = any(tool.on_images for tool in self.agent.tools.values())
            if prepared and not image_reader and not self.recorder.manifest.get("medthink_case"):
                raise WebError("图片只通过工具读取，请启用影像专家工具")
            if image_metadata is not None:
                keys = {f'image-{len(self.images)+i+1}' for i in range(len(prepared))}
                if not isinstance(image_metadata,dict) or set(image_metadata)-keys:
                    raise WebError('图片元信息必须对应本次图片ID')
            images, parts, released = [], [], {}
            for raw, suffix, original in prepared:
                key = f"image-{len(self.images) + 1}"
                path = self.recorder.run_dir / "uploads" / (key + suffix)
                path.write_bytes(raw)
                info = {"id": key, "name": original,
                        "url": f"/api/sessions/{self.id}/images/{key}", "file": str(path)}
                if image_metadata is not None:
                    info.update(safe_image_metadata(image_metadata.get(key)))
                self.images[key] = info
                images.append({k: v for k, v in info.items() if k != "file"})
                released[key] = path
                if key in direct_image_ids:
                    parts.extend([f"Attached image: {key}", image(path)])
            if released:
                catalog = format_image_catalog(released, image_metadata)
                if not direct_image_ids:
                    catalog += "\nImage pixels are not included."
                if image_reader:
                    first_image_number = len(self.images) - len(released) + 1
                    catalog += ("\nUse the image expert to obtain textual observations and confidence, "
                                'with a focused query and image_ids=["image-N"]. '
                                f"Replace N with an integer from {first_image_number} to {len(self.images)} "
                                "(inclusive) to select one image from this catalog per call.")
                    if len(released) > 1:
                        catalog += ("\nChoose views based on the question. Before answering, consider whether "
                                    "another view could resolve an important uncertainty. If the evidence so far "
                                    "is weak, incomplete, or conflicting and a complementary view could change "
                                    "the conclusion, inspect that view. Stop when the available evidence is adequate "
                                    "and state any important limitations.")
                else:
                    catalog += "\nImage inspection is unavailable in this run; do not guess unseen image contents."
                parts.insert(0, catalog)
            if image_metadata and SII_IMAGE_TOOL in self.agent.tools:
                self.agent.tools[SII_IMAGE_TOOL].on_images.__self__.release_metadata(image_metadata)
            for tool in self.agent.tools.values():
                if tool.on_images:
                    tool.on_images(released)
            self.agent.evidence_ids.update(released)
            self.turn += 1
            self.status = "running"
            self.completed.clear()
            if self.turn == 1 and not self.recorder.manifest.get("tool_test_run"):
                self.title = (text.strip() or (images[0]["name"] if images else "会话"))[:48]
            self.recorder.manifest["expected_turns"]["session"].append(f"t{self.turn}")
            self.recorder.manifest["image_delivery"] = "mixed" if direct_image_ids else "tool_only"
            self._save_manifest()
            self._record("user_message", text=text, images=images)
            if released:
                self.recorder.event("evidence_release", episode_id="session", turn_id=f"t{self.turn}",
                                    source="upload", evidence_ids=list(released))
            message = [text or "Analyze the available images and respond in English.", *parts] if parts else text
            threading.Thread(target=self._run, args=(message,), daemon=True,
                             name=f"ama-{self.id}").start()
            return self.snapshot()

    def _run(self, message):
        first_call = len(self.agent.calls)
        answer, error = None, None
        prepared = False
        try:
            if self.app.replicas:
                resource = self.app.replicas.begin(self.id)
                prepared = True
                self._observe('gpu_preparation', {'result': resource})
            answer = self.agent.chat(message)
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if prepared:
                try:
                    self._observe('gpu_restoration', {'result': self.app.replicas.end(self.id)})
                except Exception as exc:
                    self._observe('gpu_restoration', {'result': {'status': 'uncertain', 'error': str(exc)}})
            try:
                with self.lock:
                    self.recorder.history(self.agent, episode_id="session")
                    for call in self.agent.calls[first_call:]:
                        self.recorder.event("model_call", episode_id="session", turn_id=f"t{self.turn}", **call)
                    write_json(self.recorder.run_dir / "model_calls.json", self.agent.calls)
                    self.status = "failed" if error else "idle"
                    self._record("turn_end", status=self.status, **({"error": error} if error else {"answer": answer}))
                    self._save_manifest()
            finally:
                self.completed.set()


class WebApp:
    def __init__(self, config_path=Path("ama.json"), runs_root=Path("runs/ui"), model_factory=None):
        self.config_path = Path(config_path).resolve()
        self.runs_root = Path(runs_root).resolve()
        self.runs_root.mkdir(parents=True, exist_ok=True)
        settings = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.image_service_url = sii_service_url(self.config_path)
        self.server_model_pool = settings.get('server_model_pool')
        configs = settings["models"]
        self.models = {key: value for key, value in configs.items() if key in {"qwen35", "qwen35-b"}}
        if not self.models:
            raise ValueError("配置中需要 qwen35 或 qwen35-b 模型")
        self.replicas = None
        factory = model_factory or (lambda name, config, timeout: Model(name, config, timeout))
        if settings.get("web_pool"):
            from .web_replicas import RoutedModel, WebReplicas
            self.replicas = WebReplicas(self.config_path.parent, settings["web_pool"])
            self.models = {"qwen35-pool": copy.deepcopy(next(iter(self.models.values()))), **self.models}
            self.model_factory = lambda name, config, timeout: RoutedModel(self.replicas, factory, name, config, timeout)
        else:
            self.model_factory = factory
        self.sessions, self.lock = {}, threading.RLock()
        from .web_tool_tests import ToolTests
        self.tool_tests = ToolTests(self)
        from .web_medthink import MedThinkLab
        self.medthink = MedThinkLab(self)
        from .web_search import SearchLab
        self.search = SearchLab(self, max_active=settings.get("search_max_active", 1))
        from .web_medagentbench import MedAgentBenchLab
        self.medagentbench = MedAgentBenchLab(self)
        from .web_medagentbench_search import MedBenchSearchLab
        self.medagentbench_search = MedBenchSearchLab(self)

    def get_config(self):
        from .web_medthink import MEDTHINK_SYSTEM, QUESTION
        public_models = {"qwen35-pool": self.models["qwen35-pool"]} if self.replicas else self.models
        return {"models": [{"id": key, "label": (f"{value['model']} · 服务器共享池" if self.server_model_pool else f"{value['model']} · {len(self.replicas.endpoints)} GPU 共享池" if self.replicas
                                                   else f"{value['model']} · {'A / 8000' if key == 'qwen35' else 'B / 8001'}"),
                            **({"base_urls": list(self.replicas.endpoints)} if self.replicas else
                               {"base_url": value["base_url"]})} for key, value in public_models.items()],
                "replica_pool": {"replicas": self.replicas.snapshot(), "max_inflight": self.replicas.limit,
                                 "per_endpoint": self.replicas.per_endpoint} if self.replicas else None,
                "image_analysis_service": {"base_url": self.image_service_url, "remote_confidence": True, "version": SII_VERSION},
                "server_model_pool": self.server_model_pool,
                "tool_confidence_guidance": TOOL_CONFIDENCE_GUIDANCE,
                "tools": [{"name": tool.name, "description": tool.description} for tool in [make_sii_image_tool(service_url=self.image_service_url)]],
                "defaults": {"model": next(iter(self.models)), "system": DEFAULT_SYSTEM,
                             "thinking": True, "temperature": 1.0, "max_calls": 8},
                "medthink_defaults": {"system": MEDTHINK_SYSTEM, "question": QUESTION, "max_calls": 32},
                "upload_limits": {"max_images": MAX_IMAGES, "max_bytes": MAX_IMAGE_BYTES}}

    def health(self):
        from concurrent.futures import ThreadPoolExecutor

        if self.replicas:
            with ThreadPoolExecutor(max_workers=len(self.replicas.endpoints)) as pool:
                ready = list(pool.map(self.replicas.health, range(len(self.replicas.endpoints))))
            return {"models": [{"id": "qwen35-pool", "ok": any(ready)}],
                    "replicas": [{"base_url": url, "ok": ok} for url, ok in zip(self.replicas.endpoints, ready)],
                    "ready_replicas": sum(ready), "total_replicas": len(ready)}

        def check(item):
            name, config = item
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(config["base_url"].rstrip("/") + "/models", timeout=3) as response:
                    data = json.load(response)
                found = config["model"] in {row["id"] for row in data["data"]}
                return {"id": name, "ok": found, **({} if found else {"error": "服务未返回预期模型"})}
            except (OSError, ValueError, KeyError, TypeError) as exc:
                return {"id": name, "ok": False, "error": f"服务不可达，请检查 SSH 转发（{type(exc).__name__}）"}
        def get_status(url):
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(url, timeout=3) as response:
                    return json.load(response)
            except (OSError, ValueError):
                return {}

        server_pool = self.server_model_pool or {}
        health_url = server_pool.get("health_url")
        with ThreadPoolExecutor(max_workers=4) as pool:
            model_checks = [pool.submit(check, item) for item in self.models.items()]
            if health_url:
                gateway = pool.submit(get_status, health_url)
                sii = pool.submit(get_status, self.image_service_url.rstrip("/") + "/health")
            result = {"models": [future.result() for future in model_checks]}
        if health_url:
            gateway_status = gateway.result()
            routes = gateway_status.get("replicas") if isinstance(gateway_status, dict) else None
            total = server_pool["replicas"]
            ready = len({port for port in routes if type(port) is int}) if isinstance(routes, list) else 0
            result.update(ready_replicas=min(ready, total), total_replicas=total,
                          sii_service={"ok": sii.result() == {"status": "ready", "version": SII_VERSION},
                                       "version": SII_VERSION})
        return result

    def create_session(self, payload):
        if not isinstance(payload, dict):
            raise WebError("请求必须是 JSON 对象")
        name = payload.get("model", next(iter(self.models)))
        if not isinstance(name, str) or name not in self.models:
            raise WebError("未知模型")
        system = payload.get("system", DEFAULT_SYSTEM)
        thinking = payload.get("thinking", True)
        temperature = payload.get("temperature", 1.0)
        max_calls = payload.get("max_calls", 8)
        if not isinstance(system, str) or len(system) > 20000:
            raise WebError("系统提示词必须是 20000 字符以内的文本")
        if type(thinking) is not bool:
            raise WebError("thinking 必须是布尔值")
        if (type(temperature) not in {int, float} or not math.isfinite(temperature)
                or not 0 <= temperature <= 2):
            raise WebError("temperature 必须在 0 到 2 之间")
        if type(max_calls) is not int or not 1 <= max_calls <= 32:
            raise WebError("每轮最大模型调用次数必须在 1 到 32 之间")
        expert = make_sii_image_tool(service_url=self.image_service_url)
        available = {expert.name: expert}
        names = payload.get("tools", list(available))
        if (not isinstance(names, list) or not all(isinstance(key, str) and key in available for key in names)
                or len(set(names)) != len(names)):
            raise WebError("工具列表无效")
        selected = [available[key] for key in names]
        if SII_IMAGE_TOOL in names:
            system = with_tool_confidence(system)
            if len(system)>20000:
                raise WebError('系统提示词含置信度说明后不能超过20000字符')
        config = {"model": name, "system": system, "thinking": thinking, "temperature": temperature,
                  "max_calls": max_calls, "tools": names}

        def model_config(alias):
            result = copy.deepcopy(self.models[alias])
            result["temperature"] = temperature
            result["chat_template_kwargs"] = {**result.get("chat_template_kwargs", {}), "enable_thinking": thinking}
            return result

        model = self.model_factory(name, model_config(name), 600)
        session = WebSession(self, config, model, selected)
        with self.lock:
            self.sessions[session.id] = session
        return session.snapshot()

    def _folder(self, session_id):
        if not re.fullmatch(r"\d{8}T\d{6}-[a-f0-9]{8}", session_id):
            raise WebError("会话不存在", 404)
        folder = self.runs_root / session_id
        if not (folder / "manifest.json").is_file():
            raise WebError("会话不存在", 404)
        return folder

    def get_session(self, session_id, after=0):
        if type(after) is not int or after < 0:
            raise WebError("事件序号无效")
        with self.lock:
            session = self.sessions.get(session_id)
        if session:
            return session.snapshot(after)
        folder = self._folder(session_id)
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        events = _json_lines(folder / "trace.jsonl")
        history = json.loads((folder / "messages.json").read_text(encoding="utf-8")).get("session", [])
        return {"id": session_id, "title": manifest.get("title", session_id), "status": "archived",
                "created_at": manifest.get("created_at"), "model": manifest["model"],
                "config": manifest.get("ui_config", {}), "run_dir": str(folder),
                "effective_system": history[0].get("content", "") if history else "",
                "events": [event for event in events if event["sequence"] > after],
                "last_sequence": max((event["sequence"] for event in events), default=0)}

    def list_sessions(self):
        rows = []
        for path in sorted(self.runs_root.glob("*/manifest.json"), reverse=True)[:100]:
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
                if manifest.get("mode") != "web":
                    continue
                key = manifest["run_id"]
                with self.lock:
                    session = self.sessions.get(key)
                rows.append({"id": key, "title": manifest.get("title", key),
                             "status": session.snapshot()["status"] if session else "archived",
                             "created_at": manifest.get("created_at"), "model": manifest["model"]})
            except (OSError, ValueError, KeyError):
                continue
        return {"sessions": rows, "active": self.medagentbench.list_runs()["active"] + self.medagentbench_search.list_runs()["active"]}

    def send_message(self, session_id, payload):
        with self.lock:
            session = self.sessions.get(session_id)
        if not session:
            self._folder(session_id)
            raise WebError("历史会话仅可查看，请新建会话", 409)
        if session.recorder.manifest.get("tool_test_run"):
            raise WebError("工具测试会话仅供查看，请从工具测试页创建新测试", 409)
        if session.recorder.manifest.get("medthink_case"):
            raise WebError("病例测试会话仅供查看，请从病例测试页重新运行", 409)
        if not isinstance(payload, dict):
            raise WebError("请求必须是 JSON 对象")
        text = payload.get("text", "")
        if not isinstance(text, str) or len(text) > 100000:
            raise WebError("消息必须是 100000 字符以内的文本")
        prepared = self.prepare_images(payload)
        if payload.get("example"):
            text = text.strip() or "Describe the visible structures and uncertainty in this image in English. Use the image tool when inspection is needed."
        if not text.strip() and not prepared:
            raise WebError("请输入文字或添加图片")
        return session.submit(text, prepared)

    def prepare_images(self, payload):
        """Validate uploads before starting any model work, including test batches."""
        uploads = payload.get("images", [])
        if not isinstance(uploads, list) or len(uploads) > MAX_IMAGES:
            raise WebError("每次最多上传 4 张图片")
        prepared = [_image_bytes(item) for item in uploads]
        if payload.get("example"):
            if payload["example"] != "roco" or prepared:
                raise WebError("示例参数无效，请单独加载示例")
            path = self.config_path.parent / "datasets/rocov2_demo/artifacts/ROCOv2_2023_test_000001.jpg"
            if not path.is_file():
                raise WebError("ROCO 示例图片不存在", 404)
            prepared = [_image_bytes({"name": path.name, "data_url":
                "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")})]
        if sum(len(row[0]) for row in prepared) > MAX_IMAGE_BYTES:
            raise WebError("本次图片合计不能超过 24 MiB", 413)
        return prepared

    def export_session(self, session_id):
        folder = self._folder(session_id)
        with self.lock:
            session = self.sessions.get(session_id)
        lock = session.lock if session else threading.RLock()
        with lock:
            return {"manifest": json.loads((folder / "manifest.json").read_text(encoding="utf-8")),
                    "messages": json.loads((folder / "messages.json").read_text(encoding="utf-8")),
                    "trace": _json_lines(folder / "trace.jsonl"),
                    "diagnostics": _json_lines(folder / "diagnostics.jsonl")}

    def image_file(self, session_id, image_id):
        data = self.export_session(session_id)["manifest"].get("images", {})
        if image_id not in data:
            raise WebError("图片不存在", 404)
        path = Path(data[image_id]["file"]).resolve()
        if path.parent != (self._folder(session_id) / "uploads").resolve() or not path.is_file():
            raise WebError("图片不存在", 404)
        return path


def create_server(app, host="127.0.0.1", port=7860):
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("测试 UI 仅监听本机 127.0.0.1")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def _respond(self, value, status=200, content_type="application/json; charset=utf-8", filename=None):
            body = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(body)

        def _check_origin(self):
            allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            if self.headers.get("Host") not in allowed:
                raise WebError("仅接受本机访问", 403)
            origin = self.headers.get("Origin")
            if origin and origin not in {"http://" + value for value in allowed}:
                raise WebError("不允许跨站请求", 403)
            if self.command == "POST" and self.headers.get("Sec-Fetch-Site") == "cross-site":
                raise WebError("不允许跨站请求", 403)

        def _route(self):
            self._check_origin()
            parsed = urlsplit(self.path)
            path = parsed.path
            payload = None
            if self.command == "POST":
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    raise WebError("请使用 application/json", 415)
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                except ValueError as exc:
                    raise WebError("请求长度无效") from exc
                if not 0 < size <= MAX_BODY:
                    raise WebError("请求过大或为空", 413)
                try:
                    payload = json.loads(self.rfile.read(size))
                except (ValueError, UnicodeError) as exc:
                    raise WebError("无效 JSON") from exc
            if self.command == "GET" and path in {"/", "/tools", "/tools/", "/medthink", "/medthink/", "/search", "/search/", "/app.js", "/styles.css", "/static/app.js", "/static/styles.css", "/tools.js", "/tools.css", "/medthink.js", "/medthink.css", "/search.js", "/search.css"}:
                file = STATIC / ({"/": "index.html", "/tools": "tools.html", "/tools/": "tools.html",
                                  "/medthink": "medthink.html", "/medthink/": "medthink.html",
                                  "/search": "search.html", "/search/": "search.html"}.get(path) or path.rsplit("/", 1)[-1])
                content_type = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}[file.suffix]
                return self._respond(file.read_bytes(), content_type=content_type + "; charset=utf-8")
            if self.command == "GET" and path == "/api/config":
                return self._respond(app.get_config())
            if self.command == "GET" and path in {"/medagentbench/search", "/medagentbench/search/", "/medagentbench-search.js", "/medagentbench-search.css"}:
                file = STATIC / ("medagentbench-search.html" if path.rstrip("/") == "/medagentbench/search" else path[1:])
                mime = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}[file.suffix]
                return self._respond(file.read_bytes(), content_type=mime + "; charset=utf-8")
            if path.startswith("/api/medagentbench-search/"):
                lab = app.medagentbench_search
                tail = path[len("/api/medagentbench-search/"):]
                if tail.startswith("search/"):
                    from .web_medagentbench_search_view import SearchView
                    view=SearchView(lab); part=tail[len("search/"):]
                    if self.command == "GET" and part == "config": return self._respond(view.config())
                    if self.command == "GET" and part == "cases": return self._respond(view.cases())
                    if self.command == "GET" and part.startswith("cases/"): return self._respond(view.cases(part[6:]))
                    if part == "runs": return self._respond(view.listing() if self.command == "GET" else view.start(payload),200 if self.command == "GET" else 202)
                    match=re.fullmatch(r"runs/([^/]+)(?:/(input|stop|export|events)(?:/(\d+))?)?",part)
                    if match:
                        key,action,sequence=match.groups()
                        if self.command == "POST" and action == "stop": return self._respond(view.stop(key),202)
                        if self.command == "GET":
                            if action == "input": return self._respond(view.input(key))
                            if action == "events" and sequence: return self._respond(view.detail(key,int(sequence)))
                            if action == "export": return self._respond(view.export(key),content_type="application/zip",filename="medagentbench-search.zip")
                            if action is None: return self._respond(view.snapshot(key,parse_qs(parsed.query).get("after",[0])[0],parse_qs(parsed.query).get("limit",[200])[0]))
                if self.command == "GET" and tail == "config": return self._respond(lab.config())
                if self.command == "GET" and tail == "cases": return self._respond(lab.list_cases(task="task9"))
                if self.command == "GET" and tail == "batches": return self._respond(lab.batches())
                match = re.fullmatch(r"batches/(medagentbench_task9_search_\d{8}_\d{6})(?:/jobs/([a-z_]+)/(\d)/(task9_\d+)(?:/events/(\d+))?)?", tail)
                if self.command == "GET" and match:
                    key, metric, depth, case_id, sequence = match.groups()
                    return self._respond(lab.job(key,metric,int(depth),case_id,int(sequence) if sequence else None) if metric else lab.batch(key))
                if tail == "runs": return self._respond(lab.list_runs() if self.command == "GET" else lab.start(payload),200 if self.command == "GET" else 202)
                match = re.fullmatch(r"runs/([^/]+)(?:/(control|export|events)(?:/(\d+))?)?", tail)
                if match:
                    key, action, sequence = match.groups()
                    if self.command == "POST" and action == "control": return self._respond(lab.control(key,payload),202)
                    if self.command == "GET":
                        if action == "export": return self._respond(lab.export(key),content_type="application/zip",filename=f"medagentbench-search-{key}.zip")
                        if action == "events" and sequence: return self._respond(lab.detail(key,int(sequence)))
                        if action is None: return self._respond(lab.get(key))
            if self.command == "GET" and path in {"/medagentbench", "/medagentbench/", "/medagentbench.js", "/medagentbench.css"}:
                file = STATIC / ("medagentbench.html" if path.rstrip("/") == "/medagentbench" else path[1:])
                mime = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}[file.suffix]
                return self._respond(file.read_bytes(), content_type=mime + "; charset=utf-8")
            if path.startswith("/api/medagentbench/"):
                lab = app.medagentbench
                tail = path[len("/api/medagentbench/"):]
                if self.command == "GET":
                    if tail == "config":
                        return self._respond(lab.config())
                    if tail == "health":
                        return self._respond(lab.health(refresh=True))
                    if tail == "cases":
                        q = parse_qs(parsed.query)
                        return self._respond(lab.list_cases(q.get("q", [""])[0], q.get("task", [""])[0]))
                    if tail.startswith("cases/"):
                        return self._respond(lab.case(tail[6:]))
                if tail == "runs":
                    return self._respond(lab.list_runs() if self.command == "GET" else lab.start(payload),
                                         200 if self.command == "GET" else 202)
                if self.command == "POST" and tail == "tool-test":
                    return self._respond(lab.tool_test(payload))
                match = re.fullmatch(r"runs/([^/]+)(?:/(control|export|events)(?:/(\d+))?)?", tail)
                if match:
                    key, action, sequence = match.groups()
                    if self.command == "POST" and action == "control":
                        return self._respond(lab.control(key, payload), 202)
                    if self.command == "GET":
                        if action == "export":
                            return self._respond(lab.export(key), content_type="application/zip", filename=f"medagentbench-{key}.zip")
                        if action == "events" and sequence and int(sequence) > 0:
                            return self._respond(lab.detail(key, int(sequence)))
                        if action is None:
                            return self._respond(lab.get(key))
            if self.command == "GET" and path == "/api/health":
                return self._respond(app.health())
            if self.command == "GET" and path == "/api/search/config":
                return self._respond(app.search.config())
            if path == "/api/search/runs":
                return self._respond(app.search.list_runs() if self.command == "GET" else app.search.start(payload),
                                     200 if self.command == "GET" else 202)
            match = re.fullmatch(r"/api/search/runs/([^/]+)(?:/(input|stop|export|events)(?:/(\d+))?)?", path)
            if match:
                run_id, action, sequence = match.groups()
                if self.command == "POST" and action == "stop" and sequence is None:
                    return self._respond(app.search.cancel(run_id))
                if self.command == "GET":
                    if action == "events" and sequence is not None:
                        return self._respond(app.search.detail(run_id, int(sequence)))
                    if action == "input" and sequence is None:
                        return self._respond(app.search.initial_input(run_id))
                    if action == "export" and sequence is None:
                        import shutil
                        file = app.search.export(run_id)
                        self.send_response(200)
                        self.send_header("Content-Type", "application/zip")
                        self.send_header("Content-Length", str(file.stat().st_size))
                        self.send_header("Content-Disposition", f'attachment; filename="search-{run_id}.zip"')
                        self.end_headers()
                        with file.open("rb") as stream:
                            shutil.copyfileobj(stream, self.wfile)
                        return
                    if action is None:
                        query = parse_qs(parsed.query)
                        try:
                            after = int(query.get("after", ["0"])[0])
                            limit = int(query.get("limit", ["100"])[0])
                        except ValueError as exc:
                            raise WebError("无效事件游标") from exc
                        if after < 0 or not 1 <= limit <= 200:
                            raise WebError("无效事件游标或分页大小")
                        return self._respond(app.search.get(run_id, after, limit))
            if self.command == "GET" and path == "/api/medthink/cases":
                query = parse_qs(parsed.query).get("q", [""])[0]
                return self._respond(app.medthink.dataset.list_cases(query))
            match = re.fullmatch(r"/api/medthink/cases/([^/]+)(?:/(reference|images|options)(?:/(\d+))?)?", path)
            if self.command == "GET" and match:
                case_id, action, index = match.groups()
                if not action:
                    return self._respond(app.medthink.dataset.case(case_id))
                if action == "reference" and index is None:
                    return self._respond(app.medthink.dataset.reference(case_id))
                if action == 'options' and index is None:
                    return self._respond(app.medthink.dataset.options(case_id))
                if action == "images" and index is not None:
                    raw, suffix, _ = app.medthink.dataset.image(case_id, int(index))
                    return self._respond(raw, content_type="image/png" if suffix == ".png" else "image/jpeg")
            if path == "/api/medthink/runs":
                return self._respond(app.medthink.list_runs() if self.command == "GET" else app.medthink.start(payload),
                                     200 if self.command == "GET" else 202)
            match = re.fullmatch(r"/api/medthink/runs/([^/]+)(/export)?", path)
            if self.command == "GET" and match:
                run_id, exporting = match.groups()
                if exporting:
                    return self._respond(app.medthink.export(run_id), filename=f"medthink-{run_id}.json")
                return self._respond(app.medthink.get(run_id))
            if self.command == "GET" and path == "/api/tool-tests/config":
                return self._respond(app.tool_tests.config())
            if path == "/api/tool-tests":
                return self._respond(app.tool_tests.list_runs() if self.command == "GET" else app.tool_tests.start(payload),
                                     200 if self.command == "GET" else 202)
            match = re.fullmatch(r"/api/tool-tests/([^/]+)(/export)?", path)
            if self.command == "GET" and match:
                run_id, exporting = match.groups()
                if exporting:
                    return self._respond(app.tool_tests.export(run_id), filename=f"ama-tools-{run_id}.json")
                return self._respond(app.tool_tests.get(run_id))
            if path == "/api/sessions":
                return self._respond(app.list_sessions() if self.command == "GET" else app.create_session(payload),
                                     200 if self.command == "GET" else 201)
            match = re.fullmatch(r"/api/sessions/([^/]+)(?:/(messages|export|images)(?:/([^/]+))?)?", path)
            if match:
                session_id, action, image_id = match.groups()
                if self.command == "GET" and not action:
                    try:
                        after = int(parse_qs(parsed.query).get("after", ["0"])[0])
                    except ValueError as exc:
                        raise WebError("事件序号无效") from exc
                    return self._respond(app.get_session(session_id, after))
                if self.command == "POST" and action == "messages" and not image_id:
                    return self._respond(app.send_message(session_id, payload), 202)
                if self.command == "GET" and action == "export" and not image_id:
                    return self._respond(app.export_session(session_id), filename=f"ama-{session_id}.json")
                if self.command == "GET" and action == "images" and image_id:
                    file = app.image_file(session_id, image_id)
                    return self._respond(file.read_bytes(), content_type=mimetypes.guess_type(file.name)[0])
            raise WebError("页面或接口不存在", 404)

        def _handle(self):
            try:
                self._route()
            except WebError as exc:
                self._respond({"error": str(exc)}, exc.status)
            except (ValueError, KeyError) as exc:
                self._respond({"error": str(exc)}, 400)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                self._respond({"error": f"服务内部错误：{type(exc).__name__}"}, 500)

        do_GET = _handle
        do_POST = _handle

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    app.tool_tests.recover_interrupted()
    app.medthink.recover_interrupted()
    app.search.recover_interrupted()
    app.medagentbench.recover_interrupted()
    app.medagentbench_search.recover_interrupted()
    return server


def main(argv=None):
    from .cli import _load_dotenv

    parser = argparse.ArgumentParser(description="AMA local agent testing UI")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--config", type=Path, default=Path("ama.json"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs/ui"))
    args = parser.parse_args(argv)
    _load_dotenv()
    app = WebApp(args.config, args.runs_root)
    server = create_server(app, port=args.port)
    print(f"AMA Lab: http://127.0.0.1:{server.server_port}", flush=True)
    print(f"Records: {app.runs_root}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
