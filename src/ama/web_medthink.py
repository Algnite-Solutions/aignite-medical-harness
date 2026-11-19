"""Local MedThinkVQA cases and isolated, recorded Agent evaluations.

Only an explicit input allowlist reaches the model. Reference answers, captions,
titles and discussion stay in the evaluation record, outside Agent history.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import threading

from .recorder import write_json
from .image_catalog import safe_image_metadata
from .confidence_guidance import with_tool_confidence

MEDTHINK_SYSTEM = with_tool_confidence(
    "You are a medical analysis agent. Answer in English by default. "
    "Use the provided information and available tools to answer the user's question. "
    "Original images are not provided by default; use their IDs with an appropriate tool to obtain textual observations. "
    "Verify uncertain claims with relevant evidence. Distinguish observations from hypotheses, "
    "cite only evidence actually obtained, and state uncertainty. Never invent findings, sources, or tool results."
)

QUESTION = "What is the most likely diagnosis based on the clinical history and available images? Explain the evidence, key differential diagnoses, and uncertainty."
ANSWER_INSTRUCTION = "Provide a short answer in English, without option letters. End with a separate line: Final diagnosis: <your diagnosis or insufficient evidence>."
MCQ_ANSWER_INSTRUCTION = ('Answer the multiple-choice question in English. Explain the key evidence, '
    'differentials, and uncertainty briefly. Choose exactly one of the supplied options. '
    'End with a separate line: Final option: <A, B, C, D, or E>.')


def choice_comparison(answer, reference):
    from .choice_extraction import recover_choice
    final = recover_choice(answer)
    expected = reference.get('correct_answer')
    valid = isinstance(expected, str) and len(expected) == 1 and expected in 'ABCDE'
    return {'method': 'explicit_final_option', 'predicted_choice': final.answer if final else None,
            'expected_choice': expected if valid else None,
            'correct': final.answer == expected if final and valid else None,
            'note': '仅按明确的最终选项字母对照标准选项；不从诊断正文或标准答案推测选项。'}


def short_answer_comparison(answer, reference):
    matches = []
    lines = (answer or "").splitlines()
    for index, line in enumerate(lines):
        # Heading markers are presentation, not part of the diagnosis label.
        plain = re.sub(r"^#{1,6}[ \t]+", "", line.strip()).strip("*").strip()
        match = re.fullmatch(r"(?:Final diagnosis|最终诊断)\s*[：:]\s*(.*)", plain, re.IGNORECASE)
        if match:
            diagnosis = match[1].strip().strip("*").strip()
            if not diagnosis:
                # An explicit empty label may put its value on the next text line.
                # Never search later sections or infer an answer from the reference.
                following = next((value.strip() for value in lines[index + 1:] if value.strip()), "")
                if following and not re.match(r"^(?:#{1,6}[ \t]|[-*+][ \t]|\d+[.)][ \t]|>|```|~~~)", following):
                    candidate = following.strip("*").strip()
                    if not candidate.endswith((":", "：")) and not re.match(r"(?:Final diagnosis|最终诊断)\s*[：:]", candidate, re.I):
                        diagnosis = candidate
            if diagnosis:
                matches.append(diagnosis)
    diagnosis = matches[-1] if matches else None
    return {"method": "manual_short_answer", "predicted_diagnosis": diagnosis,
            "reference_diagnosis": reference["correct_answer_text"], "correct": None,
            "note": "简答题仅展示标准诊断与讨论供人工评阅，不用字面匹配判断诊断对错。"}


def now():
    return datetime.now(timezone.utc).isoformat()


def error(message, status=400):
    from .web import WebError
    return WebError(message, status)


class MedThinkDataset:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.RLock()
        self.index = None
        self.cache = OrderedDict()
        self.reader = None
        self.sha256 = None

    def _load(self):
        if not self.path.is_file():
            raise error("未找到 datasets/MedThinkVQA/test.parquet", 404)
        if self.index is not None:
            return
        try:
            import pyarrow
            import pyarrow.parquet as pq
            if int(pyarrow.__version__.split(".")[0]) < 23:
                raise ImportError("需要 PyArrow 23 或更新版本")
        except ImportError as exc:
            raise error('病例测试需要 PyArrow >= 23；请安装项目的 .[web] 依赖后重启。', 503) from exc
        reader = pq.ParquetFile(self.path)
        fields = ["title", "CLINICAL_HISTORY", "image_count", "is_longitudinal"]
        rows = reader.read(columns=fields).to_pylist()
        self.index = [{"id": f"medthink-test-{i + 1:06d}", "number": i + 1,
                       "title": row.get("title") or f"病例 {i + 1}",
                       "clinical_history": row.get("CLINICAL_HISTORY") or "",
                       "image_count": row.get("image_count") or 0,
                       "is_longitudinal": bool(row.get("is_longitudinal"))}
                      for i, row in enumerate(rows)]
        self.reader = reader

    def list_cases(self, query=""):
        with self.lock:
            self._load()
            query = query.strip().casefold()
            rows = [row for row in self.index if not query or query in
                    f"{row['number']} {row['id']} {row['title']} {row['clinical_history']}".casefold()]
            return {"dataset": "MedThinkVQA", "split": "test", "total": len(self.index),
                    "cases": [{**{key: value for key, value in row.items() if key != "clinical_history"},
                               "search_text": row["clinical_history"]} for row in rows]}

    def row(self, case_id):
        with self.lock:
            self._load()
            if not isinstance(case_id, str) or not re.fullmatch(r"medthink-test-\d{6}", case_id):
                raise error("病例不存在", 404)
            index = int(case_id.rsplit("-", 1)[-1]) - 1
            if not 0 <= index < len(self.index):
                raise error("病例不存在", 404)
            if case_id not in self.cache:
                offset = index
                for group in range(self.reader.metadata.num_row_groups):
                    count = self.reader.metadata.row_group(group).num_rows
                    if offset < count:
                        row = self.reader.read_row_group(group).slice(offset, 1).to_pylist()[0]
                        self.cache[case_id] = row
                        break
                    offset -= count
                while len(self.cache) > 3:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(case_id)
            return self.cache[case_id]

    @staticmethod
    def slots(row):
        return [int(key[6:]) for key in row if re.fullmatch(r"image_\d{2}", key)
                and isinstance(row[key], dict) and row[key].get("bytes")]

    def case(self, case_id):
        row = self.row(case_id)
        slots = self.slots(row)
        images = [{"index": slot, "label": f"影像 {slot:02d}",
                   **safe_image_metadata({'modality':row.get(f'image_{slot:02d}_modality'),
                                          'sub_modality':row.get(f'image_{slot:02d}_sub_modality')}),
                   "size_bytes": len(row[f"image_{slot:02d}"]["bytes"]),
                   "url": f"/api/medthink/cases/{case_id}/images/{slot}"} for slot in slots]
        return {"id": case_id, "number": int(case_id.rsplit("-", 1)[-1]),
                "clinical_history": row.get("CLINICAL_HISTORY") or "",
                "imaging_findings": row.get("IMAGING_FINDINGS") or "",
                "question": QUESTION, "is_longitudinal": bool(row.get("is_longitudinal")),
                "timepoint_count": row.get("timepoint_count"), "interval_text": row.get("interval_text") or "",
                "declared_image_count": row.get("image_count"), "images": images}

    def reference(self, case_id):
        row = self.row(case_id)
        return {key: row.get(key) or "" for key in
                ("title", "correct_answer", "correct_answer_text", "discussion", "ICD Chapter", "ICD Block", "ICD Category")}

    def options(self, case_id):
        values = self.row(case_id).get('options')
        if (not isinstance(values, dict) or set(values) != set('ABCDE')
                or any(not isinstance(v, str) or not v.strip() for v in values.values())):
            raise error('本例缺少完整的原始 A–E 选项', 422)
        return {k: values[k] for k in 'ABCDE'}

    def image(self, case_id, index):
        from PIL import Image, UnidentifiedImageError
        row = self.row(case_id)
        if type(index) is not int or index not in self.slots(row):
            raise error("病例图片不存在", 404)
        raw = row[f"image_{index:02d}"]["bytes"]
        try:
            with Image.open(BytesIO(raw)) as picture:
                if picture.width * picture.height > 40_000_000:
                    raise error("病例图片超过 4000 万像素", 413)
                if picture.format in {"PNG", "JPEG"}:
                    suffix = ".png" if picture.format == "PNG" else ".jpg"
                    picture.verify()
                else:
                    output = BytesIO()
                    picture.convert("RGB").save(output, "PNG")
                    raw, suffix = output.getvalue(), ".png"
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise error("无法解码病例图片", 422) from exc
        return raw, suffix, f"medthink-image-{index:02d}{suffix}"

    def fingerprint(self):
        with self.lock:
            if self.sha256 is None:
                hasher = hashlib.sha256()
                with self.path.open("rb") as stream:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        hasher.update(block)
                self.sha256 = hasher.hexdigest()
            return self.sha256


class MedThinkLab:
    def __init__(self, app):
        self.app = app
        test_parquet = os.environ.get("AMA_MEDTHINK_TEST_PARQUET")
        path = (Path(test_parquet).expanduser() if test_parquet else
                app.config_path.parent / "datasets/MedThinkVQA/test.parquet")
        self.dataset = MedThinkDataset(path)
        self.root = app.runs_root / "medthink"
        self.root.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.active = None

    def _path(self, run_id):
        if not isinstance(run_id, str) or not re.fullmatch(r"\d{8}T\d{6}-[a-f0-9]{8}", run_id):
            raise error("病例测试不存在", 404)
        path = self.root / run_id / "report.json"
        if not path.is_file():
            raise error("病例测试不存在", 404)
        return path

    def get(self, run_id):
        with self.lock:
            report = json.loads(self._path(run_id).read_text(encoding="utf-8"))
            request_path = self.app.runs_root / run_id / "initial_request.json"
            if request_path.is_file():
                report["initial_request"] = json.loads(request_path.read_text(encoding="utf-8"))
            return report

    def list_runs(self):
        with self.lock:
            runs = []
            for path in sorted(self.root.glob("*/report.json"), reverse=True)[:100]:
                report = json.loads(path.read_text(encoding="utf-8"))
                runs.append({key: report.get(key) for key in
                             ("id", "case_id", "case_number", "status", "created_at", "model", "comparison", "task_type")})
            return {"runs": runs, "active": self.active}

    def recover_interrupted(self):
        with self.lock:
            for path in self.root.glob("*/report.json"):
                report = json.loads(path.read_text(encoding="utf-8"))
                if report.get("status") == "running":
                    report.update(status="interrupted", finished_at=now(), error="服务重启，测试中断；请重新运行。")
                    write_json(path, report)

    def start(self, payload):
        from .web import MAX_IMAGE_BYTES
        if not isinstance(payload, dict):
            raise error("请求必须是 JSON 对象")
        case_id = payload.get("case_id")
        case = self.dataset.case(case_id)
        task_type = payload.get('task_type', 'short_answer')
        if task_type not in {'short_answer', 'multiple_choice'}:
            raise error('题型必须为 short_answer 或 multiple_choice')
        selected = payload.get("agent_image_indices", [])
        available = {image["index"] for image in case["images"]}
        if (not isinstance(selected, list) or len(selected) > 49
                or any(type(index) is not int or index not in available for index in selected)
                or len(set(selected)) != len(selected)):
            raise error("请选择这例病例的有效图片，最多 49 张，不能重复")
        selected = sorted(selected)
        tool_indices = sorted(available)
        include_findings = payload.get("include_findings", False)
        if type(include_findings) is not bool:
            raise error("include_findings 必须是布尔值")
        if include_findings:
            raise error('为避免诊断泄漏，病例影像描述不再允许拼入Agent输入')
        instruction = payload.get("instruction", "")
        if not isinstance(instruction, str) or len(instruction) > 10000:
            raise error("附加要求必须是 10000 字符以内的文本")
        pictures = [self.dataset.image(case_id, index) for index in tool_indices]
        if sum(len(raw) for raw, _, _ in pictures) > MAX_IMAGE_BYTES:
            raise error("病例原图合计超过 24 MiB；系统不会自动丢图", 413)
        prompt = f"Question:\n{QUESTION}\n\nClinical history:\n{case['clinical_history']}"
        if case["is_longitudinal"]:
            prompt += f"\n\nLongitudinal case. Number of timepoints: {case['timepoint_count']}; interval: {case['interval_text']}"
        prompt += "\n\n" + (MCQ_ANSWER_INSTRUCTION if task_type == 'multiple_choice' else ANSWER_INSTRUCTION)
        extra = []
        if task_type == 'multiple_choice':
            choices = self.dataset.options(case_id)
            extra.append('Answer options:\n' + '\n'.join(f'{k}. {choices[k]}' for k in 'ABCDE'))
        if instruction.strip():
            extra.append(instruction.strip())
        if extra:
            prompt += "\n\nAdditional instructions:\n" + '\n\n'.join(extra)
        config = copy.deepcopy(payload.get("config", {}))
        if not isinstance(config, dict):
            raise error("Agent 配置必须是 JSON 对象")
        config.setdefault("system", MEDTHINK_SYSTEM)
        config.setdefault("max_calls", 32)
        base_system = config["system"]
        if not isinstance(base_system, str):
            raise error("系统提示词必须是文本")
        tool_policy = "autonomous"
        reference = self.dataset.reference(case_id)
        metadata_by_index = {item['index']:safe_image_metadata(item) for item in case['images']}
        image_metadata = {f'image-{i+1}':metadata_by_index[index] for i,index in enumerate(tool_indices)}
        with self.lock:
            if self.active:
                raise error("已有病例测试正在运行，请等待完成", 409)
            snapshot = self.app.create_session(config)
            session = self.app.sessions[snapshot["id"]]
            contextual = task_type == 'multiple_choice' and getattr(self.app, 'context_image_service_url', None)
            caption_quality = getattr(self.app, 'image_service_profile', '') == 'medthink_caption_quality_v1'
            if caption_quality:
                from .image_service import ImageServiceClient, CaseImageMetadataClient
                from .domain_expert_tools import is_domain_expert
                for name, tool in session.agent.tools.items():
                    if is_domain_expert(name):
                        tool.on_images.__self__.service = CaseImageMetadataClient(
                            ImageServiceClient(self.app.image_service_url), image_metadata)
            elif contextual:
                from .image_service import ImageServiceClient, CaseContextImageClient
                from .domain_expert_tools import is_domain_expert
                for name, tool in session.agent.tools.items():
                    if not is_domain_expert(name):
                        continue
                    analyzer = tool.on_images.__self__
                    analyzer.service = CaseContextImageClient(ImageServiceClient(contextual), prompt, image_metadata)
                    domain = name.removesuffix('_expert_with_confidence')
                    tool.description = (f'Consult the {domain} visual expert. Pass exactly one released image ID '
                        'and a focused question. The remote expert reads the original image and returns its answer '
                        'and analysis. The original question, clinical history, answer options, and controlled '
                        'image modality metadata are supplied automatically. Modality mismatch is advisory; '
                        'this tool does not auto-route. Each call is independent. Identical requests reuse cached results.'
                        ' It also returns confidence: the estimated probability that its answer '
                        'is correct (0–1, or null if unavailable). This estimate can be wrong and its calibration '
                        'may not transfer to the current question.')
            folder = self.root / session.id
            folder.mkdir()
            report = {"id": session.id, "schema_version": 4, "task_type": task_type, "prompt_language": "en",
                      "session_id": session.id, "case_id": case_id,
                      "case_number": case["number"], "dataset": "MedThinkVQA", "split": "test",
                      "source_path": str(self.dataset.path), "source_sha256": self.dataset.fingerprint(),
                      "created_at": now(), "status": "running", "model": session.config["model"],
                      "config": copy.deepcopy(session.config), "run_dir": str(session.recorder.run_dir),
                      "effective_system": session.agent.history[0]["content"],
                      "base_system": base_system,
                      "tool_definitions": [tool.definition() for tool in session.agent.tools.values()],
                      "tool_policy": tool_policy, "model_timeout_seconds": session.agent.model.timeout,
                      "vision_tool_enabled": any(t.on_images for t in session.agent.tools.values()),
                      "image_delivery": "mixed" if selected else "tool_only",
                      "visual_context_flow": 'single_image_caption_with_safe_modality_only' if caption_quality else
                          'automatic_original_clinical_input_and_options' if contextual else 'caller_query',
                      "agent_image_indices": selected,
                      "image_indices": tool_indices, "total_images": len(case["images"]),
                      "include_findings": include_findings, "instruction": instruction,
                      "prompt": prompt, "reference": reference, "comparison": None, "answer": None,
                      "image_mapping": [{"evidence_id": f"image-{i + 1}", "source_image_index": index,
                                         **image_metadata[f'image-{i+1}'],
                                         "sent_to_agent": index in selected,
                                         "sha256": hashlib.sha256(pictures[i][0]).hexdigest()}
                                        for i, index in enumerate(tool_indices)]}
            with session.lock:
                session.title = f"MedThinkVQA · 病例 {case['number']:03d}"
                session.recorder.manifest.update(input_mode="medthinkvqa",
                    dataset_dir=str(self.dataset.path.parent), medthink_case={"case_id": case_id,
                    "report": str(folder / "report.json"), "source_sha256": report["source_sha256"],
                    "image_indices": tool_indices, "agent_image_indices": selected, "include_findings": include_findings})
                session._save_manifest()
            write_json(folder / "report.json", report)
            self.active = session.id
            try:
                session.submit(prompt, pictures, image_metadata=image_metadata,
                               direct_image_ids={row["evidence_id"] for row in report["image_mapping"]
                                                                  if row["sent_to_agent"]})
            except Exception:
                report.update(status="failed", error="提交病例失败", finished_at=now())
                write_json(folder / "report.json", report)
                self.active = None
                raise
            threading.Thread(target=self._finish, args=(session, report), daemon=True,
                             name=f"medthink-{session.id}").start()
            return copy.deepcopy(report)

    def _finish(self, session, report):
        session.completed.wait()
        try:
            exported = self.app.export_session(session.id)
            end = next((event for event in reversed(exported["trace"]) if event["kind"] == "turn_end"), {})
            if end.get("error") or end.get("status") != "idle":
                report.update(status="failed", error=end.get("error", "Agent 未完成回答"))
            else:
                compare = choice_comparison if report.get('task_type') == 'multiple_choice' else short_answer_comparison
                report.update(status="completed", answer=end["answer"], comparison=compare(end["answer"], report["reference"]))
            calls = [event for event in exported["trace"] if event["kind"] == "tool_call"]
            report["tool_call_count"] = len(calls)
            report["tool_requirement_met"] = None  # Autonomous tools have no mandatory-call condition.
            readers = {name for name, tool in session.agent.tools.items() if tool.on_images}
            report["vision_tool_called"] = any(call.get("name") in readers for call in calls)
            read_ids = {key for event in exported["trace"] if event["kind"] == "tool_result"
                        and event.get("name") in readers and event.get("metadata", {}).get("status") == "completed"
                        for key in event["metadata"].get("image_ids", [])}
            report["images_read"] = sorted(read_ids)
            direct_ids = {row["evidence_id"] for row in report["image_mapping"] if row.get("sent_to_agent")}
            report["unread_image_ids"] = [row["evidence_id"] for row in report["image_mapping"]
                                          if row["evidence_id"] not in read_ids | direct_ids]
        except Exception as exc:
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            with self.lock:
                report["finished_at"] = now()
                write_json(self._path(report["id"]), report)
                self.active = None

    def export(self, run_id):
        report = self.get(run_id)
        return {"report": report, "session": self.app.export_session(report["session_id"])}
