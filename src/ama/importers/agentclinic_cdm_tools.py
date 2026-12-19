"""Episode-bound deterministic tools for AgentClinic OpenQA."""
import json
from functools import lru_cache
from pathlib import Path

from ama.importers.agentclinic_cdm import _format_clinical_data
from ama.tools import Tool, ToolResult


@lru_cache(maxsize=2)
def _cases(folder: Path) -> dict:
    with (folder / "cases.jsonl").open(encoding="utf-8") as stream:
        return {row["id"]: row for row in map(json.loads, stream)}


def make_tools(dataset_dir: Path, episode_id: str) -> list[Tool]:
    dataset_dir = dataset_dir.resolve()
    case = _cases(dataset_dir)[episode_id]
    variant = case["variant"]
    empty_schema = {"type": "object", "properties": {}, "additionalProperties": False}

    if variant != "nejm":
        exams = {item["exam_id"]: item for item in case["examinations"]}
        tests = {item["test_id"]: item for item in case["tests"]}

        def list_examinations() -> ToolResult:
            catalog = [{"exam_id": eid, "name": item["name"]} for eid, item in exams.items()]
            return ToolResult(json.dumps({"examinations": catalog}, ensure_ascii=False))

        def get_examination(exam_id: str) -> ToolResult:
            if exam_id not in exams:
                raise ValueError("unknown examination ID; use list_examinations")
            item = exams[exam_id]
            return ToolResult(
                f"{item['name']}:\n{_format_clinical_data(item['findings'])}",
                evidence_ids=[exam_id],
            )

        def list_tests() -> ToolResult:
            catalog = [{"test_id": tid, "name": item["name"]} for tid, item in tests.items()]
            return ToolResult(json.dumps({"tests": catalog}, ensure_ascii=False))

        def get_test(test_id: str) -> ToolResult:
            if test_id not in tests:
                raise ValueError("unknown test ID; use list_tests")
            item = tests[test_id]
            return ToolResult(
                f"{item['name']}:\n{_format_clinical_data(item['results'])}",
                evidence_ids=[test_id],
            )

        return [
            Tool(
                "list_examinations",
                "List available physical examination sections and their exam_ids without revealing findings.",
                empty_schema,
                list_examinations,
            ),
            Tool(
                "get_examination",
                "Read one physical examination section by exam_id from list_examinations.",
                {
                    "type": "object",
                    "properties": {"exam_id": {"type": "string"}},
                    "required": ["exam_id"],
                    "additionalProperties": False,
                },
                get_examination,
            ),
            Tool(
                "list_tests",
                "List available diagnostic tests and their test_ids without revealing results.",
                empty_schema,
                list_tests,
            ),
            Tool(
                "get_test",
                "Read one diagnostic test result by test_id from list_tests.",
                {
                    "type": "object",
                    "properties": {"test_id": {"type": "string"}},
                    "required": ["test_id"],
                    "additionalProperties": False,
                },
                get_test,
            ),
        ]

    raw_images = case.get("images") or [
        {"image_id": "image-1", "file": case["image"], "modalities": ["clinical figure"]}
    ]
    images: dict[str, tuple[Path, list[str]]] = {}
    for item in raw_images:
        image_path = (dataset_dir / item["file"]).resolve()
        if dataset_dir not in image_path.parents or not image_path.is_file():
            raise ValueError(f"missing or unsafe NEJM image path: {item['file']}")
        images[item["image_id"]] = (image_path, list(item.get("modalities") or ["clinical figure"]))

    def exam_and_test_findings() -> ToolResult:
        return ToolResult(case["physical_exams"], evidence_ids=["exam-findings"])

    def list_imaging() -> ToolResult:
        catalog = [{"image_id": iid, "modalities": mods} for iid, (_, mods) in images.items()]
        return ToolResult(json.dumps({"images": catalog}, ensure_ascii=False))

    def request_image(image_id: str) -> ToolResult:
        if image_id not in images:
            raise ValueError("unknown image ID; use list_imaging")
        image_path, modalities = images[image_id]
        return ToolResult(
            text=f"Clinical image {image_id} ({', '.join(modalities)}).",
            images=[image_path],
            evidence_ids=[image_id],
        )

    return [
        Tool(
            "exam_and_test_findings",
            "Read the patient's recorded physical examination and test findings.",
            empty_schema,
            exam_and_test_findings,
        ),
        Tool(
            "list_imaging",
            "List available clinical images and their modalities without revealing image findings.",
            empty_schema,
            list_imaging,
        ),
        Tool(
            "request_image",
            "View one clinical image by image_id from list_imaging.",
            {
                "type": "object",
                "properties": {"image_id": {"type": "string"}},
                "required": ["image_id"],
                "additionalProperties": False,
            },
            request_image,
        ),
    ]
