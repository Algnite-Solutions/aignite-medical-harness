"""Project the other four AgentClinic branches into the existing AMA runner."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from ..catalog import REGISTRY
from ..data import validate_dataset
from ..recorder import write_json
from .agentclinic import INSTRUCTIONS, ROLE_FILE, TURN, VARIANT_SCORER, _write_rows, osce_fields

SOURCE_FILES = {
    "agentclinic-mimiciv": "agentclinic_mimiciv_reconstructed.jsonl",
    "agentclinic-spec": "agentclinic_spec_reconstructed.jsonl",
    "agentclinic-lang": "agentclinic_lang_reconstructed.jsonl",
    "agentclinic-nejm": "agentclinic_nejm_extended.jsonl",
}
LANGUAGES = {"en": "English", "zh": "Simplified Chinese", "hi": "Hindi", "ko": "Korean",
             "es": "Spanish", "fr": "French", "fa": "Persian"}
IMAGE_MANIFEST = "agentclinic_images.json"


def configure_cli(parser):
    parser.description = "Import AgentClinic evidence, tools, and isolated diagnosis targets."
    if parser.prog.endswith("agentclinic-nejm"):
        parser.add_argument("--images", type=Path, help="directory of downloaded NEJM JPEGs; defaults to adjacent images/")


def import_from_cli(args):
    return import_variant(args.import_kind, args.source, args.out, images=getattr(args, "images", None))


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected nonempty source text")
    return value.strip()


def _metadata(benchmark, row, line):
    metadata = {"source_line": line}
    if benchmark == "agentclinic-spec":
        metadata.update(specialty=_text(row["specialty"]), source_id=_text(row["id"]))
    if benchmark == "agentclinic-lang":
        metadata.update(language=_text(row["language"]), pair_id=_text(row["pair_id"]), source_id=_text(row["id"]))
        if metadata["language"] not in LANGUAGES:
            raise ValueError("unsupported AgentClinic language")
    return metadata


def _project_nejm(row, images, stage, case_id):
    choices = row["answers"]
    if not isinstance(choices, list) or not all(type(choice["correct"]) is bool for choice in choices):
        raise ValueError("invalid NEJM answer options")
    answers = [_text(option["text"]) for option in choices if option["correct"]]
    if len(answers) != 1:
        raise ValueError("expected exactly one reference diagnosis")
    source_key, = parse_qs(urlsplit(_text(row["image_url"])).query)["id"]
    if re.fullmatch(r"[A-Za-z0-9_-]+", source_key) is None:
        raise ValueError("invalid NEJM image ID")
    images_by_id = [path for path in images.glob(f"*_{source_key}.jpg") if path.is_file() and not path.is_symlink()]
    if len(images_by_id) != 1:
        raise ValueError("missing or ambiguous NEJM JPEG")
    media = images_by_id[0]
    with media.open("rb") as stream:
        if stream.read(3) != b"\xff\xd8\xff":
            raise ValueError("invalid NEJM JPEG signature")
    relative = f"artifacts/{case_id}.jpg"
    (stage / "artifacts").mkdir(exist_ok=True)
    shutil.copyfile(media, stage / relative)
    # The raw question includes findings and sometimes the full vignette. The
    # author's ScenarioNEJM exposes a generic prompt and retains the rest by role.
    opening = "What is the most likely diagnosis? Interview the patient for their presenting symptoms."
    return opening, answers[0], {"History": _text(row["patient_info"])}, {}, {"Findings": _text(row["physical_exams"])}, relative


def _splits(benchmark, metadata, ids):
    if benchmark != "agentclinic-lang":
        return {"all": ids, "pilot": ids[:REGISTRY[benchmark].sample_count]}
    by_pair = {}
    for row in metadata:
        entries = by_pair.setdefault(row["pair_id"], {})
        if row["language"] in entries:
            raise ValueError("duplicate language in an AgentClinic pair")
        entries[row["language"]] = row["id"]
    if any(set(group) != set(LANGUAGES) for group in by_pair.values()):
        raise ValueError("each AgentClinic-Lang pair must contain all seven languages")
    pairs = list(by_pair)
    if len(pairs) < 3:
        raise ValueError("Lang requires two full sample pairs and a separate development pair")
    return {"all": ids,
            "pilot": [by_pair[pair][code] for pair in pairs[:2] for code in LANGUAGES],
            "development": [by_pair[pairs[2]][code] for code in LANGUAGES],
            "evaluation": [by_pair[pair][code] for pair in (*pairs[:2], *pairs[3:]) for code in LANGUAGES]}


def import_variant(benchmark, source, out, *, images=None):
    if benchmark not in SOURCE_FILES:
        raise ValueError("unknown AgentClinic variant")
    source, out = Path(source), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"output already exists: {out}")
    if source.is_dir():
        source = source / SOURCE_FILES[benchmark]
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    images = Path(images) if images is not None else source.parent / "images"
    episodes, roles, targets, metadata = [], [], [], []
    image_hashes = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".agentclinic-", dir=out.parent) as temp:
        stage = Path(temp) / "data"
        stage.mkdir(mode=0o700 if benchmark == "agentclinic-mimiciv" else 0o755)
        for line, text in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
            if not text.strip():
                continue
            case_id = f"{benchmark}-{line:04d}"
            try:
                row = json.loads(text)
                meta = _metadata(benchmark, row, line)
                image_path = None
                if benchmark == "agentclinic-nejm":
                    opening, diagnosis, patient, exams, tests, image_path = _project_nejm(row, images, stage, case_id)
                    image_hashes[image_path] = hashlib.sha256((stage / image_path).read_bytes()).hexdigest()
                else:
                    opening, diagnosis, patient, exams, tests = osce_fields(row["OSCE_Examination"])
                if "source_id" in meta:
                    case_id = meta["source_id"]
                turn = {"id": TURN, "evidence": [{"id": "presentation", "type": "presenting_complaint", "text": opening}]}
                role = {"id": case_id, "patient": patient, "exams": exams, "tests": tests}
                if "language" in meta:
                    role["language"] = LANGUAGES[meta["language"]]
                    turn["observation"] = f"Conduct this consultation and final diagnosis in {role['language']}."
                if image_path:
                    role["image"] = image_path
                episodes.append({"id": case_id, "turns": [turn]})
                roles.append(role)
                metadata.append({"id": case_id, **meta})
                targets.append({"id": case_id, "turns": {TURN: {"answer": {"diagnosis": diagnosis}}}})
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{source.name}:{line}: invalid {benchmark} case: {exc}") from exc

        ids = [episode["id"] for episode in episodes]
        splits = _splits(benchmark, metadata, ids)
        catalog = REGISTRY[benchmark]
        if len(splits["pilot"]) != catalog.sample_count:
            raise ValueError(f"{benchmark} requires at least {catalog.sample_count} sample records")
        instructions = INSTRUCTIONS
        if benchmark == "agentclinic-nejm":
            instructions += "Call request_image to obtain the recorded clinical figure before diagnosis.\n"
        if benchmark == "agentclinic-mimiciv":
            instructions += "Physical examination may be unavailable. Use recorded data only.\n"
        report = {"source_file": source.name, "source_sha256": digest, "n_imported": len(ids), "benchmark": benchmark,
                  "pilot_ids": splits["pilot"], "scorer": VARIANT_SCORER, "image_release": "on_request" if image_hashes else None}
        source_report = source.parent / "build_report.json"
        if source_report.is_file():
            origin = json.loads(source_report.read_text(encoding="utf-8"))
            if origin.get("data_sha256") != digest:
                raise ValueError("reconstruction report does not match the input JSONL")
            report["source_provenance"] = {key: origin[key] for key in ("artifact_kind", "extraction_model", "translation_model") if key in origin}
        write_json(stage / "dataset.json", {"schema": "ama-dataset", "name": benchmark, "splits": splits})
        write_json(stage / "eval.json", {"scorer": VARIANT_SCORER})
        write_json(stage / "import_report.json", report)
        write_json(stage / "cohort-lock.json", {"schema": "ama-regression-cohort-v1", "benchmark": benchmark, "suite": "sample",
                   "version": catalog.sample_version, "scorer": VARIANT_SCORER, "episode_ids": splits["pilot"], "source_sha256": digest})
        _write_rows(stage / "episodes.jsonl", episodes)
        _write_rows(stage / ROLE_FILE, roles)
        _write_rows(stage / "targets.jsonl", targets)
        _write_rows(stage / "case_metadata.jsonl", metadata)
        (stage / "instructions.txt").write_text(instructions, encoding="utf-8")
        if image_hashes:
            write_json(stage / IMAGE_MANIFEST, image_hashes)
        errors = validate_dataset(stage)
        if errors:
            raise ValueError("invalid AgentClinic dataset: " + "; ".join(errors))
        if benchmark == "agentclinic-mimiciv":
            for file in stage.iterdir():
                file.chmod(0o600)
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"output already exists: {out}")
        stage.rename(out)
    return report
