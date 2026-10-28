"""MedHEB similar-image retrieval: --tools src/ama/image_search_tools.py.

Only the retrieval API is contacted. Paths refer to server-prepared JPEGs.
Episode binding reads local observation images to resolve their SHA256;
images are never uploaded and the client does not connect to Qdrant.
"""
from __future__ import annotations

import hashlib
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from ama.tools import Tool, ToolResult


TIMEOUT = 180
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_IMAGE_PATH = re.compile(r"files/p\d{2}/p(?P<patient>\d+)/s(?P<study>\d+)/(?P<image>[A-Za-z0-9-]+)\.jpg")
_HTTP_ERRORS = {400: "invalid_request_or_image", 401: "unauthorized", 404: "not_found", 503: "retrieval_failed"}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # The service contract has no redirects; never forward its API key elsewhere.
        return None


def _image_path(value: str):
    if not isinstance(value, str) or not 1 <= len(value) <= 512:
        raise ValueError("image_path must be a server-relative JPEG path of 1-512 characters")
    matched = _IMAGE_PATH.fullmatch(value)
    if matched is None:
        raise ValueError("image_path must use files/pXX/pPATIENT_ID/sSTUDY_ID/IMAGE_ID.jpg")
    return matched


def _configuration() -> tuple[str, str]:
    base = os.environ.get("MEDHEB_SEARCH_URL", "http://127.0.0.1:8766").rstrip("/")
    try:
        parsed = urlsplit(base)
        port = parsed.port
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None
                or parsed.password is not None or parsed.query or parsed.fragment
                or any(char.isspace() for char in base) or port == 0):
            raise ValueError
    except ValueError:
        raise ValueError("MEDHEB_SEARCH_URL must be an HTTP(S) API base URL without credentials, query or fragment") from None
    key = os.environ.get("MEDHEB_SEARCH_KEY", "").strip()
    if not key and os.environ.get("MEDHEB_SEARCH_KEY_FILE"):
        try:
            with Path(os.environ["MEDHEB_SEARCH_KEY_FILE"]).expanduser().open(encoding="utf-8") as stream:
                key = stream.read(4097).strip()
        except (OSError, UnicodeError):
            raise ValueError("Could not read MEDHEB_SEARCH_KEY_FILE") from None
    if not key:
        raise ValueError("Set MEDHEB_SEARCH_KEY or MEDHEB_SEARCH_KEY_FILE")
    if len(key) > 4096 or any(ord(char) < 33 or ord(char) > 126 for char in key):
        raise ValueError("Search API key must be a nonempty printable ASCII value without whitespace")
    return base, key


def _number(value, *, minimum: float, maximum: float = math.inf) -> bool:
    try:
        return type(value) in {int, float} and math.isfinite(value) and minimum <= value <= maximum
    except OverflowError:
        return False


def _relative_path(value) -> bool:
    return (isinstance(value, str) and bool(value) and not value.startswith("/")
            and not any(char in value for char in ("\\", ":", "\x00"))
            and all(part not in {"", ".", ".."} for part in value.split("/")))


def _report_source(value) -> bool:
    """Validate provenance only; never open archive members on the client."""
    if isinstance(value, str) and value.startswith("archive:"):
        archive, separator, member = value[len("archive:"):].partition("!/")
        return (bool(separator) and _relative_path(archive) and archive.endswith(".zip")
                and _relative_path(member) and "!" not in archive + member)
    return _relative_path(value)


def _validate_response(data, *, top_k: int, query_path: str, dataset=None, modality=None) -> list[str]:
    if isinstance(data, dict) and data.get("api_version") == 2:
        return _validate_scoped_response(data, top_k=top_k, query_path=query_path, dataset=dataset, modality=modality)
    if dataset is not None or modality is not None:
        raise ValueError("Scoped requests require API v2")
    if (not isinstance(data, dict) or data.get("similarity") != "cosine"
            or data.get("same_patient_excluded") is not True or data.get("identical_image_excluded") is not True
            or not _number(data.get("elapsed_seconds"), minimum=0)
            or any(not isinstance(data.get(field), str) or not data[field].strip()
                   for field in ("model", "collection", "scope"))
            or not isinstance(data.get("results"), list) or len(data["results"]) > top_k):
        raise ValueError("Invalid search response")
    query = _image_path(query_path)
    evidence_ids, previous = [], math.inf
    for row in data["results"]:
        if (not isinstance(row, dict) or row.get("split") != "train"
                or any(not isinstance(row.get(field), str) or not row[field].strip()
                       for field in ("evidence_id", "study_id", "image_id"))
                or not isinstance(row.get("report"), str)
                or not _report_source(row.get("report_path"))
                or not _number(row.get("score"), minimum=-1, maximum=1)):
            raise ValueError("Invalid search result")
        reference = _image_path(row.get("image_path"))
        if (reference["patient"] == query["patient"] or row["image_path"] == query_path
                or reference["study"] != row["study_id"] or reference["image"] != row["image_id"]
                or row["evidence_id"] != f"mimic-train:{row['study_id']}" or row["score"] > previous):
            raise ValueError("Inconsistent search result")
        previous = row["score"]
        if row["evidence_id"] not in evidence_ids:
            evidence_ids.append(row["evidence_id"])
    return evidence_ids



MODALITIES = ["xray", "ct", "mri", "pathology", "microscopy", "dermoscopy", "oct", "fundus", "ultrasound", "endoscopy"]


def _selectors(dataset, modality):
    if dataset is not None and (not isinstance(dataset, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", dataset) is None):
        raise ValueError("dataset must be a known dataset name")
    if modality is not None and modality not in MODALITIES:
        raise ValueError("Unknown imaging modality")


def _validate_scoped_response(data, *, top_k, query_path, dataset, modality):
    query = _image_path(query_path)
    datasets, collections = data.get("datasets"), data.get("collections")
    if (not isinstance(datasets, list) or not datasets or any(not isinstance(x, str) or not x for x in datasets)
            or len(set(datasets)) != len(datasets) or not isinstance(collections, list) or len(collections) != len(datasets)
            or any(not isinstance(x, str) or not x for x in collections)
            or data.get("similarity") != "cosine" or data.get("deduplicated") is not True
            or data.get("same_patient_excluded") is not True or data.get("identical_image_excluded") is not True
            or data.get("allow_unpartitioned") is not False or data.get("query_dataset") != "MIMIC-CXR-JPG"
            or data.get("requested_dataset") != dataset or data.get("requested_modality") != modality
            or (dataset is not None and datasets != [dataset])
            or (dataset is None and modality is None and datasets != ["MIMIC-CXR-JPG"])
            or (modality is not None and data.get("modality") != modality)
            or not _number(data.get("elapsed_seconds"), minimum=0)
            or any(not isinstance(data.get(k), str) or not data[k] for k in ("model", "collection", "scope"))
            or not isinstance(data.get("results"), list) or len(data["results"]) > top_k):
        raise ValueError("Invalid scoped search response")
    expected = dict(zip(datasets, collections))
    evidence_ids, images, studies, reports, pixels = [], set(), set(), set(), set()
    previous = math.inf
    for row in data["results"]:
        if (not isinstance(row, dict) or row.get("dataset") not in expected
                or row.get("collection") != expected[row["dataset"]] or row.get("split") != "train"
                or row.get("usage_scope") != "train_reference" or row.get("duplicate_of")
                or any(not isinstance(row.get(k), str) or not row[k] for k in ("evidence_id", "image_id", "image_path", "annotation_type"))
                or re.fullmatch(r"[0-9a-f]{64}", row.get("image_sha256", "")) is None
                or not _number(row.get("score"), minimum=-1, maximum=1) or row["score"] > previous
                or (modality is not None and row.get("modality") != modality)):
            raise ValueError("Result violates requested source scope")
        if row["dataset"] == "MIMIC-CXR-JPG":
            ref = _image_path(row["image_path"])
            if (ref["patient"] == query["patient"] or ref["study"] != row.get("study_id")
                    or ref["image"] != row["image_id"] or row["evidence_id"] != f"mimic-train:{row['study_id']}"):
                raise ValueError("Inconsistent MIMIC reference")
        if row["annotation_type"] == "report":
            if not isinstance(row.get("report"), str) or not row["report"].strip() or not _report_source(row.get("report_path")):
                raise ValueError("Missing original paired report")
        elif row["annotation_type"] in {"class_label", "folder_class_label"}:
            if "labels" not in row and "label_from_folder" not in row:
                raise ValueError("Missing source class annotation")
        elif row["annotation_type"] in {"question_answer", "tissue_and_cell_category"}:
            if not isinstance(row.get("annotations"), list) or not row["annotations"]:
                raise ValueError("Missing source annotations")
        elif row["annotation_type"] not in {"image_only", "segmentation_source_reference"}:
            raise ValueError("Unknown annotation type")
        image = row["image_sha256"]
        study = (row["dataset"], row.get("patient_id"), row["study_id"]) if row.get("study_id") else None
        report = " ".join(row["report"].split()) if isinstance(row.get("report"), str) and row["report"].strip() else None
        pixel = row.get("decoded_pixel_sha256")
        if data.get("decoded_pixel_deduplication") is True and (not isinstance(pixel, str) or re.fullmatch(r"[0-9a-f]{64}", pixel) is None):
            raise ValueError("Missing decoded pixel identity")
        if image in images or (study and study in studies) or (report and report in reports) or (pixel and pixel in pixels):
            raise ValueError("Duplicate scoped result")
        images.add(image)
        if pixel: pixels.add(pixel)
        if study: studies.add(study)
        if report: reports.add(report)
        previous = row["score"]
        if row["evidence_id"] not in evidence_ids: evidence_ids.append(row["evidence_id"])
    return evidence_ids


def _error(code: str, *, http_status: int | None = None, message: str = "") -> ToolResult:
    result = {"error": code}
    if http_status is not None:
        result["http_status"] = http_status
    if message:
        result["message"] = message
    return ToolResult(json.dumps(result, ensure_ascii=False))


def image_search(image_path: str, top_k: int = 5, dataset: str | None = None, modality: str | None = None) -> ToolResult:
    """Return scoped train references with original annotations and provenance."""
    _image_path(image_path)
    if type(top_k) is not int or not 1 <= top_k <= 10:
        raise ValueError("top_k must be an integer between 1 and 10 (not a boolean)")
    _selectors(dataset, modality)
    payload = {"image_path": image_path, "top_k": top_k}
    if dataset is not None: payload["dataset"] = dataset
    if modality is not None: payload["modality"] = modality
    body = json.dumps(payload).encode("utf-8")
    if not 1 <= len(body) <= 4096:
        raise ValueError("Search request must contain 1-4096 bytes")
    try:
        base, key = _configuration()
    except ValueError as exc:
        return _error("client_configuration", message=str(exc))
    request = Request(base + "/search/image", data=body, method="POST", headers={
        "Content-Type": "application/json", "Content-Length": str(len(body)), "X-API-Key": key,
    })
    try:
        # Ignore proxy environment variables for the private API/SSH tunnel.
        opener = build_opener(ProxyHandler({}), _NoRedirect())
        with opener.open(request, timeout=TIMEOUT) as response:
            if response.status != 200:
                return _error(_HTTP_ERRORS.get(response.status, "http_error"), http_status=response.status)
            if response.headers.get_content_type() != "application/json":
                return _error("invalid_response")
            raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                return _error("response_too_large")
        data = json.loads(raw.decode("utf-8"))
        evidence_ids = _validate_response(data, top_k=top_k, query_path=image_path, dataset=dataset, modality=modality)
    except HTTPError as exc:
        # Check status first. Error bodies may be HTML and must not leak secrets.
        status = exc.code
        exc.close()
        return _error(_HTTP_ERRORS.get(status, "http_error"), http_status=status)
    except (URLError, OSError, HTTPException):
        return _error("transport_error", message="Search API connection failed, was interrupted or timed out")
    except (ValueError, UnicodeError, TypeError):
        return _error("invalid_response")
    return ToolResult(json.dumps(data, ensure_ascii=False), evidence_ids=evidence_ids)


TOOLS = [Tool(
    name="image_search",
    description=("Retrieve similar training images and original source annotations from the MedHEB API. "
                 "Supply an actual server-prepared MIMIC JPEG relative path, never a local path or URL. "
                 "Optional dataset and modality filters restrict references; both mean intersection. "
                 "Without filters the source is MIMIC-CXR-JPG. MedSigLIP encodes images, not whole reports. "
                 "Returns up to top_k deduplicated references with original reports, labels or Q&A, "
                 "source dataset, collection and cosine scores, not diagnostic probabilities. "
                 "Cite returned evidence IDs. Remote paths are provenance, not downloadable URLs."),
    parameters={"type": "object", "properties": {
        "image_path": {"type": "string", "minLength": 1, "maxLength": 512,
                       "description": "Actual prepared-manifest path: files/pXX/pPATIENT_ID/sSTUDY_ID/IMAGE_ID.jpg"},
        "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
        "dataset": {"type": "string", "minLength": 1, "maxLength": 128, "description": "Restrict references to this dataset. Defaults to query dataset when no modality is set."},
        "modality": {"type": "string", "enum": MODALITIES, "description": "Restrict references to this imaging modality; intersects dataset when both are given."},
    }, "required": ["image_path"], "additionalProperties": False},
    handler=image_search,
)]


def make_tools(dataset_dir: Path | None, episode_id: str | None, *,
               disabled_tools: frozenset[str] = frozenset()) -> list[Tool]:
    """Bind single-turn observation IDs to prepared paths by exact image bytes.

    Only episodes.jsonl and that episode's images are read; targets and private
    provenance are never used. Multi-turn release state is not available here.
    Calls for unmapped images fail locally, allowing other episodes/views to run.
    """
    if "image_search" in disabled_tools:
        return []
    if dataset_dir is None and episode_id is None:
        return TOOLS  # Explicit server paths remain available for manual use.
    if dataset_dir is None or episode_id is None:
        raise ValueError("Supply both dataset_dir and episode_id for image search")
    root = Path(dataset_dir).resolve()
    episode = None
    with (root / "episodes.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            candidate = json.loads(line)
            if candidate.get("id") == episode_id:
                episode = candidate
                break
    if episode is None or len(episode.get("turns", [])) != 1:
        raise ValueError("Image search binding requires an existing single-turn episode")
    lookup_file = os.environ.get("MEDHEB_QUERY_LOOKUP")
    if not lookup_file:
        raise ValueError("Set MEDHEB_QUERY_LOOKUP to the prepared SHA256-to-server-path JSON")
    try:
        lookup = json.loads(Path(lookup_file).expanduser().read_text(encoding="utf-8"))
        if not isinstance(lookup, dict):
            raise ValueError
        for digest, server_path in lookup.items():
            if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
                raise ValueError
            _image_path(server_path)
    except (OSError, UnicodeError, ValueError, TypeError):
        raise ValueError("Invalid MEDHEB_QUERY_LOOKUP; expected SHA256-to-server-path JSON") from None

    bound: dict[str, str | None] = {}
    for evidence in episode["turns"][0].get("evidence", []):
        if evidence.get("type") != "image":
            continue
        image_id, file = evidence.get("id"), evidence.get("file")
        if not isinstance(image_id, str) or not image_id.strip() or image_id in bound:
            raise ValueError("Observation image IDs must be nonempty and unique")
        if not _relative_path(file):
            raise ValueError("Unsafe observation image path")
        path = (root / file).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Observation image must be a file within the dataset")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        bound[image_id] = lookup.get(digest)
    if not bound:
        raise ValueError("No image observations in this episode")

    def search_observation(image_id: str, top_k: int = 5, dataset: str | None = None, modality: str | None = None) -> ToolResult:
        if not isinstance(image_id, str) or image_id not in bound:
            raise ValueError("image_id must refer to this episode observation")
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise ValueError("top_k must be an integer between 1 and 10 (not a boolean)")
        server_path = bound[image_id]
        if server_path is None:
            return _error("query_not_prepared", message="This observation image has no prepared server mapping")
        return image_search(server_path, top_k, dataset=dataset, modality=modality)

    return [Tool(
        name="image_search",
        description=("Retrieve similar training chest images and their paired original reports for an observed "
                     "image in this episode. Choose its image_id; the tool resolves the prepared server path. "
                     "Optional dataset/modality filters restrict reference sources (intersection when both are supplied). "
                     "Results contain original reports, labels, or Q&A as available, not invented reports. "
                     "References are other patients, not verified findings for this patient. Cosine scores are "
                     "not diagnostic confidence. Cite returned evidence IDs. An unprepared query returns an error."),
        parameters={"type": "object", "properties": {
            "image_id": {"type": "string", "enum": sorted(bound)},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
        "dataset": {"type": "string", "minLength": 1, "maxLength": 128, "description": "Restrict references to this dataset. Defaults to query dataset when no modality is set."},
        "modality": {"type": "string", "enum": MODALITIES, "description": "Restrict references to this imaging modality; intersects dataset when both are given."},
        }, "required": ["image_id"], "additionalProperties": False},
        handler=search_observation,
    )]
