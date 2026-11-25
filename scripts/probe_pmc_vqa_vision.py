"""Probe an AMA model alias with synthetic digits and, on a mismatch, four colors."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import secrets

from PIL import Image, ImageDraw, ImageFont, __version__ as pillow_version

from ama.model import Model, ModelError, content, image
from ama.recorder import write_json


PALETTE = {"red": "#f00000", "blue": "#124ee8", "green": "#0ca040",
           "yellow": "#ffdf00", "purple": "#8c22a9", "orange": "#ff8a00"}
COLOR_WORD = re.compile(r"\b(?:" + "|".join(PALETTE) + r")\b")
PROMPTS = {
    "digits": "Read the six digits shown in the image from left to right. Answer only with the digits.",
    "colors": "Name the colors of the four squares from left to right. Use only English color names, in order.",
}


def matches(task: str, answer: str, expected: str) -> bool:
    if task == "digits":
        groups = re.findall(r"(?<!\d)\d{6}(?!\d)", answer)
        return groups == [expected] or re.sub(r"\s+", "", answer) == expected
    return " ".join(COLOR_WORD.findall(answer.lower())) == expected


def digit_font(path: Path | None):
    helvetica = Path("/System/Library/Fonts/Helvetica.ttc")
    if path is None:
        path = helvetica if helvetica.is_file() else Path("DejaVuSans.ttf")
    try:
        font = ImageFont.truetype(str(path), 88)
    except OSError as exc:
        raise ValueError("No usable digit font; supply a TrueType or OpenType font with --font") from exc
    actual = Path(font.path)
    return font, {"file": actual.name, "size": 88, "sha256": sha256(actual.read_bytes()).hexdigest()}


def make_challenge(task, rng, font):
    if task == "digits":
        expected = "".join(rng.choice("23456789") for _ in range(6))
        bitmap = Image.new("RGB", (512, 150), "white")
        ImageDraw.Draw(bitmap).text((32, 18), expected, fill="black", font=font)
    else:
        colors = rng.sample(list(PALETTE), 4)
        expected = " ".join(colors)
        bitmap = Image.new("RGB", (512, 144), "white")
        draw = ImageDraw.Draw(bitmap)
        for n, color in enumerate(colors):
            draw.rectangle((14 + n * 126, 16, 108 + n * 126, 128), fill=PALETTE[color])
    return bitmap, expected


def probe(model, out: Path, *, seed: int | None = None, font_path: Path | None = None):
    font, font_info = digit_font(font_path)
    out.mkdir(parents=True, exist_ok=False)
    seed = secrets.randbits(128) if seed is None else seed
    rng = random.Random(seed)
    summary = {
        "protocol": "pmc-vqa-synthetic-digits-colors-v1", "seed": seed, "medical_images": 0,
        "alias": model.name, "requested_model": model.config["model"], "timeout_seconds": model.timeout,
        "font": font_info, "pillow_version": pillow_version, "passed": False, "attempts": [],
    }
    for task in PROMPTS:
        bitmap, expected = make_challenge(task, rng, font)
        path = out / f"{task}.png"
        bitmap.save(path)
        record = {"task": task, "utc": datetime.now(timezone.utc).isoformat(), "expected": expected,
                  "prompt": PROMPTS[task], "image": path.name, "sha256": sha256(path.read_bytes()).hexdigest(),
                  "matched": False, "returned_model": None}
        try:
            reply = model.complete([{"role": "user", "content": content([image(path), PROMPTS[task]])}])
            answer = reply.get("content") or ""
            if not isinstance(answer, str):
                raise ValueError("response text must be a string")
            record.update(answer=answer, matched=matches(task, answer, expected))
        except (ModelError, ValueError, OSError) as exc:
            record["error_type"] = type(exc).__name__
            record["http_status"] = getattr(exc, "http_status", None)
        record["returned_model"] = (model.last_response_metadata or {}).get("model")
        summary["attempts"].append(record)
        summary["passed"] = record["matched"]
        write_json(out / "summary.json", summary)
        if "error_type" in record or summary["passed"]:
            break
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", required=True, help="model alias in --config; export its configured API key")
    parser.add_argument("--out", type=Path, required=True, help="new directory for generated PNGs and summary.json")
    parser.add_argument("--seed", type=int, help="repeat the synthetic challenge sequence")
    parser.add_argument("--font", type=Path, help="digit font; defaults to system Helvetica or DejaVu Sans")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args(argv)
    try:
        model = Model.from_config(args.model, args.config, timeout=args.timeout)
        result = probe(model, args.out, seed=args.seed, font_path=args.font)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps({"alias": result["alias"], "passed": result["passed"], "summary": str(args.out / "summary.json")}))
    if "error_type" in result["attempts"][-1]:
        return 2
    return 0 if result["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
