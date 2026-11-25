import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image, ImageColor

from ama.model import ModelError
from scripts import probe_pmc_vqa_vision as vision


@pytest.mark.parametrize(("task", "reply", "expected", "ok"), [
    ("digits", "I read 326554.", "326554", True),
    ("digits", "3 2 6 5 5 4\n", "326554", True),
    ("digits", "326554 or 326554", "326554", False),
    ("digits", "0326554", "326554", False),
    ("colors", "Orange, RED, Purple & Green.", "orange red purple green", True),
    ("colors", "orange red green purple", "orange red purple green", False),
    ("colors", "orange red purple green or blue", "orange red purple green", False),
])
def test_matching_matches_recorded_protocol(task, reply, expected, ok):
    assert vision.matches(task, reply, expected) is ok


@pytest.mark.parametrize(("replies", "status", "tasks"), [
    (["326554"], 0, ["digits"]),
    (["wrong", "Orange, red, purple, green."], 0, ["digits", "colors"]),
    (["wrong", "green"], 3, ["digits", "colors"]),
    ([ModelError("HTTP 429", http_status=429)], 2, ["digits"]),
])
def test_offline_probe_artifacts_and_exit_codes(tmp_path, monkeypatch, replies, status, tasks):
    out = tmp_path / "probe"
    pending = iter(replies)

    class Fixture:
        name = "fixture-alias"
        config = {"model": "fixture-requested"}
        timeout = 180
        last_response_metadata = None

        def complete(self, messages):
            user, = messages
            source, prompt = user["content"]
            assert user["role"] == "user" and source["type"] == "image"
            assert prompt["text"] == vision.PROMPTS[Path(source["path"]).stem]
            reply = next(pending)
            if isinstance(reply, Exception):
                raise reply
            self.last_response_metadata = {"model": "fixture-returned"}
            return {"content": reply}

    monkeypatch.setattr(vision.Model, "from_config", lambda *a, **kw: Fixture())
    assert vision.main(["--model", "fixture-alias", "--config", "fake.json", "--out", str(out), "--seed", "42"]) == status
    summary = json.loads((out / "summary.json").read_text())
    assert summary["seed"] == 42 and summary["passed"] == (status == 0)
    assert [a["task"] for a in summary["attempts"]] == tasks
    assert sorted(p.stem for p in out.glob("*.png")) == sorted(tasks)
    for a in summary["attempts"]:
        path = out / a["image"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == a["sha256"]
        with Image.open(path) as bitmap:
            if a["task"] == "digits":
                assert a["expected"] == "326554" and bitmap.size == (512, 150)
                assert bitmap.getextrema() == ((0, 255),) * 3
            else:
                assert a["expected"] == "orange red purple green" and bitmap.size == (512, 144)
                for n, color in enumerate(a["expected"].split()):
                    assert bitmap.getpixel((14 + n * 126, 16)) == ImageColor.getrgb(vision.PALETTE[color])
                    assert bitmap.getpixel((109 + n * 126, 128)) == (255, 255, 255)
    if status == 2:
        assert summary["attempts"][-1]["http_status"] == 429
        assert summary["attempts"][-1]["returned_model"] is None
    else:
        assert summary["attempts"][-1]["returned_model"] == "fixture-returned"
