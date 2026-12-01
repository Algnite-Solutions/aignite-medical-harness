"""Run one subscription-backed Codex CLI request locally or over SSH."""

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


SUBSCRIPTION_ENV = {"OPENAI_API_KEY", "CODEX_API_KEY", "AZURE_OPENAI_API_KEY"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}


def probe(executable, env):
    login = subprocess.run([executable, "login", "status"], env=env, capture_output=True,
                           text=True, encoding="utf-8", timeout=15)
    if login.returncode or "Logged in using ChatGPT" not in login.stdout + login.stderr:
        return {"status": "chatgpt_login_required"}
    version = subprocess.run([executable, "--version"], env=env, capture_output=True,
                             text=True, encoding="utf-8", timeout=10)
    if version.returncode:
        return {"status": "cli_error"}
    return {"status": "ok", "version": version.stdout.strip()}


def infer(request, executable, env):
    with tempfile.TemporaryDirectory(prefix="ama-codex-") as folder:
        scratch = Path(folder)
        schema = scratch / "reply-schema.json"
        answer = scratch / "reply.json"
        schema.write_text(json.dumps(request["schema"]), encoding="utf-8")
        command = [executable, "exec", "--ignore-user-config", "--disable", "shell_tool",
                   "-c", 'web_search="disabled"', "--sandbox", "read-only", "--skip-git-repo-check",
                   "--ephemeral", "--json", "--output-schema", str(schema),
                   "--output-last-message", str(answer), "--cd", str(scratch)]
        for index, item in enumerate(request["attachments"], start=1):
            if item["suffix"] not in IMAGE_SUFFIXES:
                return {"status": "unsupported_image"}
            path = scratch / f"image-{index}{item['suffix']}"
            path.write_bytes(base64.b64decode(item["data"], validate=True))
            command.extend(("--image", str(path)))
        reply = subprocess.run([*command, "-"], input=request["prompt"], capture_output=True,
                               text=True, encoding="utf-8", env=env, timeout=request["timeout"])
        if reply.returncode or not answer.is_file():
            return {"status": "cli_error", "exit_code": reply.returncode}
        events = []
        for line in reply.stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("type") in {"thread.started", "turn.completed"}:
                events.append({key: event[key] for key in ("type", "thread_id", "usage") if key in event})
        return {"status": "ok", "result": json.loads(answer.read_bytes()), "events": events}


def dispatch(request, executable="codex"):
    env = {key: value for key, value in os.environ.items() if key not in SUBSCRIPTION_ENV}
    try:
        if request["operation"] == "probe":
            return probe(executable, env)
        if request["operation"] == "infer":
            return infer(request, executable, env)
        return {"status": "unknown_operation"}
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    except FileNotFoundError:
        return {"status": "cli_missing"}
    except (OSError, ValueError, KeyError, TypeError):
        return {"status": "invalid_worker_response"}


if __name__ == "__main__":
    request = json.loads(sys.stdin.buffer.read())
    print(json.dumps(dispatch(request)))
