"""Portable replacements for the descriptor-relative file helpers of the research sandbox.

The production helpers rely on Linux descriptor flags. Tests that run a delegated
job apply these on Windows; other platforms keep the production functions.
"""
import os
from hashlib import sha256


def portable_fixture_io(monkeypatch):
    if os.name != "nt":
        return
    from ama.evidence import research_tools
    from ama.research import context, session

    def read(root, name, *, limit, source_limit=5 * 1024**2, offset=0):
        raw = (root / name).read_bytes()
        assert len(raw) <= source_limit
        return raw[offset:offset + limit], len(raw)

    def write(root, name, data):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def stage(source, destination, *, max_bytes, check_deadline):
        check_deadline()
        raw = source.read_bytes()
        assert len(raw) <= max_bytes
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
        return sha256(raw).hexdigest(), len(raw)

    monkeypatch.setattr(session, "read_bytes", read)
    monkeypatch.setattr(research_tools, "read_bytes", read)
    monkeypatch.setattr(research_tools, "write_bytes", write)
    monkeypatch.setattr(context, "source_bytes", lambda path: read(path.parent, path.name, limit=5 * 1024**2)[0])
    monkeypatch.setattr(context, "write_bytes", write)
    monkeypatch.setattr(context, "stage_file", stage)
