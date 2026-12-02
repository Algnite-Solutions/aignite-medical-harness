"""Relay one case's controller connection inside RootlessKit's network namespace."""

from __future__ import annotations

import asyncio
from ipaddress import IPv4Address
import os
from pathlib import Path
import socket
import subprocess
import sys


def daemon_pid():
    value = os.environ.get("AMA_RESEARCH_ROOTLESS_PID")
    if value is None:
        return None
    if not value.isascii() or not value.isdecimal() or int(value) < 2:
        raise ValueError("AMA_RESEARCH_ROOTLESS_PID must be the local Rootless Docker daemon PID")
    proc = Path("/proc") / str(int(value))
    if (proc.stat().st_uid != os.getuid() or (proc / "comm").read_text().strip() != "dockerd"
            or (proc / "ns/net").stat().st_ino == Path("/proc/self/ns/net").stat().st_ino):
        raise ValueError("AMA_RESEARCH_ROOTLESS_PID does not name a local namespaced Docker daemon")
    return int(value)


class RootlessRPC:
    def __init__(self, pid, ip):
        destination = str(IPv4Address(ip))
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(8)
            self.port = listener.getsockname()[1]
            fd = listener.fileno()
            self.process = subprocess.Popen(
                ["nsenter", "--target", str(pid), "--user", "--net", "--", sys.executable,
                 "-I", str(Path(__file__).resolve()), str(fd), destination],
                pass_fds=(fd,), env={"LANG": "C"}, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)


async def _copy(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    writer.write_eof()


async def _serve(fd, destination):
    async def relay(reader, writer):
        upstream = None
        try:
            response, upstream = await asyncio.wait_for(asyncio.open_connection(destination, 8000), 3)
            upload = asyncio.create_task(_copy(reader, upstream))
            download = asyncio.create_task(_copy(response, writer))
            try:
                await asyncio.gather(upload, download)
            finally:
                upload.cancel()
                download.cancel()
        except (OSError, TimeoutError):
            pass
        finally:
            writer.close()
            if upstream is not None:
                upstream.close()

    async with await asyncio.start_server(relay, sock=socket.socket(fileno=fd)) as server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(_serve(int(sys.argv[1]), sys.argv[2]))
