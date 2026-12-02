import asyncio
from contextlib import suppress
import socket
import sys

import pytest

from ama.research import rootless_rpc


@pytest.mark.skipif(sys.platform != 'linux', reason='RootlessKit relay runs on Linux')
def test_rootless_relay_preserves_request_response_and_half_close(monkeypatch):
    async def exercise():
        async def echo(reader, writer):
            data = await reader.read()
            writer.write(data.upper())
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        async with await asyncio.start_server(echo, '127.0.0.1', 0) as upstream:
            upstream_address = upstream.sockets[0].getsockname()
            open_connection = asyncio.open_connection

            async def connect(host, port):
                assert (host, port) == ('192.0.2.5', 8000)
                return await open_connection(*upstream_address)

            monkeypatch.setattr(asyncio, 'open_connection', connect)
            with socket.socket() as listener:
                listener.bind(('127.0.0.1', 0))
                listener.listen(8)
                address = listener.getsockname()
                relay = asyncio.create_task(rootless_rpc._serve(listener.dup().detach(), '192.0.2.5'))
            try:
                reader, writer = await asyncio.wait_for(open_connection(*address), 3)
                try:
                    writer.write(b'one bounded request')
                    writer.write_eof()
                    assert await asyncio.wait_for(reader.read(), 3) == b'ONE BOUNDED REQUEST'
                finally:
                    writer.close()
                    await writer.wait_closed()
            finally:
                relay.cancel()
                with suppress(asyncio.CancelledError):
                    await relay

    asyncio.run(exercise())
