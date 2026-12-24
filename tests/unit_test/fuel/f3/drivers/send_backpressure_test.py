# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import socket
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock

from nvflare.fuel.f3.drivers.aio_conn import AioConnection
from nvflare.fuel.f3.drivers.aio_context import (
    DEFAULT_SEND_MAX_FRAMES,
    AioContext,
    AsyncSendWindow,
    run_coro_backpressure,
)
from nvflare.fuel.f3.drivers.aio_grpc_driver import AioStreamSession
from nvflare.fuel.f3.drivers.aio_http_driver import WsConnection
from nvflare.fuel.f3.drivers.grpc.qq import QQ, QueueClosed
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.f3.sfm.constants import Types
from nvflare.fuel.f3.sfm.sfm_conn import SfmConnection


def _start_aio_context(name: str):
    ctx = AioContext(name)
    thread = threading.Thread(target=ctx.run_aio_loop, daemon=True)
    thread.start()
    assert ctx.ready.wait(timeout=5)
    return ctx, thread


def _stop_aio_context(ctx: AioContext, thread: threading.Thread):
    ctx.stop_aio_loop()
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_qq_bounds_queue_and_unblocks_on_close():
    q = QQ(maxsize=2)
    q.append(1)
    q.append(2)

    blocked_error = []

    def push_third():
        try:
            q.append(3)
        except Exception as ex:
            blocked_error.append(ex)

    worker = threading.Thread(target=push_third, daemon=True)
    worker.start()
    time.sleep(0.15)
    assert worker.is_alive(), "QQ.append should block when full"

    q.close()
    worker.join(timeout=2)
    assert not worker.is_alive()
    assert len(blocked_error) == 1
    assert isinstance(blocked_error[0], QueueClosed)


def test_aio_connection_send_backpressure_sets_send_started_at_and_unblocks_on_close():
    ctx, loop_thread = _start_aio_context("aio_conn_backpressure_test")
    server = None
    peer = None
    conn = None
    try:
        accepted = threading.Event()
        holder = {}

        async def handle(reader, writer):
            connector = MagicMock()
            connector.driver.is_stopping.return_value = False
            c = AioConnection(connector, ctx, reader, writer)
            holder["conn"] = c
            accepted.set()
            while not c.closing:
                await asyncio.sleep(0.05)

        async def setup():
            srv = await asyncio.start_server(handle, "127.0.0.1", 0)
            return srv

        server = ctx.run_coro(setup()).result(timeout=5)
        port = server.sockets[0].getsockname()[1]

        peer = socket.socket()
        peer.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        peer.connect(("127.0.0.1", port))
        assert accepted.wait(timeout=5)

        conn = holder["conn"]
        sock = conn.writer.get_extra_info("socket")
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)

        sfm_conn = SfmConnection(conn, Endpoint("sender"))
        payload = b"x" * (1024 * 1024)
        send_finished = threading.Event()

        def flood():
            try:
                for _ in range(32):
                    if conn.closing:
                        break
                    sfm_conn.send_dict(Types.PING, 1, {"p": payload})
            finally:
                send_finished.set()

        sender = threading.Thread(target=flood, daemon=True)
        sender.start()

        deadline = time.monotonic() + 3.0
        saw_stall = False
        while time.monotonic() < deadline:
            if sfm_conn.get_send_stall_seconds() > 0.0 and sender.is_alive():
                time.sleep(0.1)
                if sfm_conn.get_send_stall_seconds() > 0.05:
                    saw_stall = True
                    break
            time.sleep(0.01)

        assert saw_stall, "expected send_frame backpressure to keep SfmConnection.send_started_at set"
        conn.force_close().result(timeout=5)
        assert send_finished.wait(timeout=5)
        assert sfm_conn.get_send_stall_seconds() == 0.0
    finally:
        if conn is not None:
            try:
                conn.force_close().result(timeout=2)
            except Exception:
                pass
        if peer is not None:
            peer.close()
        if server is not None:
            server.close()
            ctx.run_coro(server.wait_closed()).result(timeout=2)
        _stop_aio_context(ctx, loop_thread)


def test_aio_connection_send_frame_on_loop_does_not_deadlock():
    async def run():
        ctx = AioContext("aio_on_loop_test")
        ctx.loop = asyncio.get_running_loop()
        ctx.ready.set()
        connector = MagicMock()
        connector.driver.is_stopping.return_value = False
        writer = MagicMock()
        written = asyncio.Event()
        drain_gate = asyncio.Event()

        def record_write(_frame):
            written.set()

        async def blocked_drain():
            await drain_gate.wait()

        writer.write.side_effect = record_write
        writer.drain = blocked_drain
        writer.get_extra_info.return_value = None
        conn = AioConnection(connector, ctx, MagicMock(), writer)

        conn.send_frame(b"hello")
        await written.wait()
        writer.write.assert_called_once_with(b"hello")
        drain_gate.set()
        await asyncio.sleep(0)

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_aio_stream_session_send_backpressure_unblocks_on_close():
    ctx, loop_thread = _start_aio_context("aio_grpc_backpressure_test")
    session = None
    try:
        connector = SimpleNamespace(driver=MagicMock())

        async def make_session():
            return AioStreamSession(ctx, connector, {})

        session = ctx.run_coro(make_session()).result(timeout=5)
        for _ in range(16):
            session.send_frame(b"f")

        finished = threading.Event()

        def send_overflow():
            try:
                session.send_frame(b"overflow")
            finally:
                finished.set()

        worker = threading.Thread(target=send_overflow, daemon=True)
        worker.start()
        assert not finished.wait(timeout=0.15), "AioStreamSession.send_frame should block when oq is full"

        session.close()
        assert finished.wait(timeout=5)
    finally:
        if session is not None:
            session.close()
        _stop_aio_context(ctx, loop_thread)


def test_ws_connection_send_backpressure_unblocks_on_close():
    ctx, loop_thread = _start_aio_context("ws_backpressure_test")
    try:
        ws = MagicMock()
        ws._writer = None
        ws.get_extra_info.return_value = None
        entered = threading.Event()
        release = asyncio.Event()

        async def stalled_send(_frame):
            entered.set()
            await release.wait()

        async def noop_close():
            pass

        ws.send_bytes = stalled_send
        ws.close = noop_close
        conn = WsConnection(ws, ctx, MagicMock(), None)

        finished = threading.Event()

        def flood_window():
            try:
                for _ in range(DEFAULT_SEND_MAX_FRAMES + 1):
                    conn.send_frame(b"ws-frame")
            finally:
                finished.set()

        worker = threading.Thread(target=flood_window, daemon=True)
        worker.start()
        assert entered.wait(timeout=5)
        assert not finished.wait(timeout=0.15), "WsConnection.send_frame should block when send window is full"
        assert conn.get_send_stall_seconds() > 0.05

        conn.close()
        assert finished.wait(timeout=5)
        assert conn.get_send_stall_seconds() == 0.0
        ctx.loop.call_soon_threadsafe(release.set)
    finally:
        _stop_aio_context(ctx, loop_thread)


def test_async_send_window_pipelines_preserves_fifo_and_propagates_errors():
    ctx, loop_thread = _start_aio_context("send_window_fifo_test")
    try:
        received = []
        fail_next = False

        async def send_item(item):
            await asyncio.sleep(0.005)
            if fail_next:
                raise RuntimeError("boom")
            received.append(item)

        errors = []
        window = AsyncSendWindow(ctx, send_item, lambda: False, on_error=errors.append, max_frames=4, max_bytes=1024)
        for i in range(4):
            window.enqueue(i, 10)
        assert received == [], "window should return immediately while frames are pipelined"

        deadline = time.monotonic() + 5.0
        while len(received) < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert received == [0, 1, 2, 3]

        fail_next = True
        window.enqueue(99, 10)
        deadline = time.monotonic() + 5.0
        while not errors and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(errors) == 1
        assert str(errors[0]) == "boom"

        try:
            window.enqueue(100, 10)
            raise AssertionError("expected pending error to propagate")
        except RuntimeError as ex:
            assert str(ex) == "boom"
    finally:
        _stop_aio_context(ctx, loop_thread)


def test_async_send_window_loop_thread_surfaces_pending_error():
    async def run():
        ctx = AioContext("send_window_loop_err_test")
        ctx.loop = asyncio.get_running_loop()
        ctx.ready.set()

        failed = asyncio.Event()

        async def fail(_item):
            failed.set()
            raise RuntimeError("loop-boom")

        window = AsyncSendWindow(ctx, fail, lambda: False, max_frames=2, max_bytes=1024)
        window.enqueue(b"one", 3)
        await failed.wait()
        await asyncio.sleep(0)

        try:
            window.enqueue(b"two", 3)
            raise AssertionError("expected pending error on loop thread")
        except RuntimeError as ex:
            assert str(ex) == "loop-boom"

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_aio_connection_closes_on_send_error():
    async def run():
        ctx = AioContext("aio_conn_send_err_close_test")
        ctx.loop = asyncio.get_running_loop()
        ctx.ready.set()
        connector = MagicMock()
        connector.driver.is_stopping.return_value = False
        writer = MagicMock()
        writer.get_extra_info.return_value = None
        writer.write.side_effect = BrokenPipeError("broken pipe")
        conn = AioConnection(connector, ctx, MagicMock(), writer)

        conn.send_frame(b"boom")
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert conn.closing
        writer.close.assert_called_once()

    asyncio.run(asyncio.wait_for(run(), timeout=5))


def test_run_coro_backpressure_exits_when_loop_is_closed():
    loop = asyncio.new_event_loop()
    loop.close()
    pending = Future()
    aio_ctx = MagicMock()
    aio_ctx.get_event_loop.return_value = loop
    aio_ctx.run_coro.return_value = pending

    assert run_coro_backpressure(aio_ctx, object(), lambda: False) is None
    assert not pending.cancelled()
