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
import tracemalloc
from unittest.mock import Mock

import msgpack
import pytest

from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.fuel.f3.cellnet.utils import decode_payload, encode_payload, make_reply, new_cell_message
from nvflare.fuel.f3.connection import Connection
from nvflare.fuel.f3.drivers.aio_conn import AioConnection
from nvflare.fuel.f3.drivers.connector_info import ConnectorInfo, Mode
from nvflare.fuel.f3.drivers.socket_conn import SocketConnection
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.f3.message import MessageReceiver
from nvflare.fuel.f3.sfm.conn_manager import ConnManager
from nvflare.fuel.f3.sfm.constants import Types
from nvflare.fuel.f3.sfm.prefix import PREFIX_LEN, Prefix
from nvflare.fuel.f3.sfm.sfm_conn import SfmConnection
from nvflare.fuel.f3.sfm.sfm_endpoint import SfmEndpoint
from nvflare.fuel.f3.streaming.byte_streamer import TxTask
from nvflare.fuel.f3.streaming.download_service import _PropKey
from nvflare.fuel.f3.streaming.stream_const import StreamHeaderKey
from nvflare.fuel.f3.streaming.stream_types import Stream
from tests.unit_test.fuel.f3.streaming.download_test_utils import MockDownloadable, make_service_no_monitor


def _connector():
    return ConnectorInfo("zc", Mock(is_stopping=lambda: False), {}, Mode.ACTIVE, 0, 0, False, threading.Event())


class _CaptureConn(Connection):
    def __init__(self, override_parts: bool):
        super().__init__(_connector())
        self.frames = []
        self.parts = []
        self._override_parts = override_parts

    def get_conn_properties(self) -> dict:
        return {}

    def close(self):
        pass

    def send_frame(self, frame):
        self.frames.append(frame)

    def send_frame_parts(self, parts):
        if self._override_parts:
            self.parts.append(list(parts))
        else:
            super().send_frame_parts(parts)


class _DefaultPartsConn(Connection):
    def __init__(self):
        super().__init__(_connector())
        self.frames = []

    def get_conn_properties(self) -> dict:
        return {}

    def close(self):
        pass

    def send_frame(self, frame):
        self.frames.append(frame)


class _CaptureReceiver(MessageReceiver):
    def __init__(self):
        self.messages = []

    def process_message(self, endpoint, connection, app_id, message):
        self.messages.append(message)


def test_process_frame_task_slices_payload_as_memoryview():
    cm = ConnManager(Endpoint("local"))
    try:
        receiver = _CaptureReceiver()
        cm.register_message_receiver(1, receiver)
        conn = _DefaultPartsConn()
        sfm_conn = SfmConnection(conn, Endpoint("local"))
        sfm_conn.sfm_endpoint = SfmEndpoint(Endpoint("peer"))

        headers = {"k": "v", "n": 42}
        header_bytes = msgpack.packb(headers)
        payload_bytes = b"A" * 4096
        frame = bytearray(PREFIX_LEN + len(header_bytes) + len(payload_bytes))
        Prefix(length=len(frame), header_len=len(header_bytes), type=Types.DATA, app_id=1).to_buffer(frame, 0)
        frame[PREFIX_LEN : PREFIX_LEN + len(header_bytes)] = header_bytes
        frame[PREFIX_LEN + len(header_bytes) :] = payload_bytes

        cm.process_frame_task(sfm_conn, frame)

        assert len(receiver.messages) == 1
        msg = receiver.messages[0]
        assert msg.headers == headers
        assert isinstance(msg.payload, memoryview)
        assert msg.payload.obj is frame
        assert msg.payload.tobytes() == payload_bytes
    finally:
        cm.stop()


def test_sfm_send_frame_uses_send_frame_parts_for_large_payload():
    conn = _CaptureConn(override_parts=True)
    sfm_conn = SfmConnection(conn, Endpoint("local"))
    payload = b"P" * (10 * 1024 * 1024)

    tracemalloc.start()
    try:
        sfm_conn.send_frame(Prefix(type=Types.DATA, app_id=1), {"h": 1}, payload)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(conn.frames) == 0
    assert len(conn.parts) == 1
    assert conn.parts[0][1] is payload
    prefix = Prefix.from_bytes(conn.parts[0][0])
    assert prefix.length == len(conn.parts[0][0]) + len(payload)
    assert peak < 1024 * 1024


def test_sfm_send_frame_falls_back_for_small_or_default_conn():
    parts_conn = _CaptureConn(override_parts=True)
    SfmConnection(parts_conn, Endpoint("local")).send_frame(Prefix(type=Types.DATA, app_id=1), {"h": 1}, b"tiny")
    assert len(parts_conn.frames) == 1
    assert len(parts_conn.parts) == 0

    default_conn = _DefaultPartsConn()
    SfmConnection(default_conn, Endpoint("local")).send_frame(Prefix(type=Types.DATA, app_id=1), {"h": 1}, b"L" * 2048)
    assert len(default_conn.frames) == 1
    default_conn.send_frame_parts([b"single"])
    default_conn.send_frame_parts([b"ab", b"cd"])
    assert default_conn.frames[-2:] == [b"single", bytearray(b"abcd")]


@pytest.mark.parametrize("secure", [False, True])
def test_socket_conn_send_frame_parts_handles_partial_writes(monkeypatch, secure):
    class _PartialSock:
        def __init__(self):
            self.sent = bytearray()

        def sendmsg(self, buffers):
            chunk = b"".join(bytes(b) for b in buffers)[:3]
            self.sent.extend(chunk)
            return len(chunk)

        def send(self, view):
            chunk = bytes(view)[:3]
            self.sent.extend(chunk)
            return len(chunk)

    sock = _PartialSock()
    conn = SocketConnection.__new__(SocketConnection)
    conn.name = "test"
    conn.sock = sock
    conn.secure = secure
    conn.closing = False
    conn.send_timeout = 5.0
    monkeypatch.setattr("nvflare.fuel.f3.drivers.socket_conn.select.select", lambda _r, _w, _x, _t: ([], [sock], []))

    conn.send_frame_parts([b"header-", b"payload-1234"])
    assert bytes(sock.sent) == b"header-payload-1234"


def test_socket_conn_send_frame_parts_loopback():
    s1, s2 = socket.socketpair()
    connector = _connector()
    tx = SocketConnection(s1, connector)
    rx = SocketConnection(s2, connector)
    try:
        header = bytearray(PREFIX_LEN)
        payload = b"Z" * 8192
        Prefix(length=PREFIX_LEN + len(payload), type=Types.DATA).to_buffer(header, 0)
        tx.send_frame_parts([header, payload])
        received = rx.read_frame()
        assert received == header + payload
    finally:
        tx.close()
        rx.close()


def test_aio_conn_send_frame_parts_snapshots_mutable_buffers_only():
    captured_coros = []

    class _Ctx:
        def run_coro(self, coro):
            captured_coros.append(coro)

    class _Writer:
        def __init__(self):
            self.parts = None

        def writelines(self, parts):
            self.parts = list(parts)

        async def drain(self):
            pass

    conn = AioConnection.__new__(AioConnection)
    conn.aio_ctx = _Ctx()
    conn.writer = _Writer()
    conn.closing = False

    immutable = b"immutable-payload"
    immutable_view = memoryview(immutable)
    immutable_slice = immutable_view[2:10]
    mutable = bytearray(b"original-bytes")
    mutable_ro_source = bytearray(b"readonly-view!")
    mutable_ro_view = memoryview(mutable_ro_source).toreadonly()
    non_contiguous = memoryview(b"0123456789")[::2]
    conn.send_frame_parts([mutable, mutable_ro_view, immutable_view, immutable_slice, non_contiguous, immutable])
    mutable[:] = b"MUTATED!!bytes"
    mutable_ro_source[:] = b"CORRUPTED!!!!!"

    asyncio.run(captured_coros[0])
    assert conn.writer.parts[0] == b"original-bytes"
    assert conn.writer.parts[1] == b"readonly-view!"
    assert conn.writer.parts[2] is immutable
    assert isinstance(conn.writer.parts[3], memoryview) and conn.writer.parts[3].obj is immutable
    assert conn.writer.parts[4] == b"02468"
    assert conn.writer.parts[5] is immutable


def test_ws_connection_send_frame_parts_single_binary_message_roundtrip():
    import aiohttp
    from aiohttp import web

    from nvflare.fuel.f3.drivers.aio_context import AioContext
    from nvflare.fuel.f3.drivers.aio_http_driver import WsConnection

    ctx = AioContext("ws_parts_roundtrip")
    t = threading.Thread(target=ctx.run_aio_loop, daemon=True)
    t.start()
    assert ctx.ready.wait(timeout=5)
    try:
        header = bytearray(b"HDR!" + b"H" * 12)
        backing = b"A" * 1000 + b"B" * 2000 + b"C" * 500
        payload_slice = memoryview(backing)[500:2500]
        non_contig = memoryview(b"0123456789" * 200)[::2]
        received = []
        done = threading.Event()
        server_port = {}

        async def handler(request):
            ws = web.WebSocketResponse(compress=False, writer_limit=4 * 1024 * 1024)
            await ws.prepare(request)
            conn = WsConnection(ws, ctx, _connector(), None)
            assert conn.supports_send_frame_parts()
            conn.send_frame_parts([header, payload_slice])
            header[:] = b"X" * len(header)
            conn.send_frame_parts([b"tiny", b"-msg"])
            conn.send_frame_parts([b"N" * 1024, non_contig])
            deadline = asyncio.get_running_loop().time() + 5.0
            while conn.get_send_stall_seconds() > 0 and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.01)
            await ws.close()
            return ws

        async def run_client():
            app = web.Application()
            app.router.add_get("/f3", handler)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            server_port["port"] = site._server.sockets[0].getsockname()[1]
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(f"http://127.0.0.1:{server_port['port']}/f3", compress=0) as ws:
                        async for msg in ws:
                            if msg.type == aiohttp.WSMsgType.BINARY:
                                received.append(msg.data)
            finally:
                await runner.cleanup()
                done.set()

        ctx.run_coro(run_client()).result(timeout=10)
        assert done.wait(timeout=5)
        assert len(received) == 3
        assert received[0] == b"HDR!" + b"H" * 12 + backing[500:2500]
        assert received[1] == b"tiny-msg"
        assert received[2] == b"N" * 1024 + (b"0123456789" * 200)[::2]
    finally:
        ctx.stop_aio_loop()
        t.join(timeout=5)


def test_ws_connection_send_frame_parts_non_byte_memoryview_preserves_length():
    import array

    import aiohttp
    from aiohttp import web

    from nvflare.fuel.f3.drivers.aio_context import AioContext
    from nvflare.fuel.f3.drivers.aio_http_driver import WsConnection

    ctx = AioContext("ws_parts_uint32")
    t = threading.Thread(target=ctx.run_aio_loop, daemon=True)
    t.start()
    assert ctx.ready.wait(timeout=5)
    try:
        arr = array.array("I", range(400))
        expected = b"\x00" * 16 + arr.tobytes()
        raw_2d = bytes(range(256)) * 8
        mv_2d = memoryview(raw_2d).cast("B", (512, 4))
        assert mv_2d.itemsize == 1 and mv_2d.ndim == 2
        expected_2d = b"\x01" * 16 + raw_2d
        received = []

        async def handler(request):
            ws = web.WebSocketResponse(compress=False, writer_limit=4 * 1024 * 1024)
            await ws.prepare(request)
            conn = WsConnection(ws, ctx, _connector(), None)
            conn.send_frame_parts([b"\x00" * 16, memoryview(arr)])
            conn.send_frame_parts([b"\x01" * 16, mv_2d])
            deadline = asyncio.get_running_loop().time() + 5.0
            while conn.get_send_stall_seconds() > 0 and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.01)
            await ws.close()
            return ws

        async def run_client():
            app = web.Application()
            app.router.add_get("/f3", handler)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(f"http://127.0.0.1:{port}/f3", compress=0) as ws:
                        async for msg in ws:
                            if msg.type == aiohttp.WSMsgType.BINARY:
                                received.append(msg.data)
            finally:
                await runner.cleanup()

        ctx.run_coro(run_client()).result(timeout=10)
        assert len(received) == 2
        assert len(received[0]) == len(expected) == 1616
        assert received[0] == expected
        assert len(received[1]) == len(expected_2d) == 2064
        assert received[1] == expected_2d
    finally:
        ctx.stop_aio_loop()
        t.join(timeout=5)


def test_ws_connection_send_frame_parts_does_not_interleave_with_ping():
    import aiohttp
    from aiohttp import web

    from nvflare.fuel.f3.drivers.aio_context import AioContext
    from nvflare.fuel.f3.drivers.aio_http_driver import WsConnection

    ctx = AioContext("ws_parts_ping")
    t = threading.Thread(target=ctx.run_aio_loop, daemon=True)
    t.start()
    assert ctx.ready.wait(timeout=5)
    try:
        header = b"H" * 32
        payload = bytes(range(256)) * 64
        expected = header + payload
        num_frames = 12
        received = []

        async def handler(request):
            ws = web.WebSocketResponse(compress=False, autoping=True, writer_limit=4 * 1024 * 1024)
            await ws.prepare(request)
            conn = WsConnection(ws, ctx, _connector(), None)

            def push():
                for _ in range(num_frames):
                    conn.send_frame_parts([header, payload])

            sender = threading.Thread(target=push, daemon=True)
            sender.start()
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.CLOSE:
                    break
            sender.join(timeout=5)
            return ws

        async def run_client():
            app = web.Application()
            app.router.add_get("/f3", handler)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            port = site._server.sockets[0].getsockname()[1]
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(f"http://127.0.0.1:{port}/f3", compress=0) as ws:
                        for i in range(6):
                            await ws.ping(f"p{i}".encode())
                        while len(received) < num_frames:
                            msg = await asyncio.wait_for(ws.receive(), timeout=5.0)
                            if msg.type == aiohttp.WSMsgType.BINARY:
                                received.append(msg.data)
                        await ws.close()
            finally:
                await runner.cleanup()

        ctx.run_coro(run_client()).result(timeout=10)
        assert len(received) == num_frames
        assert all(frame == expected for frame in received)
    finally:
        ctx.stop_aio_loop()
        t.join(timeout=5)


def test_snapshot_immutable_part_respects_ownership():
    from nvflare.fuel.f3.connection import OwnedByteArray
    from nvflare.fuel.f3.drivers.aio_context import snapshot_immutable_part

    borrowed = bytearray(b"borrowed-data")
    snap = snapshot_immutable_part(borrowed)
    borrowed[:] = b"MUTATED!!data"
    assert snap == b"borrowed-data"
    assert isinstance(snap, bytes)

    owned = bytearray(b"owned-data")
    assert snapshot_immutable_part(owned, owned=True) is owned

    inbound = OwnedByteArray(b"inbound-relay-frame")
    assert snapshot_immutable_part(inbound) is inbound
    inbound_slice = memoryview(inbound)[8:]
    snap_slice = snapshot_immutable_part(inbound_slice)
    assert isinstance(snap_slice, memoryview) and snap_slice.obj is inbound


def test_tx_task_snapshot_payload_immutable_vs_mutable():
    from nvflare.fuel.f3.streaming.byte_streamer import _snapshot_payload

    raw = b"0123456789abcdef"
    full_mv = memoryview(raw)
    slice_mv = full_mv[4:12]
    mutable = bytearray(b"hello world")
    mutable_ro = memoryview(mutable).toreadonly()
    non_contig = full_mv[::2]

    assert _snapshot_payload(raw) is raw
    assert _snapshot_payload(full_mv) is raw
    snap_slice = _snapshot_payload(slice_mv)
    assert isinstance(snap_slice, memoryview) and snap_slice.obj is raw
    slice_mv.release()
    assert snap_slice.tobytes() == b"456789ab"
    assert _snapshot_payload(mutable) == b"hello world"
    assert isinstance(_snapshot_payload(mutable), bytes)
    assert _snapshot_payload(mutable_ro) == b"hello world"
    mutable[:] = b"CHANGED!!!!"
    assert _snapshot_payload(non_contig) == b"02468ace"
    assert _snapshot_payload([full_mv, mutable])[0] is raw


def test_tx_task_reliable_wakes_scheduler_only_on_empty_to_nonempty(monkeypatch):
    from nvflare.fuel.f3.streaming import byte_streamer as bs_mod

    wakeups = []
    monkeypatch.setattr(bs_mod.reliable_retry_scheduler, "register", lambda _t: None)
    monkeypatch.setattr(bs_mod.reliable_retry_scheduler, "unregister", lambda _t: None)
    monkeypatch.setattr(bs_mod.reliable_retry_scheduler, "wakeup", lambda: wakeups.append(1))

    cell = Mock()
    cell.fire_and_forget.return_value = {}
    task = TxTask(cell, 4, "ch", "tp", "peer", {}, _ListStream([b"aaaa", b"bbbb", b"cccc"]), True, False, False)
    task.send_loop()
    assert len(wakeups) == 2
    assert len(task.pending_messages) == 3

    wakeups.clear()
    task.pending_messages.clear()
    task.send_pending_buffer(final=False)
    assert len(wakeups) == 1
    task.send_pending_buffer(final=False)
    assert len(wakeups) == 1


def test_aio_conn_crafted_large_prefix_eof_does_not_preallocate():
    prefix_buf = bytearray(PREFIX_LEN)
    Prefix(length=100 * 1024 * 1024, type=Types.DATA).to_buffer(prefix_buf, 0)

    async def read_crafted():
        reader = asyncio.StreamReader()
        reader.feed_data(bytes(prefix_buf))
        reader.feed_eof()
        conn = AioConnection.__new__(AioConnection)
        conn.reader = reader
        conn.frame_receiver = None
        await conn._async_read_frame()

    tracemalloc.start()
    try:
        with pytest.raises(asyncio.IncompleteReadError) as exc_info:
            asyncio.run(read_crafted())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert exc_info.value.expected == 100 * 1024 * 1024
    assert peak < 1024 * 1024


def test_aio_conn_read_frame_preallocates_bytearray():
    class _ChunkReader:
        def __init__(self, data: bytes, chunk_size: int):
            self._data = data
            self._pos = 0
            self._chunk_size = chunk_size

        async def read(self, n: int) -> bytes:
            take = min(n, self._chunk_size, len(self._data) - self._pos)
            out = self._data[self._pos : self._pos + take]
            self._pos += take
            return out

    payload = b"Q" * 100
    expected = bytearray(PREFIX_LEN + len(payload))
    Prefix(length=len(expected), type=Types.DATA).to_buffer(expected, 0)
    expected[PREFIX_LEN:] = payload

    conn = AioConnection.__new__(AioConnection)
    conn.reader = _ChunkReader(bytes(expected), chunk_size=7)
    conn.frame_receiver = None

    frame = asyncio.run(conn._async_read_frame())
    assert isinstance(frame, bytearray)
    assert frame == expected


def test_aio_conn_read_frame_4mib_peak_under_6mib():
    frame_size = 4 * 1024 * 1024
    raw = bytearray(frame_size)
    Prefix(length=frame_size, type=Types.DATA).to_buffer(raw, 0)
    data = memoryview(raw)

    class _BoundedReader:
        def __init__(self, view: memoryview, chunk_size: int):
            self._view = view
            self._pos = 0
            self._chunk_size = chunk_size

        async def read(self, n: int) -> bytes:
            take = min(n, self._chunk_size, len(self._view) - self._pos)
            out = self._view[self._pos : self._pos + take]
            self._pos += take
            return out

    conn = AioConnection.__new__(AioConnection)
    conn.reader = _BoundedReader(data, chunk_size=64 * 1024)
    conn.frame_receiver = None

    tracemalloc.start()
    try:
        frame = asyncio.run(conn._async_read_frame())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert isinstance(frame, bytearray)
    assert len(frame) == frame_size
    assert peak < 6 * 1024 * 1024


def test_download_service_reply_externalizes_large_chunks_and_round_trips():
    service = make_service_no_monitor()
    chunk = b"D" * (2 * 1024 * 1024)
    obj = MockDownloadable([[chunk]])
    tx_id = service.new_transaction(cell=Mock(), timeout=60.0, num_receivers=1)
    ref_id = service.add_object(tx_id, obj)
    try:
        req = new_cell_message({MessageHeaderKey.ORIGIN: "receiver-1"}, {_PropKey.REF_ID: ref_id})
        reply = service._handle_download(req)
        assert reply.payload[_PropKey.DATA] == [chunk]

        encode_payload(reply, StreamHeaderKey.PAYLOAD_ENCODING, fobs_ctx={})
        assert isinstance(reply.payload, list)
        assert any(part is chunk for part in reply.payload)

        decode_payload(reply, StreamHeaderKey.PAYLOAD_ENCODING, fobs_ctx={})
        assert reply.payload[_PropKey.DATA] == [chunk]
    finally:
        service.delete_transaction(tx_id)


def test_download_service_reply_inline_chunk_backward_compatible():
    reply = make_reply("ok", body={_PropKey.STATUS: 0, _PropKey.STATE: {"chunk_idx": 1}, _PropKey.DATA: [b"inline"]})
    encode_payload(reply, StreamHeaderKey.PAYLOAD_ENCODING, fobs_ctx={})
    decode_payload(reply, StreamHeaderKey.PAYLOAD_ENCODING, fobs_ctx={})
    assert reply.payload[_PropKey.DATA] == [b"inline"]


class _ListStream(Stream):
    def __init__(self, chunks):
        super().__init__(sum(len(c) for c in chunks))
        self._chunks = list(chunks)

    def read(self, chunk_size: int) -> bytes:
        return self._chunks.pop(0) if self._chunks else b""


@pytest.mark.parametrize("chunks", [[b"small-rpc"], [b"X" * (1024 * 1024)]])
def test_tx_task_skips_buffer_allocation_for_single_or_direct_chunk(chunks):
    sent = []
    cell = Mock()
    cell.fire_and_forget.side_effect = lambda _ch, _tp, _tgt, msg, **_kw: sent.append(msg.payload) or {}
    stream = _ListStream(chunks)

    tracemalloc.start()
    try:
        task = TxTask(cell, 1024 * 1024, "ch", "tp", "peer", {}, stream, False, False, False)
        task.send_loop()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert task._buffer is None
    assert sent == chunks
    assert peak < 256 * 1024


def test_tx_task_lazily_allocates_buffer_when_coalescing_small_chunks():
    sent = []
    cell = Mock()
    cell.fire_and_forget.side_effect = lambda _ch, _tp, _tgt, msg, **_kw: sent.append(bytes(msg.payload)) or {}
    task = TxTask(cell, 16, "ch", "tp", "peer", {}, _ListStream([b"abc", b"def"]), False, False, False)
    assert task._buffer is None

    task.send_loop()

    assert task._buffer is not None
    assert sent == [b"abcdef"]
