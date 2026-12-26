# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
import hashlib
import hmac
import logging
import re
import secrets
import threading
import time
from concurrent.futures import CancelledError
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import aiohttp
from aiohttp import web
from aiohttp.web_request import Request
from aiohttp.web_response import StreamResponse

from nvflare.fuel.f3.comm_config_utils import requires_secure_connection
from nvflare.fuel.f3.connection import BytesAlike, Connection
from nvflare.fuel.f3.drivers import net_utils
from nvflare.fuel.f3.drivers.aio_base_driver import AioBaseDriver
from nvflare.fuel.f3.drivers.aio_context import AioContext, run_coro_backpressure
from nvflare.fuel.f3.drivers.driver import ConnectorInfo
from nvflare.fuel.f3.drivers.driver_params import DriverCap, DriverParams
from nvflare.fuel.f3.drivers.net_utils import get_tcp_urls
from nvflare.fuel.f3.streaming.stream_utils import callback_thread_pool
from nvflare.security.logging import secure_format_exception

log = logging.getLogger(__name__)

WS_PATH = "f3"
BLOB_PATH = "f3/blob"
BLOB_GRANT_HEADER = "X-NVF-Blob-Grant"
BLOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
BLOB_PURGE_INTERVAL = 5.0
DEFAULT_MAX_BLOB_BYTES = 16 * 1024 * 1024 * 1024
MAX_ACTIVE_BLOBS = 256
MAX_BLOB_PARTS = 16
DEFAULT_BLOB_CHUNK_BYTES = 4 * 1024 * 1024
# WebSocket/HTTP is not subject to the gRPC 2 GiB frame-size limit, so this stays at 2 GiB
# rather than reusing net_utils.MAX_FRAME_SIZE (which is 2 GiB - 2 MiB for gRPC).
MAX_FRAME_SIZE = 2 * 1024 * 1024 * 1024


def blob_part_range(total_bytes: int, num_parts: int, part_idx: int) -> Tuple[int, int]:
    base, rem = divmod(total_bytes, num_parts)
    start = part_idx * base + min(part_idx, rem)
    end = start + base + (1 if part_idx < rem else 0)
    return start, end


@dataclass
class _BlobEntry:
    token_digest: bytes
    segments: List[memoryview]
    seg_ends: List[int]
    total_bytes: int
    num_parts: int
    expires_at: float
    keep_alive: Any = None
    on_done: Optional[Callable[[bool], None]] = None
    claimed_parts: set = field(default_factory=set)
    completed_parts: int = 0
    failed: bool = False
    done_called: bool = False


def _run_blob_callback(cb: Callable[[bool], None], ok: bool) -> None:
    try:
        cb(ok)
    except Exception as ex:
        log.error(f"Blob completion callback failed: {secure_format_exception(ex)}")


def _dispatch_blob_callback(cb: Optional[Callable[[bool], None]], ok: bool) -> None:
    if cb is None:
        return
    try:
        future = callback_thread_pool.submit(_run_blob_callback, cb, ok)
    except RuntimeError:
        future = None
    if future is None:
        _run_blob_callback(cb, ok)


def validate_blob_params(
    blob_id: Any, total_bytes: Any, num_parts: Any, max_bytes: int = DEFAULT_MAX_BLOB_BYTES
) -> None:
    if not isinstance(blob_id, str) or not BLOB_ID_PATTERN.fullmatch(blob_id):
        raise ValueError("invalid blob_id")
    if type(total_bytes) is not int or not (0 <= total_bytes <= max_bytes):
        raise ValueError(f"invalid total_bytes: {total_bytes!r}")
    if type(num_parts) is not int or not (1 <= num_parts <= MAX_BLOB_PARTS):
        raise ValueError(f"invalid num_parts: {num_parts!r}")


async def download_blob_to_buffer(
    base_url: str,
    blob_id: str,
    grant: str,
    total_bytes: int,
    num_parts: int = 1,
    ssl_context=None,
    timeout: float = 600.0,
    chunk_bytes: int = DEFAULT_BLOB_CHUNK_BYTES,
    max_bytes: int = DEFAULT_MAX_BLOB_BYTES,
    abort_signal=None,
    on_bytes: Optional[Callable[[int], None]] = None,
) -> bytearray:
    validate_blob_params(blob_id, total_bytes, num_parts, max_bytes=max_bytes)
    buf = bytearray(total_bytes)
    mv = memoryview(buf)
    headers = {BLOB_GRANT_HEADER: grant}
    connector = aiohttp.TCPConnector(limit=max(4, num_parts), ssl=ssl_context)
    client_timeout = aiohttp.ClientTimeout(total=timeout)
    received_bytes = 0

    async def _fetch_part(session: aiohttp.ClientSession, part_idx: int) -> None:
        nonlocal received_bytes
        start, end = blob_part_range(total_bytes, num_parts, part_idx)
        url = f"{base_url.rstrip('/')}/{BLOB_PATH}/{blob_id}"
        if num_parts > 1:
            url = f"{url}/{part_idx}"
        async with session.get(url, headers=headers, allow_redirects=False) as resp:
            if resp.status != 200:
                raise RuntimeError(f"blob GET failed with HTTP {resp.status}")
            pos = start
            async for chunk in resp.content.iter_chunked(chunk_bytes):
                if abort_signal is not None and abort_signal.triggered:
                    raise RuntimeError("blob download aborted")
                n = len(chunk)
                if pos + n > end:
                    raise RuntimeError("blob response exceeded expected byte range")
                mv[pos : pos + n] = chunk
                pos += n
                received_bytes += n
                if on_bytes is not None:
                    on_bytes(received_bytes)
            if pos != end:
                raise RuntimeError(f"blob response truncated: got {pos - start} of {end - start} bytes")

    async with aiohttp.ClientSession(connector=connector, timeout=client_timeout, trust_env=False) as session:
        if num_parts == 1:
            await _fetch_part(session, 0)
        else:
            await asyncio.gather(*(_fetch_part(session, i) for i in range(num_parts)))
    return buf


class WsConnection(Connection):
    def __init__(self, websocket: Any, aio_context: AioContext, connector: ConnectorInfo, ssl_context):
        super().__init__(connector)
        self.websocket = websocket
        self.aio_context = aio_context
        self.closing = False
        self.ssl_context = ssl_context

        self.conn_props = self._get_ws_properties()

    def get_conn_properties(self) -> dict:
        return self.conn_props

    def close(self):
        self.closing = True
        self.aio_context.run_coro(self.websocket.close())

    def send_frame(self, frame: BytesAlike):
        if self.closing:
            return
        try:
            run_coro_backpressure(self.aio_context, self._async_send_frame(frame), lambda: self.closing)
        except Exception as ex:
            if not self.closing:
                log.error(f"Error sending frame for connection {self}, closing: {secure_format_exception(ex)}")
                self.close()

    def _get_ws_properties(self) -> dict:

        conn_props = {}
        local_sock = self.websocket.get_extra_info("sockname")
        if local_sock:
            conn_props[DriverParams.LOCAL_ADDR.value] = f"{local_sock[0]}:{local_sock[1]}"

        peer_sock = self.websocket.get_extra_info("peername")
        if peer_sock:
            conn_props[DriverParams.PEER_ADDR.value] = f"{peer_sock[0]}:{peer_sock[1]}"

        ssl_object = self.websocket.get_extra_info("ssl_object")
        self.record_peer(
            conn_props, ssl_object.getpeercert(binary_form=True) if ssl_object else None, bool(self.ssl_context)
        )

        return conn_props

    async def _async_send_frame(self, frame: BytesAlike):
        try:
            await self.websocket.send_bytes(frame)
        except Exception as ex:
            log.error(f"Error sending frame for connection {self}, closing: {secure_format_exception(ex)}")
            self.close()


class AioHttpDriver(AioBaseDriver):
    """Async HTTP driver using aiohttp library"""

    def __init__(self):
        super().__init__()
        self.aio_context = AioContext.get_global_context()
        self.loop = self.aio_context.get_event_loop()
        self.ssl_context = None
        self.stop_event = self.loop.create_future()
        self.app = None
        self.site = None
        self.runner = None
        self._blobs: Dict[str, _BlobEntry] = {}
        self._blobs_lock = threading.Lock()
        self._blob_purge_task = None
        self.max_blob_bytes = DEFAULT_MAX_BLOB_BYTES
        self.blob_chunk_bytes = DEFAULT_BLOB_CHUNK_BYTES

    def register_blob(
        self,
        segments: List[memoryview],
        total_bytes: int,
        ttl: float,
        num_parts: int = 1,
        max_bytes: Optional[int] = None,
        on_done: Optional[Callable[[bool], None]] = None,
        keep_alive: Any = None,
    ) -> Tuple[str, str]:
        if self.is_stopping():
            raise RuntimeError("HTTP driver is stopping")
        limit = self.max_blob_bytes if max_bytes is None else min(self.max_blob_bytes, max_bytes)
        if type(total_bytes) is not int or total_bytes < 0 or total_bytes > limit:
            raise ValueError(f"blob size {total_bytes} exceeds limit {limit}")
        if type(num_parts) is not int or not (1 <= num_parts <= MAX_BLOB_PARTS):
            raise ValueError(f"num_parts must be in [1, {MAX_BLOB_PARTS}], got {num_parts}")
        if ttl <= 0:
            raise ValueError(f"ttl must be positive, got {ttl}")
        seg_ends = []
        running = 0
        for seg in segments:
            running += len(seg)
            seg_ends.append(running)
        if running != total_bytes:
            raise ValueError(f"segment total {running} does not match declared {total_bytes}")

        now = time.monotonic()
        blob_id = secrets.token_urlsafe(16)
        grant = secrets.token_urlsafe(32)
        token_digest = hashlib.sha256(grant.encode("ascii")).digest()
        entry = _BlobEntry(
            token_digest=token_digest,
            segments=segments,
            seg_ends=seg_ends,
            total_bytes=total_bytes,
            num_parts=num_parts,
            expires_at=now + ttl,
            keep_alive=keep_alive,
            on_done=on_done,
        )
        expired_callbacks = []
        with self._blobs_lock:
            if self.is_stopping():
                raise RuntimeError("HTTP driver is stopping")
            expired_callbacks = self._purge_expired_blobs_locked(now)
            if len(self._blobs) >= MAX_ACTIVE_BLOBS:
                raise RuntimeError("too many active blob grants")
            self._blobs[blob_id] = entry
        for cb in expired_callbacks:
            _dispatch_blob_callback(cb, False)
        return blob_id, grant

    def release_blob(self, blob_id: str) -> None:
        cb = None
        with self._blobs_lock:
            entry = self._blobs.pop(blob_id, None)
            if entry is not None:
                entry.failed = True
                entry.segments = []
                entry.keep_alive = None
                if not entry.done_called:
                    entry.done_called = True
                    cb = entry.on_done
        _dispatch_blob_callback(cb, False)

    def purge_expired_blobs(self) -> None:
        now = time.monotonic()
        with self._blobs_lock:
            expired_callbacks = self._purge_expired_blobs_locked(now)
        for cb in expired_callbacks:
            _dispatch_blob_callback(cb, False)

    def _purge_expired_blobs_locked(self, now: float) -> List[Callable[[bool], None]]:
        expired = [bid for bid, entry in self._blobs.items() if entry.expires_at <= now]
        callbacks = []
        for bid in expired:
            entry = self._blobs.pop(bid)
            entry.failed = True
            entry.segments = []
            entry.keep_alive = None
            if not entry.done_called:
                entry.done_called = True
                if entry.on_done:
                    callbacks.append(entry.on_done)
        return callbacks

    async def _blob_purge_loop(self) -> None:
        while not self.is_stopping():
            try:
                await asyncio.sleep(BLOB_PURGE_INTERVAL)
                self.purge_expired_blobs()
            except asyncio.CancelledError:
                return
            except Exception as ex:
                log.error(f"Blob expiry purge loop error: {secure_format_exception(ex)}")

    def _finish_blob_part(self, blob_id: str, entry: _BlobEntry, ok: bool) -> None:
        cb = None
        failed = False
        with self._blobs_lock:
            if not ok:
                entry.failed = True
                self._blobs.pop(blob_id, None)
            else:
                entry.completed_parts += 1
            if not entry.done_called and (entry.failed or entry.completed_parts == entry.num_parts):
                entry.done_called = True
                entry.segments = []
                entry.keep_alive = None
                failed = entry.failed
                cb = entry.on_done
        _dispatch_blob_callback(cb, ok and not failed)

    @staticmethod
    def supported_transports() -> List[str]:
        return ["http", "https"]

    @staticmethod
    def capabilities() -> Dict[str, Any]:
        return {DriverCap.SEND_HEARTBEAT.value: True, DriverCap.SUPPORT_SSL.value: True}

    def listen(self, connector: ConnectorInfo):
        self.connector = connector
        self.ssl_context = net_utils.get_ssl_context(self.connector.params, True)

        params = connector.params
        host = params.get(DriverParams.HOST.value)
        port = params.get(DriverParams.PORT.value)

        app = web.Application(client_max_size=MAX_FRAME_SIZE)
        app.router.add_get(f"/{WS_PATH}", self._websocket_handler)
        app.router.add_get(f"/{BLOB_PATH}/{{blob_id}}", self._blob_handler)
        app.router.add_get(f"/{BLOB_PATH}/{{blob_id}}/{{part_idx}}", self._blob_handler)

        async def setup():
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            site = web.TCPSite(runner, host, port, ssl_context=self.ssl_context)
            await site.start()
            # Publish only after startup so shutdown cannot detach a partially started site.
            self.app, self.runner, self.site = app, runner, site
            self._blob_purge_task = asyncio.create_task(self._blob_purge_loop())
            if self.is_stopping() or connector.stopped.is_set() or self.stop_event.done():
                await self._async_shutdown()
            await self.stop_event

        self.aio_context.run_coro(setup()).result()

    def connect(self, connector: ConnectorInfo):
        self.connector = connector
        self.ssl_context = net_utils.get_ssl_context(self.connector.params, False)

        async def async_connect():
            params = connector.params
            host = params.get(DriverParams.HOST.value)
            port = params.get(DriverParams.PORT.value)
            scheme = "wss" if self.ssl_context else "ws"
            url = f"{scheme}://{host}:{port}/{WS_PATH}"

            async with aiohttp.ClientSession(trust_env=True) as session:
                async with session.ws_connect(url, ssl_context=self.ssl_context, max_msg_size=MAX_FRAME_SIZE) as ws:
                    await self._connection_handler(ws)

        try:
            self.aio_context.run_coro(self._run_connect(connector, async_connect)).result()
        except CancelledError:
            log.debug(f"Connector {connector} is cancelled")

    def shutdown(self):
        self.stop_connection_admission()
        return self.aio_context.run_coro(self._async_shutdown())

    @staticmethod
    def get_urls(scheme: str, resources: dict) -> (str, str):
        secure = requires_secure_connection(resources)
        if secure:
            scheme = "https"

        return get_tcp_urls(scheme, resources)

    # Internal methods

    async def _connection_handler(self, websocket):
        # A pending upgrade or incoming request may complete after shutdown's
        # connection snapshot. Do not admit it into the receive loop.
        if self.is_stopping() or self.connector.stopped.is_set():
            await websocket.close()
            return
        conn = None
        try:
            conn = WsConnection(websocket, self.aio_context, self.connector, self.ssl_context)
            if not self.add_connection(conn):
                await websocket.close()
                return
            await self._read_loop(conn)
        except Exception as ex:
            conn_info = str(conn) if conn else "N/A"
            log.error(f"Connection {conn_info} is closed due to error: {secure_format_exception(ex)}")
        finally:
            if conn:
                self.close_connection(conn)

    async def _websocket_handler(self, request: Request) -> StreamResponse:
        ws = web.WebSocketResponse(max_msg_size=MAX_FRAME_SIZE)
        await ws.prepare(request)
        await self._connection_handler(ws)
        return ws

    async def _blob_handler(self, request: Request) -> StreamResponse:
        blob_id = request.match_info.get("blob_id", "")
        raw_part = request.match_info.get("part_idx")
        try:
            part_idx = int(raw_part) if raw_part is not None else 0
        except ValueError:
            return web.Response(status=400)

        raw_grant = request.headers.get(BLOB_GRANT_HEADER)
        grant_digest = None
        if raw_grant:
            try:
                grant_digest = hashlib.sha256(raw_grant.encode("ascii")).digest()
            except UnicodeEncodeError:
                return web.Response(status=403)

        now = time.monotonic()
        expired_callbacks = []
        status = 200
        entry = None
        segments = None
        seg_ends = None
        _keep_alive = None
        with self._blobs_lock:
            expired_callbacks = self._purge_expired_blobs_locked(now)
            candidate = self._blobs.get(blob_id)
            if candidate is None:
                status = 404
            elif grant_digest is None or not hmac.compare_digest(grant_digest, candidate.token_digest):
                status = 403
            elif candidate.total_bytes > self.max_blob_bytes:
                status = 413
            elif not (0 <= part_idx < candidate.num_parts) or part_idx in candidate.claimed_parts:
                status = 403
            elif candidate.failed:
                status = 404
            else:
                candidate.claimed_parts.add(part_idx)
                entry = candidate
                segments = entry.segments
                seg_ends = entry.seg_ends
                _keep_alive = entry.keep_alive
                if len(entry.claimed_parts) == entry.num_parts:
                    self._blobs.pop(blob_id, None)
        for cb in expired_callbacks:
            _dispatch_blob_callback(cb, False)
        if status != 200 or entry is None or segments is None or seg_ends is None:
            return web.Response(status=status)

        start, end = blob_part_range(entry.total_bytes, entry.num_parts, part_idx)
        resp = web.StreamResponse(status=200, headers={"Content-Type": "application/octet-stream"})
        resp.content_length = end - start
        chunk_bytes = self.blob_chunk_bytes
        ok = False
        try:
            await resp.prepare(request)
            with self._blobs_lock:
                if entry.failed:
                    raise RuntimeError("blob transfer aborted before streaming")
            seg_start = 0
            for seg, seg_end in zip(segments, seg_ends):
                if seg_end <= start:
                    seg_start = seg_end
                    continue
                if seg_start >= end:
                    break
                lo = max(0, start - seg_start)
                hi = min(len(seg), end - seg_start)
                pos = lo
                while pos < hi:
                    nxt = min(hi, pos + chunk_bytes)
                    await resp.write(seg[pos:nxt])
                    pos = nxt
                seg_start = seg_end
            await resp.write_eof()
            ok = True
        except Exception as ex:
            log.debug(f"Blob stream failed for part {part_idx}: {secure_format_exception(ex)}")
            raise
        finally:
            self._finish_blob_part(blob_id, entry, ok)
        return resp

    @staticmethod
    async def _read_loop(conn: WsConnection):

        async for msg in conn.websocket:
            if msg.type == aiohttp.WSMsgType.BINARY:
                conn.process_frame(msg.data)
            elif msg.type == aiohttp.WSMsgType.CLOSE:
                log.info(f"{conn} is closed by peer")
                break
            elif msg.type == aiohttp.WSMsgType.ERROR:
                log.error(f"{conn} is closed due to error: {conn.websocket.exception()}")
                break
            else:
                log.info(f"Unknown message type {msg.type} received, ignored")

            if conn.closing:
                log.info(f"Connection {conn} is closed by calling close()")
                break

    async def _async_shutdown(self):
        self.stop_connection_admission()
        # Keep completion behind cleanup, including when shutdown calls overlap.
        async with self._shutdown_lock:
            await self._cancel_connect_tasks()
            self.close_all()

            purge_task, self._blob_purge_task = self._blob_purge_task, None
            if purge_task:
                purge_task.cancel()
                try:
                    await purge_task
                except asyncio.CancelledError:
                    pass

            pending_callbacks = []
            with self._blobs_lock:
                for entry in self._blobs.values():
                    entry.failed = True
                    entry.segments = []
                    entry.keep_alive = None
                    if not entry.done_called:
                        entry.done_called = True
                        if entry.on_done:
                            pending_callbacks.append(entry.on_done)
                self._blobs.clear()
            for cb in pending_callbacks:
                _dispatch_blob_callback(cb, False)

            # Detach before awaiting so repeated shutdowns cannot clean up the same site.
            site, self.site = self.site, None
            runner, self.runner = self.runner, None
            app, self.app = self.app, None

            if site:
                await site.stop()

            if runner:
                await runner.cleanup()

            if app:
                await app.shutdown()
                await app.cleanup()

            if self.stop_event and not self.stop_event.done():
                self.stop_event.set_result(None)
