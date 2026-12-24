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
import logging
import struct
from concurrent.futures import CancelledError
from typing import Any, Dict, List, Sequence

import aiohttp
from aiohttp import web
from aiohttp.web_request import Request
from aiohttp.web_response import StreamResponse

from nvflare.fuel.f3.comm_config_utils import requires_secure_connection
from nvflare.fuel.f3.connection import BytesAlike, Connection
from nvflare.fuel.f3.drivers import net_utils
from nvflare.fuel.f3.drivers.aio_base_driver import AioBaseDriver
from nvflare.fuel.f3.drivers.aio_context import AioContext, AsyncSendWindow, snapshot_immutable_part
from nvflare.fuel.f3.drivers.driver import ConnectorInfo
from nvflare.fuel.f3.drivers.driver_params import DriverCap, DriverParams
from nvflare.fuel.f3.drivers.net_utils import get_tcp_urls
from nvflare.security.logging import secure_format_exception

log = logging.getLogger(__name__)

WS_PATH = "f3"
# WebSocket/HTTP is not subject to the gRPC 2 GiB frame-size limit, so this stays at 2 GiB
# rather than reusing net_utils.MAX_FRAME_SIZE (which is 2 GiB - 2 MiB for gRPC).
MAX_FRAME_SIZE = 2 * 1024 * 1024 * 1024
WS_WRITER_LIMIT = 4 * 1024 * 1024
_WS_PARTS_THRESHOLD = 1024
_PACK_LEN1 = struct.Struct("!BB").pack
_PACK_LEN2 = struct.Struct("!BBH").pack
_PACK_LEN3 = struct.Struct("!BBQ").pack


def _can_write_unmasked_parts(writer) -> bool:
    if writer is None:
        return False
    use_mask = getattr(writer, "use_mask", None)
    compress = getattr(writer, "compress", None)
    transport = getattr(writer, "transport", None)
    protocol = getattr(writer, "protocol", None)
    if use_mask is not False or compress != 0 or transport is None or protocol is None:
        return False
    return (
        isinstance(getattr(writer, "_closing", None), bool)
        and isinstance(getattr(writer, "_output_size", None), int)
        and isinstance(getattr(writer, "_limit", None), int)
        and hasattr(transport, "write")
        and hasattr(transport, "is_closing")
        and isinstance(getattr(protocol, "_paused", None), bool)
        and callable(getattr(protocol, "_drain_helper", None))
    )


def _is_contiguous_1d_bytes_like(part) -> bool:
    if isinstance(part, (bytes, bytearray)):
        return True
    return isinstance(part, memoryview) and part.c_contiguous and part.ndim == 1 and part.itemsize == 1


class WsConnection(Connection):
    def __init__(self, websocket: Any, aio_context: AioContext, connector: ConnectorInfo, ssl_context):
        super().__init__(connector)
        self.websocket = websocket
        self.aio_context = aio_context
        self.closing = False
        self.ssl_context = ssl_context
        writer = getattr(websocket, "_writer", None)
        writer_limit = getattr(writer, "_limit", None)
        if isinstance(writer_limit, int) and writer_limit < WS_WRITER_LIMIT:
            writer._limit = WS_WRITER_LIMIT
        self._send_window = AsyncSendWindow(
            aio_context,
            self._async_send_item,
            lambda: self.closing,
            on_error=self._on_send_error,
        )

        self.conn_props = self._get_ws_properties()

    def get_conn_properties(self) -> dict:
        return self.conn_props

    def close(self):
        self.closing = True
        self._send_window.close()
        self.aio_context.run_coro(self.websocket.close())

    def supports_send_frame_parts(self) -> bool:
        return _can_write_unmasked_parts(getattr(self.websocket, "_writer", None))

    def get_send_stall_seconds(self) -> float:
        return self._send_window.get_oldest_inflight_seconds()

    def send_frame(self, frame: BytesAlike, owned: bool = False):
        if self.closing:
            return
        safe_frame = snapshot_immutable_part(frame, owned=owned)
        try:
            self._send_window.enqueue((False, safe_frame), len(safe_frame))
        except Exception as ex:
            if not self.closing:
                log.error(f"Error sending frame for connection {self}, closing: {secure_format_exception(ex)}")
                self.close()

    def send_owned_frame(self, frame: BytesAlike):
        self.send_frame(frame, owned=True)

    def send_frame_parts(self, parts: Sequence[BytesAlike]):
        if self.closing:
            return
        writer = getattr(self.websocket, "_writer", None)
        if not _can_write_unmasked_parts(writer) or not all(_is_contiguous_1d_bytes_like(p) for p in parts):
            normalized = [
                bytes(p) if isinstance(p, memoryview) and not _is_contiguous_1d_bytes_like(p) else p for p in parts
            ]
            super().send_frame_parts(normalized)
            return
        safe_parts = [snapshot_immutable_part(p) for p in parts]
        total_len = sum(len(p) for p in safe_parts)
        if total_len < _WS_PARTS_THRESHOLD:
            super().send_frame_parts(safe_parts)
            return
        try:
            self._send_window.enqueue((True, (safe_parts, total_len)), total_len)
        except Exception as ex:
            if not self.closing:
                log.error(f"Error sending frame for connection {self}, closing: {secure_format_exception(ex)}")
                self.close()

    def _on_send_error(self, ex: Exception):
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

    async def _async_send_item(self, item):
        is_parts, payload = item
        if is_parts:
            parts, total_len = payload
            await self._async_send_frame_parts(parts, total_len)
        else:
            await self._async_send_frame(payload)

    async def _async_send_frame(self, frame: BytesAlike):
        await self.websocket.send_bytes(frame)

    async def _async_send_frame_parts(self, parts: Sequence[BytesAlike], total_len: int):
        writer = self.websocket._writer
        if writer._closing or writer.transport.is_closing():
            raise aiohttp.ClientConnectionResetError("Cannot write to closing transport")
        if not _can_write_unmasked_parts(writer):
            buf = bytearray(total_len)
            offset = 0
            for part in parts:
                n = len(part)
                buf[offset : offset + n] = part
                offset += n
            await self.websocket.send_bytes(buf)
            return

        first_byte = 0x80 | aiohttp.WSMsgType.BINARY
        if total_len < 126:
            header = _PACK_LEN1(first_byte, total_len)
            header_len = 2
        elif total_len < 65536:
            header = _PACK_LEN2(first_byte, 126, total_len)
            header_len = 4
        else:
            header = _PACK_LEN3(first_byte, 127, total_len)
            header_len = 10

        writer.transport.write(header)
        for part in parts:
            if part:
                writer.transport.write(part)
        writer._output_size += header_len + total_len
        if writer._output_size > writer._limit:
            writer._output_size = 0
            if writer.protocol._paused:
                await writer.protocol._drain_helper()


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

        async def setup():
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            site = web.TCPSite(runner, host, port, ssl_context=self.ssl_context)
            await site.start()
            # Publish only after startup so shutdown cannot detach a partially started site.
            self.app, self.runner, self.site = app, runner, site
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
                async with session.ws_connect(
                    url, ssl_context=self.ssl_context, max_msg_size=MAX_FRAME_SIZE, compress=0
                ) as ws:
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
        ws = web.WebSocketResponse(max_msg_size=MAX_FRAME_SIZE, compress=False, writer_limit=WS_WRITER_LIMIT)
        await ws.prepare(request)
        await self._connection_handler(ws)
        return ws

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
