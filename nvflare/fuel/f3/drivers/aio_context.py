# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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
import os
import threading
import time
from collections import deque
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Callable, Optional

from nvflare.fuel.f3.connection import OwnedByteArray
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.security.logging import secure_format_exception

DEFAULT_SEND_MAX_FRAMES = 8
DEFAULT_SEND_MAX_BYTES = 16 * 1024 * 1024


def snapshot_immutable_part(part, owned: bool = False):
    if isinstance(part, bytes) or isinstance(part, OwnedByteArray):
        return part
    if isinstance(part, bytearray):
        return part if owned else bytes(part)
    if isinstance(part, memoryview):
        if part.c_contiguous and part.ndim == 1 and part.itemsize == 1:
            if (part.readonly and isinstance(part.obj, bytes)) or isinstance(part.obj, OwnedByteArray):
                if part.nbytes == len(part.obj) and part.format == "B":
                    return part.obj
                return memoryview(part).cast("B")
        return bytes(part)
    return part


class AsyncSendWindow:
    """Bounded FIFO send queue drained by a single asyncio task on the AioContext loop."""

    def __init__(
        self,
        aio_ctx: "AioContext",
        async_send: Callable[[object], object],
        is_closing: Callable[[], bool],
        on_error: Optional[Callable[[Exception], None]] = None,
        max_frames: int = DEFAULT_SEND_MAX_FRAMES,
        max_bytes: int = DEFAULT_SEND_MAX_BYTES,
    ):
        self._aio_ctx = aio_ctx
        self._async_send = async_send
        self._is_closing = is_closing
        self._on_error = on_error
        self._max_frames = max_frames
        self._max_bytes = max_bytes
        self._cond = threading.Condition()
        self._queue = deque()
        self._inflight_bytes = 0
        self._draining = False
        self._closed = False
        self._pending_error = None

    def enqueue(self, item, size: int) -> None:
        loop = self._aio_ctx.get_event_loop()
        if loop.is_closed():
            return
        on_loop = False
        try:
            on_loop = asyncio.get_running_loop() is loop
        except RuntimeError:
            pass
        if on_loop:
            with self._cond:
                if self._pending_error is not None:
                    err, self._pending_error = self._pending_error, None
                    raise err
                if self._closed or self._is_closing():
                    return
                # shortcut: loop-thread sends bypass max_frames/max_bytes to avoid self-deadlock, move loop senders off-thread if loop callers burst bulk frames
                self._queue.append((item, size, time.monotonic()))
                self._inflight_bytes += size
                if not self._draining:
                    self._draining = True
                    loop.create_task(self._drain())
            return

        with self._cond:
            while (
                not self._closed
                and not self._is_closing()
                and not loop.is_closed()
                and (
                    len(self._queue) >= self._max_frames
                    or (self._queue and self._inflight_bytes + size > self._max_bytes)
                )
            ):
                if self._pending_error is not None:
                    err, self._pending_error = self._pending_error, None
                    raise err
                self._cond.wait(timeout=0.1)

            if self._pending_error is not None:
                err, self._pending_error = self._pending_error, None
                raise err
            if self._closed or self._is_closing() or loop.is_closed():
                return

            self._queue.append((item, size, time.monotonic()))
            self._inflight_bytes += size
            schedule = not self._draining
            if schedule:
                self._draining = True

        if schedule:
            try:
                loop.call_soon_threadsafe(self._start_drain, loop)
            except RuntimeError:
                with self._cond:
                    self._draining = False
                    self._queue.clear()
                    self._inflight_bytes = 0
                    self._cond.notify_all()

    def _start_drain(self, loop) -> None:
        if loop.is_closed():
            with self._cond:
                self._draining = False
                self._queue.clear()
                self._inflight_bytes = 0
                self._cond.notify_all()
            return
        loop.create_task(self._drain())

    async def _drain(self) -> None:
        while True:
            with self._cond:
                if self._closed or self._is_closing() or not self._queue:
                    self._draining = False
                    if self._closed or self._is_closing():
                        self._queue.clear()
                        self._inflight_bytes = 0
                    self._cond.notify_all()
                    return
                item, size, _started_at = self._queue[0]

            try:
                await self._async_send(item)
            except Exception as ex:
                with self._cond:
                    if self._pending_error is None:
                        self._pending_error = ex
                    self._queue.clear()
                    self._inflight_bytes = 0
                    self._draining = False
                    self._cond.notify_all()
                if self._on_error is not None:
                    self._on_error(ex)
                return

            with self._cond:
                if self._queue:
                    self._queue.popleft()
                    self._inflight_bytes = max(0, self._inflight_bytes - size)
                self._cond.notify_all()

    def get_oldest_inflight_seconds(self) -> float:
        with self._cond:
            if not self._queue:
                return 0.0
            return time.monotonic() - self._queue[0][2]

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._queue.clear()
            self._inflight_bytes = 0
            self._cond.notify_all()


def run_coro_backpressure(aio_ctx: "AioContext", coro, is_closing: Callable[[], bool]):
    loop = aio_ctx.get_event_loop()
    future = aio_ctx.run_coro(coro)
    try:
        if asyncio.get_running_loop() is loop:
            return future
    except RuntimeError:
        pass
    while not is_closing() and not loop.is_closed():
        try:
            return future.result(timeout=0.1)
        except FuturesTimeoutError:
            continue
    if not loop.is_closed():
        future.cancel()
    return None


class AioContext:
    """Asyncio context. Used to share the asyncio event loop among multiple classes"""

    _ctx_lock = threading.Lock()
    _global_ctx = None

    def __init__(self, name):
        self.closed = False
        self.name = name
        self.loop = None
        self.ready = threading.Event()
        self.logger = get_obj_logger(self)
        self.logger.debug(f"{os.getpid()}: ******** Created AioContext {name}")

    def get_event_loop(self):
        t = threading.current_thread()
        if not self.ready.is_set():
            self.logger.debug(f"{os.getpid()} {t.name}: {self.name}: waiting for loop to be ready")
            self.ready.wait()

        return self.loop

    def _handle_exception(self, loop, context):
        try:
            msg = context.get("exception", context["message"])
            self.logger.debug(f"AIO Exception: {msg}")
        except Exception as ex:
            # ignore exception in the exception handler
            self.logger.debug(f"exception in aio exception handler: {ex}")

    def run_aio_loop(self):
        self.logger.debug(f"{self.name}: started AioContext in thread {threading.current_thread().name}")
        # self.loop = asyncio.get_event_loop()
        self.loop = asyncio.new_event_loop()
        self.loop.set_exception_handler(self._handle_exception)
        asyncio.set_event_loop(self.loop)
        self.logger.debug(f"{self.name}: got loop: {id(self.loop)}")
        self.ready.set()
        try:
            self.loop.run_forever()
            pending_tasks = asyncio.all_tasks(self.loop)
            for t in [t for t in pending_tasks if not (t.done() or t.cancelled())]:
                # give canceled tasks the last chance to run
                self.loop.run_until_complete(t)
            # self.loop.run_until_complete(self.loop.shutdown_asyncgens())
        except Exception as ex:
            self.logger.error(f"error running aio loop: {secure_format_exception(ex)}")
            raise ex
        finally:
            self.logger.debug(f"{self.name}: AIO Loop run done!")
            self.loop.close()
        self.logger.debug(f"{self.name}: AIO Loop Completed!")

    def run_coro(self, coro):
        event_loop = self.get_event_loop()
        return asyncio.run_coroutine_threadsafe(coro, event_loop)

    def stop_aio_loop(self, grace=1.0):
        self.logger.debug("Cancelling pending tasks")
        pending_tasks = asyncio.all_tasks(self.loop)
        for task in pending_tasks:
            self.logger.debug(f"{self.name}: cancelled a task")
            try:
                # task.cancel()
                self.loop.call_soon_threadsafe(task.cancel)
            except Exception as ex:
                self.logger.debug(f"{self.name}: error cancelling task {type(ex)}")

        # wait until all pending tasks are done
        start = time.time()
        while asyncio.all_tasks(self.loop):
            if time.time() - start > grace:
                self.logger.debug(f"pending tasks are not cancelled in {grace} seconds")
                break
            time.sleep(0.1)

        self.logger.debug("Stopping AIO loop")
        try:
            self.loop.call_soon_threadsafe(self.loop.stop)
        except Exception as ex:
            self.logger.debug(f"Loop stopping error: {secure_format_exception(ex)}")

        start = time.time()
        while self.loop.is_running():
            self.logger.debug("looping still running ...")
            time.sleep(0.1)
            if time.time() - start > grace:
                break

        if self.loop.is_running():
            self.logger.error("could not stop AIO loop")
        else:
            self.logger.debug("stopped loop!")

    @classmethod
    def get_global_context(cls):
        with cls._ctx_lock:
            if not cls._global_ctx:
                cls._global_ctx = AioContext(f"Ctx_{os.getpid()}")
                t = threading.Thread(target=cls._global_ctx.run_aio_loop, name="aio_ctx")
                t.daemon = True
                t.start()
        return cls._global_ctx

    @classmethod
    def close_global_context(cls):
        with cls._ctx_lock:
            if cls._global_ctx:
                cls._global_ctx.stop_aio_loop()
                cls._global_ctx = None
