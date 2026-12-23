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
import logging
import random
import threading
import time
from concurrent.futures import BrokenExecutor, ThreadPoolExecutor

from nvflare.fuel.f3.connection import BytesAlike
from nvflare.fuel.f3.mpm import MainProcessMonitor

STREAM_THREAD_POOL_SIZE = 128
CALLBACK_THREAD_POOL_SIZE = 64
DOWNLOAD_REQUEST_THREAD_POOL_SIZE = 64
ONE_MB = 1024 * 1024
MILLION = 1000000

lock = threading.Lock()
sid_base = int(time.time() * MILLION) + random.randint(0, MILLION)  # microseconds + random
stream_count = 0

log = logging.getLogger(__name__)


class CheckedExecutor(ThreadPoolExecutor):
    """This executor ignores task after shutting down"""

    def __init__(self, max_workers=None, thread_name_prefix=""):
        super().__init__(max_workers, thread_name_prefix)
        self.stopped = False
        # ThreadPoolExecutor protects its own shutdown flag, but our public
        # ``stopped`` check used to happen before entering that protection. A
        # concurrent shutdown could therefore land between the check and
        # ``super().submit()`` and raise "cannot schedule new futures after
        # shutdown" on an F3 worker during process teardown.
        self._lifecycle_lock = threading.Lock()

    def shutdown(self, wait=True, *, cancel_futures=False):
        # Mark both our wrapper and the base executor stopped while submitters
        # are excluded. Do not hold this lock while waiting for workers: an
        # already-admitted task may itself make a best-effort nested submission.
        with self._lifecycle_lock:
            if not self.stopped:
                self.stopped = True
                super().shutdown(wait=False, cancel_futures=cancel_futures)
        if wait:
            super().shutdown(wait=True, cancel_futures=cancel_futures)

    def submit(self, fn, *args, **kwargs):
        with self._lifecycle_lock:
            if self.stopped:
                log.debug(f"Call {fn} is ignored after streaming shutting down")
                return None
            try:
                return super().submit(fn, *args, **kwargs)
            except BrokenExecutor:
                # A genuinely broken pool is not a lifecycle stop and must remain
                # visible to the caller.
                raise
            except RuntimeError as e:
                # ThreadPoolExecutor.submit raises RuntimeError after either pool
                # shutdown or interpreter shutdown. Other RuntimeErrors, notably
                # Thread.start() failing under PID/thread pressure after submit has
                # enqueued work, describe a live but resource-starved pool and must
                # remain visible without permanently bricking future submissions.
                if not str(e).startswith("cannot schedule new futures after"):
                    raise
                self.stopped = True
                log.debug(f"Call {fn} is ignored after the executor shut down")
                return None


stream_thread_pool = CheckedExecutor(STREAM_THREAD_POOL_SIZE, "stm")
callback_thread_pool = CheckedExecutor(CALLBACK_THREAD_POOL_SIZE, "stm_cb")
download_request_thread_pool = CheckedExecutor(DOWNLOAD_REQUEST_THREAD_POOL_SIZE, "stm_dl")


def wrap_view(buffer: BytesAlike) -> memoryview:
    if isinstance(buffer, memoryview):
        view = buffer
    else:
        view = memoryview(buffer)

    return view


def gen_stream_id() -> int:
    global lock, stream_count, sid_base
    with lock:
        stream_count += 1
    return sid_base + stream_count


class FastBuffer:
    """A buffer with fast appending"""

    def __init__(self, buf: BytesAlike = None):
        self.buffer = bytearray(buf) if buf else bytearray()
        self.size = len(self.buffer)
        self.capacity = self.size

    def to_bytes(self) -> BytesAlike:
        """Return bytes-like object.
        Once this method is called, append() may not work any longer, since the buffer may have been exported"""
        return self.buffer

    def append(self, buf: BytesAlike):
        """Append bytes-like data into the underlying bytearray."""
        if not buf:
            return self

        self.buffer.extend(buf)
        self.size = len(self.buffer)
        self.capacity = self.size
        return self

    def __len__(self):
        return self.size


def stream_stats_category(fqcn: str, channel: str, topic: str, stream_type: str = "byte"):
    return f"{fqcn}:{stream_type}:{channel}:{topic}"


def stream_shutdown():
    download_request_thread_pool.shutdown(wait=True)
    callback_thread_pool.shutdown(wait=True)
    stream_thread_pool.shutdown(wait=True)


MainProcessMonitor.add_cleanup_cb(stream_shutdown)
