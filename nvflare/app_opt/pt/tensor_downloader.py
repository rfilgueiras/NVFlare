# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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
import json
import math
import os
import struct
import tempfile
import threading
import weakref
from contextlib import nullcontext
from typing import Any, List, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save as save_tensors

from nvflare.app_common.utils.tensor_disk_offload_context import (
    _TENSOR_DISK_OFFLOAD_CONTEXT,
    _TENSOR_DISK_OFFLOAD_ROOT_DIR,
    TensorDiskOffloadContext,
)
from nvflare.fuel.f3.cellnet.cell import Cell
from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.f3.streaming.cacheable import CacheableObject, ItemConsumer
from nvflare.fuel.f3.streaming.download_service import download_object
from nvflare.fuel.f3.streaming.obj_downloader import ObjectDownloader
from nvflare.fuel.f3.streaming.stream_types import DownloadCancelled
from nvflare.fuel.f3.streaming.stream_utils import stream_thread_pool

from .lazy_tensor_dict import _MODEL_ID, LazyTensorDict, _cleanup_temp_dir, _LazyRef, read_safetensors_metadata
from .tensor_file_ref import _TensorFileRef

_TWO_MB = 2 * 1024 * 1024
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
_ACTIVE_DISK_TENSOR_CONSUMERS = weakref.WeakSet()
_ACTIVE_DISK_TENSOR_CONSUMERS_LOCK = threading.Lock()

_ST_TO_TORCH_DTYPE = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}


def _load_safetensors_zero_copy(buf) -> dict[str, torch.Tensor]:
    if isinstance(buf, memoryview):
        if buf.readonly or not buf.c_contiguous or buf.ndim != 1:
            buf = bytearray(buf)
    elif not isinstance(buf, bytearray):
        buf = bytearray(buf)

    if len(buf) < 8:
        raise ValueError("truncated safetensors header length")
    header_len = struct.unpack_from("<Q", buf, 0)[0]
    if header_len > MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(f"safetensors header exceeds {MAX_SAFETENSORS_HEADER_BYTES} bytes")
    data_base = 8 + header_len
    if data_base > len(buf):
        raise ValueError("truncated safetensors header")
    mv = memoryview(buf)
    header = json.loads(bytes(mv[8:data_base]))
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")
    data_len = len(buf) - data_base
    out: dict[str, torch.Tensor] = {}
    ranges: List[Tuple[int, int]] = []
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(key, str) or not isinstance(meta, dict):
            raise ValueError(f"invalid metadata entry for tensor {key!r}")
        raw_dtype = meta.get("dtype")
        dtype = _ST_TO_TORCH_DTYPE.get(raw_dtype) if isinstance(raw_dtype, str) else None
        if dtype is None:
            raise ValueError(f"unsupported safetensors dtype {raw_dtype!r}")
        raw_shape = meta.get("shape")
        if not isinstance(raw_shape, list) or any(type(d) is not int or d < 0 for d in raw_shape):
            raise ValueError(f"invalid shape for tensor {key!r}")
        shape = tuple(raw_shape)
        raw_offsets = meta.get("data_offsets")
        if (
            not isinstance(raw_offsets, list)
            or len(raw_offsets) != 2
            or type(raw_offsets[0]) is not int
            or type(raw_offsets[1]) is not int
        ):
            raise ValueError(f"invalid data_offsets for tensor {key!r}")
        start, end = raw_offsets
        if not (0 <= start <= end <= data_len):
            raise ValueError(f"invalid data_offsets for tensor {key!r}")
        numel = math.prod(shape) if shape else 1
        elem_size = torch.empty((), dtype=dtype).element_size()
        if end - start != numel * elem_size:
            raise ValueError(f"byte length mismatch for tensor {key!r}")
        if end > start:
            ranges.append((start, end))
        if numel == 0:
            out[key] = torch.empty(shape, dtype=dtype)
        elif (data_base + start) % elem_size == 0:
            out[key] = torch.frombuffer(buf, dtype=dtype, count=numel, offset=data_base + start).reshape(shape)
        else:
            raw = bytearray(mv[data_base + start : data_base + end])
            out[key] = torch.frombuffer(raw, dtype=dtype, count=numel).reshape(shape)
    ranges.sort()
    prev_end = 0
    for start, end in ranges:
        if start < prev_end:
            raise ValueError("overlapping tensor byte ranges in safetensors header")
        prev_end = end
    return out


def cleanup_active_disk_tensor_downloads(reason: str = "download aborted", root_dir: Optional[str] = None) -> None:
    """Clean partial tensor offload dirs still owned by active disk consumers.

    Args:
        reason: local cancellation reason recorded on each selected consumer.
        root_dir: when set, only clean consumers writing below this root.
    """
    with _ACTIVE_DISK_TENSOR_CONSUMERS_LOCK:
        consumers = list(_ACTIVE_DISK_TENSOR_CONSUMERS)

    for consumer in consumers:
        if root_dir is None or consumer.is_under_root(root_dir):
            consumer.cleanup(cancel_reason=reason)


def _serialize_tensor(key: str, tensor: torch.Tensor) -> bytes:
    return save_tensors({key: tensor.contiguous()})


class TensorDownloadable(CacheableObject):
    """Downloadable over a dict of tensors or disk-backed lazy tensor refs."""

    def __init__(self, tensors: dict, max_chunk_size: int, max_cache_bytes: Optional[int] = None):
        self.size = len(tensors)
        self.keys = list(tensors.keys())
        self._prefetch_lock = threading.Lock()
        self._prefetch_futures = {}
        self._readers = {}
        self._released = False
        if max_cache_bytes is None:
            max_cache_bytes = CommConfigurator().get_streaming_max_cache_bytes()
        super().__init__(tensors, max_chunk_size, max_cache_bytes=max_cache_bytes)
        if any(isinstance(value, (_LazyRef, _TensorFileRef)) for value in tensors.values()):
            # Lazy refs are re-read from disk for each receiver. A shared chunk cache would
            # otherwise grow toward the model size when receivers progress at different speeds.
            self.clear_cache()

    def get_item_count(self) -> int:
        return self.size

    def produce_item(self, index: int) -> bytes:
        key = self.keys[index]
        with self._prefetch_lock:
            future = self._prefetch_futures.pop(index, None)
        if future:
            return future.result()
        base_obj = self.base_obj
        if base_obj is None:
            raise RuntimeError(f"item {index} requested after tensors were released")
        tensor = base_obj[key]
        if isinstance(tensor, _TensorFileRef):
            return tensor.serialize(key)
        if isinstance(tensor, _LazyRef):
            if tensor.verified_fingerprint is not None:
                # Use the opener bound to the verified task artifact.
                with tensor.open(backend="pread") as reader:
                    tensor = reader.get_tensor(tensor.key)
            else:
                reader = self._get_reader(tensor)
                tensor = reader.get_tensor(tensor.key)
        return _serialize_tensor(key, tensor)

    def _get_reader(self, ref: _LazyRef):
        # Use pread to reuse the file and header without retaining a full-model memory mapping.
        with self._prefetch_lock:
            if self._released:
                raise RuntimeError("tensors were released")
            path = ref.file_path
            key = (path, ref._model_id)
            entry = self._readers.get(key)
            if entry is None:
                identity = os.stat(path)
                reader = safe_open(path, framework="pt", backend="pread")
                if (reader.metadata() or {}).get(_MODEL_ID) != ref._model_id:
                    raise RuntimeError("disk-backed model was replaced before tensor read")
                entry = (identity, reader)
            # Check cached readers too, including replacement during the initial open.
            if not os.path.samestat(os.stat(path), entry[0]):
                raise RuntimeError("disk-backed model was replaced before tensor read")
            self._readers[key] = entry
            # A local reference keeps an in-flight reader alive during release.
            return entry[1]

    def prefetch_item(self, index: int):
        with self._prefetch_lock:
            if self._released or index in self._prefetch_futures:
                return
            base_obj = self.base_obj
            if base_obj is None:
                return
            key = self.keys[index]
            if isinstance(base_obj[key], (_LazyRef, _TensorFileRef)):
                # Avoid retaining another tensor or serialized payload ahead of the receiver.
                return
            future = stream_thread_pool.submit(_serialize_tensor, key, base_obj[key])
            if future:
                self._prefetch_futures[index] = future

    def get_item_size(self, index: int) -> Optional[int]:
        base_obj = self.base_obj
        if base_obj is None:
            return None
        value = base_obj[self.keys[index]]
        if isinstance(value, (_LazyRef, _TensorFileRef)):
            return value.get_metadata().nbytes
        return value.numel() * value.element_size()

    def release(self):
        with self._prefetch_lock:
            self._released = True
            futures = list(self._prefetch_futures.values())
            self._prefetch_futures.clear()
            # Dropping the last reference closes the reader; active calls retain theirs.
            self._readers.clear()
        for future in futures:
            future.cancel()
        super().release()


class TensorConsumer(ItemConsumer):

    def __init__(self, tensors_received_cb, cb_kwargs):
        ItemConsumer.__init__(self)
        self.tensors_received_cb = tensors_received_cb
        self.cb_kwargs = cb_kwargs
        if tensors_received_cb is not None and not callable(tensors_received_cb):
            raise ValueError("tensors_received_cb must be callable")

    def consume_items(self, items: List[Any], result: Any) -> Any:
        if not isinstance(items, list):
            raise TypeError(f"items must be list but got {type(items)}")
        if result is None:
            result = {}

        tensors = {}
        for item in items:
            td = _load_safetensors_zero_copy(item)
            if not isinstance(td, dict):
                raise ValueError("cannot load received bytes to tensors")
            tensors.update(td)

        if self.tensors_received_cb:
            cb_result = self.tensors_received_cb(tensors, **self.cb_kwargs)
            if isinstance(cb_result, dict):
                result.update(cb_result)
        else:
            result.update(tensors)
        return result


def add_tensors(
    downloader: ObjectDownloader,
    tensors: dict[str, torch.Tensor],
    max_chunk_size: int = _TWO_MB,
) -> str:
    """Add tensors to be downloaded to the specified downloader.

    Args:
        downloader: the downloader to add tensors to.
        tensors: state dict to be downloaded
        max_chunk_size: max chunk size

    Returns: reference id for the state dict.

    """
    obj = TensorDownloadable(tensors, max_chunk_size)
    return downloader.add_object(obj)


def download_tensors(
    from_fqcn: str,
    ref_id: str,
    per_request_timeout: float,
    cell: Cell,
    secure=False,
    optional=False,
    abort_signal=None,
    tensors_received_cb=None,
    progress_cb=None,
    **cb_kwargs,
) -> Tuple[str, Optional[dict[str, torch.Tensor]]]:
    """Download the referenced state dict from the source.

    Args:
        from_fqcn: FQCN of the data source.
        ref_id: reference ID of the state dict to be downloaded.
        per_request_timeout: timeout for requests sent to the data source.
        cell: cell to be used for communicating to the data source.
        secure: P2P private mode for communication
        optional: supress log messages of communication
        abort_signal: signal for aborting download.
        tensors_received_cb: the callback to be called when one set of tensors are received

    Returns: tuple of (error message if any, downloaded state dict).

    Raises:
        DownloadUnavailable: another attempt completed this source; retry the enclosing submission.

    """
    consumer = TensorConsumer(tensors_received_cb, cb_kwargs)
    download_object(
        from_fqcn=from_fqcn,
        ref_id=ref_id,
        consumer=consumer,
        per_request_timeout=per_request_timeout,
        cell=cell,
        secure=secure,
        optional=optional,
        abort_signal=abort_signal,
        progress_cb=progress_cb,
    )
    return consumer.error, consumer.result


class DiskTensorConsumer(ItemConsumer):
    """Writes raw safetensors bytes to disk without deserializing to tensors."""

    def __init__(self, temp_dir: str):
        ItemConsumer.__init__(self)
        self._temp_dir = temp_dir
        self._cleaned = False
        self._cancel_reason = None
        self._file_counter = 0
        self.metadata = {}
        self._io_lock = threading.Lock()
        with _ACTIVE_DISK_TENSOR_CONSUMERS_LOCK:
            _ACTIVE_DISK_TENSOR_CONSUMERS.add(self)

    def release(self) -> None:
        # Serialize ownership transfer with cleanup: a cancelled download must
        # never return refs into files that finalization has already removed.
        with self._io_lock:
            if self._cancel_reason is not None:
                raise DownloadCancelled(self._cancel_reason)
            if not self.error:
                with _ACTIVE_DISK_TENSOR_CONSUMERS_LOCK:
                    _ACTIVE_DISK_TENSOR_CONSUMERS.discard(self)
                    self._cleaned = True

    def is_under_root(self, root_dir: str) -> bool:
        try:
            return os.path.commonpath(
                (os.path.realpath(self._temp_dir), os.path.realpath(root_dir))
            ) == os.path.realpath(root_dir)
        except (TypeError, ValueError):
            return False

    def cleanup(self, cancel_reason: Optional[str] = None) -> None:
        # Pipelined downloads can have a chunk write in progress while workflow
        # finalization aborts active consumers. Wait for that write to finish so
        # rmtree cannot race an open/create operation and leave a partial directory.
        with self._io_lock:
            with _ACTIVE_DISK_TENSOR_CONSUMERS_LOCK:
                if self._cleaned:
                    return
                if cancel_reason is not None and not self.error:
                    self._cancel_reason = cancel_reason
                    self.error = cancel_reason
                self._cleaned = True
                _ACTIVE_DISK_TENSOR_CONSUMERS.discard(self)

            _cleanup_temp_dir(self._temp_dir)

    def consume_items(self, items: List[Any], result: Any) -> Any:
        if not isinstance(items, list):
            raise TypeError(f"items must be list but got {type(items)}")
        if result is None:
            result = {}

        with self._io_lock:
            if self._cleaned:
                raise RuntimeError("tensor download was cleaned up")
            for item in items:
                metadata = read_safetensors_metadata(item)
                file_path = os.path.join(self._temp_dir, f"chunk_{self._file_counter}.safetensors")
                self._file_counter += 1
                with open(file_path, "wb") as f:
                    f.write(item)
                for key in metadata:
                    if key in result:
                        raise ValueError(
                            f"Duplicate tensor key '{key}' seen in multiple safetensors chunks; "
                            "streaming data may be malformed."
                        )
                    result[key] = (file_path, key)
                self.metadata.update(metadata)

        return result

    def download_failed(self, ref_id, reason: str):
        with self._io_lock:
            # A late chunk or transport error must not overwrite local cancellation.
            if self._cancel_reason is None:
                super().download_failed(ref_id, reason)
        # Eager cleanup on download callback error; the outer caller may also
        # attempt cleanup via consumer.error path. Double cleanup is intentional
        # and safe because _cleanup_temp_dir handles already-removed paths.
        self.cleanup()


def download_tensors_to_disk(
    from_fqcn: str,
    ref_id: str,
    per_request_timeout: float,
    cell: Cell,
    secure=False,
    optional=False,
    abort_signal=None,
    progress_cb=None,
    root_dir: Optional[str] = None,
    offload_context: Optional[TensorDiskOffloadContext] = None,
) -> Tuple[str, Optional[LazyTensorDict]]:
    """Download tensors to disk instead of memory.

    Args:
        root_dir: optional call-scoped destination root. When omitted, use the
            root configured on the Cell for backward compatibility.
        offload_context: lifecycle guard captured by this decode operation.

    Returns: tuple of (error message if any, LazyTensorDict for lazy access).

    Raises:
        DownloadCancelled: workflow cleanup cancelled this download.
        DownloadUnavailable: another attempt completed this source; retry the enclosing submission.
    """
    cell_ctx = cell.get_fobs_context()
    if root_dir is None:
        root_dir = cell_ctx.get(_TENSOR_DISK_OFFLOAD_ROOT_DIR)
    if not root_dir:
        raise RuntimeError(f"{_TENSOR_DISK_OFFLOAD_ROOT_DIR} is not set in FOBS context")
    if offload_context is None:
        offload_context = cell_ctx.get(_TENSOR_DISK_OFFLOAD_CONTEXT)
    # An explicit call-scoped root (for example Swarm) can differ from the cell's root.
    if offload_context is not None and offload_context.root_dir != root_dir:
        offload_context = None
    with offload_context.lock if offload_context is not None else nullcontext():
        if offload_context is not None and offload_context.closed:
            raise DownloadCancelled("tensor disk offload ended before download started")
        temp_dir = tempfile.mkdtemp(prefix="nvflare_tensors_", dir=root_dir)
        consumer = DiskTensorConsumer(temp_dir)
    try:
        download_object(
            from_fqcn=from_fqcn,
            ref_id=ref_id,
            consumer=consumer,
            per_request_timeout=per_request_timeout,
            cell=cell,
            secure=secure,
            optional=optional,
            abort_signal=abort_signal,
            progress_cb=progress_cb,
        )
    except Exception:
        consumer.cleanup()
        if consumer._cancel_reason is not None:
            raise DownloadCancelled(consumer._cancel_reason)
        raise

    consumer.release()
    if consumer.error:
        consumer.cleanup()
        return consumer.error, None

    key_to_file = consumer.result if consumer.result is not None else {}
    return None, LazyTensorDict(key_to_file=key_to_file, temp_dir=temp_dir, metadata=consumer.metadata)
