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
from io import BytesIO
from typing import Any, List, Optional, Tuple

import numpy as np
from safetensors.numpy import load as st_load
from safetensors.numpy import save as st_save

from nvflare.fuel.f3.cellnet.cell import Cell
from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.f3.streaming.cacheable import CacheableObject, ItemConsumer
from nvflare.fuel.f3.streaming.download_service import download_object
from nvflare.fuel.f3.streaming.obj_downloader import ObjectDownloader

_TWO_MB = 2 * 1024 * 1024
_NPY_MAGIC = b"\x93NUMPY"
_NPZ_MAGICS = (b"PK\x03\x04", b"PK\x05\x06")
_SINGLE_ARRAY_KEY = "a"
_SAFETENSORS_DTYPES = frozenset(
    np.dtype(t)
    for t in (
        np.bool_,
        np.int8,
        np.uint8,
        np.int16,
        np.uint16,
        np.int32,
        np.uint32,
        np.int64,
        np.uint64,
        np.float16,
        np.float32,
        np.float64,
        np.complex64,
    )
)


def _supports_safetensors(arr: np.ndarray) -> bool:
    return arr.ndim > 0 and arr.dtype in _SAFETENSORS_DTYPES


def save_arrays(arrays: dict[str, np.ndarray]) -> bytes:
    if arrays and all(_supports_safetensors(v) for v in arrays.values()):
        return st_save({k: np.ascontiguousarray(v) for k, v in arrays.items()})
    stream = BytesIO()
    np.savez(allow_pickle=False, file=stream, **arrays)
    return stream.getvalue()


def load_arrays(data: bytes) -> dict[str, np.ndarray]:
    if not isinstance(data, bytes):
        data = bytes(data)
    if data.startswith(_NPZ_MAGICS):
        stream = BytesIO(data)
        with np.load(stream, allow_pickle=False) as npz_obj:
            return {k: npz_obj[k] for k in npz_obj.files}
    return st_load(data)


def save_array(arr: np.ndarray) -> bytes:
    if _supports_safetensors(arr):
        return st_save({_SINGLE_ARRAY_KEY: np.ascontiguousarray(arr)})
    stream = BytesIO()
    np.save(stream, arr, allow_pickle=False)
    return stream.getvalue()


def load_array(data: bytes) -> np.ndarray:
    if not isinstance(data, bytes):
        data = bytes(data)
    if data.startswith(_NPY_MAGIC):
        return np.load(BytesIO(data), allow_pickle=False)
    return st_load(data)[_SINGLE_ARRAY_KEY]


class ArrayDownloadable(CacheableObject):

    def __init__(self, arrays: dict[str, np.ndarray], max_chunk_size: int, max_cache_bytes: Optional[int] = None):
        self.size = len(arrays)
        self.keys = list(arrays.keys())
        if max_cache_bytes is None:
            max_cache_bytes = CommConfigurator().get_streaming_max_cache_bytes()
        super().__init__(arrays, max_chunk_size, max_cache_bytes=max_cache_bytes)

    def get_item_count(self) -> int:
        return self.size

    def produce_item(self, index: int) -> bytes:
        key = self.keys[index]
        return save_arrays({key: self.base_obj[key]})


class ArrayConsumer(ItemConsumer):

    def __init__(self, arrays_received_cb, cb_kwargs):
        ItemConsumer.__init__(self)
        self.arrays_received_cb = arrays_received_cb
        self.cb_kwargs = cb_kwargs
        if arrays_received_cb is not None and not callable(arrays_received_cb):
            raise ValueError("arrays_received_cb must be callable")

    @staticmethod
    def _to_dict(item: bytes) -> dict:
        return load_arrays(item)

    def consume_items(self, items: List[Any], result: Any) -> Any:
        assert isinstance(items, list)
        if result is None:
            result = {}

        arrays = {}
        for item in items:
            td = self._to_dict(item)
            if not isinstance(td, dict):
                raise ValueError("cannot load received bytes to arrays")
            arrays.update(td)

        if self.arrays_received_cb is not None:
            cb_result = self.arrays_received_cb(arrays, **self.cb_kwargs)
            if isinstance(cb_result, dict):
                result.update(cb_result)
        else:
            result.update(arrays)
        return result


def add_arrays(
    downloader: ObjectDownloader,
    arrays: dict[str, np.ndarray],
    max_chunk_size: int = _TWO_MB,
) -> str:
    """Add arrays to be downloaded to the specified downloader.

    Args:
        downloader: the downloader to add arrays to.
        arrays: arrays to be downloaded
        max_chunk_size: max chunk size

    Returns: reference id for the arrays.

    """
    obj = ArrayDownloadable(arrays, max_chunk_size)
    return downloader.add_object(obj)


def download_arrays(
    from_fqcn: str,
    ref_id: str,
    per_request_timeout: float,
    cell: Cell,
    secure=False,
    optional=False,
    abort_signal=None,
    arrays_received_cb=None,
    progress_cb=None,
    **cb_kwargs,
) -> Tuple[str, Optional[dict[str, np.ndarray]]]:
    """Download the referenced arrays from the source.

    Args:
        from_fqcn: FQCN of the data source.
        ref_id: reference ID of the arrays to be downloaded.
        per_request_timeout: timeout for requests sent to the data source.
        cell: cell to be used for communicating to the data source.
        secure: P2P private mode for communication
        optional: suppress log messages of communication
        abort_signal: signal for aborting download.
        arrays_received_cb: the callback to be called when one set of arrays are received

    Returns: tuple of (error message if any, downloaded state dict).

    Raises:
        DownloadUnavailable: another attempt completed this source; retry the enclosing submission.

    """
    consumer = ArrayConsumer(arrays_received_cb, cb_kwargs)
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
