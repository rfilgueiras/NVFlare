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

"""Unit tests for ArrayDownloadable.

Note: Deep copy protection is now handled at broadcast level in WFCommServer,
not in ArrayDownloadable itself. These tests verify the Downloadable's basic behavior.
"""

from io import BytesIO

import numpy as np
import pytest

from nvflare.app_common.np.np_downloader import _NPZ_MAGICS, ArrayConsumer, ArrayDownloadable


class TestArrayDownloadableBasic:
    """Test basic ArrayDownloadable functionality."""

    def test_basic_functionality(self):
        """Verify basic Downloadable creation and data access."""
        # Create arrays
        arrays = {
            "weights": np.array([[1.0, 2.0], [3.0, 4.0]]),
            "bias": np.array([0.5, 1.5]),
        }

        # Create downloadable
        downloadable = ArrayDownloadable(arrays=arrays, max_chunk_size=1024)

        # Verify basic properties
        assert downloadable.size == 2
        assert set(downloadable.keys) == {"weights", "bias"}
        assert np.allclose(downloadable.base_obj["weights"], arrays["weights"])
        assert np.allclose(downloadable.base_obj["bias"], arrays["bias"])

    def test_shares_memory_with_original(self):
        """Verify that Downloadable references original arrays (no copy at this level)."""
        original = {"layer": np.array([1.0, 2.0, 3.0])}

        downloadable = ArrayDownloadable(arrays=original, max_chunk_size=1024)

        # Should share memory (snapshot is done at broadcast level, not here)
        assert np.shares_memory(
            downloadable.base_obj["layer"], original["layer"]
        ), "Downloadable should share memory with original (copy is done at broadcast level)"

    def test_modification_affects_downloadable(self):
        """Verify that modifications to original DO affect Downloadable (by design).

        Note: Protection against this is now handled at broadcast level in WFCommServer.
        """
        arrays = {"model": np.array([1.0, 2.0])}

        downloadable = ArrayDownloadable(arrays=arrays, max_chunk_size=1024)

        # Modify original
        arrays["model"][0] = 999.0

        # Downloadable IS affected (this is expected - protection is at broadcast level)
        assert downloadable.base_obj["model"][0] == 999.0

    def test_uses_configured_max_cache_bytes_when_omitted(self, monkeypatch):
        from nvflare.fuel.f3.comm_config import CommConfigurator

        monkeypatch.setattr(CommConfigurator, "get_streaming_max_cache_bytes", lambda self, default=None: 2048)
        arrays = {"model": np.array([1.0, 2.0])}

        assert ArrayDownloadable(arrays=arrays, max_chunk_size=1024).max_cache_bytes == 2048
        assert ArrayDownloadable(arrays=arrays, max_chunk_size=1024, max_cache_bytes=0).max_cache_bytes == 0


class TestArrayDownloadableSafetensors:
    @pytest.mark.parametrize(
        "key,arr,expect_npz",
        [
            ("f32", np.array([1.0, 2.5, -3.0], dtype=np.float32), False),
            ("i64", np.array([[1, 2], [3, 4]], dtype=np.int64), False),
            ("bool", np.array([True, False, True], dtype=np.bool_), False),
            ("slice", np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2], False),
            ("neg_stride", np.arange(10, dtype=np.float32)[::-1], False),
            ("fortran", np.asfortranarray(np.arange(6, dtype=np.float32).reshape(2, 3)), False),
            ("complex64", np.array([1 + 2j, 3 - 4j], dtype=np.complex64), False),
            ("empty", np.empty((0, 4), dtype=np.float32), False),
            ("big_endian", np.array([1.0, 2.5, -3.0], dtype=">f4"), True),
            ("scalar0d", np.array(3.14, dtype=np.float32), True),
            ("str", np.array(["foo", "bar"]), True),
            ("structured", np.array([(1, 2.0)], dtype=[("x", "i4"), ("y", "f4")]), True),
            ("complex128", np.array([1 + 2j, 3 + 4j], dtype=np.complex128), True),
        ],
    )
    def test_round_trip_and_format_selection(self, key, arr, expect_npz):
        downloadable = ArrayDownloadable({key: arr}, max_chunk_size=1024)
        payload = downloadable.produce_item(0)
        assert payload.startswith(_NPZ_MAGICS) is expect_npz

        consumer = ArrayConsumer(None, {})
        restored = consumer.consume_items([payload], None)
        assert key in restored
        assert restored[key].dtype == arr.dtype
        assert restored[key].shape == arr.shape
        assert np.array_equal(restored[key], arr)

    def test_object_dtype_rejected_without_pickle(self):
        downloadable = ArrayDownloadable({"obj": np.array([{"a": 1}], dtype=object)}, max_chunk_size=1024)
        with pytest.raises(ValueError, match="allow_pickle=False"):
            downloadable.produce_item(0)

    def test_legacy_npz_backward_compatibility(self):
        arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        stream = BytesIO()
        np.savez(stream, allow_pickle=False, w=arr)

        consumer = ArrayConsumer(None, {})
        restored = consumer.consume_items([stream.getvalue()], None)
        assert np.array_equal(restored["w"], arr)
        assert restored["w"].dtype == arr.dtype
