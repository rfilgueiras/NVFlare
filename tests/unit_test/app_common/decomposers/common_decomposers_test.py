# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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
import os
from io import BytesIO
from typing import Any

import numpy as np
import pytest

from nvflare.apis.shareable import Shareable
from nvflare.apis.utils.decomposers import flare_decomposers
from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.abstract.learnable import Learnable
from nvflare.app_common.abstract.model import ModelLearnable
from nvflare.app_common.decomposers import common_decomposers
from nvflare.app_common.widgets.event_recorder import _CtxPropReq, _EventReq, _EventStats
from nvflare.fuel.utils import fobs

FIVE_M = 5 * 1024 * 1024


class TestCommonDecomposers:
    @classmethod
    def setup_class(cls):
        flare_decomposers.register()
        common_decomposers.register()

    @pytest.mark.parametrize(
        "size",
        [100, 1000, FIVE_M],
    )
    def test_learnable(self, size):
        # Learnable is simply a dict with 2 extra methods
        learnable = Learnable()
        learnable["A"] = os.urandom(size)
        learnable["B"] = 123
        new_learnable = self._run_fobs(learnable)
        assert new_learnable == learnable

    @pytest.mark.parametrize(
        "size",
        [100, 1000, FIVE_M],
    )
    def test_model_learnable(self, size):
        # Learnable is simply a dict with 2 extra methods
        model_learnable = ModelLearnable()
        model_learnable["A"] = os.urandom(size)
        model_learnable["B"] = 456
        new_learnable = self._run_fobs(model_learnable)
        assert new_learnable == model_learnable

    def test_model_learnable_in_shareable(self):
        model_learnable = ModelLearnable()
        model_learnable["A"] = os.urandom(200)
        model_learnable["B"] = 456
        s = Shareable()
        s["model"] = model_learnable
        ds = fobs.dumps(s, max_value_size=1024)
        s2 = fobs.loads(ds)
        assert s == s2

    @pytest.mark.parametrize(
        "size",
        [100, 1000, FIVE_M],
    )
    def test_fl_model(self, size):
        m1 = FLModel(
            params_type=ParamsType.FULL,
            params={
                "x": os.urandom(size),
                "y": "abc",
            },
            total_rounds=100,
            current_round=0,
            metrics={"metric": "accuracy", "value": 0.456},
            meta={"algo": "sag"},
        )

        m2 = self._run_fobs(m1)
        assert isinstance(m2, FLModel)
        assert m1.params_type == m2.params_type and m1.params == m2.params and m1.meta == m2.meta
        assert m1.metrics == m2.metrics and m1.optimizer_params == m2.optimizer_params
        assert m1.current_round == m2.current_round and m1.total_rounds == m2.total_rounds

    def test_np_float64(self):

        f64 = np.float64(1.234)

        new_f64 = self._run_fobs(f64)

        assert new_f64 == f64

    def test_np_array(self):

        npa = np.array([[1, 2, 3], [4, 5, 6]])

        new_npa = self._run_fobs(npa)

        assert (new_npa == npa).all()

    @pytest.mark.parametrize(
        "arr,expect_npy",
        [
            (np.array([1.0, 2.0, 3.0], dtype=np.float32), False),
            (np.array([1, 2, 3], dtype=np.int64), False),
            (np.arange(12, dtype=np.float32).reshape(3, 4)[:, ::2], False),
            (np.arange(10, dtype=np.float32)[::-1], False),
            (np.array([1 + 2j, 3 - 4j], dtype=np.complex64), False),
            (np.empty((0, 4), dtype=np.float32), False),
            (np.array([1.0, 2.5, -3.0], dtype=">f4"), True),
            (np.array(3.14, dtype=np.float32), True),
            (np.array(["a", "b"]), True),
            (np.array([(1, 2.0)], dtype=[("x", "i4"), ("y", "f4")]), True),
            (np.array([1 + 2j], dtype=np.complex128), True),
        ],
    )
    def test_np_array_decomposer_safetensors_and_fallback(self, arr, expect_npy):
        from nvflare.app_common.decomposers.numpy_decomposers import NumpyArrayDecomposer
        from nvflare.app_common.np.np_downloader import _NPY_MAGIC

        dec = NumpyArrayDecomposer()
        raw = dec.native_decompose(arr)
        assert raw.startswith(_NPY_MAGIC) is expect_npy

        restored = dec.native_recompose(raw)
        assert restored.dtype == arr.dtype
        assert restored.shape == arr.shape
        assert np.array_equal(restored, arr)

    def test_np_array_decomposer_object_dtype_rejected_without_pickle(self):
        from nvflare.app_common.decomposers.numpy_decomposers import NumpyArrayDecomposer

        with pytest.raises(ValueError, match="allow_pickle=False"):
            NumpyArrayDecomposer().native_decompose(np.array([{"x": 1}], dtype=object))

    def test_np_array_decomposer_legacy_npy_read(self):
        from nvflare.app_common.decomposers.numpy_decomposers import NumpyArrayDecomposer

        arr = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32)
        stream = BytesIO()
        np.save(stream, arr, allow_pickle=False)

        restored = NumpyArrayDecomposer().native_recompose(stream.getvalue())
        assert restored.dtype == arr.dtype
        assert np.array_equal(restored, arr)

    def test_ctx_prop_req(self):

        cpr = _CtxPropReq("data_type", True, False, True)

        new_cpr = self._run_fobs(cpr)

        assert new_cpr.dtype == cpr.dtype
        assert new_cpr.is_sticky == cpr.is_sticky
        assert new_cpr.is_private == cpr.is_private
        assert new_cpr.allow_none == cpr.allow_none

    def test_event_req(self):

        req = _EventReq(
            {"A": "foo"}, {"B": "bar"}, ["block_list1", "block_list2"], ["peer_block_list1", "peer_block_list2"]
        )

        new_req = self._run_fobs(req)

        assert new_req.ctx_reqs == req.ctx_reqs
        assert new_req.peer_ctx_reqs == req.peer_ctx_reqs
        assert new_req.ctx_block_list == req.ctx_block_list
        assert new_req.peer_ctx_block_list == req.peer_ctx_block_list

    def test_event_stats(self):

        stats = _EventStats()
        stats.call_count = 1
        stats.prop_missing = 2
        stats.prop_none_value = 3
        stats.prop_dtype_mismatch = 4
        stats.prop_attr_mismatch = 5
        stats.prop_block_list_violation = 6
        stats.peer_ctx_missing = 7

        new_stats = self._run_fobs(stats)

        assert new_stats.call_count == stats.call_count
        assert new_stats.prop_missing == stats.prop_missing
        assert new_stats.prop_none_value == stats.prop_none_value
        assert new_stats.prop_dtype_mismatch == stats.prop_dtype_mismatch
        assert new_stats.prop_attr_mismatch == stats.prop_attr_mismatch
        assert new_stats.prop_block_list_violation == stats.prop_block_list_violation
        assert new_stats.peer_ctx_missing == stats.peer_ctx_missing

    @staticmethod
    def _run_fobs(data: Any) -> Any:
        buf = fobs.dumps(data, fobs_ctx={"native": True})
        return fobs.loads(buf)
