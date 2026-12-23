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
import os
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock

import aiohttp
import pytest
import torch
from aiohttp import web
from safetensors.torch import load as st_load

from nvflare.app_opt.pt.tensor_downloader import (
    TensorDownloadable,
    _build_safetensors_segments,
    _load_safetensors_zero_copy,
    _try_download_tensors_http,
)
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.cellnet.utils import new_cell_message
from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.f3.drivers.aio_http_driver import BLOB_GRANT_HEADER, BLOB_PATH, AioHttpDriver, download_blob_to_buffer
from nvflare.fuel.f3.streaming import download_service as ds_mod
from nvflare.fuel.f3.streaming.download_service import DownloadService, DownloadStatus, _PropKey


def _start_blob_app(driver: AioHttpDriver):
    app = web.Application()
    app.router.add_get(f"/{BLOB_PATH}/{{blob_id}}", driver._blob_handler)
    app.router.add_get(f"/{BLOB_PATH}/{{blob_id}}/{{part_idx}}", driver._blob_handler)
    return app


def test_blob_grant_auth_and_lifecycle():
    async def run():
        driver = AioHttpDriver()
        app = _start_blob_app(driver)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        try:
            async with aiohttp.ClientSession() as sess:
                async with sess.get(f"{base}/{BLOB_PATH}/nonexistent") as r:
                    assert r.status == 404

                done = []
                data = os.urandom(2049)
                bid, grant = driver.register_blob([memoryview(data)], len(data), ttl=30.0, on_done=done.append)

                async with sess.get(f"{base}/{BLOB_PATH}/{bid}") as r:
                    assert r.status == 403
                async with sess.get(f"{base}/{BLOB_PATH}/{bid}", headers={BLOB_GRANT_HEADER: "X" * len(grant)}) as r:
                    assert r.status == 403
                async with sess.get(f"{base}/{BLOB_PATH}/{bid}", headers={BLOB_GRANT_HEADER: "short"}) as r:
                    assert r.status == 403
                async with sess.get(f"{base}/{BLOB_PATH}/{bid}", headers={BLOB_GRANT_HEADER: "tökën"}) as r:
                    assert r.status == 403

                buf = await download_blob_to_buffer(base, bid, grant, len(data), num_parts=1)
                assert bytes(buf) == data
                assert done == [True]

                async with sess.get(f"{base}/{BLOB_PATH}/{bid}", headers={BLOB_GRANT_HEADER: grant}) as r:
                    assert r.status == 404

                done_exp = []
                bid_e, grant_e = driver.register_blob([memoryview(data)], len(data), ttl=0.05, on_done=done_exp.append)
                await asyncio.sleep(0.1)
                async with sess.get(f"{base}/{BLOB_PATH}/{bid_e}", headers={BLOB_GRANT_HEADER: grant_e}) as r:
                    assert r.status == 404
                assert done_exp == [False]

                with pytest.raises(ValueError, match="exceeds limit"):
                    driver.register_blob([memoryview(data)], len(data), ttl=10.0, max_bytes=16)

                bid_big, grant_big = driver.register_blob([memoryview(data)], len(data), ttl=10.0)
                driver.max_blob_bytes = 16
                async with sess.get(f"{base}/{BLOB_PATH}/{bid_big}", headers={BLOB_GRANT_HEADER: grant_big}) as r:
                    assert r.status == 413
                driver.release_blob(bid_big)
                driver.max_blob_bytes = 16 * 1024 * 1024 * 1024
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_blob_multipart_reassembly_and_replay_rejection():
    async def run():
        driver = AioHttpDriver()
        app = _start_blob_app(driver)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        try:
            data = os.urandom(4099)
            done = []
            bid, grant = driver.register_blob([memoryview(data)], len(data), ttl=30.0, num_parts=4, on_done=done.append)
            async with aiohttp.ClientSession() as sess:
                async with sess.get(f"{base}/{BLOB_PATH}/{bid}/bad", headers={BLOB_GRANT_HEADER: grant}) as r:
                    assert r.status == 400
                async with sess.get(f"{base}/{BLOB_PATH}/{bid}/4", headers={BLOB_GRANT_HEADER: grant}) as r:
                    assert r.status == 403
                async with sess.get(f"{base}/{BLOB_PATH}/{bid}/-1", headers={BLOB_GRANT_HEADER: grant}) as r:
                    assert r.status == 403

                parts = []
                for idx in range(4):
                    async with sess.get(f"{base}/{BLOB_PATH}/{bid}/{idx}", headers={BLOB_GRANT_HEADER: grant}) as r:
                        assert r.status == 200
                        parts.append(await r.read())
                    if idx == 0:
                        async with sess.get(f"{base}/{BLOB_PATH}/{bid}/0", headers={BLOB_GRANT_HEADER: grant}) as r2:
                            assert r2.status == 403
                assert b"".join(parts) == data
                assert done == [True]

            done2 = []
            bid2, grant2 = driver.register_blob(
                [memoryview(data[:1000]), memoryview(data[1000:])],
                len(data),
                ttl=30.0,
                num_parts=4,
                on_done=done2.append,
            )
            buf = await download_blob_to_buffer(base, bid2, grant2, len(data), num_parts=4, chunk_bytes=512)
            assert bytes(buf) == data
            assert done2 == [True]
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_safetensors_zero_copy_mixed_dtypes_alignment_and_interop():
    torch.manual_seed(123)
    src = {
        "f64": torch.randn(5, dtype=torch.float64),
        "f32": torch.randn(128, 7, dtype=torch.float32),
        "u8_odd": torch.tensor([1, 2, 3], dtype=torch.uint8),
        "f32_after_odd": torch.randn(9, dtype=torch.float32),
        "bf16": torch.randn(4, 5, dtype=torch.bfloat16),
        "f16": torch.randn(6, dtype=torch.float16),
        "i64": torch.arange(10, dtype=torch.int64),
        "i32": torch.arange(-3, 3, dtype=torch.int32),
        "i16": torch.tensor([-5, 0, 5], dtype=torch.int16),
        "i8": torch.tensor([-1, 0, 1], dtype=torch.int8),
        "flag": torch.tensor([True, False, True], dtype=torch.bool),
        "empty": torch.empty(0, 4, dtype=torch.float32),
    }
    segs, total, _ = _build_safetensors_segments(src)
    wire = b"".join(bytes(s) for s in segs)
    assert len(wire) == total

    official = st_load(wire)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        zc = _load_safetensors_zero_copy(bytearray(wire))
    assert not [w for w in caught if issubclass(w.category, UserWarning)]

    assert set(official.keys()) == set(src.keys()) == set(zc.keys())
    for k, t in src.items():
        assert official[k].dtype == t.dtype and official[k].shape == t.shape and torch.equal(official[k], t)
        assert zc[k].dtype == t.dtype and zc[k].shape == t.shape and torch.equal(zc[k], t)
    zc["f32_after_odd"][0] = 999.0
    assert zc["f32_after_odd"][0].item() == 999.0


def test_try_download_tensors_http_fallbacks(monkeypatch):
    cell = MagicMock()
    cell.core_cell = SimpleNamespace(root_url="tcp://127.0.0.1:8002")
    assert _try_download_tensors_http("server", "r1", 5.0, cell, False, False, None, None, {}) is None

    cell.core_cell = SimpleNamespace(root_url="http://127.0.0.1:8002")
    monkeypatch.setattr(CommConfigurator, "get_tensor_http_blob_stream", lambda self, default=True: False)
    assert _try_download_tensors_http("server", "r1", 5.0, cell, False, False, None, None, {}) is None


def test_blob_grant_receiver_confirm_lifecycle(monkeypatch):
    DownloadService.shutdown()
    try:
        captured = {}

        class FakeDriver:
            app = object()

            def register_blob(self, segments, total_bytes, ttl, num_parts=1, on_done=None, keep_alive=None):
                captured["on_done"] = on_done
                return "bid-1", "grant-1"

        fake_cell = MagicMock()
        monkeypatch.setattr(ds_mod, "get_http_driver_for_cell", lambda cell, listener=False: FakeDriver())
        monkeypatch.setattr(ds_mod, "_receiver_confirm_enabled", lambda: True)

        tx1 = DownloadService.new_transaction(cell=fake_cell, timeout=60.0, num_receivers=1, receiver_ids=["site-a"])
        rid1 = DownloadService.add_object(tx1, TensorDownloadable({"w": torch.ones(4)}, 1024))
        req1 = new_cell_message(
            headers={MessageHeaderKey.ORIGIN: "site-a"},
            payload={_PropKey.REF_ID: rid1, "parts": 1, _PropKey.CONFIRM_CAPABLE: True},
        )
        reply1 = DownloadService._handle_blob_grant(req1)
        assert reply1.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        assert reply1.payload["supported"] is True
        assert reply1.payload[_PropKey.CONFIRM_EXPECTED] is True
        nonce1 = reply1.payload[_PropKey.CONFIRM_NONCE]
        assert nonce1

        captured["on_done"](True)
        assert DownloadService.get_transaction_info(tx1) is not None

        stale = DownloadService._handle_confirm(rid1, "site-a", DownloadStatus.SUCCESS, "wrong-nonce")
        assert stale.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        assert DownloadService.get_transaction_info(tx1) is not None

        ok_reply = DownloadService._handle_confirm(rid1, "site-a", DownloadStatus.SUCCESS, nonce1)
        assert ok_reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        assert DownloadService.get_transaction_info(tx1) is None

        tx2 = DownloadService.new_transaction(cell=fake_cell, timeout=60.0, num_receivers=1, receiver_ids=["site-b"])
        rid2 = DownloadService.add_object(tx2, TensorDownloadable({"w": torch.ones(4)}, 1024))
        req2 = new_cell_message(
            headers={MessageHeaderKey.ORIGIN: "site-b"},
            payload={_PropKey.REF_ID: rid2, "parts": 1, _PropKey.CONFIRM_CAPABLE: True},
        )
        reply2 = DownloadService._handle_blob_grant(req2)
        assert reply2.payload["supported"] is True
        captured["on_done"](False)
        assert DownloadService.get_transaction_info(tx2) is None

        tx3 = DownloadService.new_transaction(cell=fake_cell, timeout=60.0, num_receivers=1, receiver_ids=["site-c"])
        rid3 = DownloadService.add_object(tx3, TensorDownloadable({"w": torch.ones(4)}, 1024))
        req3 = new_cell_message(
            headers={MessageHeaderKey.ORIGIN: "site-c"},
            payload={_PropKey.REF_ID: rid3, "parts": 1},
        )
        reply3 = DownloadService._handle_blob_grant(req3)
        assert reply3.payload["supported"] is True
        assert _PropKey.CONFIRM_EXPECTED not in reply3.payload
        captured["on_done"](True)
        assert DownloadService.get_transaction_info(tx3) is None

        tx4 = DownloadService.new_transaction(cell=fake_cell, timeout=60.0, num_receivers=1, receiver_ids=["site-d"])
        rid4 = DownloadService.add_object(tx4, TensorDownloadable({}, 1024))
        req4 = new_cell_message(
            headers={MessageHeaderKey.ORIGIN: "site-d"},
            payload={_PropKey.REF_ID: rid4, "parts": 1},
        )
        reply4 = DownloadService._handle_blob_grant(req4)
        assert reply4.payload == {"supported": False}
    finally:
        DownloadService.shutdown()
