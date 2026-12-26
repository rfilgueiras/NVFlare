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
import json
import os
import struct
import threading
import time
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock

import aiohttp
import pytest
import torch
from aiohttp import web
from safetensors.torch import load as st_load

from nvflare.apis.signal import Signal
from nvflare.app_opt.pt import tensor_downloader as td_mod
from nvflare.app_opt.pt.tensor_downloader import (
    MAX_SAFETENSORS_HEADER_BYTES,
    TensorDownloadable,
    _build_safetensors_segments,
    _load_safetensors_zero_copy,
    _try_download_tensors_http,
)
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.cellnet.utils import new_cell_message
from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.f3.drivers.aio_context import AioContext
from nvflare.fuel.f3.drivers.aio_http_driver import (
    BLOB_GRANT_HEADER,
    BLOB_PATH,
    MAX_BLOB_PARTS,
    AioHttpDriver,
    download_blob_to_buffer,
    validate_blob_params,
)
from nvflare.fuel.f3.streaming import download_service as ds_mod
from nvflare.fuel.f3.streaming.download_service import DownloadService, DownloadStatus, _PropKey
from nvflare.fuel.f3.streaming.stream_types import DownloadCancelled


def _start_blob_app(driver: AioHttpDriver):
    app = web.Application()
    app.router.add_get(f"/{BLOB_PATH}/{{blob_id}}", driver._blob_handler)
    app.router.add_get(f"/{BLOB_PATH}/{{blob_id}}/{{part_idx}}", driver._blob_handler)
    return app


def _wait_for(predicate, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("timed out waiting for callback")
        time.sleep(0.01)


def _pack_st(header_obj, body: bytes = b"") -> bytearray:
    hb = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    return bytearray(struct.pack("<Q", len(hb)) + hb + body)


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
                _wait_for(lambda: done == [True])

                async with sess.get(f"{base}/{BLOB_PATH}/{bid}", headers={BLOB_GRANT_HEADER: grant}) as r:
                    assert r.status == 404

                done_exp = []
                bid_e, _ = driver.register_blob([memoryview(data)], len(data), ttl=0.05, on_done=done_exp.append)
                await asyncio.sleep(0.1)
                driver.purge_expired_blobs()
                assert bid_e not in driver._blobs
                _wait_for(lambda: done_exp == [False])

                with pytest.raises(ValueError, match="exceeds limit"):
                    driver.register_blob([memoryview(data)], len(data), ttl=10.0, max_bytes=16)

                driver.max_blob_bytes = 16
                with pytest.raises(ValueError, match="exceeds limit"):
                    driver.register_blob([memoryview(data)], len(data), ttl=10.0, max_bytes=4096)
                driver.max_blob_bytes = 16 * 1024 * 1024 * 1024

                bid_big, grant_big = driver.register_blob([memoryview(data)], len(data), ttl=10.0)
                driver.max_blob_bytes = 16
                async with sess.get(f"{base}/{BLOB_PATH}/{bid_big}", headers={BLOB_GRANT_HEADER: grant_big}) as r:
                    assert r.status == 413
                driver.release_blob(bid_big)
                driver.max_blob_bytes = 16 * 1024 * 1024 * 1024
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_blob_redirect_does_not_leak_grant():
    async def run():
        leaked = []

        async def trap_handler(request):
            leaked.append(request.headers.get(BLOB_GRANT_HEADER))
            return web.Response(text="secret")

        trap_app = web.Application()
        trap_app.router.add_get("/steal", trap_handler)
        trap_runner = web.AppRunner(trap_app, access_log=None)
        await trap_runner.setup()
        trap_site = web.TCPSite(trap_runner, "127.0.0.1", 0)
        await trap_site.start()
        trap_port = trap_site._server.sockets[0].getsockname()[1]

        async def redirect_handler(_request):
            raise web.HTTPFound(location=f"http://127.0.0.1:{trap_port}/steal")

        redir_app = web.Application()
        redir_app.router.add_get(f"/{BLOB_PATH}/abc123", redirect_handler)
        redir_runner = web.AppRunner(redir_app, access_log=None)
        await redir_runner.setup()
        redir_site = web.TCPSite(redir_runner, "127.0.0.1", 0)
        await redir_site.start()
        redir_port = redir_site._server.sockets[0].getsockname()[1]

        try:
            with pytest.raises(RuntimeError, match="HTTP 302"):
                await download_blob_to_buffer(
                    f"http://127.0.0.1:{redir_port}", "abc123", "SECRET_TOKEN", 16, num_parts=1
                )
            assert leaked == []
        finally:
            await redir_runner.cleanup()
            await trap_runner.cleanup()

    asyncio.run(run())


def test_validate_blob_params_bounds():
    validate_blob_params("abc_DEF-012", 0, 1, max_bytes=16)
    for bad_id in ("", "../evil", "a/b", "a?x=1", "a#frag", 123):
        with pytest.raises(ValueError, match="blob_id"):
            validate_blob_params(bad_id, 16, 1, max_bytes=1024)
    for bad_size in (-1, 1025, True, 4.0, "16"):
        with pytest.raises(ValueError, match="total_bytes"):
            validate_blob_params("ok", bad_size, 1, max_bytes=1024)
    for bad_parts in (0, -1, MAX_BLOB_PARTS + 1, True, 1.0):
        with pytest.raises(ValueError, match="num_parts"):
            validate_blob_params("ok", 16, bad_parts, max_bytes=1024)


def test_shutdown_isolates_raising_blob_callbacks_and_rejects_late_register():
    async def run():
        driver = AioHttpDriver()
        called = []

        def bad_cb(_ok):
            called.append("bad")
            raise RuntimeError("boom")

        def good_cb(ok):
            called.append(("good", ok))

        data = b"abcd"
        driver.register_blob([memoryview(data)], 4, ttl=30.0, on_done=bad_cb)
        driver.register_blob([memoryview(data)], 4, ttl=30.0, on_done=good_cb)
        await driver._async_shutdown()
        assert driver.stop_event.done()
        _wait_for(lambda: "bad" in called and ("good", False) in called)

        with pytest.raises(RuntimeError, match="stopping"):
            driver.register_blob([memoryview(data)], 4, ttl=30.0)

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
                _wait_for(lambda: done == [True])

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
            _wait_for(lambda: done2 == [True])
        finally:
            await runner.cleanup()

    asyncio.run(run())


def test_safetensors_zero_copy_mixed_dtypes_alignment_and_interop():
    torch.manual_seed(123)
    src = {
        "scalar": torch.tensor(3.5, dtype=torch.float32),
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


def test_safetensors_rejects_malformed_headers_and_keys():
    assert _build_safetensors_segments({"__metadata__": torch.ones(1)}) is None
    assert _build_safetensors_segments({1: torch.ones(1)}) is None

    with pytest.raises(ValueError, match="exceeds"):
        _load_safetensors_zero_copy(bytearray(struct.pack("<Q", MAX_SAFETENSORS_HEADER_BYTES + 1)))

    with pytest.raises(ValueError, match="JSON object"):
        _load_safetensors_zero_copy(_pack_st([1, 2, 3]))

    with pytest.raises(ValueError, match="overlapping"):
        _load_safetensors_zero_copy(
            _pack_st(
                {
                    "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                    "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
                },
                b"\x00" * 12,
            )
        )

    for bad_offsets in ([0.0, 4.0], [True, 4], [0, 4.0]):
        with pytest.raises(ValueError, match="data_offsets"):
            _load_safetensors_zero_copy(
                _pack_st({"a": {"dtype": "F32", "shape": [1], "data_offsets": bad_offsets}}, b"\x00" * 4)
            )

    for bad_shape in ([-1], [True], [1.0]):
        with pytest.raises(ValueError, match="shape"):
            _load_safetensors_zero_copy(
                _pack_st({"a": {"dtype": "F32", "shape": bad_shape, "data_offsets": [0, 4]}}, b"\x00" * 4)
            )

    with pytest.raises(ValueError, match="unsupported safetensors dtype"):
        _load_safetensors_zero_copy(_pack_st({"a": {"dtype": [], "shape": [1], "data_offsets": [0, 4]}}, b"\x00" * 4))


def test_try_download_tensors_http_fallbacks_and_progress(monkeypatch):
    cell = MagicMock()
    cell.core_cell = SimpleNamespace(root_url="http://127.0.0.1:8002")
    assert _try_download_tensors_http("site-2", "r1", 5.0, cell, False, False, None, None, {}) is None

    cell.core_cell = SimpleNamespace(root_url="tcp://127.0.0.1:8002")
    assert _try_download_tensors_http(FQCN.ROOT_SERVER, "r1", 5.0, cell, False, False, None, None, {}) is None

    cell.core_cell = SimpleNamespace(root_url="http://127.0.0.1:8002")
    monkeypatch.setattr(CommConfigurator, "get_tensor_http_blob_stream", lambda self, default=True: False)
    assert _try_download_tensors_http(FQCN.ROOT_SERVER, "r1", 5.0, cell, False, False, None, None, {}) is None

    int_driver = AioHttpDriver()
    int_driver.app = object()
    core_int = SimpleNamespace(
        ext_listeners={},
        int_listener=SimpleNamespace(handle="int"),
        bb_ext_connector=None,
        bb_int_connector=SimpleNamespace(handle="int"),
        communicator=SimpleNamespace(
            conn_manager=SimpleNamespace(connectors={"int": SimpleNamespace(driver=int_driver)})
        ),
    )
    assert ds_mod.get_http_driver_for_cell(SimpleNamespace(core_cell=core_int), listener=True) is None
    assert ds_mod.get_http_driver_for_cell(SimpleNamespace(core_cell=core_int), listener=False) is None

    async def run_abort_and_progress():
        context = AioContext("blob_prog_test")
        context.loop = asyncio.get_running_loop()
        context.ready.set()
        driver = AioHttpDriver()
        driver.aio_context = context
        app = _start_blob_app(driver)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        src = {"w": torch.arange(8, dtype=torch.float32)}
        segs, total, _ = _build_safetensors_segments(src)
        bid, grant = driver.register_blob(segs, total, ttl=30.0)

        monkeypatch.setattr(CommConfigurator, "get_tensor_http_blob_stream", lambda self, default=True: True)
        monkeypatch.setattr(CommConfigurator, "get_tensor_http_blob_parts", lambda self, default=1: 1)
        monkeypatch.setattr(td_mod, "get_http_driver_for_cell", lambda _cell, listener=False: driver)
        monkeypatch.setattr(td_mod, "_receiver_confirm_enabled", lambda: False)

        fake_cell = MagicMock()
        fake_cell.core_cell = SimpleNamespace(root_url=f"http://127.0.0.1:{port}")
        fake_cell.send_request.return_value = new_cell_message(
            headers={MessageHeaderKey.RETURN_CODE: ReturnCode.OK},
            payload={"supported": True, "blob_id": bid, "grant": grant, "total_bytes": total, "parts": 1},
        )
        events = []
        try:
            err, got = await asyncio.to_thread(
                _try_download_tensors_http,
                FQCN.ROOT_SERVER,
                "r1",
                5.0,
                fake_cell,
                False,
                False,
                None,
                None,
                {},
                lambda **kw: events.append(kw),
            )
            assert err is None
            assert torch.equal(got["w"], src["w"])
            assert [e["state"] for e in events][0] == "start"
            assert events[-1]["state"] == "completed" and events[-1]["bytes_done"] == total

            sig = Signal()
            sig.trigger("stop")
            bid2, grant2 = driver.register_blob(segs, total, ttl=30.0)
            fake_cell.send_request.return_value = new_cell_message(
                headers={MessageHeaderKey.RETURN_CODE: ReturnCode.OK},
                payload={"supported": True, "blob_id": bid2, "grant": grant2, "total_bytes": total, "parts": 1},
            )
            abort_events = []
            err2, got2 = await asyncio.to_thread(
                _try_download_tensors_http,
                FQCN.ROOT_SERVER,
                "r2",
                5.0,
                fake_cell,
                False,
                False,
                sig,
                None,
                {},
                lambda **kw: abort_events.append(kw),
            )
            assert err2 == "stop" and got2 is None
            assert abort_events[-1]["state"] == "aborted"
            driver.release_blob(bid2)
        finally:
            await runner.cleanup()

    asyncio.run(run_abort_and_progress())


def test_blob_grant_receiver_confirm_and_fanout_lifecycle(monkeypatch):
    DownloadService.shutdown()
    try:
        captured = {}
        released = []
        register_calls = []

        class FakeDriver:
            app = object()

            def register_blob(self, segments, total_bytes, ttl, num_parts=1, on_done=None, keep_alive=None):
                idx = len(register_calls) + 1
                bid = f"bid-{idx}"
                register_calls.append(bid)
                captured[bid] = on_done
                return bid, f"grant-{idx}"

            def release_blob(self, blob_id):
                released.append(blob_id)

        fake_cell = MagicMock()
        fake_driver = FakeDriver()
        monkeypatch.setattr(ds_mod, "get_http_driver_for_cell", lambda cell, listener=False: fake_driver)
        monkeypatch.setattr(ds_mod, "_receiver_confirm_enabled", lambda: True)

        tx1 = DownloadService.new_transaction(cell=fake_cell, timeout=60.0, num_receivers=2, receiver_ids=["a", "b"])
        dl1 = TensorDownloadable({"w": torch.ones(4)}, 1024)
        rid1 = DownloadService.add_object(tx1, dl1)
        reply_a1 = DownloadService._handle_blob_grant(
            new_cell_message(
                headers={MessageHeaderKey.ORIGIN: "a"},
                payload={_PropKey.REF_ID: rid1, "parts": 1, _PropKey.CONFIRM_CAPABLE: True},
            )
        )
        reply_b = DownloadService._handle_blob_grant(
            new_cell_message(
                headers={MessageHeaderKey.ORIGIN: "b"},
                payload={_PropKey.REF_ID: rid1, "parts": 1, _PropKey.CONFIRM_CAPABLE: True},
            )
        )
        assert reply_a1.payload["supported"] is True and reply_b.payload["supported"] is True
        cached_blob = dl1._http_blob
        assert cached_blob is not None

        reply_a2 = DownloadService._handle_blob_grant(
            new_cell_message(
                headers={MessageHeaderKey.ORIGIN: "a"},
                payload={_PropKey.REF_ID: rid1, "parts": 1, _PropKey.CONFIRM_CAPABLE: True},
            )
        )
        assert reply_a1.payload["blob_id"] in released
        assert dl1._http_blob is cached_blob

        captured[reply_a1.payload["blob_id"]](False)
        assert DownloadService.get_transaction_info(tx1) is not None

        captured[reply_a2.payload["blob_id"]](True)
        assert DownloadService.get_transaction_info(tx1) is not None

        stale = DownloadService._handle_confirm(rid1, "a", DownloadStatus.SUCCESS, "wrong-nonce")
        assert stale.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        assert DownloadService.get_transaction_info(tx1) is not None

        DownloadService._handle_confirm(rid1, "a", DownloadStatus.SUCCESS, reply_a2.payload[_PropKey.CONFIRM_NONCE])
        assert DownloadService.get_transaction_info(tx1) is not None

        DownloadService._handle_confirm(rid1, "b", DownloadStatus.SUCCESS, reply_b.payload[_PropKey.CONFIRM_NONCE])
        assert DownloadService.get_transaction_info(tx1) is None

        tx_del = DownloadService.new_transaction(cell=fake_cell, timeout=60.0, num_receivers=1, receiver_ids=["c"])
        rid_del = DownloadService.add_object(tx_del, TensorDownloadable({"w": torch.ones(4)}, 1024))
        reply_del = DownloadService._handle_blob_grant(
            new_cell_message(
                headers={MessageHeaderKey.ORIGIN: "c"},
                payload={_PropKey.REF_ID: rid_del, "parts": 1, _PropKey.CONFIRM_CAPABLE: True},
            )
        )
        DownloadService.delete_transaction(tx_del)
        assert reply_del.payload["blob_id"] in released

        tx2 = DownloadService.new_transaction(cell=fake_cell, timeout=60.0, num_receivers=1, receiver_ids=["d"])
        rid2 = DownloadService.add_object(tx2, TensorDownloadable({"w": torch.ones(4)}, 1024))
        reply2 = DownloadService._handle_blob_grant(
            new_cell_message(
                headers={MessageHeaderKey.ORIGIN: "d"},
                payload={_PropKey.REF_ID: rid2, "parts": 1, _PropKey.CONFIRM_CAPABLE: True},
            )
        )
        captured[reply2.payload["blob_id"]](False)
        assert DownloadService.get_transaction_info(tx2) is None

        tx3 = DownloadService.new_transaction(cell=fake_cell, timeout=60.0, num_receivers=1, receiver_ids=["e"])
        rid3 = DownloadService.add_object(tx3, TensorDownloadable({"w": torch.ones(4)}, 1024))
        reply3 = DownloadService._handle_blob_grant(
            new_cell_message(headers={MessageHeaderKey.ORIGIN: "e"}, payload={_PropKey.REF_ID: rid3, "parts": 1})
        )
        assert _PropKey.CONFIRM_EXPECTED not in reply3.payload
        captured[reply3.payload["blob_id"]](True)
        assert DownloadService.get_transaction_info(tx3) is None

        tx4 = DownloadService.new_transaction(cell=fake_cell, timeout=60.0, num_receivers=1, receiver_ids=["f"])
        rid4 = DownloadService.add_object(tx4, TensorDownloadable({}, 1024))
        reply4 = DownloadService._handle_blob_grant(
            new_cell_message(headers={MessageHeaderKey.ORIGIN: "f"}, payload={_PropKey.REF_ID: rid4, "parts": 1})
        )
        assert reply4.payload == {"supported": False}

        tx5 = DownloadService.new_transaction(cell=fake_cell, timeout=60.0, num_receivers=1, receiver_ids=["g"])
        rid5 = DownloadService.add_object(tx5, TensorDownloadable({"w": torch.ones(4)}, 1024))
        ref5 = DownloadService._ref_table[rid5]
        ref5.obj_downloaded("g", DownloadStatus.FAILED)
        before_count = len(register_calls)
        reply5 = DownloadService._handle_blob_grant(
            new_cell_message(
                headers={MessageHeaderKey.ORIGIN: "g"},
                payload={_PropKey.REF_ID: rid5, "parts": 1, _PropKey.CONFIRM_CAPABLE: True},
            )
        )
        assert reply5.payload == {"supported": False}
        assert len(register_calls) == before_count
    finally:
        DownloadService.shutdown()


def test_concurrent_grant_retry_does_not_kill_newer_grant(monkeypatch):
    DownloadService.shutdown()
    try:
        a_in_register = threading.Event()
        release_a = threading.Event()
        released = []
        captured = {}
        counter = [0]
        counter_lock = threading.Lock()

        class RacingDriver:
            app = object()

            def register_blob(self, segments, total_bytes, ttl, num_parts=1, on_done=None, keep_alive=None):
                with counter_lock:
                    counter[0] += 1
                    idx = counter[0]
                    bid = f"bid-{idx}"
                captured[bid] = on_done
                if idx == 1:
                    a_in_register.set()
                    assert release_a.wait(timeout=5.0)
                return bid, f"grant-{idx}"

            def release_blob(self, blob_id):
                released.append(blob_id)

        fake_cell = MagicMock()
        fake_driver = RacingDriver()
        monkeypatch.setattr(ds_mod, "get_http_driver_for_cell", lambda cell, listener=False: fake_driver)
        monkeypatch.setattr(ds_mod, "_receiver_confirm_enabled", lambda: True)

        tx = DownloadService.new_transaction(cell=fake_cell, timeout=60.0, num_receivers=1, receiver_ids=["site-a"])
        rid = DownloadService.add_object(tx, TensorDownloadable({"w": torch.ones(4)}, 1024))
        req = new_cell_message(
            headers={MessageHeaderKey.ORIGIN: "site-a"},
            payload={_PropKey.REF_ID: rid, "parts": 1, _PropKey.CONFIRM_CAPABLE: True},
        )
        results = {}

        def _call_a():
            results["a"] = DownloadService._handle_blob_grant(req)

        t_a = threading.Thread(target=_call_a)
        t_a.start()
        assert a_in_register.wait(timeout=5.0)
        reply_b = DownloadService._handle_blob_grant(req)
        release_a.set()
        t_a.join(timeout=5.0)

        reply_a = results["a"]
        assert reply_b.payload["supported"] is True
        assert reply_b.payload["blob_id"] == "bid-2"
        assert reply_a.payload == {"supported": False}
        assert released == ["bid-1"]

        ref = DownloadService._ref_table[rid]
        assert ref._pending_confirms["site-a"][1] == reply_b.payload[_PropKey.CONFIRM_NONCE]
        assert ref._http_blobs["site-a"][2] == "bid-2"

        captured["bid-1"](False)
        assert DownloadService.get_transaction_info(tx) is not None
        DownloadService._handle_confirm(rid, "site-a", DownloadStatus.SUCCESS, reply_b.payload[_PropKey.CONFIRM_NONCE])
        assert DownloadService.get_transaction_info(tx) is None
    finally:
        DownloadService.shutdown()


def test_on_done_before_register_returns_returns_unsupported(monkeypatch):
    DownloadService.shutdown()
    try:
        released = []

        class FailingEarlyDriver:
            app = object()

            def register_blob(self, segments, total_bytes, ttl, num_parts=1, on_done=None, keep_alive=None):
                on_done(False)
                return "bid-dead", "grant-dead"

            def release_blob(self, blob_id):
                released.append(blob_id)

        fake_cell = MagicMock()
        monkeypatch.setattr(ds_mod, "get_http_driver_for_cell", lambda cell, listener=False: FailingEarlyDriver())
        monkeypatch.setattr(ds_mod, "_receiver_confirm_enabled", lambda: True)

        tx = DownloadService.new_transaction(cell=fake_cell, timeout=60.0, num_receivers=1, receiver_ids=["site-a"])
        rid = DownloadService.add_object(tx, TensorDownloadable({"w": torch.ones(4)}, 1024))
        reply = DownloadService._handle_blob_grant(
            new_cell_message(
                headers={MessageHeaderKey.ORIGIN: "site-a"},
                payload={_PropKey.REF_ID: rid, "parts": 1, _PropKey.CONFIRM_CAPABLE: True},
            )
        )
        assert reply.payload == {"supported": False}
        assert DownloadService.get_transaction_info(tx) is None
        assert released == ["bid-dead"]
    finally:
        DownloadService.shutdown()


def test_release_during_prepare_does_not_hang_or_mark_ok():
    async def run():
        driver = AioHttpDriver()
        data = os.urandom(512)
        done_cb = []
        finish_calls = []
        orig_finish = driver._finish_blob_part

        def _spy_finish(bid, entry, ok):
            finish_calls.append(ok)
            return orig_finish(bid, entry, ok)

        driver._finish_blob_part = _spy_finish
        bid, grant = driver.register_blob([memoryview(data)], len(data), ttl=30.0, num_parts=2, on_done=done_cb.append)

        orig_prepare = web.StreamResponse.prepare

        async def _releasing_prepare(self, request):
            ret = await orig_prepare(self, request)
            driver.release_blob(bid)
            return ret

        app = _start_blob_app(driver)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        web.StreamResponse.prepare = _releasing_prepare
        try:
            with pytest.raises((aiohttp.ClientError, RuntimeError)):
                await download_blob_to_buffer(
                    f"http://127.0.0.1:{port}", bid, grant, len(data), num_parts=2, timeout=2.0
                )
            assert finish_calls == [False]
            _wait_for(lambda: done_cb == [False])
        finally:
            web.StreamResponse.prepare = orig_prepare
            await runner.cleanup()

    asyncio.run(run())


def test_blob_purge_loop_survives_exception(monkeypatch):
    async def run():
        driver = AioHttpDriver()
        calls = []

        def _flaky_purge():
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("transient")
            driver.stop_connection_admission()

        monkeypatch.setattr("nvflare.fuel.f3.drivers.aio_http_driver.BLOB_PURGE_INTERVAL", 0.01)
        driver.purge_expired_blobs = _flaky_purge
        await asyncio.wait_for(driver._blob_purge_loop(), timeout=1.0)
        assert len(calls) == 2

    asyncio.run(run())


def test_download_cancelled_sends_failed_confirm_and_fallback_clears_bytes(monkeypatch):
    async def run():
        context = AioContext("blob_cancel_test")
        context.loop = asyncio.get_running_loop()
        context.ready.set()
        driver = AioHttpDriver()
        driver.aio_context = context
        app = _start_blob_app(driver)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        src = {"w": torch.arange(8, dtype=torch.float32)}
        segs, total, _ = _build_safetensors_segments(src)
        bid, grant = driver.register_blob(segs, total, ttl=30.0)

        monkeypatch.setattr(CommConfigurator, "get_tensor_http_blob_stream", lambda self, default=True: True)
        monkeypatch.setattr(CommConfigurator, "get_tensor_http_blob_parts", lambda self, default=1: 1)
        monkeypatch.setattr(td_mod, "get_http_driver_for_cell", lambda _cell, listener=False: driver)
        monkeypatch.setattr(td_mod, "_receiver_confirm_enabled", lambda: True)

        fake_cell = MagicMock()
        fake_cell.core_cell = SimpleNamespace(root_url=f"http://127.0.0.1:{port}")
        fake_cell.send_request.return_value = new_cell_message(
            headers={MessageHeaderKey.RETURN_CODE: ReturnCode.OK},
            payload={
                "supported": True,
                "blob_id": bid,
                "grant": grant,
                "total_bytes": total,
                "parts": 1,
                _PropKey.CONFIRM_EXPECTED: True,
                _PropKey.CONFIRM_NONCE: "n1",
            },
        )
        sent = []
        fake_cell.fire_and_forget.side_effect = lambda **kw: sent.append(kw["message"].payload)

        def _raising_cb(_tensors):
            raise DownloadCancelled("cancelled")

        events = []
        try:
            with pytest.raises(DownloadCancelled):
                await asyncio.to_thread(
                    _try_download_tensors_http,
                    FQCN.ROOT_SERVER,
                    "r1",
                    5.0,
                    fake_cell,
                    False,
                    False,
                    None,
                    _raising_cb,
                    {},
                    lambda **kw: events.append(kw),
                )
            assert sent == [
                {_PropKey.REF_ID: "r1", _PropKey.CONFIRM: DownloadStatus.FAILED, _PropKey.CONFIRM_NONCE: "n1"}
            ]
            assert events[-1]["state"] == "aborted"
        finally:
            await runner.cleanup()

    asyncio.run(run())

    tx = DownloadService.new_transaction(cell=MagicMock(), timeout=60.0, num_receivers=1, receiver_ids=["site-x"])
    try:
        rid = DownloadService.add_object(tx, TensorDownloadable({"w": torch.ones(4)}, 1024))
        ref = DownloadService._ref_table[rid]
        gen, blob_nonce = ref.begin_http_blob_slot("site-x", 9999, expect_confirm=True)
        assert gen is not None and blob_nonce is not None
        assert ref._pending_confirm_bytes["site-x"] == 9999
        nonce = ref.obj_served("site-x", DownloadStatus.SUCCESS, expect_confirm=True)
        assert nonce is not None
        assert "site-x" not in ref._pending_confirm_bytes
    finally:
        DownloadService.shutdown()


def test_mid_stream_abort_cancels_http_blob_download(monkeypatch):
    async def run():
        context = AioContext("blob_mid_abort_test")
        context.loop = asyncio.get_running_loop()
        context.ready.set()
        driver = AioHttpDriver()
        driver.aio_context = context
        driver.blob_chunk_bytes = 64 * 1024
        app = _start_blob_app(driver)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        src = {"w": torch.arange(1024 * 1024, dtype=torch.float32)}
        segs, total, _ = _build_safetensors_segments(src)
        bid, grant = driver.register_blob(segs, total, ttl=30.0)
        sig = Signal()

        orig_write = web.StreamResponse.write
        writes = [0]

        async def _aborting_write(self, data):
            ret = await orig_write(self, data)
            writes[0] += 1
            if writes[0] == 1:
                sig.trigger("mid-abort")
                await asyncio.sleep(0.05)
            return ret

        web.StreamResponse.write = _aborting_write

        monkeypatch.setattr(CommConfigurator, "get_tensor_http_blob_stream", lambda self, default=True: True)
        monkeypatch.setattr(CommConfigurator, "get_tensor_http_blob_parts", lambda self, default=1: 1)
        monkeypatch.setattr(td_mod, "get_http_driver_for_cell", lambda _cell, listener=False: driver)
        monkeypatch.setattr(td_mod, "_receiver_confirm_enabled", lambda: True)

        fake_cell = MagicMock()
        fake_cell.core_cell = SimpleNamespace(root_url=f"http://127.0.0.1:{port}")
        fake_cell.send_request.return_value = new_cell_message(
            headers={MessageHeaderKey.RETURN_CODE: ReturnCode.OK},
            payload={
                "supported": True,
                "blob_id": bid,
                "grant": grant,
                "total_bytes": total,
                "parts": 1,
                _PropKey.CONFIRM_EXPECTED: True,
                _PropKey.CONFIRM_NONCE: "n-mid",
            },
        )
        sent = []
        fake_cell.fire_and_forget.side_effect = lambda **kw: sent.append(kw["message"].payload)
        try:
            err, got = await asyncio.to_thread(
                _try_download_tensors_http,
                FQCN.ROOT_SERVER,
                "r-mid",
                5.0,
                fake_cell,
                False,
                False,
                sig,
                None,
                {},
            )
            assert got is None and err in ("mid-abort", "blob download aborted")
            assert sent == [
                {_PropKey.REF_ID: "r-mid", _PropKey.CONFIRM: DownloadStatus.FAILED, _PropKey.CONFIRM_NONCE: "n-mid"}
            ]
        finally:
            web.StreamResponse.write = orig_write
            await runner.cleanup()

    asyncio.run(run())


def test_build_http_blob_serializes_concurrent_cold_start(monkeypatch):
    builds = []
    orig_build = td_mod._build_safetensors_segments

    def _counting_build(tensors):
        builds.append(1)
        time.sleep(0.05)
        return orig_build(tensors)

    monkeypatch.setattr(td_mod, "_build_safetensors_segments", _counting_build)
    dl = TensorDownloadable({"w": torch.ones(16)}, 1024)
    barrier = threading.Barrier(4)
    results = []

    def _worker():
        barrier.wait()
        results.append(dl.build_http_blob())

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert len(builds) == 1
    assert all(r is results[0] for r in results)


def test_atomic_grant_slot_prevents_pending_nonce_desync(monkeypatch):
    DownloadService.shutdown()
    try:
        a_paused = threading.Event()
        resume_a = threading.Event()
        released = []
        counter = [0]
        counter_lock = threading.Lock()

        class FakeDriver:
            app = object()

            def register_blob(self, segments, total_bytes, ttl, num_parts=1, on_done=None, keep_alive=None):
                with counter_lock:
                    counter[0] += 1
                    idx = counter[0]
                return f"bid-{idx}", f"grant-{idx}"

            def release_blob(self, blob_id):
                released.append(blob_id)

        fake_cell = MagicMock()
        fake_driver = FakeDriver()
        monkeypatch.setattr(ds_mod, "get_http_driver_for_cell", lambda cell, listener=False: fake_driver)
        monkeypatch.setattr(ds_mod, "_receiver_confirm_enabled", lambda: True)

        tx = DownloadService.new_transaction(cell=fake_cell, timeout=60.0, num_receivers=1, receiver_ids=["site-a"])
        rid = DownloadService.add_object(tx, TensorDownloadable({"w": torch.ones(4)}, 1024))
        ref = DownloadService._ref_table[rid]
        orig_begin = ref.begin_http_blob_slot
        first_call = [True]

        def _paused_begin(*args, **kwargs):
            if first_call[0]:
                first_call[0] = False
                a_paused.set()
                assert resume_a.wait(timeout=5.0)
            return orig_begin(*args, **kwargs)

        ref.begin_http_blob_slot = _paused_begin
        req = new_cell_message(
            headers={MessageHeaderKey.ORIGIN: "site-a"},
            payload={_PropKey.REF_ID: rid, "parts": 1, _PropKey.CONFIRM_CAPABLE: True},
        )
        results = {}
        t_a = threading.Thread(target=lambda: results.setdefault("a", DownloadService._handle_blob_grant(req)))
        t_a.start()
        assert a_paused.wait(timeout=5.0)
        reply_b = DownloadService._handle_blob_grant(req)
        resume_a.set()
        t_a.join(timeout=5.0)
        reply_a = results["a"]

        assert reply_b.payload["blob_id"] == "bid-1"
        assert reply_a.payload["blob_id"] == "bid-2"
        assert released == ["bid-1"]
        assert ref._pending_confirms["site-a"][1] == reply_a.payload[_PropKey.CONFIRM_NONCE]
        assert ref._http_blobs["site-a"][2] == "bid-2"

        DownloadService._handle_confirm(rid, "site-a", DownloadStatus.SUCCESS, reply_b.payload[_PropKey.CONFIRM_NONCE])
        assert DownloadService.get_transaction_info(tx) is not None
        DownloadService._handle_confirm(rid, "site-a", DownloadStatus.SUCCESS, reply_a.payload[_PropKey.CONFIRM_NONCE])
        assert DownloadService.get_transaction_info(tx) is None
    finally:
        DownloadService.shutdown()


def test_multipart_partial_disconnect_fails_blob():
    async def run():
        driver = AioHttpDriver()
        data = os.urandom(512)
        done_cb = []
        bid, grant = driver.register_blob([memoryview(data)], len(data), ttl=30.0, num_parts=2, on_done=done_cb.append)
        app = _start_blob_app(driver)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as sess:
                async with sess.get(
                    f"http://127.0.0.1:{port}/{BLOB_PATH}/{bid}/0", headers={BLOB_GRANT_HEADER: grant}
                ) as r0:
                    assert r0.status == 200 and len(await r0.read()) == 256
            driver.release_blob(bid)
            _wait_for(lambda: done_cb == [False])
        finally:
            await runner.cleanup()

    asyncio.run(run())
