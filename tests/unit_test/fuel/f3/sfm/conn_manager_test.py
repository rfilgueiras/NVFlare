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

import time
from hashlib import sha256
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import msgpack
import pytest

from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.fuel.f3.comm_error import CommError
from nvflare.fuel.f3.connection import ConnState
from nvflare.fuel.f3.drivers.connector_info import Mode
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.endpoint import Endpoint, EndpointState
from nvflare.fuel.f3.sfm.conn_manager import FRAME_THREAD_POOL_SIZE, MAX_PRE_HANDSHAKE_STREAM_QUEUES, ConnManager
from nvflare.fuel.f3.sfm.constants import FLARE_PROTOCOL_VERSION, HandshakeKeys, Types
from nvflare.fuel.f3.sfm.prefix import PREFIX_LEN, Prefix
from nvflare.fuel.f3.streaming.stream_const import STREAM_CHANNEL, STREAM_DATA_TOPIC, StreamHeaderKey
from tests.timing_utils import WAIT_TIMEOUT, ThreadGroup


@pytest.mark.parametrize("binding", ["certificate", "connection"])
def test_pinned_reply_is_only_sent_to_the_authenticated_peer(binding):
    def selected_connection(cert):
        props = {DriverParams.PEER_CERT.value: cert} if binding == "certificate" else {}
        return SimpleNamespace(
            conn=SimpleNamespace(
                get_conn_properties=lambda: props,
                connector=SimpleNamespace(driver=Mock()),
            ),
            send_data=Mock(),
        )

    original = selected_connection(b"original")
    replacement = selected_connection(b"replacement")
    peer = sha256(b"original").digest() if binding == "certificate" else original.conn
    endpoint = Endpoint("admin")
    endpoint.state = EndpointState.READY
    route = Mock(endpoint=endpoint)
    route.get_connection.return_value = original
    manager = object.__new__(ConnManager)
    manager.local_endpoint = Endpoint("server")
    manager.sfm_endpoints = {endpoint.name: route}
    manager.send_frame_stats = Mock()

    manager.send_message(endpoint, 1, {}, b"reply", target_peer=peer)
    original.send_data.assert_called_once()

    route.get_connection.return_value = replacement
    with pytest.raises(CommError, match="Authenticated peer changed"):
        manager.send_message(endpoint, 1, {}, b"reply", target_peer=peer)
    replacement.send_data.assert_not_called()


def _register_connection(manager, name):
    conn = Mock(connector=SimpleNamespace(mode=Mode.PASSIVE, params={}), state=ConnState.CONNECTED)
    conn.name = name
    conn.get_conn_properties.return_value = {}
    manager.handle_new_connection(conn)
    return manager.sfm_conns[name]


def test_replacement_is_ready_before_evicted_transport_closes(monkeypatch):
    manager = ConnManager(Endpoint("server"))
    original = _register_connection(manager, "CN1")
    manager.update_endpoint(original, {HandshakeKeys.ENDPOINT_NAME: "site-1"})
    replacement = _register_connection(manager, "CN2")
    notifications = []
    route = original.sfm_endpoint
    add_connection = route.add_connection

    def check_attachment(link):
        assert manager.lock.locked(), "attachment must share the teardown lock"
        return add_connection(link)

    def check_eviction():
        assert replacement.sfm_endpoint is route
        assert not manager.lock.locked()
        assert not route.lock.locked()
        assert manager.find_endpoint("site-1").state == EndpointState.READY
        assert route.get_connection(0) is replacement

    def check_notification(endpoint):
        original.conn.close.assert_called_once_with()
        notifications.append(endpoint.state)

    monkeypatch.setattr(route, "add_connection", check_attachment)
    original.conn.close.side_effect = check_eviction
    monitor = Mock()
    monitor.state_change.side_effect = check_notification
    manager.add_endpoint_monitor(monitor)
    manager.update_endpoint(replacement, {HandshakeKeys.ENDPOINT_NAME: "site-1"})
    assert notifications == [EndpointState.READY]

    manager.close_connection(original.conn)
    assert manager.find_endpoint("site-1").state == EndpointState.READY
    manager.close_connection(replacement.conn)
    assert manager.find_endpoint("site-1").state == EndpointState.DISCONNECTED
    assert notifications == [EndpointState.READY, EndpointState.DISCONNECTED]


def test_closed_connection_does_not_replace_ready_endpoint():
    manager = ConnManager(Endpoint("server"))
    original = _register_connection(manager, "CN1")
    manager.update_endpoint(original, {HandshakeKeys.ENDPOINT_NAME: "site-1"})
    replacement = _register_connection(manager, "CN2")
    replacement.conn.state = ConnState.CLOSED
    manager.close_connection(replacement.conn)

    manager.update_endpoint(replacement, {HandshakeKeys.ENDPOINT_NAME: "site-1"})

    assert replacement.sfm_endpoint is None
    assert manager.find_endpoint("site-1").state == EndpointState.READY
    assert manager.get_connections("site-1") == [original]
    original.conn.close.assert_not_called()


def test_superseded_handshake_does_not_republish_endpoint():
    manager = ConnManager(Endpoint("server"))
    original = _register_connection(manager, "CN1")
    manager.update_endpoint(original, {HandshakeKeys.ENDPOINT_NAME: "site-1"})
    replacement = _register_connection(manager, "CN2")
    latest = _register_connection(manager, "CN3")
    notifications = []
    monitor = Mock()
    monitor.state_change.side_effect = lambda endpoint: notifications.append(endpoint.state)
    manager.add_endpoint_monitor(monitor)

    def complete_newer_handshake():
        assert not manager.lock.locked()
        assert not original.sfm_endpoint.lock.locked()
        manager.update_endpoint(latest, {HandshakeKeys.ENDPOINT_NAME: "site-1"})
        manager.close_connection(latest.conn)

    original.conn.close.side_effect = complete_newer_handshake
    manager.update_endpoint(replacement, {HandshakeKeys.ENDPOINT_NAME: "site-1"})

    assert manager.find_endpoint("site-1").state == EndpointState.DISCONNECTED
    assert notifications == [EndpointState.READY, EndpointState.DISCONNECTED]


def test_disconnect_notification_cannot_overtake_ready(monkeypatch):
    manager = ConnManager(Endpoint("server"))
    first = _register_connection(manager, "CN1")
    replacement = _register_connection(manager, "CN2")
    ready_started = Event()
    release_ready = Event()
    replacement_closed = Event()
    notifications = []
    monitor = Mock()
    monitor.state_change.side_effect = lambda endpoint: notifications.append(
        (endpoint.get_prop("connection"), endpoint.state)
    )
    manager.add_endpoint_monitor(monitor)
    notify_monitors = manager.notify_monitors

    def pause_first_ready(endpoint):
        if endpoint.get_prop("connection") == "first":
            ready_started.set()
            release_ready.wait()
        notify_monitors(endpoint)

    def replace_and_close():
        manager.update_endpoint(replacement, {HandshakeKeys.ENDPOINT_NAME: "site-1", "connection": "replacement"})
        manager.close_connection(replacement.conn)
        replacement_closed.set()

    monkeypatch.setattr(manager, "notify_monitors", pause_first_ready)
    with ThreadGroup(release_ready) as threads:
        threads.start(manager.update_endpoint, first, {HandshakeKeys.ENDPOINT_NAME: "site-1", "connection": "first"})
        assert ready_started.wait(WAIT_TIMEOUT)
        threads.start(replace_and_close)
        assert replacement_closed.wait(WAIT_TIMEOUT)
        assert manager.find_endpoint("site-1").state == EndpointState.DISCONNECTED
        assert notifications == []

    assert notifications == [("first", EndpointState.READY), ("replacement", EndpointState.DISCONNECTED)]


def test_monitor_failure_does_not_stop_notification_delivery():
    manager = ConnManager(Endpoint("server"))
    connection = _register_connection(manager, "CN1")
    manager.add_endpoint_monitor(Mock(state_change=Mock(side_effect=RuntimeError("monitor failed"))))
    notifications = []
    monitor = Mock()
    monitor.state_change.side_effect = lambda endpoint: notifications.append(endpoint.state)
    manager.add_endpoint_monitor(monitor)

    manager.update_endpoint(connection, {HandshakeKeys.ENDPOINT_NAME: "site-1"})
    manager.close_connection(connection.conn)

    assert notifications == [EndpointState.READY, EndpointState.DISCONNECTED]


def _make_frame(frame_type: int, app_id: int, headers=None, payload: bytes = b"") -> bytes:
    header_bytes = msgpack.packb(headers) if headers is not None else b""
    prefix = Prefix(0, 0, frame_type, 0, 0, app_id, 1, 0)
    prefix.header_len = len(header_bytes)
    prefix.length = PREFIX_LEN + len(header_bytes) + len(payload)
    buf = bytearray(prefix.length)
    prefix.to_buffer(buf, 0)
    if header_bytes:
        buf[PREFIX_LEN : PREFIX_LEN + len(header_bytes)] = header_bytes
    if payload:
        buf[PREFIX_LEN + len(header_bytes) :] = payload
    return bytes(buf)


def test_stream_data_frames_dispatch_in_strict_fifo_order():
    manager = ConnManager(Endpoint("server"))
    try:
        sfm_conn = _register_connection(manager, "CN1")
        manager.update_endpoint(sfm_conn, {HandshakeKeys.ENDPOINT_NAME: "site-1"})

        count = 40
        received = []
        active = 0
        max_active = 0
        state_lock = Lock()
        done = Event()
        first_entered = Event()
        release_first = Event()

        class _Receiver:
            def process_message(self, endpoint, conn, app_id, message):
                nonlocal active, max_active
                seq = message.headers["seq"]
                with state_lock:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    if seq == 0:
                        first_entered.set()
                        assert release_first.wait(WAIT_TIMEOUT)
                    sfm_conn.send_data(app_id, 1, {"reply": seq}, b"ok")
                    with state_lock:
                        received.append(seq)
                        if len(received) == count:
                            done.set()
                finally:
                    with state_lock:
                        active -= 1

        manager.register_message_receiver(1, _Receiver())

        for seq in range(count):
            headers = {
                MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
                MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC,
                "seq": seq,
            }
            manager.process_frame(sfm_conn, _make_frame(Types.DATA, 1, headers=headers))
            if seq == 0:
                assert first_entered.wait(WAIT_TIMEOUT)

        release_first.set()
        assert done.wait(WAIT_TIMEOUT)
        assert received == list(range(count))
        assert max_active == 1
        assert sfm_conn.conn.send_frame.call_count == count
    finally:
        manager.stop()


def test_non_stream_frame_does_not_deadlock_behind_stream_frame():
    manager = ConnManager(Endpoint("server"))
    try:
        sfm_conn = _register_connection(manager, "CN1")
        manager.update_endpoint(sfm_conn, {HandshakeKeys.ENDPOINT_NAME: "site-1"})

        stream_entered = Event()
        release_stream = Event()
        second_stream_done = Event()
        reply_done = Event()
        order = []
        order_lock = Lock()

        class _Receiver:
            def process_message(self, endpoint, conn, app_id, message):
                kind = message.headers["kind"]
                if kind == "stream-0":
                    stream_entered.set()
                    assert release_stream.wait(WAIT_TIMEOUT)
                    with order_lock:
                        order.append(kind)
                elif kind == "reply":
                    with order_lock:
                        order.append(kind)
                    release_stream.set()
                    reply_done.set()
                elif kind == "stream-1":
                    with order_lock:
                        order.append(kind)
                    second_stream_done.set()

        manager.register_message_receiver(1, _Receiver())

        manager.process_frame(
            sfm_conn,
            _make_frame(
                Types.DATA,
                1,
                headers={
                    MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
                    MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC,
                    "kind": "stream-0",
                },
            ),
        )
        assert stream_entered.wait(WAIT_TIMEOUT)

        manager.process_frame(
            sfm_conn,
            _make_frame(
                Types.DATA,
                1,
                headers={
                    MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
                    MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC,
                    "kind": "stream-1",
                },
            ),
        )
        manager.process_frame(
            sfm_conn,
            _make_frame(
                Types.DATA, 1, headers={MessageHeaderKey.CHANNEL: "rpc", MessageHeaderKey.TOPIC: "r", "kind": "reply"}
            ),
        )

        assert reply_done.wait(WAIT_TIMEOUT)
        assert second_stream_done.wait(WAIT_TIMEOUT)
        assert order == ["reply", "stream-0", "stream-1"]
    finally:
        manager.stop()


def test_ordered_stream_frame_error_does_not_stall_queue():
    manager = ConnManager(Endpoint("server"))
    try:
        sfm_conn = _register_connection(manager, "CN1")
        manager.update_endpoint(sfm_conn, {HandshakeKeys.ENDPOINT_NAME: "site-1"})

        received = []
        done = Event()

        class _Receiver:
            def process_message(self, endpoint, conn, app_id, message):
                seq = message.headers["seq"]
                if seq == 0:
                    raise RuntimeError("boom")
                received.append(seq)
                if seq == 2:
                    done.set()

        manager.register_message_receiver(1, _Receiver())

        for seq in range(3):
            manager.process_frame(
                sfm_conn,
                _make_frame(
                    Types.DATA,
                    1,
                    headers={
                        MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
                        MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC,
                        "seq": seq,
                    },
                ),
            )

        assert done.wait(WAIT_TIMEOUT)
        assert received == [1, 2]
    finally:
        manager.stop()


def test_stream_data_waits_for_ready_handshake_on_same_connection():
    manager = ConnManager(Endpoint("server"))
    try:
        sfm_conn = _register_connection(manager, "CN1")
        received = []
        done = Event()
        ready_entered = Event()
        release_ready = Event()
        orig_update = manager.update_endpoint

        def paused_update(conn, data):
            ready_entered.set()
            assert release_ready.wait(WAIT_TIMEOUT)
            orig_update(conn, data)

        manager.update_endpoint = paused_update

        class _Receiver:
            def process_message(self, endpoint, conn, app_id, message):
                received.append(message.headers["seq"])
                done.set()

        manager.register_message_receiver(1, _Receiver())

        ready_payload = msgpack.packb(
            {
                HandshakeKeys.ENDPOINT_NAME: "site-1",
                HandshakeKeys.FLARE_PROTOCOL: FLARE_PROTOCOL_VERSION,
            }
        )
        manager.process_frame(sfm_conn, _make_frame(Types.READY, 0, payload=ready_payload))
        assert ready_entered.wait(WAIT_TIMEOUT)

        manager.process_frame(
            sfm_conn,
            _make_frame(
                Types.DATA,
                1,
                headers={MessageHeaderKey.CHANNEL: STREAM_CHANNEL, MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC, "seq": 0},
            ),
        )
        release_ready.set()

        assert done.wait(WAIT_TIMEOUT)
        assert received == [0]
    finally:
        manager.stop()


def test_close_connection_clears_queued_stream_frames():
    manager = ConnManager(Endpoint("server"))
    try:
        sfm_conn = _register_connection(manager, "CN1")
        manager.update_endpoint(sfm_conn, {HandshakeKeys.ENDPOINT_NAME: "site-1"})

        first_entered = Event()
        release_first = Event()
        received = []

        class _Receiver:
            def process_message(self, endpoint, conn, app_id, message):
                seq = message.headers["seq"]
                if seq == 0:
                    first_entered.set()
                    assert release_first.wait(WAIT_TIMEOUT)
                received.append(seq)

        manager.register_message_receiver(1, _Receiver())

        for seq in range(3):
            manager.process_frame(
                sfm_conn,
                _make_frame(
                    Types.DATA,
                    1,
                    headers={
                        MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
                        MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC,
                        MessageHeaderKey.ORIGIN: "site-1",
                        StreamHeaderKey.STREAM_ID: 10,
                        "seq": seq,
                    },
                ),
            )
            if seq == 0:
                assert first_entered.wait(WAIT_TIMEOUT)

        sfm_conn.conn.state = ConnState.CLOSED
        manager.close_connection(sfm_conn.conn)
        with sfm_conn.stream_lock:
            assert sfm_conn.stream_queues == {}

        release_first.set()
        manager.stop()
        assert received == [0]
        assert sfm_conn.stream_queues == {}
        assert sfm_conn.stream_dispatching == set()
    finally:
        release_first.set()
        if not manager.stopped:
            manager.stop()


def test_separate_streams_do_not_head_of_line_block_and_clean_up_queues():
    manager = ConnManager(Endpoint("server"))
    try:
        sfm_conn = _register_connection(manager, "CN1")
        manager.update_endpoint(sfm_conn, {HandshakeKeys.ENDPOINT_NAME: "site-1"})

        stream_a_entered = Event()
        release_stream_a = Event()
        stream_b_done = Event()
        ready_done = Event()
        received = []
        recv_lock = Lock()
        orig_update = manager.update_endpoint

        def track_update(conn, data):
            orig_update(conn, data)
            ready_done.set()

        manager.update_endpoint = track_update

        class _Receiver:
            def process_message(self, endpoint, conn, app_id, message):
                sid = message.headers[StreamHeaderKey.STREAM_ID]
                seq = message.headers["seq"]
                if sid == 10 and seq == 0:
                    stream_a_entered.set()
                    assert release_stream_a.wait(WAIT_TIMEOUT)
                with recv_lock:
                    received.append((sid, seq))
                    if sid == 20 and seq == 1:
                        stream_b_done.set()

        manager.register_message_receiver(1, _Receiver())

        manager.process_frame(
            sfm_conn,
            _make_frame(
                Types.DATA,
                1,
                headers={
                    MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
                    MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC,
                    MessageHeaderKey.ORIGIN: "site-1",
                    StreamHeaderKey.STREAM_ID: 10,
                    "seq": 0,
                },
            ),
        )
        assert stream_a_entered.wait(WAIT_TIMEOUT)

        for seq in (0, 1):
            manager.process_frame(
                sfm_conn,
                _make_frame(
                    Types.DATA,
                    1,
                    headers={
                        MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
                        MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC,
                        MessageHeaderKey.ORIGIN: "site-2",
                        StreamHeaderKey.STREAM_ID: 20,
                        "seq": seq,
                    },
                ),
            )

        ready_payload = msgpack.packb(
            {
                HandshakeKeys.ENDPOINT_NAME: "site-1",
                HandshakeKeys.FLARE_PROTOCOL: FLARE_PROTOCOL_VERSION,
            }
        )
        manager.process_frame(sfm_conn, _make_frame(Types.READY, 0, payload=ready_payload))

        assert stream_b_done.wait(WAIT_TIMEOUT)
        assert ready_done.wait(WAIT_TIMEOUT)
        release_stream_a.set()
        manager.stop()

        assert [(sid, seq) for sid, seq in received if sid == 20] == [(20, 0), (20, 1)]
        assert (10, 0) in received
        assert sfm_conn.stream_queues == {}
        assert sfm_conn.stream_dispatching == set()
    finally:
        release_stream_a.set()
        if not manager.stopped:
            manager.stop()


def test_ping_runtime_error_not_swallowed_as_shutdown():
    manager = ConnManager(Endpoint("server"))
    try:
        sfm_conn = _register_connection(manager, "CN1")
        sfm_conn.send_heartbeat_async = Mock(side_effect=RuntimeError("can't start new thread"))

        with pytest.raises(RuntimeError, match="can't start new thread"):
            manager.process_frame(sfm_conn, _make_frame(Types.PING, 0))
    finally:
        manager.stop()


def test_non_stream_rpc_not_starved_by_100_active_streams():
    manager = ConnManager(Endpoint("server"))
    stop_feeding = Event()
    rpc_ran = Event()
    received_per_stream = {sid: [] for sid in range(FRAME_THREAD_POOL_SIZE)}
    recv_lock = Lock()
    try:
        sfm_conn = _register_connection(manager, "CN1")
        manager.update_endpoint(sfm_conn, {HandshakeKeys.ENDPOINT_NAME: "site-1"})

        class _Receiver:
            def process_message(self, endpoint, conn, app_id, message):
                if message.headers.get("kind") == "rpc":
                    rpc_ran.set()
                    return
                time.sleep(0.01)
                sid = message.headers[StreamHeaderKey.STREAM_ID]
                with recv_lock:
                    received_per_stream[sid].append(message.headers["seq"])

        manager.register_message_receiver(1, _Receiver())

        def make_stream_frame(sid, seq):
            return _make_frame(
                Types.DATA,
                1,
                headers={
                    MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
                    MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC,
                    MessageHeaderKey.ORIGIN: "site-1",
                    StreamHeaderKey.STREAM_ID: sid,
                    "seq": seq,
                },
            )

        for sid in range(FRAME_THREAD_POOL_SIZE):
            manager.process_frame(sfm_conn, make_stream_frame(sid, 0))
            manager.process_frame(sfm_conn, make_stream_frame(sid, 1))

        def feed():
            seq = 2
            while not stop_feeding.is_set():
                for sid in range(FRAME_THREAD_POOL_SIZE):
                    manager.process_frame(sfm_conn, make_stream_frame(sid, seq))
                seq += 1
                stop_feeding.wait(0.002)

        with ThreadGroup(stop_feeding) as threads:
            threads.start(feed)
            time.sleep(0.02)
            manager.process_frame(
                sfm_conn,
                _make_frame(
                    Types.DATA,
                    1,
                    headers={MessageHeaderKey.CHANNEL: "rpc", MessageHeaderKey.TOPIC: "r", "kind": "rpc"},
                ),
            )
            assert rpc_ran.wait(WAIT_TIMEOUT), "RPC starved behind active streams"
            stop_feeding.set()

        manager.stop()
        for seqs in received_per_stream.values():
            assert seqs == sorted(seqs)
    finally:
        stop_feeding.set()
        if not manager.stopped:
            manager.stop()


def test_pre_handshake_stream_queues_are_capped():
    manager = ConnManager(Endpoint("server"))
    ready_entered = Event()
    release_ready = Event()
    try:
        sfm_conn = _register_connection(manager, "CN1")
        orig_update = manager.update_endpoint

        def paused_update(conn, data):
            ready_entered.set()
            assert release_ready.wait(WAIT_TIMEOUT)
            orig_update(conn, data)

        manager.update_endpoint = paused_update

        ready_payload = msgpack.packb(
            {
                HandshakeKeys.ENDPOINT_NAME: "site-1",
                HandshakeKeys.FLARE_PROTOCOL: FLARE_PROTOCOL_VERSION,
            }
        )
        manager.process_frame(sfm_conn, _make_frame(Types.READY, 0, payload=ready_payload))
        assert ready_entered.wait(WAIT_TIMEOUT)

        for sid in range(MAX_PRE_HANDSHAKE_STREAM_QUEUES + 20):
            manager.process_frame(
                sfm_conn,
                _make_frame(
                    Types.DATA,
                    1,
                    headers={
                        MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
                        MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC,
                        MessageHeaderKey.ORIGIN: "site-1",
                        StreamHeaderKey.STREAM_ID: sid,
                        "seq": 0,
                    },
                ),
            )

        with sfm_conn.stream_lock:
            assert len(sfm_conn.stream_queues) == MAX_PRE_HANDSHAKE_STREAM_QUEUES

        release_ready.set()
    finally:
        release_ready.set()
        manager.stop()


def test_stream_queue_key_rejects_boolean_stream_id():
    assert ConnManager._stream_queue_key({MessageHeaderKey.ORIGIN: "s1", StreamHeaderKey.STREAM_ID: 1}) == ("s1", 1)
    assert ConnManager._stream_queue_key({MessageHeaderKey.ORIGIN: "s1", StreamHeaderKey.STREAM_ID: True}) is None
    assert ConnManager._stream_queue_key({MessageHeaderKey.ORIGIN: "s1", StreamHeaderKey.STREAM_ID: False}) is None
    assert ConnManager._stream_queue_key({MessageHeaderKey.CHANNEL: STREAM_CHANNEL}) == (None, None)


def test_drain_stream_frames_batches_up_to_limit_and_resubmits(monkeypatch):
    from nvflare.fuel.f3.sfm.conn_manager import STREAM_DRAIN_BATCH_SIZE

    manager = ConnManager(Endpoint("server"))
    try:
        sfm_conn = _register_connection(manager, "CN1")
        stream_key = ("site-1", 7)
        total = STREAM_DRAIN_BATCH_SIZE + 3
        processed = []
        submits = []

        monkeypatch.setattr(
            manager,
            "process_frame_task",
            lambda _c, frame, prefix=None, headers=None: processed.append(headers["seq"]),
        )
        monkeypatch.setattr(manager, "_submit_stream_drain", lambda _c, key: submits.append(key))

        with sfm_conn.stream_lock:
            from collections import deque

            sfm_conn.stream_queues[stream_key] = deque((b"", None, {"seq": i}) for i in range(total))
            sfm_conn.stream_dispatching.add(stream_key)

        manager._drain_stream_frames(sfm_conn, stream_key)
        assert processed == list(range(STREAM_DRAIN_BATCH_SIZE))
        assert submits == [stream_key]

        manager._drain_stream_frames(sfm_conn, stream_key)
        assert processed == list(range(total))
        assert submits == [stream_key]
        with sfm_conn.stream_lock:
            assert stream_key not in sfm_conn.stream_queues
            assert stream_key not in sfm_conn.stream_dispatching
    finally:
        manager.stop()
