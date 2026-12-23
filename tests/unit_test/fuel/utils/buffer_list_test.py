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

import tracemalloc

import pytest

from nvflare.fuel.utils.buffer_list import BufferList, ConsumableBufferList


@pytest.mark.parametrize(
    "buffers",
    [
        [b"abc", b"def", b"ghi"],
        [bytearray(b"abc"), bytearray(b"def"), bytearray(b"ghi")],
        [memoryview(b"abc"), memoryview(b"def"), memoryview(b"ghi")],
    ],
)
def test_read_bytes_across_buffers_returns_bytes(buffers):
    result = BufferList(buffers).read_bytes(1, 8)

    assert type(result) is bytes
    assert result == b"bcdefgh"


def test_read_bytes_within_one_buffer_returns_bytes():
    result = BufferList([memoryview(b"abcdef")]).read_bytes(1, 5)

    assert type(result) is bytes
    assert result == b"bcde"


def test_read_bytes_rejects_end_past_available_data():
    with pytest.raises(ValueError, match="exceeds available data"):
        BufferList([b"abc"]).read_bytes(0, 4)


def test_discard_before_releases_complete_buffers_and_keeps_absolute_offsets():
    buffers = [b"abc", b"def", b"ghi"]
    buffer_list = BufferList(buffers)

    buffer_list.discard_before(6)

    assert buffer_list.get_list() == [b"ghi"]
    assert buffer_list.start_offset == 6
    assert buffer_list.read_bytes(6, 9) == b"ghi"
    with pytest.raises(ValueError, match="precedes discarded data"):
        buffer_list.read_bytes(0, 1)


@pytest.mark.parametrize(
    "start,end,error",
    [
        (-1, 1, "start must be non-negative"),
        (2, 1, "must not be less than start"),
    ],
)
def test_read_bytes_rejects_invalid_range(start, end, error):
    with pytest.raises(ValueError, match=error):
        BufferList([b"abc"]).read_bytes(start, end)


class _UnrenderableChunk:
    def __repr__(self):
        raise AssertionError("chunk was rendered")


def test_consumable_buffer_list_formatting_does_not_render_chunks():
    chunks = ConsumableBufferList([b"abc", _UnrenderableChunk()])

    for text in (repr(chunks), str(chunks), f"{chunks}"):
        assert text == "<ConsumableBufferList: 2 chunks>"


def test_read_sequential_backward_and_discard_reset():
    buffers = [memoryview(bytearray(b"0123")), memoryview(bytearray(b"4567")), memoryview(bytearray(b"89ab"))]
    bl = BufferList(buffers)

    assert bytes(bl.read(0, 4)) == b"0123"
    assert bytes(bl.read(2, 6)) == b"2345"
    assert bytes(bl.read(6, 12)) == b"6789ab"
    assert bytes(bl.read(1, 3)) == b"12"

    bl.discard_before(4)
    assert bytes(bl.read(0, 4)) == b"4567"
    assert bl.read(10, 12) is None

    assert BufferList(None).read(0, 1) is None
    assert BufferList([]).read(0, 1) is None


def test_read_cross_buffer_bytes_avoids_temporary_slice_allocation():
    chunk = b"a" * (512 * 1024)
    bl = BufferList([chunk, chunk, chunk])
    read_len = 2 * len(chunk)

    tracemalloc.start()
    try:
        out = bl.read(len(chunk) // 2, len(chunk) // 2 + read_len)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(out) == read_len
    assert peak < read_len * 1.15
    assert out == chunk + chunk


def test_read_after_prefix_mutation_replacement_and_pop():
    b0 = bytearray(b"0123")
    bl = BufferList([b0, bytearray(b"4567")])
    assert bytes(bl.read(4, 8)) == b"4567"
    b0.extend(b"XX")
    assert bytes(bl.read(4, 8)) == b"XX45"

    a = b"X"
    c = b"0123"
    bl = BufferList([a, c, c])
    assert bytes(bl.read(1, 5)) == b"0123"
    bl.buf_list.pop(0)
    assert bytes(bl.read(1, 5)) == b"1230"

    bl = BufferList([b"0123", b"4567"])
    assert bytes(bl.read(4, 8)) == b"4567"
    bl.buf_list[0] = b"012345"
    assert bytes(bl.read(4, 8)) == b"4545"


def test_read_edge_cases_and_bounds():
    bl = BufferList([b"", memoryview(b""), b"abcd"])
    assert bytes(bl.read(0, 4)) == b"abcd"
    assert bytes(bl.read(0, 0)) == b""
    assert bytes(bl.read(2, 6)) == b"cd\x00\x00"

    with pytest.raises(ValueError, match="start must be non-negative"):
        bl.read(-1, 2)
    with pytest.raises(ValueError, match="must not be less than start"):
        bl.read(3, 1)
