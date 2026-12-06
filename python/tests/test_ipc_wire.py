# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0
import socket
import struct

import pytest

from pyzcgpu import (
    _ACK_MAGIC,
    _FDS_MAGIC,
    _HANDLE_LEN_CUDA,
    _HANDLE_LEN_NVMM,
    _MAGIC,
    IpcFrameMeta,
    _encode_frame,
    _iter_msgs,
    _pack_ack,
    _pack_fds,
    _read_frame,
)


def test_meta_roundtrip():
    m = IpcFrameMeta(format="RGBA", width=4, height=2, pitch0=16, frame_id=9, target="cuda")
    assert IpcFrameMeta.unpack(m.pack()) == m


def test_meta_carries_timestamps_and_none():
    m = IpcFrameMeta(
        format="RGBA",
        width=4,
        height=2,
        pitch0=16,
        frame_id=9,
        target="cuda",
        pts=5,
        duration=33,
    )
    got = IpcFrameMeta.unpack(m.pack())
    assert (got.pts, got.duration) == (5, 33)
    none = IpcFrameMeta.unpack(IpcFrameMeta(format="RGBA", width=4, height=2, pitch0=16).pack())
    assert (none.pts, none.duration) == (None, None)
    zero = IpcFrameMeta.unpack(
        IpcFrameMeta(format="RGBA", width=4, height=2, pitch0=16, pts=0).pack(),
    )
    assert zero.pts == 0  # zero is a timestamp, not "none"


def test_handle_lengths():
    assert _HANDLE_LEN_NVMM == 520 and _HANDLE_LEN_CUDA == 64
    assert max(_HANDLE_LEN_NVMM, _HANDLE_LEN_CUDA) == 520  # the wire pads every handle to this


def test_messages_pack_and_iterate_across_partial_reads_and_garbage():
    buf = bytearray(b"xx" + _pack_ack(1) + _pack_fds(7) + _pack_ack(2)[:5])
    assert list(_iter_msgs(buf)) == [(_ACK_MAGIC, 1), (_FDS_MAGIC, 7)]
    buf += _pack_ack(2)[5:]
    assert list(_iter_msgs(buf)) == [(_ACK_MAGIC, 2)]
    assert buf == b""


def test_the_two_message_kinds_do_not_alias():
    assert _ACK_MAGIC != _FDS_MAGIC and len(_ACK_MAGIC) == len(_FDS_MAGIC)
    assert _pack_ack(3) != _pack_fds(3)


def _pair():
    a, b = socket.socketpair()
    a.settimeout(5)
    b.settimeout(5)
    return a, b


def test_frame_roundtrip_over_one_stream_keeps_frames_apart():
    a, b = _pair()
    m1 = IpcFrameMeta(format="RGBA", width=4, height=2, pitch0=16, frame_id=1, target="cuda", pts=10)
    m2 = IpcFrameMeta(format="NV12", width=6, height=4, pitch0=6, pitch1=6, frame_id=2, target="nvmm")
    h1, h2 = bytes(range(_HANDLE_LEN_CUDA)), bytes(range(256)) * 2 + bytes(8)
    assert len(h2) == _HANDLE_LEN_NVMM
    a.sendall(_encode_frame(m1, h1) + _encode_frame(m2, h2))  # back to back on one connection
    assert _read_frame(b) == (m1, h1)
    assert _read_frame(b) == (m2, h2)


def test_read_frame_rejects_bad_magic_oversize_meta_and_short_read():
    a, b = _pair()
    a.sendall(b"NOPE" + struct.pack("<I", 4) + b"xxxx")
    with pytest.raises(ConnectionError, match="magic"):
        _read_frame(b)
    a, b = _pair()
    a.sendall(_MAGIC + struct.pack("<I", 1 << 20))
    with pytest.raises(ConnectionError, match="too large"):
        _read_frame(b)
    a, b = _pair()
    m = IpcFrameMeta(format="RGBA", width=4, height=2, pitch0=16, target="cuda")
    a.sendall(_encode_frame(m, bytes(_HANDLE_LEN_CUDA))[:30])
    a.close()
    with pytest.raises(ConnectionError, match="mid-frame"):
        _read_frame(b)
