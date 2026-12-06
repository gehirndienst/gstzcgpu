# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""IPC frame views: the NVMM consumer's memory view, and the plane checksum that lets the producer
and the consumer prove they see the same bytes. Mac-runnable: ctypes buffers stand in for frames."""

from __future__ import annotations

import ctypes
import os
import socket
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

import pyzcgpu as ipc
from pyzcgpu import (
    _HANDLE_LEN_NVMM,
    FrameCallback,
    IpcConsumer,
    IpcFrameMeta,
    _encode_frame,
)

JOIN_S = 15.0


def _buffer(n: int):
    buf = (ctypes.c_ubyte * n)(*[(i * 7 + 3) % 256 for i in range(n)])
    return buf, ctypes.addressof(buf)


def test_plane_checksum_rgba_sums_the_rows_not_the_padding():
    # 4x2 RGBA with a 20-byte pitch: 16 payload bytes + 4 padding bytes per row
    buf, ptr = _buffer(40)
    got = ipc.plane_checksum("RGBA", 4, 2, ptr, 20, 0, 0, host=True)
    want = sum(buf[r * 20 + c] for r in range(2) for c in range(16))
    assert got == (want, 0)  # the padding bytes (16..19 of each row) are not counted


def test_plane_checksum_nv12_sums_both_planes_separately():
    y, yp = _buffer(8 * 4)  # 8x4 Y plane, pitch 8
    uv, uvp = _buffer(8 * 2)  # (h/2) rows x w bytes, pitch 8
    got = ipc.plane_checksum("NV12", 8, 4, yp, 8, uvp, 8, host=True)
    assert got == (sum(y), sum(uv))


def test_plane_checksum_changes_when_one_byte_changes():
    buf, ptr = _buffer(32)
    a = ipc.plane_checksum("RGBA", 4, 2, ptr, 16, 0, 0, host=True)
    buf[5] = (buf[5] + 1) % 256
    assert ipc.plane_checksum("RGBA", 4, 2, ptr, 16, 0, 0, host=True) != a


class _Frame:
    """What an IpcProducer callback is given: a live frame with a host pointer."""

    def __init__(self, fid: int):
        self.buf, ptr = _buffer(64)
        self.frame_id, self.format, self.w, self.h = fid, "RGBA", 4, 4
        self.ptr0, self.pitch0, self.ptr1, self.pitch1 = ptr, 16, 0, 0
        self.host_memory, self.pts, self.duration = True, None, None


class _Sink:
    target = "cuda"

    def __init__(self):
        self.element = self
        self.released = []

    def emit(self, name, fid):
        return SimpleNamespace(get_data=lambda: bytes(ipc._HANDLE_LEN_CUDA))

    def release(self, fid):
        self.released.append(fid)


class _Bridge:
    """Sink-only bridge for `IpcProducer.attach`."""

    def __init__(self) -> None:
        self.auto_release = True
        self.cb: Callable[..., object] = lambda *a: None

    def on_frame(self, fn: FrameCallback) -> FrameCallback:
        self.cb = fn
        return fn


@pytest.fixture
def sockpath():
    with tempfile.TemporaryDirectory(prefix="zc") as d:
        yield str(Path(d) / "s")


def test_producer_puts_the_checksum_in_the_meta_when_asked(sockpath, monkeypatch):
    monkeypatch.setattr(ipc, "GLib", SimpleNamespace(idle_add=lambda *a: 1))
    bridge = _Bridge()
    prod = ipc.IpcProducer(_Sink(), sockpath, checksum=True)
    prod.attach(bridge)
    try:
        c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        c.settimeout(JOIN_S)
        c.connect(sockpath)
        frame = _Frame(9)
        bridge.cb(frame, None)
        meta, _ = ipc._read_frame(c)
        want = ipc.plane_checksum("RGBA", 4, 4, frame.ptr0, 16, 0, 0, host=True)
        assert meta.extra["checksum"] == list(want)
        c.close()
    finally:
        prod.close()


def test_producer_sends_no_checksum_by_default(sockpath, monkeypatch):
    monkeypatch.setattr(ipc, "GLib", SimpleNamespace(idle_add=lambda *a: 1))
    bridge = _Bridge()
    prod = ipc.IpcProducer(_Sink(), sockpath)
    prod.attach(bridge)
    try:
        c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        c.settimeout(JOIN_S)
        c.connect(sockpath)
        bridge.cb(_Frame(1), None)
        meta, _ = ipc._read_frame(c)
        assert "checksum" not in meta.extra
        c.close()
    finally:
        prod.close()


def test_nvmm_consumer_maps_in_the_cuda_view_by_default_and_the_cpu_view_on_request(
    sockpath,
    monkeypatch,
):
    seen: list[str] = []
    _, ptr = _buffer(64)

    def fake_open(meta, handle, fd, view):
        seen.append(view)
        host = view == "cpu"
        return (ptr, 16, 0, 0, host), lambda: None

    monkeypatch.setattr(ipc, "_open_nvmm", fake_open)
    monkeypatch.setattr(ipc, "_pidfd_getfd", lambda pid, fd: os.dup(0))
    srv = ipc._listen_private(sockpath)
    srv.settimeout(JOIN_S)
    try:
        for view, want_host in ((None, False), ("cpu", True)):
            kwargs = {} if view is None else {"memory_view": view}
            c = IpcConsumer(sockpath, "nvmm", timeout_s=JOIN_S, **kwargs)
            c.connect(wait_s=JOIN_S)
            conn, _ = srv.accept()
            meta = IpcFrameMeta(
                format="RGBA",
                width=4,
                height=4,
                pitch0=16,
                frame_id=3,
                target="nvmm",
                extra={"pidfd": {"pid": os.getpid(), "fd": 3}},
            )
            conn.sendall(_encode_frame(meta, bytes(_HANDLE_LEN_NVMM)))
            frame = c.recv()
            assert frame._geom[-1] is want_host  # host flag follows the view
            frame.release()
            c.close()
            conn.close()
        assert seen == ["cuda", "cpu"]
    finally:
        srv.close()


def test_ipc_frame_checks_its_own_bytes_against_the_producer_checksum():
    buf, ptr = _buffer(64)
    meta = IpcFrameMeta(format="RGBA", width=4, height=4, pitch0=16, target="nvmm")
    sums = ipc.plane_checksum("RGBA", 4, 4, ptr, 16, 0, 0, host=True)
    ok = ipc.IpcFrame(meta, ptr, 16, 0, 0, True, lambda: None, lambda fid: None, 0.0, 0.0)
    assert ok.checksum_matches() is None  # the producer sent none: nothing to compare
    meta.extra["checksum"] = list(sums)
    assert ok.checksum_matches() is True
    buf[0] = (buf[0] + 1) % 256
    assert ok.checksum_matches() is False
