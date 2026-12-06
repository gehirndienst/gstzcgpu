# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Mac-runnable IPC tests: real Unix sockets + threads, fake sink, no GPU.

The transport is ONE persistent connection per consumer: frames go producer -> consumer on it,
and the consumer's ``FDS`` ("I duplicated the dmabuf fd") and ``ACK`` ("release it") go back on
the same stream.
"""

from __future__ import annotations

import os
import socket
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import pyzcgpu as ipc
from pyzcgpu import (
    _ACK_MAGIC,
    _FDS_MAGIC,
    _HANDLE_LEN_CUDA,
    _HANDLE_LEN_NVMM,
    IpcConsumer,
    IpcFrameMeta,
    IpcProducer,
    _encode_frame,
    _iter_msgs,
    _NvBufSurfaceMapParams,
    _read_frame,
)

JOIN_S = 15.0
HAS_PEERCRED = hasattr(socket, "SO_PEERCRED")


@pytest.fixture
def sockpath():
    # AF_UNIX paths are short on macOS; pytest's tmp_path can exceed the limit.
    with tempfile.TemporaryDirectory(prefix="zc") as d:
        yield str(Path(d) / "s")


class FakeGLib:
    def __init__(self) -> None:
        self.idle: list = []
        self.timers: list = []

    def timeout_add(self, ms, fn):
        self.timers.append((ms, fn))
        return 1

    def idle_add(self, fn, *args):
        self.idle.append((fn, args))
        return 1

    def run_idle(self) -> None:
        """What the GLib main loop does: run the queued callbacks on THIS (the main) thread."""
        todo, self.idle = self.idle, []
        for fn, args in todo:
            fn(*args)


class FakeSink:
    """A sink whose held frames export a recognisable handle; ``fd`` makes it an NVMM sink."""

    def __init__(self, bad: frozenset[int] = frozenset(), fd: int | None = None) -> None:
        self.target = "cuda" if fd is None else "nvmm"
        self.fd = fd
        self.bad = bad
        self.released: list[tuple[int, str]] = []
        self.export_threads: list[str] = []
        self.element = self

    def emit(self, name, fid):
        assert name == "get-frame-export"
        self.export_threads.append(threading.current_thread().name)
        if fid in self.bad:
            return None
        if self.fd is not None:
            params = _NvBufSurfaceMapParams()
            params.fd = self.fd
            return SimpleNamespace(get_data=lambda: bytes(params))
        return SimpleNamespace(get_data=lambda: bytes([fid]) * _HANDLE_LEN_CUDA)

    def release(self, fid):
        self.released.append((fid, threading.current_thread().name))


class FakeBridge:
    def __init__(self) -> None:
        self.auto_release = True
        self.cb = None

    def on_frame(self, fn):
        self.cb = fn
        return fn


class StubFrame:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def _frame(fid: int, pts: int | None = None):
    return SimpleNamespace(
        frame_id=fid,
        format="RGBA",
        w=4,
        h=2,
        pitch0=16,
        pitch1=0,
        pts=pts,
        duration=None,
    )


@pytest.fixture
def fake_glib(monkeypatch):
    glib = FakeGLib()
    monkeypatch.setattr(ipc, "GLib", glib)
    return glib


def _until(cond, what: str, timeout: float = JOIN_S) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.005)


def _connect(path: str) -> socket.socket:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(JOIN_S)
    _until(lambda: Path(path).exists(), "the producer's socket")
    s.connect(path)
    return s


def _read_msgs(s: socket.socket, n: int) -> list[tuple[bytes, int]]:
    buf, got = bytearray(), []
    while len(got) < n:
        data = s.recv(4096)
        assert data, "peer closed before the expected messages arrived"
        buf += data
        got += list(_iter_msgs(buf))
    return got


def test_one_connection_carries_every_frame_and_acks_release_on_the_main_loop(
    sockpath,
    fake_glib,
    monkeypatch,
):
    opened: list[int] = []
    stubs: list[StubFrame] = []

    def fake_open(handle):
        fid = handle[0]
        assert handle == bytes([fid]) * _HANDLE_LEN_CUDA
        opened.append(fid)
        stubs.append(StubFrame())
        return 0x1000, stubs[-1].close

    monkeypatch.setattr(ipc, "_open_cuda", fake_open)

    sink = FakeSink(bad=frozenset({2}))
    bridge = FakeBridge()
    prod = IpcProducer(sink, sockpath)
    prod.attach(bridge)
    assert bridge.auto_release is False
    assert fake_glib.timers == []  # acks are read by a thread now: no 50 ms poll on the main loop

    cons_err: list[BaseException] = []

    def consume() -> None:
        try:
            c = IpcConsumer(sockpath, "cuda", timeout_s=JOIN_S)
            c.connect(wait_s=JOIN_S)
            for frame in c.frames(2):  # released (closed, then acked) as the loop advances
                assert frame.recv_us >= 0 and frame.open_us >= 0 and frame.ptr == 0x1000
            c.close()
        except BaseException as e:
            cons_err.append(e)

    ct = threading.Thread(target=consume, daemon=True)
    ct.start()
    assert bridge.cb is not None
    for fid in (1, 2, 3):  # "streaming thread": enqueue only
        bridge.cb(_frame(fid), None)

    deadline = time.monotonic() + JOIN_S
    while not prod.done(3) and time.monotonic() < deadline:
        fake_glib.run_idle()
        time.sleep(0.005)
    ct.join(JOIN_S)
    prod.close()

    assert not cons_err, cons_err
    assert prod.done(3)
    assert sorted(f for f, _ in sink.released) == [1, 2, 3]
    main = threading.current_thread().name
    assert all(t == main for _, t in sink.released)  # releases only on the main loop
    assert all(t != main for t in sink.export_threads)  # export on the exporter thread
    assert opened == [1, 3]
    assert all(s.closed for s in stubs)
    assert prod.stats["exported"] == 2
    assert prod.stats["connections"] == 1  # ONE connection for all of it
    assert len(prod.stats["errors"]) == 1 and "frame 2" in prod.stats["errors"][0]
    assert len(prod.stats["hold_us"]) == 2
    assert not Path(sockpath).exists()
    assert not Path(sockpath + ".ack").exists()  # there is no second socket any more


def test_frame_timestamps_reach_the_consumer(sockpath, fake_glib, monkeypatch):
    monkeypatch.setattr(ipc, "_open_cuda", lambda handle: (0x1000, lambda: None))
    prod = IpcProducer(FakeSink(), sockpath)
    bridge = FakeBridge()
    prod.attach(bridge)
    try:
        c = IpcConsumer(sockpath, "cuda", timeout_s=JOIN_S)
        c.connect(wait_s=JOIN_S)
        assert bridge.cb is not None
        bridge.cb(_frame(1, pts=123_000), None)
        frame = c.recv()
        assert frame.meta.pts == 123_000 and frame.meta.duration is None
        frame.release()
        c.close()
    finally:
        prod.close()


def test_a_consumer_that_hangs_up_does_not_pin_its_frames_and_a_new_one_can_connect(
    sockpath,
    fake_glib,
):
    sink = FakeSink()
    bridge = FakeBridge()
    prod = IpcProducer(sink, sockpath)
    prod.attach(bridge)
    try:
        first = _connect(sockpath)
        assert bridge.cb is not None
        bridge.cb(_frame(1), None)
        meta, _ = _read_frame(first)
        assert meta.frame_id == 1
        first.close()  # vanishes without an ACK
        _until(lambda: prod.stats["errors"], "the producer to notice the hang-up")
        fake_glib.run_idle()
        assert [f for f, _ in sink.released] == [1]  # released, not held forever
        assert "disconnected" in prod.stats["errors"][0]

        second = _connect(sockpath)  # a new consumer is accepted
        bridge.cb(_frame(2), None)
        meta, _ = _read_frame(second)
        assert meta.frame_id == 2
        second.sendall(ipc._pack_ack(2))
        _until(lambda: fake_glib.idle, "the ack to be dispatched")
        fake_glib.run_idle()
        assert sorted(f for f, _ in sink.released) == [1, 2]
        assert prod.stats["connections"] == 2
        second.close()
    finally:
        prod.close()


def test_duplicate_and_unknown_ack_not_counted(sockpath, fake_glib):
    sink = FakeSink()
    prod = IpcProducer(sink, sockpath)
    try:
        prod._pending[4] = time.perf_counter()
        prod._release(4)
        prod._release(4)  # duplicate
        prod._release(99)  # unknown
        assert prod.stats["released"] == 1
        assert [f for f, _ in sink.released] == [4]
        assert len(prod.stats["hold_us"]) == 1
    finally:
        prod.close()


def test_nvmm_grant_is_set_before_the_frame_and_revoked_after_the_fds_ack(
    sockpath,
    fake_glib,
    monkeypatch,
):
    calls: list[int] = []
    monkeypatch.setattr(ipc, "_allow_ptrace_from", calls.append)
    r, w = os.pipe()
    sink = FakeSink(fd=w)
    bridge = FakeBridge()
    prod = IpcProducer(sink, sockpath)
    prod.attach(bridge)
    try:
        conn = _connect(sockpath)
        assert bridge.cb is not None
        bridge.cb(_frame(5), None)
        meta, handle = _read_frame(conn)
        assert meta.extra["pidfd"] == {"pid": os.getpid(), "fd": w}
        assert len(handle) == _HANDLE_LEN_NVMM
        peer = os.getpid() if HAS_PEERCRED else 0
        assert calls == [peer]  # granted for this exchange, NOT revoked yet
        time.sleep(0.1)
        assert calls == [peer]  # still granted while the consumer has not duplicated the fd
        conn.sendall(ipc._pack_fds(5))
        _until(lambda: calls == [peer, 0], "the grant to be revoked")
        conn.sendall(ipc._pack_ack(5))
        _until(lambda: fake_glib.idle, "the ack to be dispatched")
        fake_glib.run_idle()
        assert [f for f, _ in sink.released] == [5]
        conn.close()
    finally:
        prod.close()
        os.close(r)
        os.close(w)


def test_nvmm_grant_is_revoked_even_if_the_consumer_never_answers(sockpath, fake_glib, monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(ipc, "_allow_ptrace_from", calls.append)
    monkeypatch.setattr(ipc, "_FDS_WAIT_S", 0.3)
    r, w = os.pipe()
    sink = FakeSink(fd=w)
    bridge = FakeBridge()
    prod = IpcProducer(sink, sockpath)
    prod.attach(bridge)
    try:
        conn = _connect(sockpath)
        assert bridge.cb is not None
        bridge.cb(_frame(6), None)
        _read_frame(conn)  # takes the frame, never sends FDS
        _until(lambda: len(calls) == 2 and calls[-1] == 0, "the grant to expire")
        _until(lambda: prod.stats["errors"], "the timeout to be recorded")
        assert "did not duplicate" in prod.stats["errors"][0]
        _until(lambda: fake_glib.idle, "the failed frame to be released")
        fake_glib.run_idle()
        assert [f for f, _ in sink.released] == [6]
        conn.close()
    finally:
        prod.close()
        os.close(r)
        os.close(w)


def _stub_producer(path: str):
    """A bare listening socket standing in for the producer, to look at what a consumer sends."""
    srv = ipc._listen_private(path)
    srv.settimeout(JOIN_S)
    return srv


def test_consumer_acks_on_the_same_connection_it_received_on(sockpath, monkeypatch):
    monkeypatch.setattr(ipc, "_open_cuda", lambda handle: (0x1000, lambda: None))
    srv = _stub_producer(sockpath)
    try:
        c = IpcConsumer(sockpath, "cuda", timeout_s=JOIN_S)
        c.connect(wait_s=JOIN_S)
        conn, _ = srv.accept()
        meta = IpcFrameMeta(format="RGBA", width=4, height=2, pitch0=16, frame_id=11, target="cuda")
        conn.sendall(_encode_frame(meta, bytes(_HANDLE_LEN_CUDA)))
        frame = c.recv()
        assert frame.frame_id == 11
        frame.release()
        conn.settimeout(JOIN_S)
        assert _read_msgs(conn, 1) == [(_ACK_MAGIC, 11)]  # same stream, no second socket
        c.close()
    finally:
        srv.close()


def test_consumer_tells_the_producer_the_fd_is_duplicated_even_when_it_failed(
    sockpath,
    monkeypatch,
):
    def failing_getfd(pid, fd):
        raise OSError(1, "pidfd_getfd: not permitted")

    monkeypatch.setattr(ipc, "_pidfd_getfd", failing_getfd)
    srv = _stub_producer(sockpath)
    try:
        c = IpcConsumer(sockpath, "nvmm", timeout_s=JOIN_S)
        c.connect(wait_s=JOIN_S)
        conn, _ = srv.accept()
        meta = IpcFrameMeta(
            format="RGBA",
            width=4,
            height=2,
            pitch0=16,
            frame_id=12,
            target="nvmm",
            extra={"pidfd": {"pid": os.getpid(), "fd": 3}},
        )
        conn.sendall(_encode_frame(meta, bytes(_HANDLE_LEN_NVMM)))
        with pytest.raises(OSError, match="not permitted"):
            c.recv()
        conn.settimeout(JOIN_S)
        # the producer must still be told, or it would keep the ptrace grant until its timeout
        assert _read_msgs(conn, 1) == [(_FDS_MAGIC, 12)]
        c.close()
    finally:
        srv.close()


def test_consumer_waits_for_a_producer_that_starts_later(sockpath, fake_glib, monkeypatch):
    monkeypatch.setattr(ipc, "_open_cuda", lambda handle: (0x1000, lambda: None))
    got: list = []
    err: list[BaseException] = []

    def consume() -> None:
        try:
            c = IpcConsumer(sockpath, "cuda", timeout_s=JOIN_S)
            got.append(c.recv().frame_id)  # connects by itself, retrying until the producer is up
            c.close()
        except BaseException as e:
            err.append(e)

    t = threading.Thread(target=consume, daemon=True)
    t.start()
    time.sleep(0.2)  # the consumer is already retrying
    bridge = FakeBridge()
    prod = IpcProducer(FakeSink(), sockpath)
    prod.attach(bridge)
    try:
        assert bridge.cb is not None
        bridge.cb(_frame(7), None)
        t.join(JOIN_S)
        assert not err, err
        assert got == [7]
    finally:
        prod.close()


@pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="pidfd needs Linux")
def test_pidfd_getfd_duplicates_a_descriptor_of_another_process_here_our_own():
    r, w = os.pipe()
    try:
        fd = ipc._pidfd_getfd(os.getpid(), w)
        assert fd not in (r, w)
        os.write(fd, b"hi")
        assert os.read(r, 2) == b"hi"  # the duplicate is the same pipe
        os.close(fd)
    finally:
        os.close(r)
        os.close(w)


def test_listening_socket_is_owner_only(sockpath):
    srv = ipc._listen_private(sockpath)
    try:
        assert Path(sockpath).stat().st_mode & 0o777 == 0o600
    finally:
        srv.close()


def test_frames_without_a_count_runs_until_the_producer_closes(sockpath, monkeypatch):
    monkeypatch.setattr(ipc, "_open_cuda", lambda handle: (0x1000, lambda: None))
    srv = _stub_producer(sockpath)
    try:
        c = IpcConsumer(sockpath, "cuda", timeout_s=JOIN_S)
        c.connect(wait_s=JOIN_S)
        conn, _ = srv.accept()
        for fid in (1, 2, 3):
            meta = IpcFrameMeta(format="RGBA", width=4, height=2, pitch0=16, frame_id=fid, target="cuda")
            conn.sendall(_encode_frame(meta, bytes(_HANDLE_LEN_CUDA)))
        conn.shutdown(socket.SHUT_WR)  # the producer stops: a clean end between frames
        assert [f.frame_id for f in c.frames()] == [1, 2, 3]
        with pytest.raises(EOFError):
            c.recv()
        c.close()
        conn.close()
    finally:
        srv.close()


def test_a_close_in_the_middle_of_a_frame_is_an_error_not_a_clean_end(sockpath):
    srv = _stub_producer(sockpath)
    try:
        c = IpcConsumer(sockpath, "cuda", timeout_s=JOIN_S)
        c.connect(wait_s=JOIN_S)
        conn, _ = srv.accept()
        meta = IpcFrameMeta(format="RGBA", width=4, height=2, pitch0=16, frame_id=1, target="cuda")
        conn.sendall(_encode_frame(meta, bytes(_HANDLE_LEN_CUDA))[:20])
        conn.shutdown(socket.SHUT_WR)
        with pytest.raises(ConnectionError, match="mid-frame"):
            c.recv()
        c.close()
        conn.close()
    finally:
        srv.close()
