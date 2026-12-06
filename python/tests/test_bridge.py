# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0
import signal
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

import pyzcgpu as bridge_mod
from pyzcgpu import Bridge, BridgeStats


def test_stats_summary_shape():
    st = BridgeStats()
    st.stages["callback"] = [100.0, 200.0, 300.0]
    st.frames = 3
    st.elapsed_s = 0.1
    s = st.summary()
    assert s["stages"]["callback"]["n"] == 3
    assert s["stages"]["callback"]["p50_us"] == 200.0
    assert s["fps"] == 30.0
    assert s["zero_copy"] is True


def test_stats_empty_stage():
    st = BridgeStats()
    assert st.summary()["stages"] == {}


# -- Bridge with a fake Gst / GLib ------------------------------------------


class FakeBus:
    def __init__(self) -> None:
        self.watching = False
        self.handler = None

    def add_signal_watch(self) -> None:
        self.watching = True

    def remove_signal_watch(self) -> None:
        self.watching = False

    def connect(self, _sig, fn) -> None:
        self.handler = fn


class FakePipe:
    def __init__(self, fail_playing: bool = False) -> None:
        self.states: list = []
        self.bus = FakeBus()
        self.fail_playing = fail_playing
        self.el = SimpleNamespace(
            get_factory=lambda: SimpleNamespace(get_name=lambda: "zcgpunvmmsrc"),
        )

    def get_by_name(self, _n):
        return self.el

    def get_bus(self) -> FakeBus:
        return self.bus

    def set_state(self, st):
        self.states.append(st)
        if st == FakeGst.State.PLAYING and self.fail_playing:
            return FakeGst.StateChangeReturn.FAILURE
        return FakeGst.StateChangeReturn.SUCCESS


class FakeGst:
    State = SimpleNamespace(PLAYING="PLAYING", NULL="NULL", READY="READY")
    StateChangeReturn = SimpleNamespace(FAILURE="FAILURE", SUCCESS="SUCCESS")
    MessageType = SimpleNamespace(ERROR="ERROR", APPLICATION="APP")
    pipes: ClassVar[list[FakePipe]] = []
    fail_playing = False

    @classmethod
    def parse_launch(cls, _desc):
        p = FakePipe(cls.fail_playing)
        cls.pipes.append(p)
        return p


class FakeSinkEl:
    def __init__(self, element) -> None:
        self.element = element
        self.drops = 0
        self.wrap_us = 10.0
        self.stage_messages = False
        self.on_error = None
        self.released: list = []
        self.cb = None
        self.memory_view = "cuda"  # the elements' default

    def size_upstream_pool(self) -> None:
        return None

    def on_frame(self, cb) -> None:
        self.cb = cb

    def release(self, frame) -> None:
        self.released.append(frame)


class FakeSourceEl:
    def __init__(self, element) -> None:
        self.stage_messages = False
        self.memory_view = "cuda"  # the elements' default
        self.injected: list = []

    def inject(self, obj, pts=None, duration=None) -> int:
        self.injected.append((obj, pts, duration))
        return 0x1000


class FakeLoop:
    def __init__(self) -> None:
        self.quit_called = False

    def run(self) -> None:
        pass

    def quit(self) -> None:
        self.quit_called = True


class FakeGLibMod:
    def __init__(self) -> None:
        self.timers: list = []
        self.removed: list = []
        self.signals: dict = {}

    MainLoop = FakeLoop

    def timeout_add(self, ms, fn):
        self.timers.append((ms, fn))
        return len(self.timers)

    def source_remove(self, sid) -> None:
        self.removed.append(sid)

    PRIORITY_DEFAULT = 0

    def unix_signal_add(self, _priority, sig, fn):
        self.signals[sig] = fn
        return 1000 + sig


@pytest.fixture
def glib(monkeypatch):
    g = FakeGLibMod()
    monkeypatch.setattr(bridge_mod, "GLib", g)
    return g


def _make(monkeypatch, *, auto_release=True, src=True, fail_playing=False, **kw) -> Bridge:
    FakeGst.pipes = []
    FakeGst.fail_playing = fail_playing
    monkeypatch.setattr(bridge_mod, "init_gst", lambda: FakeGst)
    monkeypatch.setattr(bridge_mod, "Gst", FakeGst)
    monkeypatch.setattr(bridge_mod, "Sink", FakeSinkEl)
    monkeypatch.setattr(bridge_mod, "Source", FakeSourceEl)
    monkeypatch.setattr(bridge_mod, "init_cuda", lambda: None)
    return Bridge("sink", "src" if src else None, target="nvmm", auto_release=auto_release, **kw)


def _fs(b: Bridge) -> Any:
    return b.sink


def _fsrc(b: Bridge) -> Any:
    return b.source


def _frame(fid=7) -> Any:
    return SimpleNamespace(frame_id=fid)


def test_on_frame_success_records_stages(monkeypatch):
    b = _make(monkeypatch)
    seen = []
    b.on_frame(lambda f, inject: seen.append(f))
    f = _frame()
    b._on_frame(f)
    assert seen == [f] and _fs(b).released == [f]
    assert b.stats.frames == 1 and not b.stats.errors
    for stage in ("callback", "release", "total", "wrap"):
        assert len(b.stats.stages[stage]) == 1


def test_on_frame_callback_exception_records_and_releases(monkeypatch):
    b = _make(monkeypatch)

    def boom(_f, _inject):
        raise ValueError("bad")

    b.on_frame(boom)
    f = _frame()
    b._on_frame(f)  # must not raise
    assert _fs(b).released == [f]
    assert b.stats.frames == 0
    assert len(b.stats.errors) == 1 and "frame 7: ValueError: bad" in b.stats.errors[0]


def test_on_frame_no_auto_release(monkeypatch):
    b = _make(monkeypatch, auto_release=False)
    b.on_frame(lambda f, i: None)
    b._on_frame(_frame())
    assert _fs(b).released == [] and b.stats.frames == 1
    assert "release" not in b.stats.stages

    def boom(_f, _i):
        raise RuntimeError("x")

    b.on_frame(boom)
    b._on_frame(_frame(8))
    assert _fs(b).released == [] and len(b.stats.errors) == 1


def _msg(kind, struct=None, error=("err", "dbg")):
    return SimpleNamespace(type=kind, get_structure=lambda: struct, parse_error=lambda: error)


def _struct(name, **vals):
    return SimpleNamespace(get_name=lambda: name, get_value=vals.get)


def test_on_message_error_dropped_and_stage(monkeypatch):
    b = _make(monkeypatch)
    assert b._on_message(None, _msg("ERROR")) is True
    assert b.stats.errors == ["pipeline: err dbg"]
    b._on_message(None, _msg("APP", _struct("frames-dropped")))
    assert b.stats.drops == 1 and b.sink.drops == 0  # the sink's own counter is the element's
    b._on_message(None, _msg("APP", _struct("zcgpu-stage", stage="rust_extract", us=12)))
    assert b.stats.stages["rust_extract"] == [12.0]
    b._on_message(None, _msg("APP", None))  # no structure: ignored


def test_bridge_timeout_no_frames(monkeypatch, glib):
    b = _make(monkeypatch)
    clock = [100.0]
    monkeypatch.setattr(bridge_mod.time, "monotonic", lambda: clock[0])
    b.run(timeout=5.0)
    assert [p.states[0] for p in FakeGst.pipes] == ["PLAYING", "PLAYING"]
    poll = glib.timers[0][1]
    assert poll() is True  # first tick arms the clock
    clock[0] += 4.0
    assert poll() is True and not b.stats.errors
    clock[0] += 2.0
    assert poll() is False  # stops
    assert b.stats.errors == ["timeout: no frame for 5.0s"]
    assert all(p.states[-1] == "READY" for p in FakeGst.pipes)


def test_run_set_state_failure_cleans_up(monkeypatch, glib):
    b = _make(monkeypatch, fail_playing=True)
    stats = b.run()
    assert stats is b.stats and stats.errors == ["set_state(PLAYING) failed"]
    assert glib.removed == [1]
    for p in FakeGst.pipes:
        assert p.states[-1] == "NULL"
        assert p.bus.watching is False


def test_run_with_raw_sink(monkeypatch, glib):
    b = _make(monkeypatch, raw_sink=True)
    assert b.sink is None
    b.run()  # the cpucopy bench baseline: no wrapped sink, must still reach PLAYING
    assert [p.states[0] for p in FakeGst.pipes] == ["PLAYING", "PLAYING"]


def test_run_inits_cuda_for_an_nvmm_cuda_view(monkeypatch, glib):
    b = _make(monkeypatch)
    _fs(b).memory_view = "cuda"
    calls = []
    monkeypatch.setattr(bridge_mod, "init_cuda", lambda: calls.append(1))
    b.run()
    assert calls == [1]  # torch must own the primary context before the sink registers surfaces


def test_run_inits_cuda_by_default_on_nvmm(monkeypatch, glib):
    b = _make(monkeypatch)  # both elements on their default view (cuda)
    calls = []
    monkeypatch.setattr(bridge_mod, "init_cuda", lambda: calls.append(1))
    b.run()
    assert calls == [1]


def test_run_skips_init_cuda_when_both_nvmm_elements_use_the_cpu_view(monkeypatch, glib):
    b = _make(monkeypatch)
    _fs(b).memory_view = "cpu"
    _fsrc(b).memory_view = "cpu"
    calls = []
    monkeypatch.setattr(bridge_mod, "init_cuda", lambda: calls.append(1))
    b.run()
    assert calls == []


def test_run_inits_cuda_for_an_nvmm_cuda_view_source(monkeypatch, glib):
    b = _make(monkeypatch)
    _fs(b).memory_view = "cpu"
    _fsrc(b).memory_view = "cuda"
    calls = []
    monkeypatch.setattr(bridge_mod, "init_cuda", lambda: calls.append(1))
    b.run()
    assert calls == [1]


def test_run_takes_the_drop_count_from_the_element(monkeypatch, glib):
    b = _make(monkeypatch)
    _fs(b).drops = 7  # the sink's exact counter; bus messages can still be in flight at the end
    stats = b.run()
    assert stats.drops == 7


def test_inject_given_to_the_callback_forwards_the_timestamps(monkeypatch):
    b = _make(monkeypatch)
    seen = []
    b.on_frame(lambda f, inject: seen.append(inject("tensor", pts=11, duration=22)))
    b._on_frame(_frame())
    assert seen == [0x1000]
    assert _fsrc(b).injected == [("tensor", 11, 22)]
    assert len(b.stats.stages["inject"]) == 1


def test_sigint_and_sigterm_stop_the_run_and_their_sources_are_removed(monkeypatch, glib):
    b = _make(monkeypatch)
    loops = []
    real_loop = FakeLoop

    class SignallingLoop(real_loop):
        def run(self) -> None:  # the service manager sends SIGTERM while the loop runs
            loops.append(self)
            assert glib.signals[signal.SIGTERM]() is True  # kept, removed once after the loop

    monkeypatch.setattr(glib, "MainLoop", SignallingLoop)
    b.run()
    assert set(glib.signals) == {signal.SIGINT, signal.SIGTERM}
    assert loops[0].quit_called, "SIGTERM goes through stop()"
    assert {1000 + signal.SIGINT, 1000 + signal.SIGTERM} <= set(glib.removed)
