# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0
import types

import pytest

import pyzcgpu
from pyzcgpu import _ELEMENTS, Sink, Source, _target_of, get_elements, get_formats

NONE = 2**64 - 1  # GST_CLOCK_TIME_NONE on the wire


class FakeFactory:
    def __init__(self, name):
        self._n = name

    def get_name(self):
        return self._n


class FakeElement:
    def __init__(self, factory_name):
        self._f = FakeFactory(factory_name)
        self.props = {}
        self.emitted = []
        self.handlers = {}

    def get_factory(self):
        return self._f

    def set_property(self, k, v):
        self.props[k] = v

    def get_property(self, k):
        return self.props.get(k)

    def emit(self, name, *args):
        self.emitted.append((name, *args))

    def connect(self, name, fn):
        self.handlers[name] = fn
        return 1


def test_target_of_from_factory_name():
    assert _target_of(FakeElement("zcgpucudasink")) == "cuda"
    assert _target_of(FakeElement("zcgpunvmmsrc")) == "nvmm"
    with pytest.raises(ValueError, match="not a zcgpu"):
        _target_of(FakeElement("identity"))


def test_element_names_have_no_underscores():
    for sink, src in _ELEMENTS.values():
        assert "_" not in sink and "_" not in src


def test_sink_release_marks_the_frame_released():
    el = FakeElement("zcgpucudasink")
    s = Sink(el)
    got = []
    s.on_frame(got.append)
    el.handlers["frame-ready"](el, 3, "RGBA", 4, 2, 0x1000, 16, 0, 0, NONE, NONE)
    s.release(got[0])
    assert got[0].released and el.emitted[-1] == ("release-frame", 3)
    s.release(9)  # a bare id is just forwarded
    assert el.emitted[-1] == ("release-frame", 9)


def test_sink_drops_reads_the_elements_counter():
    el = FakeElement("zcgpucudasink")
    s = Sink(el)
    assert s.drops == 0  # property unset reads as 0
    el.props["frames-dropped"] = 5
    assert s.drops == 5


def test_sink_release_emits_release_frame():
    el = FakeElement("zcgpucudasink")
    s = Sink(el)
    s.release(5)
    assert el.emitted[-1] == ("release-frame", 5)
    assert s.target == "cuda"
    assert Sink(FakeElement("zcgpunvmmsink")).target == "nvmm"


def test_sink_on_frame_builds_frame_with_sink_backref():
    el = FakeElement("zcgpucudasink")
    s = Sink(el)
    got = []
    s.on_frame(got.append)
    el.handlers["frame-ready"](el, 3, "RGBA", 4, 2, 0x1000, 16, 0, 0, NONE, NONE)
    f = got[0]
    assert f.frame_id == 3 and f.sink is s and f.host_memory is False


def test_sink_on_frame_bad_frame_does_not_unwind():
    el = FakeElement("zcgpucudasink")
    s = Sink(el)
    errs = []
    s.on_error = errs.append
    s.on_frame(lambda f: None)
    el.handlers["frame-ready"](el, 9, "I420", 4, 2, 0x1000, 16, 0, 0, NONE, NONE)  # must not raise
    assert len(errs) == 1 and "frame 9" in errs[0]
    assert el.emitted[-1] == ("release-frame", 9)


def test_source_inject_accepts_int_and_data_ptr():
    el = FakeElement("zcgpucudasrc")
    src = Source(el)
    assert src.inject(0x1234) == 0x1234
    assert el.emitted[-1] == ("inject-pointer", 0x1234, NONE, NONE)

    class T:
        is_contiguous = lambda self: True  # noqa: E731
        device = type("D", (), {"type": "cuda"})()

        def data_ptr(self):
            return 0x5678

    assert src.inject(T()) == 0x5678


def test_inject_rejects_noncontiguous_and_wrong_device():
    src = Source(FakeElement("zcgpucudasrc"))

    class NC:
        is_contiguous = lambda self: False  # noqa: E731
        device = type("D", (), {"type": "cuda"})()

        def data_ptr(self):
            return 1

    with pytest.raises(ValueError, match="contiguous"):
        src.inject(NC())

    class CPU:
        is_contiguous = lambda self: True  # noqa: E731
        device = type("D", (), {"type": "cpu"})()

        def data_ptr(self):
            return 1

    with pytest.raises(ValueError, match="cuda tensor"):
        src.inject(CPU())
    with pytest.raises(TypeError):
        src.inject("nope")
    with pytest.raises(ValueError, match="null"):
        src.inject(0)


class _FakeDevice:
    def __init__(self, type_):
        self.type = type_


class _FakeTensor:
    def __init__(self, dev, shape=()):
        self.device = _FakeDevice(dev)
        self.shape = shape

    def data_ptr(self):
        return 0x1000

    def is_contiguous(self):
        return True


def _fake_torch(monkeypatch):
    calls = []

    def device_wide():
        raise AssertionError("inject must sync torch's current stream, not the whole device")

    cuda = types.SimpleNamespace(
        is_available=lambda: True,
        synchronize=device_wide,
        current_stream=lambda: types.SimpleNamespace(synchronize=lambda: calls.append(1)),
    )
    monkeypatch.setattr(pyzcgpu.torch, "cuda", cuda)
    return calls


def test_inject_syncs_cuda_tensor_once(monkeypatch):
    calls = _fake_torch(monkeypatch)
    src = Source(FakeElement("zcgpucudasrc"))
    src.inject(_FakeTensor("cuda"))
    assert calls == [1]


def test_inject_no_sync_for_int_or_cpu(monkeypatch):
    calls = _fake_torch(monkeypatch)
    src = Source(_view_el("zcgpunvmmsrc", "cpu"))
    src.inject(0x2000)
    src.inject(_FakeTensor("cpu"))
    assert calls == []


def test_nvmm_cpu_view_frames_are_host_memory():
    el = FakeElement("zcgpunvmmsink")
    el.props["memory-view"] = types.SimpleNamespace(value_nick="cpu")
    got = []
    Sink(el).on_frame(got.append)
    el.handlers["frame-ready"](el, 1, "RGBA", 4, 2, 0x1000, 16, 0, 0, NONE, NONE)
    assert got[0].host_memory is True


def test_nvmm_default_view_is_device_memory_for_rgba_and_nv12():
    el = FakeElement("zcgpunvmmsink")  # property unset: the element's default, cuda
    got = []
    Sink(el).on_frame(got.append)
    el.handlers["frame-ready"](el, 1, "RGBA", 4, 2, 0x1000, 16, 0, 0, NONE, NONE)
    el.handlers["frame-ready"](el, 2, "NV12", 4, 2, 0x1000, 4, 0x2000, 4, NONE, NONE)
    assert [f.host_memory for f in got] == [False, False]  # both planes of NV12 are device pointers too


def _view_el(factory, nick=None, fmt="RGBA"):
    el = FakeElement(factory)
    el.props["format"] = fmt  # the source's own format property
    if nick is not None:  # a GObject enum property reads back with a value_nick
        el.props["memory-view"] = types.SimpleNamespace(value_nick=nick)
    return el


def test_memory_view_defaults_to_cuda_and_round_trips():
    s = Sink(_view_el("zcgpunvmmsink"))
    assert s.memory_view == "cuda"  # property absent/None reads as the default
    s.memory_view = "cpu"
    assert s.element.props["memory-view"] == "cpu"
    assert Sink(_view_el("zcgpunvmmsink", "cpu")).memory_view == "cpu"


def test_nvmm_cuda_view_frames_are_device_memory():
    el = _view_el("zcgpunvmmsink", "cuda")
    got = []
    Sink(el).on_frame(got.append)
    el.handlers["frame-ready"](el, 1, "RGBA", 4, 2, 0x1000, 16, 0, 0, NONE, NONE)
    assert got[0].host_memory is False


def test_memory_view_change_applies_to_the_next_frame():
    el = _view_el("zcgpunvmmsink", "cpu")
    s = Sink(el)
    got = []
    s.on_frame(got.append)
    el.handlers["frame-ready"](el, 1, "RGBA", 4, 2, 0x1000, 16, 0, 0, NONE, NONE)
    s.memory_view = "cuda"
    el.props["memory-view"] = types.SimpleNamespace(value_nick="cuda")  # what the element reports
    el.handlers["frame-ready"](el, 2, "RGBA", 4, 2, 0x1000, 16, 0, 0, NONE, NONE)
    assert [f.host_memory for f in got] == [True, False]


def test_cuda_sink_is_device_memory_whatever_the_view():
    el = _view_el("zcgpucudasink", "cpu")
    got = []
    Sink(el).on_frame(got.append)
    el.handlers["frame-ready"](el, 1, "RGBA", 4, 2, 0x1000, 16, 0, 0, NONE, NONE)
    assert got[0].host_memory is False


def test_source_memory_view_defaults_to_cuda_and_round_trips():
    src = Source(_view_el("zcgpunvmmsrc"))
    assert src.memory_view == "cuda"
    src.memory_view = "cpu"
    assert src.element.props["memory-view"] == "cpu"
    assert Source(_view_el("zcgpunvmmsrc", "cpu")).memory_view == "cpu"


def test_nvmm_cuda_view_source_takes_a_cuda_tensor_and_rejects_a_cpu_one(monkeypatch):
    _fake_torch(monkeypatch)
    el = _view_el("zcgpunvmmsrc", "cuda")
    src = Source(el)
    assert src.inject(_FakeTensor("cuda")) == 0x1000
    assert el.emitted[-1] == ("inject-pointer", 0x1000, NONE, NONE)
    with pytest.raises(ValueError, match="cuda tensor"):
        src.inject(_FakeTensor("cpu"))


def test_nvmm_nv12_source_takes_cuda_rgb_in_the_cuda_view_and_converts_it_on_the_gpu(monkeypatch):
    _fake_torch(monkeypatch)
    converted = []

    def fake_rgb_to_nv12(rgb):
        converted.append(rgb)
        return _FakeTensor("cuda")

    monkeypatch.setattr(pyzcgpu, "rgb_to_nv12", fake_rgb_to_nv12)
    src = Source(_view_el("zcgpunvmmsrc", "cuda", fmt="NV12"))
    rgb = _FakeTensor("cuda", (4, 8, 3))
    assert src.inject(rgb) == 0x1000
    assert converted == [rgb], "a CUDA RGB tensor is converted to NV12 before the element copies it"
    with pytest.raises(ValueError, match="cuda tensor"):
        src.inject(_FakeTensor("cpu"))


def test_nvmm_nv12_source_in_the_cpu_view_takes_cpu_rgb_unconverted(monkeypatch):
    _fake_torch(monkeypatch)

    def must_not_convert(_rgb):
        pytest.fail("the element converts in the cpu view")

    monkeypatch.setattr(pyzcgpu, "rgb_to_nv12", must_not_convert)
    src = Source(_view_el("zcgpunvmmsrc", "cpu", fmt="NV12"))
    rgb = _FakeTensor("cpu", (4, 8, 3))
    assert src.inject(rgb) == 0x1000


def test_nvmm_cpu_view_source_still_wants_a_cpu_tensor(monkeypatch):
    _fake_torch(monkeypatch)
    src = Source(_view_el("zcgpunvmmsrc", "cpu"))
    with pytest.raises(ValueError, match="cpu tensor"):
        src.inject(_FakeTensor("cuda"))


def test_source_gpu_id_defaults_to_zero_and_round_trips():
    src = Source(FakeElement("zcgpucudasrc"))
    assert src.gpu_id == 0  # property unset reads as the default
    src.gpu_id = 1
    assert src.element.props["gpu-id"] == 1
    assert Source(_view_el("zcgpunvmmsrc")).gpu_id == 0


def test_frame_carries_the_buffers_timestamps_none_when_absent():
    el = FakeElement("zcgpucudasink")
    got = []
    Sink(el).on_frame(got.append)
    el.handlers["frame-ready"](el, 1, "RGBA", 4, 2, 0x1000, 16, 0, 0, 5_000_000, 33_000_000)
    el.handlers["frame-ready"](el, 2, "RGBA", 4, 2, 0x1000, 16, 0, 0, NONE, NONE)
    assert (got[0].pts, got[0].duration) == (5_000_000, 33_000_000)
    assert (got[1].pts, got[1].duration) == (None, None)


def test_inject_sends_no_timestamp_unless_asked():
    el = FakeElement("zcgpucudasrc")
    src = Source(el)
    src.inject(0x1234)
    assert el.emitted[-1] == ("inject-pointer", 0x1234, NONE, NONE)
    src.inject(0x1234, pts=7, duration=3)
    assert el.emitted[-1] == ("inject-pointer", 0x1234, 7, 3)
    src.inject(0x1234, pts=0)  # a zero timestamp is a timestamp, not "none"
    assert el.emitted[-1] == ("inject-pointer", 0x1234, 0, NONE)


def test_get_elements_names_sink_then_source_and_rejects_unknown_targets():
    assert get_elements("nvmm") == ("zcgpunvmmsink", "zcgpunvmmsrc")
    assert get_elements("cuda") == ("zcgpucudasink", "zcgpucudasrc")
    with pytest.raises(ValueError, match="unknown target"):
        get_elements("rocm")


def test_get_formats_leaves_gray8_out_on_cuda():
    assert "GRAY8" in get_formats("nvmm")
    assert "GRAY8" not in get_formats("cuda")
    assert set(get_formats("cuda")) == {"RGBA", "BGRx", "NV12"}
