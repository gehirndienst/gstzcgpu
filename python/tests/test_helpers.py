# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Tests for pyzcgpu_helpers: pipeline parity between bench modes, detector helpers, report maths.
No GPU, no GStreamer."""

import dataclasses
import re

import numpy as np
import pytest
import torch
from PIL import Image

import pyzcgpu_helpers
from pyzcgpu_helpers import (
    BenchConfig,
    ModeResult,
    _trim,
    as_rgb,
    assert_same_geometry,
    bench_ok,
    cpucopy_pair,
    default_size,
    delta_line,
    draw_boxes,
    frame_bytes,
    ipc_sink,
    load_detector,
    merge_ipc_stages,
    pad_to_multiple,
    parse_consumer_json,
    preprocess_int8_to_float32,
    render_table,
    summarize,
    zerocopy_pair,
)


def _src(pair) -> str:
    assert pair.src is not None
    return pair.src


# -- pipelines --------------------------------------------------------------


@pytest.mark.parametrize("target", ["cuda", "nvmm"])
def test_pipeline_pairs_same_geometry(target):
    zc = zerocopy_pair(target, 640, 360, "RGBA", "out/x")
    cc = cpucopy_pair(target, 640, 360, "RGBA", "out/x")
    assert (zc.w, zc.h, zc.fmt) == (cc.w, cc.h, cc.fmt) == (640, 360, "RGBA")
    for s in (zc.sink, _src(zc), cc.sink, _src(cc)):
        assert "width=640" in s and "height=360" in s
    assert zc.mode == "zerocopy" and cc.mode == "cpucopy"


def test_zerocopy_uses_new_element_names_only():
    zc = zerocopy_pair("cuda", 128, 128, "RGBA", "out/x")
    assert "zcgpucudasink name=zsink" in zc.sink and "zcgpucudasrc name=zsrc" in _src(zc)
    assert "zcgpu_" not in zc.sink + _src(zc)
    nv = zerocopy_pair("nvmm", 1280, 720, "NV12", "out/x")
    assert "zcgpunvmmsink" in nv.sink and "zcgpunvmmsrc" in _src(nv)


def test_cpucopy_uses_appsink_appsrc_and_system_memory():
    cc = cpucopy_pair("cuda", 128, 128, "RGBA", "out/x")
    assert "appsink name=zsink" in cc.sink and "cudadownload" in cc.sink
    assert "appsrc name=zsrc" in _src(cc) and "cudaupload" in _src(cc)
    assert re.search(r"video/x-raw,format=RGBA(,|\s|$)", cc.sink)
    nv = cpucopy_pair("nvmm", 1280, 720, "RGBA", "out/x")
    assert nv.sink.count("nvvidconv") == 2 and "appsink" in nv.sink


def test_same_encoder_tail_in_both_modes():
    zc = zerocopy_pair("cuda", 128, 128, "RGBA", "out/o")
    cc = cpucopy_pair("cuda", 128, 128, "RGBA", "out/o")
    assert _src(zc).split("nvjpegenc")[1] == _src(cc).split("nvjpegenc")[1]


def test_ipc_sink_and_default_size():
    assert "zcgpucudasink name=zsink" in ipc_sink("cuda", 128, 128, 5)
    assert default_size("nvmm") == (1280, 720)


# -- detector helpers (need torch) ------------------------------------------


def test_preprocess_int8_to_float32_shape_and_range():
    t = torch.randint(0, 256, (8, 6, 4), dtype=torch.uint8)
    x = preprocess_int8_to_float32(t)
    assert x.shape == (1, 3, 8, 6) and x.dtype == torch.float32
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0


def test_draw_boxes_inplace_outline_only():
    t = torch.zeros((10, 10, 4), dtype=torch.uint8)
    draw_boxes(t, torch.tensor([[2.0, 2.0, 7.0, 7.0]]), thickness=1)
    assert int(t[2, 2:8, 0].min()) == 255 and int(t[7, 2:8, 0].min()) == 255
    assert int(t[4, 4, 0]) == 0, "interior untouched"


def test_pad_to_multiple_bottom_right_untouched_pixels():
    x = torch.rand(1, 3, 720, 1280)
    y = pad_to_multiple(x, 32)
    assert y.shape == (1, 3, 736, 1280)
    assert torch.equal(y[..., :720, :1280], x)
    assert float(y[..., 720:, :].abs().max()) == 0.0
    assert pad_to_multiple(y, 32) is y


def test_pth_rejected():
    with pytest.raises(ValueError, match="TorchScript"):
        load_detector("w.pth")


# -- report -----------------------------------------------------------------


def _r(mode, totals):
    return ModeResult(
        mode=mode,
        frames=len(totals),
        fps=30.0,
        drops=0,
        zero_copy=True,
        errors=[],
        stages={"total": totals},
        gpu_mem_peak_mb=1.0,
        extra={},
    )


def test_summarize_and_delta():
    zc = _r("zerocopy", [1000.0, 1100.0, 1200.0])
    cc = _r("cpucopy", [3000.0, 3100.0, 3200.0])
    s = summarize([zc, cc], {"gpu": "test"})
    assert s["runs"]["RGBA zerocopy"]["stages"]["total"]["p50_us"] == 1100.0
    assert s["delta"]["RGBA"]["total_p50_us_saved"] == 2000.0
    assert s["delta"]["RGBA"]["total_p50_pct_saved"] == 64.5
    line = delta_line([zc, cc])
    assert "2000" in line and "64.5" in line
    table = render_table(s)
    assert "RGBA zerocopy" in table and "RGBA cpucopy" in table and "total" in table


def test_delta_absent_without_both_modes():
    s = summarize([_r("zerocopy", [1.0])], {})
    assert "delta" not in s
    assert delta_line([_r("zerocopy", [1.0])]).startswith("no zerocopy")


def test_summarize_tolerates_empty_and_mismatched_stage_lists():
    r = _r("zerocopy", [1.0, 2.0, 3.0])
    r.stages["rust_extract"] = [5.0]  # shorter than python stages
    r.stages["empty"] = []
    s = summarize([r], {})
    assert s["runs"]["RGBA zerocopy"]["stages"]["rust_extract"]["n"] == 1
    assert "empty" not in s["runs"]["RGBA zerocopy"]["stages"]
    assert "zerocopy" in render_table(s)


def test_trim_drops_warmup_from_every_stage():
    out = _trim({"a": [1.0, 2.0, 3.0], "b": [9.0]}, 2)
    assert out == {"a": [3.0], "b": []}


def test_merge_ipc_stages_total_uses_min_length():
    prod = {"export_us": [1.0, 1.0, 1.0], "send_us": [2.0], "hold_us": [7.0, 7.0]}
    cons = {
        "recv_us": [10.0, 10.0, 10.0],
        "open_us": [20.0, 20.0],
        "to_torch_us": [30.0, 30.0, 30.0],
        "model_us": [40.0, 40.0, 40.0],
    }
    st = merge_ipc_stages(prod, cons)
    assert st["export"] == [1.0, 1.0, 1.0]
    assert st["recv"] == [10.0, 10.0, 10.0]
    assert st["total"] == [100.0, 100.0]  # min length 2, no crash


def test_merge_ipc_stages_missing_consumer_key():
    st = merge_ipc_stages({"export_us": [1.0]}, {"recv_us": [1.0]})
    assert st["total"] == []


@pytest.mark.parametrize("target", ["cuda", "nvmm"])
def test_parity_passes_for_matching_pairs(target):
    zc = zerocopy_pair(target, 1280, 720, "RGBA", "out/a")
    cc = cpucopy_pair(target, 1280, 720, "RGBA", "out/b")  # different location is fine
    assert_same_geometry(zc, cc)


def test_parity_raises_on_ctor_mismatch():
    zc = zerocopy_pair("cuda", 1280, 720, "RGBA", "out/x")
    with pytest.raises(ValueError, match="geometry"):
        assert_same_geometry(zc, cpucopy_pair("cuda", 640, 360, "RGBA", "out/x"))
    with pytest.raises(ValueError, match="geometry"):
        assert_same_geometry(zc, cpucopy_pair("cuda", 1280, 720, "RGBA", "out/x", fps=15))


def test_parity_raises_when_encoder_tail_differs():
    zc = zerocopy_pair("cuda", 1280, 720, "RGBA", "out/x")
    cc = cpucopy_pair("cuda", 1280, 720, "RGBA", "out/x")
    assert cc.src is not None
    bad = dataclasses.replace(cc, src=cc.src.replace("nvjpegenc", "jpegenc"))
    with pytest.raises(ValueError, match="encoder tail"):
        assert_same_geometry(zc, bad)


def test_parity_raises_when_string_width_differs():
    zc = zerocopy_pair("cuda", 1280, 720, "RGBA", "out/x")
    cc = cpucopy_pair("cuda", 1280, 720, "RGBA", "out/x")
    bad = dataclasses.replace(cc, sink=cc.sink.replace("width=1280", "width=640", 1))
    with pytest.raises(ValueError, match="geometry"):
        assert_same_geometry(zc, bad)
    assert cc.src is not None
    bad = dataclasses.replace(cc, src=cc.src.replace("framerate=30/1", "framerate=30/1 width=320"))
    with pytest.raises(ValueError, match="width"):
        assert_same_geometry(zc, bad)


def test_parse_consumer_json_ignores_noise():
    out = 'WARN banner\n{"not": "it"}\nmore noise\n{"consumer": {"frames": 3}}\n'
    assert parse_consumer_json(out) == {"frames": 3}
    with pytest.raises(ValueError, match="no JSON"):
        parse_consumer_json("nothing here\n")


def test_summarize_does_not_spread_raw_lists_from_extra():
    r = _r("ipc", [1.0, 2.0])
    r.extra = {"bytes_not_copied": 5, "half": True, "bogus": [1, 2, 3]}
    r.stages["rust_extract"] = [4.0, 5.0]
    m = summarize([r], {})["runs"]["RGBA ipc"]
    assert "bogus" not in m and m["bytes_not_copied"] == 5 and m["half"] is True
    assert m["stages"]["rust_extract"]["n"] == 2


def test_delta_line_mentions_fps_and_excluded_copies():
    line = delta_line([_r("zerocopy", [1.0]), _r("cpucopy", [3.0])])
    assert "fps zerocopy=30.0 cpucopy=30.0" in line and "cudadownload" in line


def _write_marker_jpgs(prefix: str, reds: list[int]) -> None:
    for i, red in enumerate(reds):
        img = np.full((64, 64, 3), (40, 120, 140), dtype=np.uint8)
        img[:16, :16] = (red, 0, 0)
        Image.fromarray(img).save(f"{prefix}_{i:05d}.jpg", quality=95)


def test_mark_frame_paints_block_only():
    t = torch.full((32, 32, 4), 7, dtype=torch.uint8)
    pyzcgpu_helpers.mark_frame(t, 3)
    assert t[0, 0].tolist() == [48, 0, 0, 7] and t[15, 15, 0] == 48
    assert t[16, 16].tolist() == [7, 7, 7, 7]


def test_verify_signature_accepts_rising_markers_and_rejects_constant(tmp_path):
    good = str(tmp_path / "good")
    _write_marker_jpgs(good, [pyzcgpu_helpers.MARK_STEP * i % 256 for i in range(1, 20)])
    assert pyzcgpu_helpers.verify_signature("cuda", good)["ok"]
    flat = str(tmp_path / "flat")
    _write_marker_jpgs(flat, [96] * 19)
    assert not pyzcgpu_helpers.verify_signature("cuda", flat)["ok"]


def test_runs_are_labelled_by_format_mode_and_view_and_delta_is_per_format():
    replace = dataclasses.replace
    zc = replace(_r("zerocopy", [1000.0]), fmt="NV12", memory_view="cuda")
    zc_cpu = replace(_r("zerocopy", [9000.0]), fmt="NV12", memory_view="cpu")
    cc = replace(_r("cpucopy", [3000.0]), fmt="NV12")
    other = _r("cpucopy", [5000.0])  # RGBA without a zerocopy run: no RGBA delta
    s = summarize([zc, zc_cpu, cc, other], {})
    assert set(s["runs"]) == {"NV12 zerocopy/cuda", "NV12 zerocopy/cpu", "NV12 cpucopy", "RGBA cpucopy"}
    assert set(s["delta"]) == {"NV12"}
    assert s["delta"]["NV12"]["total_p50_us_saved"] == 2000.0  # against the cuda view, not cpu
    table = render_table(s, stages=True)
    assert "NV12 zerocopy/cpu" in table and "NV12: zerocopy saves 2000" in table


def test_as_rgb_gives_three_channels_for_every_packed_format():
    t = torch.arange(2 * 2 * 4, dtype=torch.uint8).reshape(2, 2, 4)
    assert torch.equal(as_rgb(t, "RGBA"), t[..., :3])
    assert torch.equal(as_rgb(t, "BGRx"), t[..., [2, 1, 0]])
    g = torch.arange(4, dtype=torch.uint8).reshape(2, 2, 1)
    rgb = as_rgb(g, "GRAY8")
    assert rgb.shape == (2, 2, 3) and torch.equal(rgb[..., 2], g[..., 0])


def test_frame_bytes_per_format():
    assert frame_bytes("RGBA", 4, 2) == 32
    assert frame_bytes("GRAY8", 4, 2) == 8
    assert frame_bytes("NV12", 4, 2) == 12


def test_ipc_total_leaves_out_the_idle_wait_for_the_next_frame():
    cons = {
        "wait_us": [30000.0],
        "recv_us": [10.0],
        "open_us": [20.0],
        "to_torch_us": [5.0],
        "model_us": [100.0],
    }
    stages = merge_ipc_stages({}, cons)
    assert stages["wait"] == [30000.0]
    assert stages["total"] == [135.0]


def test_bench_ok_measures_fps_against_what_the_run_can_reach():
    cfg = BenchConfig("nvmm", 4, 2, frames=3, warmup=0, fps=30)
    slow = dataclasses.replace(_r("zerocopy", [60000.0, 60000.0, 60000.0]), fps=14.5)  # 16.7 fps ceiling
    assert bench_ok([slow], cfg)
    stalled = dataclasses.replace(_r("zerocopy", [6000.0, 6000.0, 6000.0]), fps=10.0)  # could do 30
    assert not bench_ok([stalled], cfg)
