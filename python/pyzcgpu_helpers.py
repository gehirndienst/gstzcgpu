# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import glob
import itertools
import json
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

import pyzcgpu
from pyzcgpu import Bridge, Frame, Inject, IpcProducer

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

_EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
WORKDIR = Path.home() / "gstzcgpu-runtime"
DEFAULT_MODEL = "torchvision:fasterrcnn_mobilenet_v3_large_320_fpn"

# /////////////////////////////////////////////////////////////////////////////////////////
# pipelines - identical source, geometry and encoder in every mode; only the
# frame hand-off differs
# /////////////////////////////////////////////////////////////////////////////////////////


@dataclass(frozen=True)
class PipelinePair:
    sink: str
    src: str
    w: int
    h: int
    fmt: str
    mode: str
    target: str = ""
    fps: int = 30


def default_size(target: str) -> tuple[int, int]:
    del target
    return (1280, 720)


def _source(w: int, h: int, fps: int, frames: int | None = None) -> str:
    buffers = f"num-buffers={frames} " if frames else ""
    return (
        f"videotestsrc {buffers}pattern=smpte ! "
        f"video/x-raw,width={w},height={h},format=I420,framerate={fps}/1 ! "
    )


def _to_gpu(target: str, w: int, h: int, fmt: str) -> str:
    if target == "cuda":
        return (
            f"cudaupload ! cudaconvert ! video/x-raw(memory:CUDAMemory),format={fmt},width={w},height={h} ! "
        )
    # bl-output=false: nvvidconv's NV12 default is block-linear, which the sink refuses ->
    # CPU window would show tiled
    return f"nvvidconv bl-output=false ! video/x-raw(memory:NVMM),format={fmt},width={w},height={h} ! "


def _encoder_tail(
    target: str,
    w: int,
    h: int,
    out_prefix: str,
    fmt: str = "RGBA",
    src_is_nvmm: bool = False,
) -> str:
    if target == "cuda":
        return (
            f"cudaconvert ! video/x-raw(memory:CUDAMemory),width={w},height={h},format=I420 ! "
            f"nvjpegenc ! multifilesink location={out_prefix}_%05d.jpg"
        )
    # the VIC cannot convert GRAY8 to NV12 (or RGBA), but it can to I420, which the encoder takes
    enc_fmt = "I420" if fmt == "GRAY8" else "NV12"
    if src_is_nvmm and fmt == "NV12":
        # the zcgpu source already emits NVMM NV12 at exactly w x h: through nvvidconv its
        # internal NvBufSurfaceCopy rejects pool surface ("buffer size mismatch") and the
        # encoder ends up with a constant frame - hand it to the encoder directly
        return (
            f"video/x-raw(memory:NVMM),width={w},height={h},format=NV12 ! "
            f"nvv4l2h264enc ! h264parse ! filesink location={out_prefix}.h264"
        )
    return (
        f"nvvidconv bl-output=false ! video/x-raw(memory:NVMM),width={w},height={h},format={enc_fmt} ! "
        f"nvv4l2h264enc ! h264parse ! filesink location={out_prefix}.h264"
    )


def zerocopy_pair(
    target: str,
    w: int,
    h: int,
    fmt: str,
    out_prefix: str,
    fps: int = 30,
    sink_fmt: str | None = None,
) -> PipelinePair:
    """Sink branch / source branch around the zcgpu elements

    ``sink_fmt="I420"`` feeds the sink a format it must reject
    (the CUDA sink refuses I420, the NVMM sink refuses RGBA)"""
    sink_el, src_el = pyzcgpu.get_elements(target)
    if sink_fmt == "I420" and target == "cuda":
        to_gpu = "cudaupload ! "
    else:
        to_gpu = _to_gpu(target, w, h, sink_fmt or fmt)
    sink = _source(w, h, fps) + to_gpu + f"{sink_el} name=zsink"
    src = f"{src_el} name=zsrc width={w} height={h} format={fmt} timeout=10000 ! " + _encoder_tail(
        target, w, h, out_prefix, fmt, src_is_nvmm=(target == "nvmm")
    )
    return PipelinePair(sink, src, w, h, fmt, "zerocopy", target, fps)


def cpucopy_pair(
    target: str,
    w: int,
    h: int,
    fmt: str,
    out_prefix: str,
    fps: int = 30,
) -> PipelinePair:
    """The conventional path: GPU -> system memory -> appsink / appsrc -> GPU"""
    down = "cudadownload ! " if target == "cuda" else "nvvidconv ! "
    up = "cudaupload ! " if target == "cuda" else "nvvidconv ! "
    sink = (
        _source(w, h, fps)
        + _to_gpu(target, w, h, fmt)
        + down
        + f"video/x-raw,format={fmt},width={w},height={h} ! "
        + "appsink name=zsink emit-signals=true sync=false max-buffers=8 drop=false"
    )
    src = (
        f"appsrc name=zsrc is-live=true format=time do-timestamp=true "
        f"caps=video/x-raw,format={fmt},width={w},height={h},framerate={fps}/1 ! "
        + up
        + _encoder_tail(target, w, h, out_prefix, fmt)
    )
    return PipelinePair(sink, src, w, h, fmt, "cpucopy", target, fps)


def ipc_sink(target: str, w: int, h: int, frames: int | None, fps: int = 30, fmt: str = "RGBA") -> str:
    """Producer-only pipeline for the IPC examples; ``frames=None`` is an endless live source"""
    return (
        _source(w, h, fps, frames)
        + _to_gpu(target, w, h, fmt)
        + f"{pyzcgpu.get_elements(target)[0]} name=zsink max-in-flight=8"
    )


def _encoder_input_tail(src: str) -> str | None:
    i = src.find("video/x-raw(memory:")
    return None if i < 0 else src[i:].split("location=", maxsplit=1)[0]


def assert_same_geometry(a: PipelinePair, b: PipelinePair) -> None:
    """A/B validity on the pipeline STRINGS: same source+upload prefix, same encoder tail,
    every width=/height=/format= value consistent. Raises ValueError"""
    if (a.w, a.h, a.fmt, a.target, a.fps) != (b.w, b.h, b.fmt, b.target, b.fps):
        raise ValueError(
            f"A/B geometry mismatch: {a.mode}={(a.w, a.h, a.fmt, a.target, a.fps)} "
            f"vs {b.mode}={(b.w, b.h, b.fmt, b.target, b.fps)}",
        )

    prefix = _source(a.w, a.h, a.fps) + _to_gpu(a.target, a.w, a.h, a.fmt)
    for p in (a, b):
        if not p.sink.startswith(prefix):
            raise ValueError(
                f"A/B geometry mismatch: {p.mode} sink does not start with the shared source prefix",
            )

    ta = _encoder_input_tail(a.src)
    tb = _encoder_input_tail(b.src)
    if ta is None or ta != tb:
        raise ValueError(f"A/B geometry mismatch: encoder tails differ ({ta!r} vs {tb!r})")

    fmts = []
    for p in (a, b):
        text = p.sink + " " + p.src
        for key, want in (("width", p.w), ("height", p.h)):
            bad = {v for v in re.findall(rf"\b{key}=(\d+)", text) if int(v) != want}
            if bad:
                raise ValueError(f"A/B geometry mismatch: {p.mode} has {key}={sorted(bad)}, expected {want}")
        fmts.append(set(re.findall(r"\bformat=(\w+)", text)) - {"time"})

    if fmts[0] != fmts[1] or a.fmt not in fmts[0]:
        raise ValueError(f"A/B geometry mismatch: format sets differ ({fmts[0]} vs {fmts[1]})")


# /////////////////////////////////////////////////////////////////////////////////////////
# detector
# /////////////////////////////////////////////////////////////////////////////////////////


class Detector(Protocol):
    name: str
    weights: str  # "pretrained" | "random" | "file"

    def __call__(self, frame_u8: torch.Tensor) -> torch.Tensor:
        """(h,w,4|3) uint8 -> (N,4) float xyxy pixel coords, on the model's device"""
        ...


def as_rgb(t: torch.Tensor, fmt: str) -> torch.Tensor:
    """A frame tensor in ``fmt`` -> (h, w, 3) RGB for a detector, on the same device

    RGBA: a view of the first three channels

    BGRx: the channels flipped (a copy, about the size of the frame)

    GRAY8: the one channel broadcast to three (a view)

    NV12 frames are RGB already (``to_torch()`` converts them)
    """
    if fmt == "BGRx":
        return t[..., :3].flip(-1)
    if fmt == "GRAY8":
        return t.expand(*t.shape[:2], 3)
    return t[..., :3]


def preprocess_int8_to_float32(t: torch.Tensor) -> torch.Tensor:
    """(h,w,4|3) uint8 -> (1,3,h,w) float32 in [0,1], same device"""
    return t[..., :3].permute(2, 0, 1).unsqueeze(0).float().div_(255.0)


def pad_to_multiple(x: torch.Tensor, m: int = 32) -> torch.Tensor:
    """Zero-pad the last two dims at the bottom/right up to a multiple of m (coordinates stay valid)"""
    h, w = int(x.shape[-2]), int(x.shape[-1])
    ph, pw = (-h) % m, (-w) % m
    return x if ph == 0 and pw == 0 else F.pad(x, (0, pw, 0, ph))


def draw_boxes(
    t: torch.Tensor,
    boxes: torch.Tensor,
    thickness: int = 2,
    color: tuple[int, int, int] = (255, 0, 0),
) -> None:
    """Draw (N,4) pixel-space boxes in-place without moving coordinates off the image device"""
    h, w = int(t.shape[0]), int(t.shape[1])
    if boxes.numel() == 0 or thickness <= 0:
        return

    coords = boxes.detach().to(device=t.device, dtype=torch.int64)
    x0 = coords[:, 0].clamp(0, w - 1)
    y0 = coords[:, 1].clamp(0, h - 1)
    x1 = coords[:, 2].clamp(0, w - 1)
    y1 = coords[:, 3].clamp(0, h - 1)
    valid = (x1 > x0) & (y1 > y0)
    color_tensor = torch.tensor(color[: int(t.shape[2])], dtype=t.dtype, device=t.device)
    channels = len(color_tensor)
    if channels == 0:
        return

    xs = x0[:, None] + torch.arange(w, device=t.device)[None, :]
    x_valid = valid[:, None] & (xs <= x1[:, None])
    ys = y0[:, None] + torch.arange(h, device=t.device)[None, :]
    y_valid = valid[:, None] & (ys <= y1[:, None])
    for offset in range(thickness):
        top = y0 + offset
        top_valid = x_valid & (top[:, None] <= y1[:, None])
        top_rows = top[:, None].expand_as(xs)
        t[top_rows[top_valid], xs[top_valid], :channels] = color_tensor

        bottom = y1 - offset
        bottom_valid = x_valid & (bottom[:, None] >= y0[:, None])
        bottom_rows = bottom[:, None].expand_as(xs)
        t[bottom_rows[bottom_valid], xs[bottom_valid], :channels] = color_tensor

        left = x0 + offset
        left_valid = y_valid & (left[:, None] <= x1[:, None])
        left_cols = left[:, None].expand_as(ys)
        t[ys[left_valid], left_cols[left_valid], :channels] = color_tensor

        right = x1 - offset
        right_valid = y_valid & (right[:, None] >= x0[:, None])
        right_cols = right[:, None].expand_as(ys)
        t[ys[right_valid], right_cols[right_valid], :channels] = color_tensor


class _TorchvisionDetector:
    def __init__(self, fn_name: str, device: str, half: bool = False) -> None:
        fn = getattr(torchvision.models.detection, fn_name)
        self.name = f"torchvision:{fn_name}"
        try:
            self.model = fn(weights="DEFAULT")
            self.weights = "pretrained"
        except Exception as e:  # offline host
            print(f"[pyzcgpu] pretrained weights unavailable ({e}); using random weights", file=sys.stderr)
            self.model = fn(weights=None, weights_backbone=None)
            self.weights = "random"
        self.model.eval().to(device)
        self.half = half and device == "cuda"
        if self.half:
            self.model.half()
        self.device = device

    def __call__(self, frame_u8: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            x = preprocess_int8_to_float32(frame_u8).to(self.device)
            if self.half:
                x = x.half()
            out = self.model([x[0]])[0]
            return out["boxes"][out["scores"] > 0.5].float()


class _UltralyticsDetector:
    def __init__(self, weights: str, device: str, half: bool) -> None:
        if YOLO is None:
            raise RuntimeError("ultralytics is not installed")
        self.model = YOLO(weights)
        self.name = f"ultralytics:{weights}"
        self.weights = "file" if Path(weights).exists() else "pretrained"
        self.device = device
        self.half = half and device == "cuda"

    def __call__(self, frame_u8: torch.Tensor) -> torch.Tensor:
        h, w = int(frame_u8.shape[0]), int(frame_u8.shape[1])
        x = pad_to_multiple(preprocess_int8_to_float32(frame_u8).to(self.device))
        res = self.model.predict(x, verbose=False, half=self.half, device=self.device)[0]
        boxes = res.boxes.xyxy.float().clone()
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
        return boxes


class _TorchScriptDetector:
    def __init__(self, path: str, device: str, half: bool) -> None:
        self.model = torch.jit.load(path, map_location=device).eval()
        self.name = path
        self.weights = "file"
        self.device = device
        self.half = half and device == "cuda"
        if self.half:
            self.model.half()

    def __call__(self, frame_u8: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            x = preprocess_int8_to_float32(frame_u8).to(self.device)
            if self.half:
                x = x.half()
            return self.model(x).float().reshape(-1, 4)


def load_detector(spec: str = DEFAULT_MODEL, device: str = "cuda", half: bool = False) -> Detector:
    """``torchvision:<fn>`` | ``ultralytics:<weights>`` | a TorchScript ``.pt``/``.ts`` file"""
    if spec.startswith("torchvision:"):
        return _TorchvisionDetector(spec.split(":", 1)[1], device, half)
    if spec.startswith("ultralytics:"):
        return _UltralyticsDetector(spec.split(":", 1)[1], device, half)
    if spec.endswith(".pth"):
        raise ValueError(
            f"{spec!r}: .pth is usually a state dict; a TorchScript module (.pt/.ts) is expected",
        )
    if spec.endswith((".pt", ".ts")):
        return _TorchScriptDetector(spec, device, half)
    raise ValueError(f"unknown model spec {spec!r}")


def warmup(det: Detector, w: int, h: int) -> None:
    det(torch.zeros((h, w, 4), dtype=torch.uint8, device="cuda"))
    torch.cuda.synchronize()


# /////////////////////////////////////////////////////////////////////////////////////////
# IPC drivers (producer process + freshly exec'd consumer process)
# /////////////////////////////////////////////////////////////////////////////////////////


@dataclass
class IpcRun:
    stats: pyzcgpu.BridgeStats
    producer: dict
    consumer_stdout: str
    consumer_rc: int | None
    errors: list[str]


def run_ipc(
    target: str,
    w: int,
    h: int,
    frames: int | None = None,
    fps: int = 30,
    *,
    consumer_args: list[str] | None = None,
    capture: bool = False,
    socket_path: str | None = None,
    checksum: bool = False,
    fmt: str = "RGBA",
) -> IpcRun:
    """Run the producer here and, if ``consumer_args`` is not None, consumer as a subprocess

    Never a fork: a forked CUDA consumer cannot re-init the driver

    ``frames=None`` runs until Ctrl-C; closing the producer then ends the consumer's loop cleanly"""
    path = socket_path or f"/tmp/zcgpu-ipc-{os.getpid()}.sock"  # noqa: S108

    bridge = Bridge(ipc_sink(target, w, h, frames, fps, fmt), None, target=target, stage_messages=True)

    prod = IpcProducer(bridge.sink, path, checksum=checksum)
    prod.attach(bridge)
    child = None
    if consumer_args is not None:
        cmd = [sys.executable, "-u", str(_EXAMPLES_DIR / "ipc_consumer.py"), "--target", target]
        cmd += ["--frames", str(frames or 0), "--socket-path", path, *consumer_args]
        child = subprocess.Popen(cmd, stdout=subprocess.PIPE if capture else None, text=True)

    if frames is not None:
        pyzcgpu.GLib.timeout_add(200, lambda: (not prod.done(frames)) or bridge.stop())

    try:
        stats = bridge.run(timeout=120)
    except BaseException:
        if child:
            child.kill()
            child.wait()
        raise
    finally:
        prod.close()

    errors = [*stats.errors, *prod.stats["errors"]]
    out, rc = "", None
    if child:
        try:
            out, _ = child.communicate(timeout=120)
            rc = child.returncode
        except subprocess.TimeoutExpired as e:
            child.kill()
            child.communicate()
            errors.append(f"consumer: {type(e).__name__}: {e}")
        if rc not in (0, None):
            errors.append(f"consumer exit code {rc}")
    return IpcRun(stats, prod.stats, out or "", rc, errors)


def recv_ipc(cons: pyzcgpu.IpcConsumer, frames: int | None = None, detector: Detector | None = None) -> dict:
    """The consumer loop: map, wrap, (detect), release+ack, with per-stage
    timing. ``frames=None`` consumes until the producer stops"""
    stages: dict[str, list[float]] = {
        "wait_us": [],  # idle until the frame arrives: not part of `total`
        "recv_us": [],
        "open_us": [],
        "to_torch_us": [],
        "model_us": [],
    }

    rep: dict = {
        "frames": 0,
        "zero_copy": True,
        "nontrivial": True,
        "checksum_checked": 0,  # frames whose raw plane sums were compared with the producer's
        "errors": [],
        "stages": stages,
    }

    received = 0
    try:
        while frames is None or received < frames:
            try:
                frame = cons.recv()
            except EOFError:  # the producer stopped and closed the connection
                break

            received += 1
            try:
                t0 = time.perf_counter()
                t = frame.to_torch()
                t1 = time.perf_counter()
                if frame.meta.format != "NV12":  # NV12 -> RGB is a new tensor by definition
                    rep["zero_copy"] &= t.data_ptr() == frame.ptr

                rep["nontrivial"] &= int(t.max()) > 8
                same = frame.checksum_matches()  # None unless the producer ran with checksum=True
                if same is not None:
                    rep["checksum_checked"] += 1
                    if not same:
                        rep["errors"].append(
                            f"frame {frame.frame_id}: pixels differ: producer sums "
                            f"{frame.meta.extra['checksum']}, consumer sums {list(frame.checksum())}",
                        )

                if detector is not None:
                    detector(as_rgb(t, frame.meta.format))

                t2 = time.perf_counter()
                for key, us in zip(
                    stages,
                    (frame.wait_us, frame.recv_us, frame.open_us, (t1 - t0) * 1e6, (t2 - t1) * 1e6),
                    strict=True,
                ):
                    stages[key].append(us)
                rep["frames"] += 1
            except Exception as e:
                rep["errors"].append(f"frame {frame.frame_id}: {type(e).__name__}: {e}")
            finally:
                try:
                    frame.release()  # closes the mapping, THEN acks the producer
                except OSError as e:
                    rep["errors"].append(f"ack {frame.frame_id}: {type(e).__name__}: {e}")
    except KeyboardInterrupt:  # the frame in hand was released by its finally
        pass

    enough = rep["frames"] > 0 if frames is None else rep["frames"] == frames
    rep["ok"] = enough and rep["zero_copy"] and rep["nontrivial"] and not rep["errors"]
    return rep


def parse_consumer_json(out: str) -> dict:
    lines = [ln for ln in out.splitlines() if ln.lstrip().startswith("{")]
    if not lines:
        raise ValueError("no JSON line in consumer stdout")
    return json.loads(lines[-1])["consumer"]


def merge_ipc_stages(prod: dict, cons: dict) -> dict[str, list[float]]:
    stages: dict[str, list[float]] = {
        "export": list(prod.get("export_us", [])),
        "send": list(prod.get("send_us", [])),
        "hold": list(prod.get("hold_us", [])),
        **{k.removesuffix("_us"): list(v) for k, v in cons.items()},
    }
    parts = [stages.get(k, []) for k in ("recv", "open", "to_torch", "model")]
    stages["total"] = [sum(vals) for vals in zip(*parts, strict=False)]
    return stages


# /////////////////////////////////////////////////////////////////////////////////////////
# bench: every (format, mode, memory view) run with the same stage names,
# so the report lines them up
# /////////////////////////////////////////////////////////////////////////////////////////


@dataclass
class BenchConfig:
    target: str
    width: int
    height: int
    frames: int
    warmup: int
    fps: int = 30
    half: bool = False
    model: str = DEFAULT_MODEL
    fmt: str = "RGBA"
    memory_view: str | None = None  # nvmm zerocopy mode; None keeps the elements' default


@dataclass
class ModeResult:
    mode: str
    frames: int
    fps: float
    drops: int
    zero_copy: bool | None
    errors: list[str]
    stages: dict[str, list[float]]
    gpu_mem_peak_mb: float
    extra: dict = field(default_factory=dict)
    fmt: str = "RGBA"
    memory_view: str | None = None  # set for nvmm zerocopy runs

    @property
    def label(self) -> str:
        return f"{self.fmt} {self.mode}{f'/{self.memory_view}' if self.memory_view else ''}"


def _trim(stages: dict[str, list[float]], warmup: int) -> dict[str, list[float]]:
    return {k: v[warmup:] for k, v in stages.items()}


def _checked_pair(mode: str, cfg: BenchConfig, out_prefix: str) -> PipelinePair:
    args = (cfg.target, cfg.width, cfg.height, cfg.fmt, out_prefix, cfg.fps)
    zc, cc = zerocopy_pair(*args), cpucopy_pair(*args)
    assert_same_geometry(zc, cc)
    return zc if mode == "zerocopy" else cc


def _gpu_peak_mb() -> float:
    return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0


def frame_bytes(fmt: str, w: int, h: int) -> int:
    """Bytes of one tightly packed frame in system memory"""
    return w * h * 3 // 2 if fmt == "NV12" else w * h * pyzcgpu.PACKED_CHANNELS[fmt]


def _run_zerocopy(cfg: BenchConfig, det: Detector, out_prefix: str) -> ModeResult:
    torch.cuda.reset_peak_memory_stats()
    pair = _checked_pair("zerocopy", cfg, out_prefix)
    bridge = Bridge(pair.sink, pair.src, target=cfg.target, stage_messages=True)
    if cfg.memory_view:
        bridge.sink.memory_view = cfg.memory_view
        if bridge.source is not None:
            bridge.source.memory_view = cfg.memory_view

    st = bridge.stats

    @bridge.on_frame
    def step(frame: Frame, inject: Inject) -> None:
        t0 = time.perf_counter()
        t = frame.to_torch(strict=True)  # packed: a view; NV12: RGB built on the planes' device
        x = t.to("cuda") if frame.host_memory else t  # NVMM cpu view: the CPU window -> one H2D
        t1 = time.perf_counter()
        boxes = det(as_rgb(x, cfg.fmt))
        if x.is_cuda:
            torch.cuda.synchronize()  # honest model timing
        t2 = time.perf_counter()
        draw_boxes(t, boxes)
        t3 = time.perf_counter()
        inject(t)  # Source.inject syncs CUDA itself (NV12: converts the RGB back on the GPU)
        t4 = time.perf_counter()
        for name, a, b in (("acquire", t0, t1), ("model", t1, t2), ("post", t2, t3), ("emit", t3, t4)):
            st.add(name, (b - a) * 1e6)

    s = bridge.run(frames=cfg.frames + cfg.warmup, timeout=60.0)
    view = bridge.sink.memory_view if cfg.target == "nvmm" else None
    extra = {"host_memory_window": view == "cpu", "half": cfg.half}

    # NV12 is converted to RGB on the GPU: the tensor is new by design, aliasing does not apply
    zero_copy = None if cfg.fmt == "NV12" else s.zero_copy
    return ModeResult(
        "zerocopy",
        max(0, s.frames - cfg.warmup),
        s.fps,
        s.drops,
        zero_copy,
        s.errors,
        _trim(s.stages, cfg.warmup),
        _gpu_peak_mb(),
        extra,
        cfg.fmt,
        view,
    )


def _run_cpucopy(cfg: BenchConfig, det: Detector, out_prefix: str) -> ModeResult:
    torch.cuda.reset_peak_memory_stats()
    pair = _checked_pair("cpucopy", cfg, out_prefix)
    bridge = Bridge(pair.sink, pair.src, target=cfg.target, raw_sink=True)
    st = bridge.stats
    appsrc = bridge.src_pipe.get_by_name("zsrc")
    w, h, fps, fmt = cfg.width, cfg.height, cfg.fps, cfg.fmt
    nbytes = frame_bytes(fmt, w, h)
    shape = (h * 3 // 2, w) if fmt == "NV12" else (h, w, pyzcgpu.PACKED_CHANNELS[fmt])
    pts = [0]

    def on_sample(sink) -> int:
        try:
            t_a = time.perf_counter()  # callback entry: same span as Bridge total
            sample = sink.emit("pull-sample")
            if sample is None:
                return pyzcgpu.Gst.FlowReturn.OK
            buf = sample.get_buffer()
            ok, info = buf.map(pyzcgpu.Gst.MapFlags.READ)
            if not ok:
                raise RuntimeError("buffer map failed")
            try:
                if len(info.data) < nbytes:
                    raise RuntimeError(f"buffer too small: {len(info.data)} < {nbytes}")
                arr = np.frombuffer(info.data, dtype=np.uint8)[:nbytes].reshape(shape).copy()
            finally:
                buf.unmap(info)

            x = torch.from_numpy(arr).to("cuda")  # the H2D copy zerocopy avoids
            img = pyzcgpu.nv12_to_rgb(x[:h], x[h:]) if fmt == "NV12" else x

            t_b = time.perf_counter()
            boxes = det(as_rgb(img, fmt))
            torch.cuda.synchronize()

            t_c = time.perf_counter()
            draw_boxes(img, boxes)
            back = pyzcgpu.rgb_to_nv12(img) if fmt == "NV12" else img
            out = back.cpu().numpy().tobytes()  # the D2H copy zerocopy avoids

            t_d = time.perf_counter()
            gbuf = pyzcgpu.Gst.Buffer.new_wrapped(out)
            gbuf.pts = pts[0]
            gbuf.duration = pyzcgpu.Gst.SECOND // fps
            pts[0] += gbuf.duration
            appsrc.emit("push-buffer", gbuf)
            t_e = time.perf_counter()
            for name, a, b in (
                ("acquire", t_a, t_b),
                ("model", t_b, t_c),
                ("post", t_c, t_d),
                ("emit", t_d, t_e),
            ):
                st.add(name, (b - a) * 1e6)
            st.add("release", 0.0)
            st.add("total", (t_e - t_a) * 1e6)
            st.frames += 1
        except Exception as e:
            st.errors.append(f"cpucopy frame: {type(e).__name__}: {e}")
        return pyzcgpu.Gst.FlowReturn.OK

    bridge.sink_element.connect("new-sample", on_sample)
    s = bridge.run(frames=cfg.frames + cfg.warmup, timeout=60.0)
    extra = {"bytes_copied_per_frame": 2 * nbytes, "half": cfg.half}
    return ModeResult(
        "cpucopy",
        max(0, s.frames - cfg.warmup),
        s.fps,
        s.drops,
        None,
        s.errors,
        _trim(s.stages, cfg.warmup),
        _gpu_peak_mb(),
        extra,
        fmt,
    )


def _run_ipc_mode(cfg: BenchConfig) -> ModeResult:
    run = run_ipc(
        cfg.target,
        cfg.width,
        cfg.height,
        cfg.frames + cfg.warmup,
        cfg.fps,
        consumer_args=["--detect", cfg.model, "--raw-stages", *(["--half"] if cfg.half else [])],
        capture=True,
        fmt=cfg.fmt,
    )
    errors = list(run.errors)
    extra: dict = {"half": cfg.half}

    try:
        cons = parse_consumer_json(run.consumer_stdout)
    except (ValueError, KeyError) as e:
        errors.append(f"consumer: {type(e).__name__}: {e}")
        return ModeResult("ipc", 0, run.stats.fps, run.stats.drops, None, errors, {}, 0.0, extra, cfg.fmt)

    errors += cons["errors"]
    stages = merge_ipc_stages(run.producer, cons["stages"])
    stages["rust_extract"] = list(run.stats.stages.get("rust_extract", []))
    extra["bytes_not_copied"] = frame_bytes(cfg.fmt, cfg.width, cfg.height) * cfg.frames
    return ModeResult(
        "ipc",
        max(0, cons["frames"] - cfg.warmup),
        run.stats.fps,
        run.stats.drops,
        None if cfg.fmt == "NV12" else cons["zero_copy"],
        errors,
        _trim(stages, cfg.warmup),
        0.0,
        extra,
        cfg.fmt,
    )


def run_mode(mode: str, cfg: BenchConfig, det: Detector, out_prefix: str) -> ModeResult:
    """One bench run"""
    try:
        if mode == "zerocopy":
            return _run_zerocopy(cfg, det, out_prefix)
        if mode == "cpucopy":
            return _run_cpucopy(cfg, det, out_prefix)
        return _run_ipc_mode(cfg)
    except Exception as e:
        return ModeResult(
            mode,
            0,
            0.0,
            0,
            None,
            [f"{type(e).__name__}: {e}"],
            {},
            0.0,
            {"half": cfg.half},
            cfg.fmt,
            cfg.memory_view if mode == "zerocopy" else None,
        )


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def host_info(target: str) -> dict:
    info: dict = {
        "target": target,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "gstreamer": pyzcgpu.init_gst().version_string(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def summarize(results: list[ModeResult], host: dict) -> dict:
    """``{"host", "runs": {label: ...}, "delta": {format: ...}}``. The delta compares, per format,
    the zero-copy run in the default view (cuda) with the cpucopy run"""
    runs: dict = {}
    for r in results:
        runs[r.label] = {
            "format": r.fmt,
            "mode": r.mode,
            "memory_view": r.memory_view,
            "frames": r.frames,
            "fps": round(r.fps, 2),
            "frames_dropped": r.drops,
            "zero_copy": r.zero_copy,
            "errors": r.errors[:10],
            "gpu_mem_peak_mb": round(r.gpu_mem_peak_mb, 1),
            "stages": {k: pyzcgpu.percentiles(v) for k, v in r.stages.items() if v},
            **{k: v for k, v in r.extra.items() if not isinstance(v, list | dict)},
        }

    out: dict = {"host": host, "runs": runs}
    delta: dict = {}
    for fmt in dict.fromkeys(r.fmt for r in results):
        zc = next(
            (m for m in runs.values()
             if m["format"] == fmt and m["mode"] == "zerocopy" and m["memory_view"] in (None, "cuda")),
            None,
        )  # fmt: skip
        cc = next((m for m in runs.values() if m["format"] == fmt and m["mode"] == "cpucopy"), None)
        zt = zc and zc["stages"].get("total", {}).get("p50_us")
        ct = cc and cc["stages"].get("total", {}).get("p50_us")
        if zc and cc and zt is not None and ct:
            delta[fmt] = {
                "total_p50_us_saved": round(ct - zt, 1),
                "total_p50_pct_saved": round(100.0 * (ct - zt) / ct, 1),
                "zerocopy_fps": zc["fps"],
                "cpucopy_fps": cc["fps"],
            }

    if delta:
        out["delta"] = delta
    return out


def _delta_text(fmt: str, d: dict) -> str:
    return (
        f"{fmt}: zerocopy saves {d['total_p50_us_saved']:.0f} µs p50 per frame "
        f"({d['total_p50_pct_saved']:.1f} %) vs cpucopy on stage total "
        f"(excludes cudadownload/cudaupload copies done in streaming threads, so the saving is "
        f"conservative; fps zerocopy={d['zerocopy_fps']} cpucopy={d['cpucopy_fps']})"
    )


def delta_line(results: list[ModeResult]) -> str:
    s = summarize(results, {})
    if "delta" not in s:
        return "no zerocopy/cpucopy pair to compare"
    return "\n".join(_delta_text(f, d) for f, d in s["delta"].items())


#: the stages the matrix shows (p50 µs); `--stages` prints every stage
MATRIX_STAGES = ("acquire", "model", "emit", "total")


def render_table(summary: dict, stages: bool = False) -> str:
    """One row per run: fps, p50 of the main stages, total p99

    With ``stages=True`` also every stage's p50/p99 per run
    """
    head = f"{'run':<22} {'fps':>6} " + " ".join(
        f"{s + ' p50':>12}" for s in ("acquire", "model", "emit", "total")
    )
    lines = [head + f" {'total p99':>12} {'zero_copy':>9}"]
    for label, m in summary["runs"].items():
        st = m["stages"]
        cells = " ".join(
            f"{st[s]['p50_us']:>12.1f}" if s in st else f"{'-':>12}"
            for s in ("acquire", "model", "emit", "total")
        )
        p99 = f"{st['total']['p99_us']:>12.1f}" if "total" in st else f"{'-':>12}"
        err = f"  ERRORS: {m['errors'][0]}" if m["errors"] else ""
        lines.append(f"{label:<22} {m['fps']:>6} {cells} {p99} {m['zero_copy']!s:>9}{err}")
    if stages:
        lines.append("")
        lines.append(f"{'run':<22} {'stage':<16} {'p50 µs':>10} {'p99 µs':>10} {'n':>6}")
        for label, m in summary["runs"].items():
            lines += [
                f"{label:<22} {stage:<16} {s['p50_us']:>10.1f} {s['p99_us']:>10.1f} {s['n']:>6}"
                for stage, s in m["stages"].items()
            ]
    for fmt, d in summary.get("delta", {}).items():
        lines.append(_delta_text(fmt, d))
    return "\n".join(lines)


def _reachable_fps(r: ModeResult, source_fps: int) -> float:
    totals = sorted(r.stages.get("total", []))
    if not totals:
        return float(source_fps)
    return min(float(source_fps), 1e6 / totals[len(totals) // 2])


def bench_ok(results: list[ModeResult], cfg: BenchConfig) -> bool:
    """Every run delivered 90% of its frames without errors, no tensor that should alias its buffer
    did not, and every non-IPC run kept at least half the rate it can reach (a stall check)"""
    return (
        all(r.frames >= cfg.frames * 0.9 and not r.errors for r in results)
        and all(r.zero_copy is not False for r in results)
        and all(r.fps >= 0.5 * _reachable_fps(r, cfg.fps) for r in results if r.mode != "ipc")
    )


def clean_outputs(prefix: str) -> None:
    for f in glob.glob(prefix + "*"):  # noqa: PTH207
        with contextlib.suppress(OSError):
            Path(f).unlink()


# /////////////////////////////////////////////////////////////////////////////////////////
# e2e acceptance helpers
# /////////////////////////////////////////////////////////////////////////////////////////


MARK_BLOCK = 16  # one JPEG MCU, so chroma subsampling leaves the block colour intact
MARK_STEP = 16  # marker red level grows by this per frame (wraps every 16 frames)


def mark_frame(t: torch.Tensor, frame_id: int) -> None:
    """In place on the zero-copy tensor: paint a ``MARK_BLOCK`` square in the top-left corner with
    red = ``frame_id * MARK_STEP % 256`` (green and blue 0). The marker survives the GPU round trip
    and JPEG, and ``verify_signature`` reads it back from the output frames"""
    block = t[:MARK_BLOCK, :MARK_BLOCK]
    block[..., 0] = frame_id * MARK_STEP % 256
    block[..., 1:3] = 0


def release_slowly(bridge: Bridge, pending: list[int], period_ms: int) -> int:
    """Slow consumer for the drop-policy test. ``frame-ready`` runs on the STREAMING thread, so a
    synchronous callback can never overflow the sink's queue; instead the callback only records
    the id and this main-loop timer releases one id every ``period_ms`` (a second Python thread
    calling into GStreamer deadlocks). Returns the GLib source id"""

    def tick() -> bool:
        if pending:
            bridge.sink.release(pending.pop(0))
        return True

    return pyzcgpu.GLib.timeout_add(period_ms, tick)


def _h264_luma_stds(path: str, n_frames: int = 5) -> list[float] | None:
    """Luma std of the first decodable frames; None when no h264 decoder plugin is available"""
    gst = pyzcgpu.init_gst()
    if gst.ElementFactory.find("nvv4l2decoder"):
        dec = "nvv4l2decoder ! nvvidconv"  # the VIC decoder outputs NVMM; get it to CPU first
    elif gst.ElementFactory.find("avdec_h264"):
        dec = "avdec_h264"
    else:
        return None
    try:
        pipe = gst.parse_launch(
            f"filesrc location={path} ! h264parse ! {dec} ! "
            f"video/x-raw,format=I420 ! appsink name=s max-buffers=8 drop=true sync=false"
        )
        sink = pipe.get_by_name("s")
    except Exception:
        return None
    stds: list[float] = []
    try:
        pipe.set_state(gst.State.PLAYING)
        while len(stds) < n_frames:
            sample = sink.emit("pull-sample")
            if sample is None:
                break
            buf = sample.get_buffer()
            res = buf.map(gst.MapFlags.READ)
            mapinfo = res[1] if isinstance(res, tuple) else res
            try:
                caps = sample.get_caps().get_structure(0)
                n = int(caps.get_value("width")) * int(caps.get_value("height"))
                y = np.frombuffer(bytes(mapinfo.data[:n]), dtype=np.uint8).astype(np.float32)
                stds.append(float(y.std()))
            finally:
                buf.unmap(mapinfo)
    except Exception:  # noqa: S110 - a decoder hiccup just yields fewer stds (or None)
        pass
    finally:
        pipe.set_state(gst.State.NULL)
    return stds or None


def verify_signature(target: str, out_prefix: str) -> dict:
    """Check the frame-specific colour signature in the output files"""
    if target == "nvmm":
        p = Path(out_prefix + ".h264")
        if not p.exists():
            return {"ok": False, "detail": "no h264 produced"}
        stds = _h264_luma_stds(str(p))
        if not stds:
            return {"ok": False, "detail": "h264 produced but no h264 decoder plugin to check it"}
        med = float(np.median(stds))
        if med <= 5.0:
            return {
                "ok": False,
                "detail": f"h264 near-constant: median luma std {med:.2f} over {len(stds)} frames",
            }
        return {
            "ok": True,
            "detail": f"h264 decodes non-constant (median luma std {med:.1f} over {len(stds)} frames)",
        }

    jpgs = sorted(glob.glob(out_prefix + "_*.jpg"))  # noqa: PTH207
    if len(jpgs) < 4:
        return {"ok": False, "detail": f"only {len(jpgs)} output frames"}

    # Read the marker (``mark_frame``) from the centre of its block in the first 16 frames. Frame
    # i+1 must show the marker of a later frame. A constant or stale picture fails this
    c0, c1 = MARK_BLOCK // 4, 3 * MARK_BLOCK // 4
    marks = [
        float(np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)[c0:c1, c0:c1, 0].mean())
        for p in jpgs[:16]
    ]
    steps = [(b - a) % 256 for a, b in itertools.pairwise(marks)]
    tol = MARK_STEP / 2 - 2
    bad = [
        s
        for s in steps
        if min(s % MARK_STEP, MARK_STEP - s % MARK_STEP) > tol or round(s / MARK_STEP) % 16 == 0
    ]
    return {
        "ok": not bad and len(steps) >= 3,
        "detail": (
            f"marker red {[round(m) for m in marks[:6]]}... "
            f"steps {[round(s) for s in steps[:6]]} (expect multiples of {MARK_STEP})"
        ),
        "marks": [round(m, 1) for m in marks],
    }


def e2e_summary(
    stats: pyzcgpu.BridgeStats | None,
    *,
    target: str,
    fmt: str,
    size: tuple[int, int],
    fps: int,
    out_prefix: str,
    expect_reject: bool = False,
    drop_test: bool = False,
    reject_error: str | None = None,
) -> dict:
    base = {"target": target, "format": fmt, "width": size[0], "height": size[1]}
    if stats is None:
        rejected = bool(expect_reject and reject_error)
        return {**base, "frames": 0, "errors": [f"pipeline: {reject_error}"],
                "reject": {"expected": True, "rejected": rejected}, "ok": rejected}  # fmt: skip

    total = sorted(stats.stages.get("total", []))
    errors = stats.errors
    zero_copy = stats.zero_copy and not any("zero-copy" in e for e in errors)
    fps_ok = stats.fps >= 0.5 * fps
    sig = verify_signature(target, out_prefix)
    extra: dict = {}
    if expect_reject:  # an unsupported format must give a clean error and ZERO frames
        rejected = stats.frames == 0 and len(errors) >= 1
        extra["reject"] = {"expected": True, "rejected": rejected, "errors": errors[:3]}
        ok = rejected
    elif drop_test:  # slow consumer + drop policy must drop frames WITHOUT stalling the pipeline
        extra["drop_test"] = {"drops": stats.drops, "no_stall": stats.frames > 0}
        ok = stats.drops > 0 and stats.frames > 0 and not errors
    else:
        ok = zero_copy and fps_ok and sig["ok"] and not errors

    return {
        **base,
        "frames": stats.frames,
        "fps": round(stats.fps, 2),
        "fps_ok": fps_ok,
        "p50_us": round(total[len(total) // 2], 1) if total else 0.0,
        "p99_us": round(total[int(0.99 * (len(total) - 1))], 1) if total else 0.0,
        "stages": stats.summary()["stages"],
        "frames_dropped": stats.drops,
        "zero_copy": zero_copy,
        "signature": sig,
        "errors": errors[:10],
        **extra,
        "ok": ok,
    }


# /////////////////////////////////////////////////////////////////////////////////////////
# Jetson decode
# /////////////////////////////////////////////////////////////////////////////////////////


def ensure_clip(path: str, w: int = 1280, h: int = 720) -> None:
    """Create the 300-frame h264 test clip (VPU-encoded) if it does not exist"""
    clip = Path(path)
    if clip.exists() and clip.stat().st_size >= 1000:
        return

    enc = pyzcgpu.init_gst().parse_launch(
        "videotestsrc num-buffers=300 pattern=smpte ! "
        f"video/x-raw,format=I420,width={w},height={h},framerate=30/1 ! "
        f"nvvidconv bl-output=false ! video/x-raw(memory:NVMM),format=NV12,width={w},height={h} ! "
        f"nvv4l2h264enc bitrate=4000000 ! filesink location={path}",
    )
    loop = pyzcgpu.GLib.MainLoop()
    done = {"ok": False}
    bus = enc.get_bus()
    bus.add_signal_watch()

    def on_msg(_bus, msg) -> None:
        if msg.type == pyzcgpu.Gst.MessageType.EOS:
            done["ok"] = True
            loop.quit()
        elif msg.type == pyzcgpu.Gst.MessageType.ERROR:
            loop.quit()

    bus.connect("message", on_msg)
    pyzcgpu.GLib.timeout_add_seconds(60, loop.quit)
    enc.set_state(pyzcgpu.Gst.State.PLAYING)
    loop.run()
    enc.set_state(pyzcgpu.Gst.State.NULL)
    bus.remove_signal_watch()
    if not done["ok"]:
        raise RuntimeError(f"failed to encode test clip {path}")
