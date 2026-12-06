# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""pyzcgpu - the Python side of the gstzcgpu zero-copy GStreamer <-> GPU bridge

One file, everything needed to integrate the `zcgpu*sink` / `zcgpu*src`
GStreamer elements into a Python/torch program::

    import pyzcgpu

    bridge = pyzcgpu.Bridge(sink_pipeline, src_pipeline, target=pyzcgpu.detect_target())

    @bridge.on_frame
    def step(frame: Frame, inject: Inject):
        t = frame.to_torch()      # zero-copy tensor over the GStreamer GPU buffer
        t[..., 0] = 255           # edit ip
        inject(t)                 # hand the same memory to the source element

    bridge.run(frames=300)

Contents
  * bootstrap   `init_gst()`, `detect_target()`, `init_cuda()`, ...
  * frames      `Frame` (`to_torch()`, `__cuda_array_interface__`, `planes()`, `__dlpack__()`, ...)
  * elements    `Sink`, `Source` (wrappers over the PyGObject elements)
  * pipelines   `Bridge` (two pipelines, one callback, one main loop)
  * IPC         `IpcProducer` / `IpcConsumer` (cross-process zero copy)

Targets:
- `cuda` (CUDA device memory)
- `nvmm` (Jetson)

On `nvmm` a frame (RGBA, BGRx, GRAY8, NV12) is a CUDA device pointer by default
(EGL interop, `memory_view="cuda"`; NV12 needs a pitch-linear surface, `nvvidconv bl-output=false`);
with `memory_view="cpu"` it is the NvBufSurface CPU-mapped window and `to_torch()` is a CPU tensor

See README.md and CUDA/NVMM models: docs/cuda-pointer-model.md, docs/nvmm-pointer-model.md
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import queue
import select
import signal
import socket
import statistics
import struct
import threading
import time
import types
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol

import gi
import numpy as np
import torch
import torch.nn.functional as F

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

# the packed (single-plane) formats and their bytes per pixel; NV12 is the only planar one
PACKED_CHANNELS = {"RGBA": 4, "BGRx": 4, "GRAY8": 1}
FORMATS = (*PACKED_CHANNELS, "NV12")

# ///////////////////////////////////////////////////////////////////////////////////////// PRIVATE
# GST_CLOCK_TIME_NONE as the signals carry it
_CLOCK_TIME_NONE = 2**64 - 1

# element factory names per target: (sink, source); read it with get_elements
_ELEMENTS: dict[str, tuple[str, str]] = {
    "cuda": ("zcgpucudasink", "zcgpucudasrc"),
    "nvmm": ("zcgpunvmmsink", "zcgpunvmmsrc"),
}


# A frame message is _MAGIC + 4-byte meta length + meta JSON + handle padded to
_MAGIC = b"ZCGP"
_HANDLE_LEN_NVMM = 520  # NvBufSurfaceMapParams
_HANDLE_LEN_CUDA = 64  # cudaIpcMemHandle

# IPC bridge message kinds and lengths
_ACK_MAGIC = b"ACK"  # "done with this frame: release it"
_FDS_MAGIC = b"FDS"  # "I have duplicated the dmabuf fd: revoke the ptrace grant"
_MSG_LEN = len(_ACK_MAGIC) + 8
# how long the producer keeps its ptrace grant waiting for the consumer's FDS
_FDS_WAIT_S = 10.0

# The default EGL frame type is pitch-linear
_CU_EGL_FRAME_TYPE_PITCH = 1

# The kernel's prctl(PR_SET_PTRACER, pid) is a sec measure: the producer grants the consumer
_PR_SET_PTRACER = 0x59616D61
# same number on x86_64 and aarch64
_SYS_PIDFD_GETFD = 438
# //////////////////////////////////////////////////////////////////////////////////////// /PRIVATE


# /////////////////////////////////////////////////////////////////////////////////////////////////
# bootstrap
# /////////////////////////////////////////////////////////////////////////////////////////////////


def init_gst() -> Any:
    """init gst and return the Gst module"""
    if Gst.is_initialized():
        return Gst
    plugin_dir = Path(os.environ.get("ZCGPU_PLUGIN_PATH") or "~/gstzcgpu/target/release").expanduser()
    if plugin_dir.is_dir():
        cur = os.environ.get("GST_PLUGIN_PATH", "")
        if str(plugin_dir) not in cur.split(":"):
            os.environ["GST_PLUGIN_PATH"] = f"{plugin_dir}:{cur}" if cur else str(plugin_dir)
    try:
        Gst.init(None)
    except TypeError:  # newer PyGObject wants an argv list
        Gst.init([])
    return Gst


def detect_target() -> Literal["cuda", "nvmm"]:
    """Which GPU backend this host has: decides element names and the IPC path"""
    if Path("/usr/src/jetson_multimedia_api/include/nvbufsurface.h").exists():
        return "nvmm"
    if any(Path("/usr/local").glob("cuda*/lib64/libcudart.so*")):
        return "cuda"
    raise RuntimeError("neither Jetson Multimedia API nor a CUDA toolkit found on this host")


def init_cuda() -> None:
    """Create the CUDA primary context on the calling (main) thread. It must exist before any
    zcgpu element that uses it reaches PLAYING"""
    if torch.cuda.is_available():
        torch.zeros(1, device="cuda:0")


def get_elements(target: str) -> tuple[str, str]:
    """(sink, source) element factory names for target, e.g. ("zcgpunvmmsink",zcgpunvmmsrc)"""
    try:
        return _ELEMENTS[target]
    except KeyError:
        raise ValueError(f"unknown target {target!r} (want 'cuda' or 'nvmm')") from None


def get_formats(target: str) -> tuple[str, ...]:
    """The pixel formats the target's elements accept"""
    get_elements(target)  # validates the target
    return tuple(f for f in FORMATS if not (target == "cuda" and f == "GRAY8"))


def _target_of(element: Any) -> str:
    name = element.get_factory().get_name()
    for target, names in _ELEMENTS.items():
        if name in names:
            return target
    raise ValueError(f"{name!r} is not a zcgpu element")


# /////////////////////////////////////////////////////////////////////////////////////////////////
# frames
# /////////////////////////////////////////////////////////////////////////////////////////////////


class ZeroCopyError(AssertionError):
    """`Frame.to_torch(strict=True)` made a tensor that does not alias the frame's buffer"""


def _view(ptr: int, shape: tuple[int, ...], strides: tuple[int, ...], host: bool = False) -> torch.Tensor:
    """Zero-copy uint8 torch tensor over raw memory at `ptr`

    host=False: CUDA device memory (via `__cuda_array_interface__`);
    host=True : CPU memory (ctypes buffer -> numpy -> torch). Strides are in bytes,
    which is how row-pitch padding is expressed without a copy
    """
    if any(n <= 0 for n in shape) or any(st <= 0 for st in strides):
        raise ValueError(f"invalid view geometry: shape={shape} strides={strides}")
    if not ptr:
        raise ValueError("null pointer")
    if not host:
        cai = types.SimpleNamespace()
        cai.__cuda_array_interface__ = {
            "shape": shape,
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
            "strides": strides,
        }
        return torch.as_tensor(cai, device="cuda")
    extent = sum((n - 1) * s for n, s in zip(shape, strides, strict=True)) + 1
    buf = (ctypes.c_char * extent).from_address(ptr)  # kept alive by the array's base
    return torch.from_numpy(np.ndarray(shape, np.uint8, buf, 0, strides))


def nv12_to_rgb(y: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """NV12 planes -> (h, w, 3) uint8 RGB (BT.601 limited range), on the planes' device.
    `y` is (h, w), `uv` is (h/2, w) interleaved"""
    h, w = y.shape

    def chroma(c: torch.Tensor) -> torch.Tensor:
        c = c.to(torch.float32)[None, None]
        return F.interpolate(c, size=(h, w), mode="bilinear", align_corners=False)[0, 0]

    luma = y.to(torch.float32) - 16.0
    u, v = chroma(uv[:, 0::2]) - 128.0, chroma(uv[:, 1::2]) - 128.0
    rgb = torch.stack([luma + 1.402 * v, luma - 0.344136 * u - 0.714136 * v, luma + 1.772 * u], -1)
    return rgb.clamp_(0, 255).to(torch.uint8)


def rgb_to_nv12(rgb: torch.Tensor) -> torch.Tensor:
    """(h, w, 3) uint8 RGB -> contiguous NV12 (h*3/2, w) uint8 on the same device: the exact inverse
    of `nv12_to_rgb` (same coefficients), 2x2-averaged chroma. h and w must be even"""
    h, w, _ = rgb.shape
    if h % 2 or w % 2:
        raise ValueError(f"NV12 needs even dimensions, got {w}x{h}")
    r, g, b = (rgb[..., i].to(torch.float32) for i in range(3))
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    u = 128.0 + (b - luma) / 1.772
    v = 128.0 + (r - luma) / 1.402

    def sub(c: torch.Tensor) -> torch.Tensor:
        return c.reshape(h // 2, 2, w // 2, 2).mean(dim=(1, 3))

    nv12 = torch.empty((h * 3 // 2, w), dtype=torch.uint8, device=rgb.device)
    nv12[:h] = (luma + 16.0).round_().clamp_(0, 255).to(torch.uint8)
    nv12[h:, 0::2] = sub(u).round_().clamp_(0, 255).to(torch.uint8)
    nv12[h:, 1::2] = sub(v).round_().clamp_(0, 255).to(torch.uint8)
    return nv12


def _check_geometry(fmt: str, w: int, h: int, pitch0: int, ptr1: int, pitch1: int) -> None:
    if w <= 0 or h <= 0 or w > 16384 or h > 16384:
        raise ValueError(f"implausible frame size {w}x{h}")
    if pitch0 < w * PACKED_CHANNELS.get(fmt, 1) or (fmt == "NV12" and pitch1 < w):
        raise ValueError(f"pitch smaller than a row: pitch0={pitch0} pitch1={pitch1} w={w}")
    if fmt == "NV12" and not ptr1:
        raise RuntimeError("NV12 frame has no chroma plane pointer")


def _frame_planes(
    fmt: str,
    w: int,
    h: int,
    ptr0: int,
    pitch0: int,
    ptr1: int,
    pitch1: int,
    host: bool,
) -> tuple[torch.Tensor, ...]:
    _check_geometry(fmt, w, h, pitch0, ptr1, pitch1)
    if fmt in PACKED_CHANNELS:
        c = PACKED_CHANNELS[fmt]
        return (_view(ptr0, (h, w, c), (pitch0, c, 1), host),)
    return (
        _view(ptr0, (h, w), (pitch0, 1), host),
        _view(ptr1, (h // 2, w // 2, 2), (pitch1, 2, 1), host),
    )


def _frame_tensor(
    fmt: str,
    w: int,
    h: int,
    ptr0: int,
    pitch0: int,
    ptr1: int,
    pitch1: int,
    host: bool,
) -> torch.Tensor:
    """A packed format (RGBA, BGRx: 4 channels, GRAY8: 1) -> (h, w, channels) zero-copy view
    (`data_ptr() == ptr0`, row padding via strides); NV12 -> (h, w, 3) RGB (converted on the
    plane's device, so it is a new tensor)"""
    if fmt in PACKED_CHANNELS:
        return _frame_planes(fmt, w, h, ptr0, pitch0, ptr1, pitch1, host)[0]

    _check_geometry(fmt, w, h, pitch0, ptr1, pitch1)

    return nv12_to_rgb(
        _view(ptr0, (h, w), (pitch0, 1), host),
        _view(ptr1, (h // 2, w), (pitch1, 1), host),
    )


def _packed_view_for_dlpack(fmt: str, planes: tuple[torch.Tensor, ...]) -> torch.Tensor:
    if fmt not in PACKED_CHANNELS:
        raise TypeError(
            f"a {fmt} frame has no single zero-copy tensor to export: use frame.planes() "
            "(each plane supports DLPack) or frame.to_torch() (RGB, a new tensor)",
        )
    return planes[0]


def _export_dlpack(t: torch.Tensor, kwargs: dict[str, Any]) -> Any:
    try:
        return t.__dlpack__(**kwargs)
    except TypeError:
        if "max_version" not in kwargs:
            raise
        return t.__dlpack__(**{k: v for k, v in kwargs.items() if k != "max_version"})


class Frame:
    """One GPU frame as seen by Python: per-plane pointer + pitch

    Built from the `frame-ready` signal. `ptr1`/`pitch1` are 0 for the packed formats. `pts` and
    `duration` are the buffer's timestamps in nanoseconds, `None` when it had none

    `host_memory` says where the pointer lives. It is False for CUDA device memory: every frame on
    the CUDA target, and NVMM frames in the default `memory_view="cuda"` (EGL interop); then
    `to_torch()` is a CUDA tensor. It is True for the NvBufSurface CPU-mapped window, NVMM with
    `memory_view="cpu"`; then `to_torch()` is a CPU tensor and a GPU model has to copy it

    After `release()` the buffer is back upstream: `to_torch()` and `__cuda_array_interface__`
    raise, and tensors made earlier must not be used
    """

    __slots__ = (
        "duration",
        "format",
        "frame_id",
        "h",
        "host_memory",
        "pitch0",
        "pitch1",
        "ptr0",
        "ptr1",
        "pts",
        "released",
        "sink",
        "w",
    )

    def __init__(
        self,
        frame_id: int,
        fmt: str,
        width: int,
        height: int,
        ptr0: int,
        pitch0: int,
        ptr1: int = 0,
        pitch1: int = 0,
        host_memory: bool = False,
        pts: int | None = None,
        duration: int | None = None,
    ) -> None:
        if fmt not in FORMATS:
            raise ValueError(f"unsupported format {fmt!r} (want one of {', '.join(FORMATS)})")
        if not ptr0:
            raise ValueError("ptr0 must be a non-zero pointer")
        self.frame_id, self.format, self.w, self.h = frame_id, fmt, width, height
        self.ptr0, self.pitch0, self.ptr1, self.pitch1 = ptr0, pitch0, ptr1, pitch1
        self.host_memory = host_memory
        #: presentation timestamp and duration of the GStreamer buffer in nanoseconds, None if absent
        self.pts, self.duration = pts, duration
        self.released = False  # once True the buffer is back upstream: no more views of it
        self.sink: Sink | None = None  # set by Sink so release() works

    @property
    def shape(self) -> tuple[int, int, int]:
        """Shape of `to_torch()`: (h, w, channels) for a packed format (RGBA, BGRx 4; GRAY8 1),
        (h, w, 3) RGB for NV12"""
        return (self.h, self.w, PACKED_CHANNELS.get(self.format, 3))

    def to_torch(self, strict: bool = False) -> torch.Tensor:
        """The frame as a tensor, on the device `host_memory` says: a CUDA tensor for device
        memory (the CUDA target; NVMM by default), a CPU tensor for the CPU window (NVMM
        `memory_view="cpu"`). A packed format is a zero-copy view of the buffer; NV12 is
        converted to RGB, a new tensor on the planes' device. `strict=True` asserts the packed
        formats' aliasing (`data_ptr() == ptr0`)"""

        if self.released:
            raise RuntimeError(f"frame {self.frame_id} was released: its buffer is back upstream")

        t = _frame_tensor(
            self.format,
            self.w,
            self.h,
            self.ptr0,
            self.pitch0,
            self.ptr1,
            self.pitch1,
            self.host_memory,
        )

        if strict and self.format in PACKED_CHANNELS and t.data_ptr() != self.ptr0:
            raise ZeroCopyError(f"zero-copy violated: {t.data_ptr():#x} != {self.ptr0:#x}")

        return t

    def planes(self) -> tuple[torch.Tensor, ...]:
        """Zero-copy tensors of the raw planes, on the device `host_memory` says. A packed
        format gives one `(h, w, channels)` tensor (the same as `to_torch()`); NV12 gives
        `(Y (h, w), UV (h/2, w/2, 2))`, for models or kernels that take YUV, with no RGB
        conversion. Valid until `release()`, like `to_torch()`"""

        if self.released:
            raise RuntimeError(f"frame {self.frame_id} was released: its buffer is back upstream")

        return _frame_planes(
            self.format,
            self.w,
            self.h,
            self.ptr0,
            self.pitch0,
            self.ptr1,
            self.pitch1,
            self.host_memory,
        )

    def __dlpack__(self, **kwargs: Any) -> Any:
        """DLPack export of a packed-format frame: `cupy.from_dlpack(frame)`,
        `jax.dlpack.from_dlpack(frame)`, `np.from_dlpack(frame)` (CPU window) or
        `torch.from_dlpack(frame)` share the buffer, no copy. Like `to_torch()`, what you
        make is valid only until `release()`. NV12 raises `TypeError`: export `planes()`."""
        return _export_dlpack(_packed_view_for_dlpack(self.format, self.planes()), kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        """`(device type, device id)` of the frame's memory, for DLPack consumers"""
        return _packed_view_for_dlpack(self.format, self.planes()).__dlpack_device__()

    @property
    def __cuda_array_interface__(self) -> dict:
        """CAI v3 of the primary plane (packed pixels / NV12 Y) for CuPy, Numba, `torch.as_tensor`"""
        if self.released:
            raise RuntimeError(f"frame {self.frame_id} was released: its buffer is back upstream")
        if self.host_memory:
            raise AttributeError(
                "this NVMM frame is a CPU window (memory_view='cpu'), not CUDA memory; use to_torch()",
            )

        if self.format in PACKED_CHANNELS:
            c = PACKED_CHANNELS[self.format]
            shape, strides = (self.h, self.w, c), (self.pitch0, c, 1)
        else:
            shape, strides = (self.h, self.w), (self.pitch0, 1)

        return {
            "shape": shape,
            "typestr": "|u1",
            "data": (self.ptr0, False),
            "version": 3,
            "strides": strides,
        }

    def release(self) -> None:
        """Give the frame back to the sink (emits `release-frame`). Idempotent"""
        if self.sink is None:
            raise RuntimeError("frame has no sink; release it via the element instead")
        if self.released:
            return
        self.released = True
        self.sink.release(self.frame_id)

    def __enter__(self) -> Frame:
        return self

    def __exit__(self, *exc: object) -> None:
        if self.sink is not None:
            self.release()


# /////////////////////////////////////////////////////////////////////////////////////////////////
# element wrappers
# /////////////////////////////////////////////////////////////////////////////////////////////////


class Inject(Protocol):
    """`inject(obj, pts=None, duration=None) -> pointer`: hand a tensor, a pointer or a CAI object
    to the source element and get the pointer used back. Pass `pts=frame.pts` to carry the
    input timestamp through. This is the second argument `Bridge` gives the frame callback"""

    def __call__(self, obj: Any, pts: int | None = None, duration: int | None = None) -> int: ...


FrameCallback = Callable[[Frame, Inject], None]


class Sink:
    """zcgpu*sink wrapper"""

    def __init__(self, element: Any) -> None:
        self.element = element
        self.target = _target_of(element)
        self.wrap_us = 0.0  # Frame construction time of the last frame-ready
        self.on_error: Callable[[str], None] | None = None

    def size_upstream_pool(self) -> int | None:
        """Under the drop policy the queue can only refuse a frame if upstream can still deliver one, so
        an upstream `nvvidconv` whose pool (`output-buffers`, default 4) is not larger than
        `max-in-flight` just blocks. Raise it to `max-in-flight + 2`. Returns the new size,
        or None when nothing needed changing (other policy, no direct `nvvidconv` upstream)"""
        if self.slow_policy != "drop":
            return None
        up = self.element

        while True:  # a caps string between the elements is a capsfilter: look through it
            pad = up.get_static_pad("sink")
            peer = pad.get_peer() if pad else None
            up = peer.get_parent_element() if peer else None
            if up is None or up.get_factory().get_name() != "capsfilter":
                break

        want = self.max_in_flight + 2
        if up is None or up.get_factory().get_name() != "nvvidconv":
            return None
        if up.get_property("output-buffers") >= want:
            return None
        up.set_property("output-buffers", want)
        return want

    def on_frame(self, callback: Callable[[Frame], None]) -> int:
        """Connect `callback(frame)` to `frame-ready`; runs on the streaming thread. Each
        `Frame` carries the buffer's `pts` / `duration` and, for NVMM, `host_memory` follows
        `memory_view` and the format (read per frame)"""

        def handler(
            _el: Any,
            frame_id: int,
            fmt: str,
            w: int,
            h: int,
            p0: int,
            pitch0: int,
            p1: int,
            pitch1: int,
            pts: int,
            duration: int,
        ) -> None:
            try:
                t0 = time.perf_counter()
                # NVMM publishes a CPU window for `memory-view=cpu` (read live)
                host = self.target == "nvmm" and self.memory_view == "cpu"
                frame = Frame(
                    frame_id,
                    fmt,
                    w,
                    h,
                    p0,
                    pitch0,
                    p1,
                    pitch1,
                    host_memory=host,
                    pts=None if pts == _CLOCK_TIME_NONE else pts,
                    duration=None if duration == _CLOCK_TIME_NONE else duration,
                )
                frame.sink = self
                self.wrap_us = (time.perf_counter() - t0) * 1e6
            except Exception as e:
                if self.on_error is not None:
                    self.on_error(f"frame {frame_id}: {type(e).__name__}: {e}")
                with contextlib.suppress(Exception):
                    self.release(frame_id)
                return

            callback(frame)

        return self.element.connect("frame-ready", handler)

    @property
    def drops(self) -> int:
        """Frames the drop policy skipped in the current run"""
        n = self.element.get_property("frames-dropped")
        return 0 if n is None else int(n)

    def release(self, frame: Frame | int) -> None:
        """Give a frame (or a frame id) back to the element: `release-frame`. A `Frame` is
        marked released, so its tensors must no longer be used; releasing it twice is a no-op"""
        if isinstance(frame, Frame):
            if frame.released:
                return
            frame.released = True
            frame_id = frame.frame_id
        else:
            frame_id = int(frame)
        self.element.emit("release-frame", frame_id)

    @property
    def memory_view(self) -> str:
        """NVMM only. "cuda" (default): frames are CUDA device pointers (EGL interop),
        so a packed-format `to_torch()` is a zero-copy CUDA tensor. "cpu": a CPU-mapped window, a CPU
        tensor. The CUDA sink is always device memory."""
        p = self.element.get_property("memory-view")
        return "cuda" if p is None else getattr(p, "value_nick", str(p))

    @memory_view.setter
    def memory_view(self, v: str) -> None:
        self.element.set_property("memory-view", v)

    @property
    def max_in_flight(self) -> int:
        """How many frames Python may hold at once before `slow_policy` applies"""
        return self.element.get_property("max-in-flight")

    @max_in_flight.setter
    def max_in_flight(self, v: int) -> None:
        self.element.set_property("max-in-flight", int(v))

    @property
    def slow_policy(self) -> str:
        """What a full queue does to the next frame: "wait" (default, the pipeline runs at
        the consumer's speed) or "drop" (the new frame is skipped and counted in drops)"""
        p = self.element.get_property("slow-policy")
        return getattr(p, "value_nick", str(p))

    @slow_policy.setter
    def slow_policy(self, v: str) -> None:
        self.element.set_property("slow-policy", v)

    @property
    def stage_messages(self) -> bool:
        """Post per-frame `zcgpu-stage timings (microsec) on the bus; `Bridge` collects them"""
        return bool(self.element.get_property("stage-messages"))

    @stage_messages.setter
    def stage_messages(self, v: bool) -> None:
        self.element.set_property("stage-messages", bool(v))


class Source:
    """zcgpu*src wrapper"""

    def __init__(self, element: Any) -> None:
        self.element = element
        self.target = _target_of(element)

    @property
    def gpu_id(self) -> int:
        n = self.element.get_property("gpu-id")
        return 0 if n is None else int(n)

    @gpu_id.setter
    def gpu_id(self, v: int) -> None:
        self.element.set_property("gpu-id", int(v))

    @property
    def memory_view(self) -> str:
        """NVMM only. "cuda" (default): `inject` takes a CUDA tensor and the element copies
        it GPU to GPU (NV12: RGB converted to NV12 on the GPU first). "cpu": a CPU tensor,
        row-copied into a surface (NV12: RGB converted by the element on the CPU). The CUDA source
        always takes device pointers"""
        p = self.element.get_property("memory-view")
        return "cuda" if p is None else getattr(p, "value_nick", str(p))

    @memory_view.setter
    def memory_view(self, v: str) -> None:
        self.element.set_property("memory-view", v)

    def inject(self, obj: Any, pts: int | None = None, duration: int | None = None) -> int:
        """Emit `inject-pointer` for `obj` and return the pointer used

        `pts` / `duration` (nanoseconds) stamp the outgoing buffer; pass `pts=frame.pts` to
        carry the input timestamp through. Without a `pts` the source stamps the pipeline's
        running time when it pushes the buffer

        `obj`: an int pointer, a contiguous torch tensor or anything with
        `__cuda_array_interface__`. For an NV12 source pass a `(h, w, 3)` RGB tensor (what
        `Frame.to_torch()` returns): a CUDA one is converted to NV12 here, on the GPU; a CPU one
        (`nvmm` cpu view) by the element. A raw pointer in a device view must be NV12 bytes.
        For a CUDA tensor this first waits for torch's CURRENT stream: the caller's
        writes run there, the element's copy on its own stream, and nothing else orders them.
        If you wrote the tensor on a different stream, synchronize that stream before `inject`
        """
        if isinstance(obj, bool):
            raise TypeError("inject() takes a pointer, tensor or CAI object")
        shape = getattr(obj, "shape", ())
        device = self.target == "cuda" or self.memory_view == "cuda"
        if device and len(shape) == 3 and shape[-1] == 3 and self.element.get_property("format") == "NV12":
            # like to_torch(): hand NV12 over as RGB; the temporary lives until emit returns
            obj = rgb_to_nv12(obj)

        if isinstance(obj, int):
            ptr = obj
        elif hasattr(obj, "data_ptr"):
            if hasattr(obj, "is_contiguous") and not obj.is_contiguous():
                raise ValueError("inject(): tensor must be contiguous (call .contiguous())")
            dev = getattr(getattr(obj, "device", None), "type", None)
            want = "cuda" if device else "cpu"
            if dev is not None and dev != want:
                raise ValueError(
                    f"inject(): {self.target} source needs a {want} tensor (got {dev})",
                )
            ptr = int(obj.data_ptr())
            if dev == "cuda" and torch.cuda.is_available():
                torch.cuda.current_stream().synchronize()
        elif hasattr(obj, "__cuda_array_interface__"):
            ptr = int(obj.__cuda_array_interface__["data"][0])
        else:
            raise TypeError(f"inject(): unsupported object {type(obj).__name__}")

        if ptr == 0:
            raise ValueError("inject(): null pointer")

        self.element.emit(
            "inject-pointer",
            ptr,
            _CLOCK_TIME_NONE if pts is None else int(pts),
            _CLOCK_TIME_NONE if duration is None else int(duration),
        )
        return ptr

    @property
    def stage_messages(self) -> bool:
        """Post per-frame zcgpu-stage timings (microseconds) on the bus; `Bridge` collects them"""
        return bool(self.element.get_property("stage-messages"))

    @stage_messages.setter
    def stage_messages(self, v: bool) -> None:
        self.element.set_property("stage-messages", bool(v))


# /////////////////////////////////////////////////////////////////////////////////////////////////
# Bridge
# /////////////////////////////////////////////////////////////////////////////////////////////////


def percentiles(values: list[float]) -> dict:
    vs = sorted(values)
    return {
        "n": len(vs),
        "mean_us": round(statistics.fmean(vs), 1),
        "p50_us": round(vs[len(vs) // 2], 1),
        "p99_us": round(vs[int(0.99 * (len(vs) - 1))], 1),
        "min_us": round(vs[0], 1),
        "max_us": round(vs[-1], 1),
    }


@dataclass
class BridgeStats:
    """What `Bridge.run` returns: frames handled, drops, errors, per-stage timings in microsecs
    (`summary()` gives their percentiles) and zero_copy, False once a callback's
    `to_torch(strict=True)` raised `ZeroCopyError`"""

    frames: int = 0
    drops: int = 0
    errors: list[str] = field(default_factory=list)
    zero_copy: bool = True
    elapsed_s: float = 0.0
    stages: dict[str, list[float]] = field(default_factory=dict)

    @property
    def fps(self) -> float:
        return self.frames / self.elapsed_s if self.elapsed_s > 0 else 0.0

    def add(self, stage: str, us: float) -> None:
        self.stages.setdefault(stage, []).append(us)

    def summary(self) -> dict:
        return {
            "frames": self.frames,
            "fps": round(self.fps, 2),
            "frames_dropped": self.drops,
            "zero_copy": self.zero_copy,
            "errors": self.errors[:10],
            "stages": {k: percentiles(v) for k, v in self.stages.items() if v},
        }


class Bridge:
    """Two pipelines (a GPU sink branch, an optional GPU source branch) joined by one
    Python callback that runs synchronously on the sink's streaming thread. Owns the
    GLib main loop, bus watches, timing, the CUDA-on-main-thread rule and shutdown

    The callback gets `(frame, inject)`; `inject(obj, pts=None, duration=None)` is
    `Source.inject` with timing. `auto_release` (default True) releases each frame after the callback
    returns; pass False when you release later via `bridge.sink.release(frame_id)`.
    `raw_sink=True` leaves the sink element unwrapped (`bridge.sink_element`), for
    baselines that use a plain `appsink`
    """

    def __init__(
        self,
        sink_pipeline: str,
        src_pipeline: str | None,
        *,
        target: str,
        sink_name: str = "zsink",
        src_name: str = "zsrc",
        stage_messages: bool = False,
        auto_release: bool = True,
        raw_sink: bool = False,
    ) -> None:
        init_gst()
        self.target = target
        self.auto_release = auto_release
        self.stats = BridgeStats()
        self._cb: FrameCallback | None = None
        self._loop: Any = None
        self._t0 = 0.0

        self.sink_pipe = Gst.parse_launch(sink_pipeline)
        el = self.sink_pipe.get_by_name(sink_name)
        if el is None:
            raise RuntimeError(f"no element named {sink_name!r} in sink pipeline")
        self.sink_element = el
        self.sink: Sink = None  # type: ignore[assignment]  # None only with raw_sink
        if not raw_sink:
            self.sink = Sink(el)
            self.sink.stage_messages = stage_messages
            self.sink.on_error = self.stats.errors.append
            self.sink.on_frame(self._on_frame)
        self.pipelines = [self.sink_pipe]

        self.source: Source | None = None
        self.src_pipe: Any = None
        if src_pipeline:
            self.src_pipe = Gst.parse_launch(src_pipeline)
            sel = self.src_pipe.get_by_name(src_name)
            if sel is None:
                raise RuntimeError(f"no element named {src_name!r} in src pipeline")
            self.source = Source(sel) if sel.get_factory().get_name() in _ELEMENTS[target] else None
            if self.source is not None:
                self.source.stage_messages = stage_messages
            self.pipelines.append(self.src_pipe)

        for p in self.pipelines:
            bus = p.get_bus()
            bus.add_signal_watch()
            bus.connect("message", self._on_message)

    def on_frame(self, fn: FrameCallback) -> FrameCallback:
        """decorator: register the per-frame callback with that"""
        self._cb = fn
        return fn

    def _inject(self, obj: Any, pts: int | None = None, duration: int | None = None) -> int:  # an `Inject`
        if self.source is None:
            raise RuntimeError("Bridge has no zcgpu source element")
        t0 = time.perf_counter()
        ptr = self.source.inject(obj, pts=pts, duration=duration)
        self.stats.add("inject", (time.perf_counter() - t0) * 1e6)
        return ptr

    def _on_frame(self, frame: Frame) -> None:
        t_start = time.perf_counter()
        try:
            if self._cb is not None:
                self._cb(frame, self._inject)
            t_cb = t_rel = time.perf_counter()
            if self.auto_release:
                self.sink.release(frame)
                t_rel = time.perf_counter()
                self.stats.add("release", (t_rel - t_cb) * 1e6)
            self.stats.add("wrap", self.sink.wrap_us)
            self.stats.add("callback", (t_cb - t_start) * 1e6)
            self.stats.add("total", (t_rel - t_start) * 1e6 + self.sink.wrap_us)
            self.stats.frames += 1
        except Exception as e:
            if isinstance(e, ZeroCopyError):
                self.stats.zero_copy = False
            self.stats.errors.append(f"frame {frame.frame_id}: {type(e).__name__}: {e}")
            if self.auto_release:
                with contextlib.suppress(Exception):
                    self.sink.release(frame)

    def _on_message(self, _bus: Any, msg: Any) -> bool:
        if msg.type == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            self.stats.errors.append(f"pipeline: {err} {dbg}")
        elif msg.type == Gst.MessageType.APPLICATION:
            s = msg.get_structure()
            if s is None:
                return True
            if s.get_name() == "frames-dropped":
                self.stats.drops += 1
            elif s.get_name() == "zcgpu-stage":
                us = s.get_value("us")
                if us is not None:
                    self.stats.add(s.get_value("stage"), float(us))
        return True

    def run(
        self,
        *,
        frames: int | None = None,
        duration: float | None = None,
        timeout: float = 10.0,
    ) -> BridgeStats:
        """PLAY both pipelines and block until `frames` were processed or `duration` s elapsed"""
        # The CUDA context must be torch's, created on this (main) thread before PLAYING: the
        # cuda backend and the NVMM `memory-view=cuda` path both attach to the primary context
        if self.target == "cuda" or "cuda" in (
            getattr(self.sink, "memory_view", "cpu"),
            getattr(self.source, "memory_view", "cpu"),
        ):
            init_cuda()

        self._loop = GLib.MainLoop()
        self._t0 = 0.0
        last = [0, time.monotonic()]

        def poll() -> bool:
            now = time.monotonic()
            if self._t0 == 0.0:
                self._t0 = now
            if self.stats.frames != last[0]:
                last[:] = [self.stats.frames, now]
            elif now - last[1] > timeout:
                self.stats.errors.append(f"timeout: no frame for {timeout}s")
                return self.stop()
            if frames is not None and self.stats.frames >= frames:
                return self.stop()
            if duration is not None and now - self._t0 >= duration:
                return self.stop()
            if self.stats.frames < 5 and any(e.startswith("pipeline:") for e in self.stats.errors):
                return self.stop()
            return True

        poll_id = GLib.timeout_add(50, poll)

        if self.sink is not None:  # None with raw_sink
            self.sink.size_upstream_pool()
        for p in reversed(self.pipelines):
            if p.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                self.stats.errors.append("set_state(PLAYING) failed")
                GLib.source_remove(poll_id)
                self._teardown()
                return self.stats

        # GLib signal sources
        def on_signal(*_: Any) -> bool:
            self.stop()
            return True  # keep the source: it is removed below, once, when the loop has returned

        signal_ids = [
            GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, sig, on_signal)
            for sig in (signal.SIGINT, signal.SIGTERM)
        ]
        try:
            self._loop.run()
        except KeyboardInterrupt:
            self.stop()
        finally:
            for sid in signal_ids:
                GLib.source_remove(sid)

        self.stats.elapsed_s = time.monotonic() - self._t0 if self._t0 else 0.0
        if self.sink is not None:  # exact: bus messages can still be in flight when the loop quits
            self.stats.drops = self.sink.drops
        self._teardown()
        return self.stats

    def _teardown(self) -> None:
        for p in self.pipelines:
            p.set_state(Gst.State.NULL)
            p.get_bus().remove_signal_watch()

    def stop(self) -> bool:
        """Stop the main loop (safe from any GLib callback). Returns False so it can be
        used directly as a `GLib.timeout_add` callback"""
        for p in self.pipelines:
            p.set_state(Gst.State.READY)
        if self._loop is not None:
            self._loop.quit()
        return False


# /////////////////////////////////////////////////////////////////////////////////////////////////
# IPC - cross-process zero copy
#
# Producer (the process owning the zcgpu sink) keeps each frame held in the sink and
# ships a handle; the consumer (a FRESH process - never a fork, the CUDA driver
# refuses to re-initialise in a forked child) maps it, runs its model and ACKs; the
# producer then releases the frame. ONE persistent Unix-socket connection carries it all:
# frames go producer -> consumer, FDS and ACK messages come back on the same stream
#
#   CUDA : 64-byte cudaIpcMemHandle (get-frame-export) -> consumer cudaIpcOpenMemHandle ->
#           zero-copy CUDA tensor
#   NVMM : 520-byte NvBufSurfaceMapParams + the dmabuf fd (pidfd_getfd) ->
#          NvBufSurfaceImport -> GPU copy into a local pitch-linear surface
#          (NvBufSurfaceCopy; NvBufSurfTransform only to de-tile a block-linear one) ->
#          CUDA tensor through EGL (default) or the CPU window. See docs/nvmm-pointer-model.md
# /////////////////////////////////////////////////////////////////////////////////////////////////


class _NvBufSurfacePlaneParams(ctypes.Structure):
    _fields_ = [
        ("num_planes", ctypes.c_uint32),
        ("width", ctypes.c_uint32 * 4),
        ("height", ctypes.c_uint32 * 4),
        ("pitch", ctypes.c_uint32 * 4),
        ("offset", ctypes.c_uint32 * 4),
        ("psize", ctypes.c_uint32 * 4),
        ("bytes_per_pix", ctypes.c_uint32 * 4),
        ("_reserved", ctypes.c_void_p * 16),
    ]


class _NvBufSurfaceMappedAddr(ctypes.Structure):
    _fields_ = [
        ("addr", ctypes.c_void_p * 4),
        ("egl_image", ctypes.c_void_p),
        ("_reserved", ctypes.c_void_p * 4),
    ]


class _NvBufSurfaceParams(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("pitch", ctypes.c_uint32),
        ("color_format", ctypes.c_int32),
        ("layout", ctypes.c_int32),
        ("buffer_desc", ctypes.c_uint64),
        ("data_size", ctypes.c_uint32),
        ("data_ptr", ctypes.c_void_p),
        ("plane_params", _NvBufSurfacePlaneParams),
        ("mapped_addr", _NvBufSurfaceMappedAddr),
        ("paramex", ctypes.c_void_p),
        ("_reserved", ctypes.c_void_p * 3),
    ]


class _NvBufSurface(ctypes.Structure):
    _fields_ = [
        ("gpu_id", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("num_filled", ctypes.c_uint32),
        ("is_contiguous", ctypes.c_bool),
        ("mem_type", ctypes.c_int32),
        ("surface_list", ctypes.POINTER(_NvBufSurfaceParams)),
        ("_reserved", ctypes.c_void_p * 4),
    ]


class _NvBufSurfaceChromaSubsamplingParams(ctypes.Structure):
    _fields_ = [
        ("chroma_loc_horiz", ctypes.c_uint8),
        ("chroma_loc_vert", ctypes.c_uint8),
    ]


class _NvBufSurfaceMapPlaneParams(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("pitch", ctypes.c_uint32),
        ("offset", ctypes.c_uint32),
        ("psize", ctypes.c_uint32),
        ("secondfieldoffset", ctypes.c_uint32),
        ("blockheightlog2", ctypes.c_uint32),
        ("flags", ctypes.c_uint64),
        ("_reserved", ctypes.c_uint8 * 64),
    ]


class _NvBufSurfaceMapParams(ctypes.Structure):
    _fields_ = [
        ("num_planes", ctypes.c_uint32),
        ("gpu_id", ctypes.c_uint32),
        ("fd", ctypes.c_uint64),
        ("total_size", ctypes.c_uint32),
        ("mem_type", ctypes.c_int32),
        ("layout", ctypes.c_int32),
        ("scanformat", ctypes.c_int32),
        ("color_format", ctypes.c_int32),
        ("chroma_subsampling", _NvBufSurfaceChromaSubsamplingParams),
        ("planes", _NvBufSurfaceMapPlaneParams * 4),
        ("_reserved", ctypes.c_uint8 * 64),
    ]


class _NvBufSurfaceCreateParams(ctypes.Structure):
    _fields_ = [
        ("gpu_id", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("size", ctypes.c_uint32),
        ("is_contiguous", ctypes.c_bool),
        ("color_format", ctypes.c_int32),
        ("layout", ctypes.c_int32),
        ("mem_type", ctypes.c_int32),
    ]


class _NvBufSurfTransformRect(ctypes.Structure):
    _fields_ = [
        ("top", ctypes.c_uint32),
        ("left", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
    ]


class _NvBufSurfTransformParams(ctypes.Structure):
    _fields_ = [
        ("transform_flag", ctypes.c_uint32),
        ("transform_flip", ctypes.c_int32),
        ("transform_filter", ctypes.c_int32),
        ("src_rect", ctypes.POINTER(_NvBufSurfTransformRect)),
        ("dst_rect", ctypes.POINTER(_NvBufSurfTransformRect)),
    ]


class _CuEglFrame(ctypes.Structure):
    _fields_ = [
        ("p_pitch", ctypes.c_void_p * 3),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("depth", ctypes.c_uint32),
        ("pitch", ctypes.c_uint32),
        ("plane_count", ctypes.c_uint32),
        ("num_channels", ctypes.c_uint32),
        ("frame_type", ctypes.c_uint32),
        ("egl_color_format", ctypes.c_uint32),
        ("cu_format", ctypes.c_uint32),
    ]


def _load_cuda_driver():
    lib = ctypes.CDLL("libcuda.so.1")
    lib.cuGraphicsEGLRegisterImage.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    lib.cuGraphicsEGLRegisterImage.restype = ctypes.c_int
    lib.cuGraphicsResourceGetMappedEglFrame.argtypes = [
        ctypes.POINTER(_CuEglFrame),
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.c_uint,
    ]
    lib.cuGraphicsResourceGetMappedEglFrame.restype = ctypes.c_int
    lib.cuGraphicsUnregisterResource.argtypes = [ctypes.c_void_p]
    lib.cuGraphicsUnregisterResource.restype = ctypes.c_int
    lib.cuCtxSynchronize.argtypes = []
    lib.cuCtxSynchronize.restype = ctypes.c_int
    return lib


def _load_nvbufsurface():
    for p in (
        "/usr/lib/aarch64-linux-gnu/nvidia/libnvbufsurface.so",
        "/usr/lib/aarch64-linux-gnu/tegra/libnvbufsurface.so",
        "libnvbufsurface.so",
    ):
        try:
            lib = ctypes.CDLL(p)
        except OSError:
            continue

        if ctypes.sizeof(_NvBufSurfaceMapParams) != _HANDLE_LEN_NVMM:
            raise RuntimeError(
                f"NvBufSurfaceMapParams is {ctypes.sizeof(_NvBufSurfaceMapParams)} B, "
                f"wire {_HANDLE_LEN_NVMM}",
            )
        lib.NvBufSurfaceImport.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(_NvBufSurfaceMapParams),
        ]
        lib.NvBufSurfaceImport.restype = ctypes.c_int
        lib.NvBufSurfaceCreate.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_uint32,
            ctypes.POINTER(_NvBufSurfaceCreateParams),
        ]
        lib.NvBufSurfaceCreate.restype = ctypes.c_int
        lib.NvBufSurfaceMap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.NvBufSurfaceMap.restype = ctypes.c_int
        lib.NvBufSurfaceSyncForCpu.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.NvBufSurfaceSyncForCpu.restype = ctypes.c_int
        lib.NvBufSurfaceSyncForDevice.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.NvBufSurfaceSyncForDevice.restype = ctypes.c_int
        lib.NvBufSurfaceUnMap.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.NvBufSurfaceUnMap.restype = ctypes.c_int
        lib.NvBufSurfaceCopy.argtypes = [ctypes.POINTER(_NvBufSurface), ctypes.POINTER(_NvBufSurface)]
        lib.NvBufSurfaceCopy.restype = ctypes.c_int
        lib.NvBufSurfaceMapEglImage.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.NvBufSurfaceMapEglImage.restype = ctypes.c_int
        lib.NvBufSurfaceUnMapEglImage.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.NvBufSurfaceUnMapEglImage.restype = ctypes.c_int
        lib.NvBufSurfaceDestroy.argtypes = [ctypes.c_void_p]
        lib.NvBufSurfaceDestroy.restype = ctypes.c_int

        tlib = None
        for tp in (
            "/usr/lib/aarch64-linux-gnu/nvidia/libnvbufsurftransform.so",
            "/usr/lib/aarch64-linux-gnu/tegra/libnvbufsurftransform.so",
            "libnvbufsurftransform.so",
        ):
            try:
                tlib = ctypes.CDLL(tp)
                break
            except OSError:
                continue
        if tlib is None:
            raise OSError("libnvbufsurftransform.so not found (Jetson only)")

        # Bind the transform symbol from its own .so ONCE, set argtypes on
        # that exact CFuncPtr, and store it as a module-level callable so the
        # call site and the argtypes are guaranteed the same object
        _transform = tlib.NvBufSurfTransform
        _transform.argtypes = [
            ctypes.POINTER(_NvBufSurface),
            ctypes.POINTER(_NvBufSurface),
            ctypes.POINTER(_NvBufSurfTransformParams),
        ]
        _transform.restype = ctypes.c_int
        lib.NvBufSurfTransform = _transform  # pyright: ignore[reportAttributeAccessIssue]
        return lib
    raise OSError("libnvbufsurface.so not found (Jetson only)")


def _load_cudart():
    class CudaIpcMemHandle(ctypes.Structure):
        _fields_ = [("i", ctypes.c_int32 * 16)]

    cands = [
        "/usr/local/cuda/lib64/libcudart.so",
        *sorted(map(str, Path("/usr/local").glob("cuda-*/lib64/libcudart.so"))),
        "libcudart.so",
    ]
    for p in cands:
        try:
            lib = ctypes.CDLL(p)
        except OSError:
            continue
        lib.cudaIpcOpenMemHandle.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            CudaIpcMemHandle,
            ctypes.c_uint,
        ]
        lib.cudaIpcOpenMemHandle.restype = ctypes.c_int
        lib.cudaIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
        lib.cudaIpcCloseMemHandle.restype = ctypes.c_int
        return lib, CudaIpcMemHandle
    raise OSError("libcudart.so not found (CUDA host only)")


# ---------------------------------------------------------------------------
# Wire protocol - one persistent connection per consumer
#
# producer -> consumer, one message per frame, back to back on the stream:
#   [4] _MAGIC | [4] LE len(meta) | [len] meta JSON | [max(_HANDLE_LEN_NVMM, _HANDLE_LEN_CUDA)] handle,
# zero padded
# consumer -> producer, 11 bytes each (see `_pack_msg`):
#   FDS + [8] LE frame_id   "I have duplicated the dmabuf fd" (NVMM): the producer revokes its
#                           ptrace grant, which lasts for ONE frame exchange
#   ACK + [8] LE frame_id   "I am done with the frame": the producer releases it
#
# NVMM: the dmabuf fd does not travel on the socket. The meta carries
# `extra["pidfd"] = {pid, fd}` and the consumer duplicates the fd with pidfd_getfd
# ---------------------------------------------------------------------------


@dataclass
class IpcFrameMeta:
    """What the producer sends with each frame (`IpcFrame.meta`): geometry, ids, timestamps;
    `extra` carries the NVMM fd location and the optional checksums"""

    format: str  # one of FORMATS
    width: int
    height: int
    pitch0: int
    pitch1: int = 0
    frame_id: int = 0
    target: str = "nvmm"  # "nvmm" | "cuda"
    pts: int | None = None  # the buffer's timestamps in nanoseconds, None if absent
    duration: int | None = None
    extra: dict = field(default_factory=dict)

    def pack(self) -> bytes:
        return json.dumps(
            {
                "format": self.format,
                "width": self.width,
                "height": self.height,
                "pitch0": self.pitch0,
                "pitch1": self.pitch1,
                "frame_id": self.frame_id,
                "target": self.target,
                "pts": self.pts,
                "duration": self.duration,
                "extra": self.extra,
            },
        ).encode()

    @classmethod
    def unpack(cls, raw: bytes) -> IpcFrameMeta:
        d = json.loads(raw)
        return cls(
            format=d["format"],
            width=d["width"],
            height=d["height"],
            pitch0=d["pitch0"],
            pitch1=d.get("pitch1", 0),
            frame_id=d.get("frame_id", 0),
            target=d.get("target", "nvmm"),
            pts=d.get("pts"),
            duration=d.get("duration"),
            extra=d.get("extra", {}),
        )


def _encode_frame(meta: IpcFrameMeta, handle: bytes) -> bytes:
    meta_b = meta.pack()
    padded = handle + b"\x00" * (max(_HANDLE_LEN_NVMM, _HANDLE_LEN_CUDA) - len(handle))
    return _MAGIC + struct.pack("<I", len(meta_b)) + meta_b + padded


def _recv_exact(sock: socket.socket, n: int, eof_ok: bool = False) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            if eof_ok and not buf:
                raise EOFError("the producer closed the connection")
            raise ConnectionError("peer closed mid-frame")
        buf += chunk
    return bytes(buf)


def _read_frame(sock: socket.socket) -> tuple[IpcFrameMeta, bytes]:
    head = _recv_exact(sock, 8, eof_ok=True)
    if head[:4] != _MAGIC:
        raise ConnectionError(f"bad magic {head[:4]!r}")
    (n_meta,) = struct.unpack("<I", head[4:])
    if n_meta > 65536:
        raise ConnectionError(f"meta length {n_meta} too large")
    data = _recv_exact(sock, n_meta + max(_HANDLE_LEN_NVMM, _HANDLE_LEN_CUDA))
    meta = IpcFrameMeta.unpack(data[:n_meta])
    hlen = _HANDLE_LEN_NVMM if meta.target == "nvmm" else _HANDLE_LEN_CUDA
    return meta, data[n_meta : n_meta + hlen]


def _pack_msg(kind: bytes, frame_id: int) -> bytes:
    return kind + int(frame_id).to_bytes(8, "little")


def _pack_ack(frame_id: int) -> bytes:
    return _pack_msg(_ACK_MAGIC, frame_id)


def _pack_fds(frame_id: int) -> bytes:
    return _pack_msg(_FDS_MAGIC, frame_id)


def _iter_msgs(buf: bytearray) -> Iterator[tuple[bytes, int]]:
    """Yield complete `(kind, frame_id)` messages from `buf`, consuming them (resyncs on garbage)."""
    while len(buf) >= _MSG_LEN:
        kind = bytes(buf[: len(_ACK_MAGIC)])
        if kind not in (_ACK_MAGIC, _FDS_MAGIC):
            del buf[0]
            continue
        fid = int.from_bytes(bytes(buf[len(_ACK_MAGIC) : _MSG_LEN]), "little")
        del buf[:_MSG_LEN]
        yield kind, fid


def plane_checksum(
    fmt: str,
    w: int,
    h: int,
    ptr0: int,
    pitch0: int,
    ptr1: int,
    pitch1: int,
    host: bool,
) -> tuple[int, int]:
    """Sum of the raw bytes of each plane (padding excluded): `(packed plane or Y, UV or 0)`"""
    if fmt in PACKED_CHANNELS:
        planes = [_view(ptr0, (h, w * PACKED_CHANNELS[fmt]), (pitch0, 1), host)]
    else:
        planes = [_view(ptr0, (h, w), (pitch0, 1), host), _view(ptr1, (h // 2, w), (pitch1, 1), host)]
    sums = [int(p.sum(dtype=torch.int64).item()) for p in planes]
    return sums[0], (sums[1] if len(sums) > 1 else 0)


# ---------------------------------------------------------------------------
# Producer side
# ---------------------------------------------------------------------------


def _allow_ptrace_from(pid: int) -> None:
    """Yama (ptrace_scope=1) only lets a process duplicate fds of its descendants; this lets
    exactly `pid` (the connected consumer) do it to us. `pid=0` revokes the grant"""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_PTRACER, pid, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"prctl(PR_SET_PTRACER, {pid}): {os.strerror(err)}")


def _listen_private(path: str) -> socket.socket:
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old = os.umask(0o177)
    try:
        srv.bind(path)
    finally:
        os.umask(old)
    srv.listen(1)
    return srv


def _peer_pid_if_same_uid(conn: socket.socket) -> int | None:
    if not hasattr(socket, "SO_PEERCRED"):
        return 0
    pid, uid, _gid = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    return pid if uid == os.getuid() else None


def _export_frame(sink: Sink | Any, frame_id: int) -> tuple[bytes, int | None]:
    el: Any = getattr(sink, "element", sink)  # a Gi element (or a test fake); untyped
    res = el.emit("get-frame-export", frame_id)
    if res is None:
        raise RuntimeError(
            f"get-frame-export({frame_id}) returned None - frame not held (released or unknown id)",
        )
    handle = bytes(res.get_data())
    if len(handle) == _HANDLE_LEN_NVMM:
        return handle, int(_NvBufSurfaceMapParams.from_buffer_copy(handle).fd)
    if len(handle) == _HANDLE_LEN_CUDA:
        return handle, None
    raise RuntimeError(f"unexpected export payload size {len(handle)}")


class _Attachable(Protocol):
    """What `IpcProducer.attach` needs: a sink-only `Bridge` (or a test fake)."""

    auto_release: bool

    def on_frame(self, fn: FrameCallback) -> FrameCallback: ...


class IpcProducer:
    """Ship every sink frame to a consumer process over one persistent connection; release each
    on its ACK

    Threads: `frame-ready` only enqueues; the exporter thread exports and sends (and, for NVMM,
    waits for the consumer's `FDS`); the reader thread accepts consumers and reads their `FDS` /
    `ACK` messages. Releases run on the GLib main loop (`idle_add`), never on those threads.

    Security is unchanged from the one-socket-per-frame design: the socket is mode 0600, only a
    peer with our uid is served, and the ptrace grant (what lets the consumer `pidfd_getfd` our
    dmabuf under Yama) covers ONE frame exchange: set before the frame is sent, revoked on the
    consumer's `FDS`, on a timeout, or when the connection ends. If the consumer disappears, the
    frames it still held are released instead of staying pinned in the sink
    """

    def __init__(self, sink, socket_path: str, checksum: bool = False) -> None:
        self.sink = sink
        self.path = socket_path
        self._checksum = checksum
        self._checksums: dict[int, tuple[int, int]] = {}
        self.stats: dict = {
            "exported": 0,
            "released": 0,
            "connections": 0,
            "errors": [],
            "hold_us": [],
            "export_us": [],
            "send_us": [],
        }
        self._q: queue.Queue = queue.Queue()
        self._pending: dict[int, float] = {}
        self._stop = threading.Event()
        Path(self.path).unlink(missing_ok=True)
        self._srv = _listen_private(self.path)  # bound once, for the producer's whole life
        self._srv.settimeout(0.2)  # the accept loop wakes up to look at `_stop`
        self._conn: socket.socket | None = None
        self._conn_pid = 0
        self._conn_ready = threading.Event()
        self._fds_events: dict[int, threading.Event] = {}
        self._send_lock = threading.Lock()
        self._exporter = threading.Thread(target=self._export_loop, daemon=True)
        self._reader = threading.Thread(target=self._accept_loop, daemon=True)

    def attach(self, bridge: _Attachable) -> None:
        """Hook into a Bridge running sink-only: its callback enqueues, auto_release is off"""
        bridge.auto_release = False

        @bridge.on_frame
        def _enqueue(frame, _inject):
            if self._checksum:  # while the frame is live: the callback runs on the streaming thread
                self._checksums[frame.frame_id] = plane_checksum(
                    frame.format,
                    frame.w,
                    frame.h,
                    frame.ptr0,
                    frame.pitch0,
                    frame.ptr1,
                    frame.pitch1,
                    frame.host_memory,
                )
            self._q.put(frame)

        self._reader.start()
        self._exporter.start()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except TimeoutError:
                continue
            except OSError:  # the listener was closed
                return
            pid = _peer_pid_if_same_uid(conn)
            if pid is None:  # another user's connection
                conn.close()
                continue
            self._conn, self._conn_pid = conn, pid
            self.stats["connections"] += 1
            self._conn_ready.set()
            try:
                self._read_loop(conn)
            finally:
                self._drop_connection(conn)

    def _read_loop(self, conn: socket.socket) -> None:
        buf = bytearray()
        while not self._stop.is_set():
            ready, _, _ = select.select([conn], [], [], 0.2)
            if not ready:
                continue
            try:
                data = conn.recv(4096)
            except OSError as e:  # e.g. ECONNRESET
                self.stats["errors"].append(f"consumer connection: {type(e).__name__}: {e}")
                return
            if not data:  # the consumer hung up
                return
            buf += data
            for kind, fid in _iter_msgs(buf):
                if kind == _FDS_MAGIC:
                    event = self._fds_events.get(fid)
                    if event is not None:
                        event.set()
                else:  # ACK: it is no longer in flight; release it on the main loop
                    t0 = self._pending.pop(fid, None)
                    if t0 is not None:  # a duplicate or unknown ACK is ignored
                        GLib.idle_add(self._finish, fid, t0)

    def _drop_connection(self, conn: socket.socket) -> None:
        self._conn_ready.clear()
        self._conn = None
        with contextlib.suppress(OSError):
            conn.close()
        for event in list(self._fds_events.values()):  # unblock a sender waiting for an FDS
            event.set()
        if self._stop.is_set():
            return
        if self._pending:
            n = len(self._pending)
            self.stats["errors"].append(f"consumer disconnected with {n} frame(s) in flight; releasing them")
            GLib.idle_add(self._release_pending)

    def _wait_for_consumer(self) -> None:
        while not self._conn_ready.wait(0.2):
            if self._stop.is_set():
                raise ConnectionError("producer is closing")

    def _export_loop(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            fid = frame.frame_id
            try:
                t0 = time.perf_counter()

                # Register before sending: the ACK can race the end of the send.
                self._pending[fid] = t0
                handle, fd = _export_frame(self.sink, fid)

                t1 = time.perf_counter()
                meta = IpcFrameMeta(
                    format=frame.format,
                    width=frame.w,
                    height=frame.h,
                    pitch0=frame.pitch0,
                    pitch1=frame.pitch1,
                    frame_id=fid,
                    target=self.sink.target,
                    pts=frame.pts,
                    duration=frame.duration,
                )
                if frame.format == "NV12" and self.sink.target == "cuda":
                    # the CUDA handle covers the whole buffer: the consumer finds the chroma plane
                    # at the same offset from the luma plane as here
                    meta.extra["uv_offset"] = frame.ptr1 - frame.ptr0

                checksum = self._checksums.pop(fid, None)
                if checksum is not None:
                    meta.extra["checksum"] = list(checksum)

                self._send(meta, handle, fd)

                t2 = time.perf_counter()
                self.stats["exported"] += 1
                self.stats["export_us"].append((t1 - t0) * 1e6)
                self.stats["send_us"].append((t2 - t1) * 1e6)
            except Exception as e:
                self._pending.pop(fid, None)
                self.stats["errors"].append(f"frame {fid}: {type(e).__name__}: {e}")
                GLib.idle_add(self._release_failed, fid)

    def _send(self, meta: IpcFrameMeta, handle: bytes, fd: int | None) -> None:
        """Send one frame to the connected consumer (waiting for one to connect first). For NVMM
        the ptrace grant is held from before the send until the consumer's `FDS`"""
        self._wait_for_consumer()
        fid = meta.frame_id
        with self._send_lock:
            conn = self._conn
            if conn is None:
                raise ConnectionError("the consumer disconnected before the frame was sent")
            granted = False
            fds_event = threading.Event()
            try:
                if fd is not None:
                    self._fds_events[fid] = fds_event
                    _allow_ptrace_from(self._conn_pid)
                    granted = True
                    meta = replace(meta, extra={**meta.extra, "pidfd": {"pid": os.getpid(), "fd": fd}})
                conn.sendall(_encode_frame(meta, handle))
                if granted and not fds_event.wait(_FDS_WAIT_S):
                    raise TimeoutError(f"consumer did not duplicate the dmabuf fd within {_FDS_WAIT_S:g} s")
            finally:
                if granted:  # the grant lives for this exchange only, so a reused pid inherits nothing
                    _allow_ptrace_from(0)
                self._fds_events.pop(fid, None)

    def _release_failed(self, fid: int) -> bool:
        self.stats["released"] += 1
        self.sink.release(fid)
        return False

    def _release(self, fid: int) -> bool:
        t0 = self._pending.pop(fid, None)
        if t0 is not None:
            self._finish(fid, t0)
        return False

    def _finish(self, fid: int, t0: float) -> bool:
        self.stats["hold_us"].append((time.perf_counter() - t0) * 1e6)
        self.stats["released"] += 1
        self.sink.release(fid)
        return False

    def _release_pending(self) -> bool:
        for fid in list(self._pending):
            self._release(fid)
        return False

    def done(self, frames: int) -> bool:
        """True once `frames` frames were acked and released"""
        return self.stats["released"] >= frames

    def close(self) -> None:
        """Stop the threads, close the sockets and remove the socket file"""
        self._stop.set()
        for thread in (self._exporter, self._reader):
            if thread.is_alive():
                thread.join(timeout=5)
        conn = self._conn
        for s in (conn, self._srv):
            if s is not None:
                with contextlib.suppress(OSError):
                    s.close()
        Path(self.path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Consumer side
# ---------------------------------------------------------------------------


def _pidfd_getfd(pid: int, fd: int) -> int:
    """Duplicate `fd` of process `pid` into this process (ker >= 5.6, needs ptrace access)"""
    libc = ctypes.CDLL(None, use_errno=True)
    pidfd = os.pidfd_open(pid)
    try:
        new = libc.syscall(_SYS_PIDFD_GETFD, pidfd, fd, 0)
        if new < 0:
            err = ctypes.get_errno()
            raise OSError(err, f"pidfd_getfd(pid={pid}, fd={fd}): {os.strerror(err)}")
        return int(new)
    finally:
        os.close(pidfd)


class IpcFrame:
    """A frame received over IPC: `to_torch()` it, then `release()` (closes the
    mapping, THEN acks the producer; idempotent). `IpcConsumer.frames()` releases
    for you when the loop moves on"""

    def __init__(
        self,
        meta: IpcFrameMeta,
        ptr0: int,
        pitch0: int,
        ptr1: int,
        pitch1: int,
        host: bool,
        close: Callable[[], None],
        ack: Callable[[int], None],
        recv_us: float,
        open_us: float,
        wait_us: float = 0.0,
    ) -> None:
        self.meta = meta
        self.frame_id = meta.frame_id
        self.pts, self.duration = meta.pts, meta.duration  # ns, None if the buffer had none
        self.ptr = ptr0  # tensor data_ptr() of a packed-format `to_torch()`
        self._geom = (ptr0, pitch0, ptr1, pitch1, host)
        self._close, self._ack = close, ack
        # wait_us: idle until the frame started to arrive; recv_us: reading it and taking its fd;
        # open_us: mapping it
        self.wait_us, self.recv_us, self.open_us = wait_us, recv_us, open_us
        self.released = False

    def checksum(self) -> tuple[int, int]:
        """The raw plane sums of this frame as THIS process sees it"""
        return plane_checksum(self.meta.format, self.meta.width, self.meta.height, *self._geom)

    def checksum_matches(self) -> bool | None:
        want = self.meta.extra.get("checksum")
        if want is None:
            return None
        return list(self.checksum()) == list(want)

    def to_torch(self) -> torch.Tensor:
        """Packed formats -> zero-copy (h, w, channels) view; NV12 -> (h, w, 3) RGB. A CUDA tensor
        for `cuda`; for `nvmm` a CUDA tensor in the default `memory_view="cuda"` and a CPU
        tensor with `"cpu"` (either way a view of a local GPU copy of the surface)"""
        return _frame_tensor(self.meta.format, self.meta.width, self.meta.height, *self._geom)

    def planes(self) -> tuple[torch.Tensor, ...]:
        """Zero-copy tensors of the raw planes, as `Frame.planes()`"""
        return _frame_planes(self.meta.format, self.meta.width, self.meta.height, *self._geom)

    def __dlpack__(self, **kwargs: Any) -> Any:
        """DLPack export of a packed-format frame, as `Frame.__dlpack__`"""
        return _export_dlpack(_packed_view_for_dlpack(self.meta.format, self.planes()), kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        """`(device type, device id)` of the frame's memory, for DLPack consumers"""
        return _packed_view_for_dlpack(self.meta.format, self.planes()).__dlpack_device__()

    def release(self) -> None:
        """Close this process's mapping, then ACK so the producer releases the frame. Idempotent"""
        if self.released:
            return
        self.released = True
        try:
            self._close()
        finally:
            self._ack(self.frame_id)


def _nv_color_format(fmt: str) -> int:
    return {"RGBA": 19, "BGRx": 24, "GRAY8": 1, "NV12": 6}.get(fmt, 19)


def _import_to_local(meta: IpcFrameMeta, handle: bytes, fd: int | None) -> tuple[Any, Any, Any]:
    """Import the producer's surface and copy it GPU-side into a local pitch-linear one

    The handle IS the producer's `NvBufSurfaceMapParams`; `.fd` is patched to the fd
    duplicated from the producer with `pidfd_getfd` (`NvBufSurfaceImport` is the cross-process path;
    `NvBufSurfaceFromFd` only resolves fds registered in the SAME process).

    The imported surface's NVMAP backing lives in the producer's kernel state, so it is a valid GPU
    copy SOURCE but cannot be CPU-mapped here

    Returns `(lib, imported, local)`; the caller maps `local` and destroys both
    """
    if fd is None:
        raise RuntimeError("NVMM frame received without its dmabuf fd")

    lib = _load_nvbufsurface()
    params = _NvBufSurfaceMapParams.from_buffer_copy(handle)
    params.fd = ctypes.c_uint64(int(fd))
    imported = ctypes.c_void_p()
    rc = lib.NvBufSurfaceImport(ctypes.byref(imported), ctypes.byref(params))
    if rc != 0 or not imported:
        raise RuntimeError(f"NvBufSurfaceImport(fd={fd}) rc={rc}")
    imp = ctypes.cast(imported, ctypes.POINTER(_NvBufSurface)).contents
    imp.num_filled = imp.batch_size if imp.batch_size else 1

    cp = _NvBufSurfaceCreateParams()
    cp.gpu_id = 0
    cp.width = meta.width
    cp.height = meta.height
    cp.size = 0
    cp.is_contiguous = True
    # The producer's own colour format, not just "NV12"
    cp.color_format = int(params.color_format) or _nv_color_format(meta.format)
    cp.layout = 0  # NVBUF_LAYOUT_PITCH
    cp.mem_type = 0  # NVBUF_MEM_DEFAULT (SURFACE_ARRAY on Jetson)
    local = ctypes.c_void_p()
    rc = lib.NvBufSurfaceCreate(ctypes.byref(local), 1, ctypes.byref(cp))
    if rc != 0 or not local:
        lib.NvBufSurfaceDestroy(imported)
        raise RuntimeError(f"NvBufSurfaceCreate(local) rc={rc}")
    loc = ctypes.cast(local, ctypes.POINTER(_NvBufSurface)).contents
    loc.num_filled = 1

    # Pitch source: NvBufSurfaceCopy is a plain, bit-exact content copy. Block-linear source (nvvidconv's
    # NV12 default): Copy would move the tiled bytes as they are, so the VIC de-tiles it with a
    # transform into a surface of the SAME colour format, which is why Copy is preferred whenever it is valid
    if imp.surface_list[0].layout == 0:  # NVBUF_LAYOUT_PITCH
        e = lib.NvBufSurfaceCopy(ctypes.byref(imp), ctypes.byref(loc))
    else:
        e = lib.NvBufSurfTransform(
            ctypes.byref(imp),
            ctypes.byref(loc),
            ctypes.byref(_NvBufSurfTransformParams()),
        )
    if e != 0:
        lib.NvBufSurfaceDestroy(local)
        lib.NvBufSurfaceDestroy(imported)
        raise RuntimeError(f"importing the producer's surface into a local one failed (e={e})")
    return lib, imported, local


def _map_cpu(
    lib: Any,
    imported: Any,
    local: Any,
) -> tuple[tuple[int, int, int, int, bool], Callable[[], None]]:
    """The local surface as a CPU window: `(ptr0, pitch0, ptr1, pitch1, host=True)` and a close"""
    rc = lib.NvBufSurfaceMap(local, 0, -1, 2)  # NVBUF_MAP_READ_WRITE
    if rc != 0:
        lib.NvBufSurfaceDestroy(local)
        lib.NvBufSurfaceDestroy(imported)
        raise RuntimeError(f"NvBufSurfaceMap(local) rc={rc}")
    lib.NvBufSurfaceSyncForCpu(local, 0, -1)
    p = ctypes.cast(local, ctypes.POINTER(_NvBufSurface)).contents.surface_list.contents
    geom = (
        p.mapped_addr.addr[0] or 0,
        int(p.plane_params.pitch[0]),
        p.mapped_addr.addr[1] or 0,
        int(p.plane_params.pitch[1]),
        True,
    )

    def close() -> None:
        lib.NvBufSurfaceDestroy(imported)
        lib.NvBufSurfaceUnMap(local, 0, -1)
        lib.NvBufSurfaceDestroy(local)

    return geom, close


def _map_cuda(
    lib: Any,
    imported: Any,
    local: Any,
) -> tuple[tuple[int, int, int, int, bool], Callable[[], None]]:
    """The local surface as CUDA device memory through EGL interop: `(ptr0, pitch0, ptr1, pitch1, host=False)`
    and a close that waits for the consumer's kernels before it unregisters. Works for NV12 too"""
    torch.empty(1, device="cuda")  # makes torch's primary context current on this thread
    cu = _load_cuda_driver()
    local_s = ctypes.cast(local, ctypes.POINTER(_NvBufSurface)).contents

    def undo(res: Any | None) -> None:
        if res is not None:
            cu.cuGraphicsUnregisterResource(res)
        lib.NvBufSurfaceUnMapEglImage(local, 0)

    def fail(msg: str) -> RuntimeError:
        lib.NvBufSurfaceDestroy(local)
        lib.NvBufSurfaceDestroy(imported)
        return RuntimeError(msg)

    rc = lib.NvBufSurfaceMapEglImage(local, 0)
    if rc != 0:
        raise fail(f"NvBufSurfaceMapEglImage(local) rc={rc}")
    params = local_s.surface_list.contents
    res = ctypes.c_void_p()
    rc = cu.cuGraphicsEGLRegisterImage(ctypes.byref(res), params.mapped_addr.egl_image, 0)
    if rc != 0:
        undo(None)
        raise fail(f"cuGraphicsEGLRegisterImage rc={rc}")

    frame = _CuEglFrame()
    rc = cu.cuGraphicsResourceGetMappedEglFrame(ctypes.byref(frame), res, 0, 0)
    if rc != 0 or frame.frame_type != _CU_EGL_FRAME_TYPE_PITCH:
        undo(res)
        raise fail(
            f"EGL gives CUDA no pitch-linear pointer for the local surface (rc={rc} "
            f"frameType={frame.frame_type}); use memory_view='cpu'",
        )
    geom = (
        int(frame.p_pitch[0] or 0),
        int(params.plane_params.pitch[0]),
        int(frame.p_pitch[1] or 0) if frame.plane_count >= 2 else 0,
        int(params.plane_params.pitch[1]),
        False,
    )

    def close() -> None:
        cu.cuCtxSynchronize()  # the consumer's kernels read this surface; finish them first
        undo(res)
        lib.NvBufSurfaceDestroy(imported)
        lib.NvBufSurfaceDestroy(local)

    return geom, close


def _open_nvmm(
    meta: IpcFrameMeta,
    handle: bytes,
    fd: int | None,
    view: str = "cuda",
) -> tuple[tuple[int, int, int, int, bool], Callable[[], None]]:
    """Import the producer's surface and give the consumer a view of a local copy of it:
    `view="cuda"` a CUDA device pointer (EGL interop), `"cpu"` the CPU-mapped window.
    Returns `((ptr0, pitch0, ptr1, pitch1, host), close)`"""
    lib, imported, local = _import_to_local(meta, handle, fd)
    return (_map_cuda if view == "cuda" else _map_cpu)(lib, imported, local)


def _open_cuda(handle: bytes) -> tuple[int, Callable[[], None]]:
    """`cudaIpcOpenMemHandle` -> `(device_pointer, close)`"""
    lib, handle_t = _load_cudart()
    dev_ptr = ctypes.c_void_p()

    # from_buffer_copy rebuilds the 64-byte opaque handle; passed BY VALUE.
    rc = lib.cudaIpcOpenMemHandle(ctypes.byref(dev_ptr), handle_t.from_buffer_copy(handle), 1)
    if rc != 0:
        raise RuntimeError(f"cudaIpcOpenMemHandle rc={rc}")
    ptr = int(dev_ptr.value or 0)

    def close() -> None:
        rc = lib.cudaIpcCloseMemHandle(ctypes.c_void_p(ptr))
        if rc != 0:
            raise RuntimeError(f"cudaIpcCloseMemHandle rc={rc}")

    return ptr, close


class IpcConsumer:
    """Receive frames from an `IpcProducer` over one persistent connection (run this in its own,
    freshly exec'd process)::

    cons = IpcConsumer(path, pyzcgpu.detect_target())
    for frame in cons.frames(n):
        out = model(frame.to_torch())   # frame is released (and acked) when the loop advances
    """

    def __init__(
        self,
        socket_path: str,
        target: str,
        timeout_s: float = 15.0,
        memory_view: str = "cuda",
    ) -> None:
        self.path = socket_path
        self.target = target
        self.timeout_s = timeout_s
        self.memory_view = memory_view
        self._sock: socket.socket | None = None
        self._send_lock = threading.Lock()

    def connect(self, wait_s: float | None = None) -> socket.socket:
        """Connect to the producer (it listens from its start); retried for `wait_s` (default:
        `timeout_s`). Idempotent"""
        if self._sock is not None:
            return self._sock
        deadline = time.monotonic() + (self.timeout_s if wait_s is None else wait_s)
        while True:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                s.connect(self.path)
            except (FileNotFoundError, ConnectionRefusedError):
                s.close()
                if time.monotonic() > deadline:
                    raise ConnectionError("producer socket never appeared") from None
                time.sleep(0.02)
            else:
                s.settimeout(self.timeout_s)
                self._sock = s
                return s

    def _send(self, data: bytes) -> None:
        with self._send_lock:
            self.connect().sendall(data)

    def _ack(self, frame_id: int) -> None:
        self._send(_pack_ack(frame_id))

    def recv(self) -> IpcFrame:
        """Receive and map one frame (blocks until the producer sends)"""
        sock = self.connect()
        t_wait = time.perf_counter()
        # idle until the producer starts sending: kept apart from the work of receiving it
        if not select.select([sock], [], [], self.timeout_s)[0]:
            raise TimeoutError(f"no frame from the producer within {self.timeout_s} s")
        t0 = time.perf_counter()
        meta, handle = _read_frame(sock)
        fd = None
        if "pidfd" in meta.extra:
            try:
                fd = _pidfd_getfd(meta.extra["pidfd"]["pid"], meta.extra["pidfd"]["fd"])
            finally:  # tell the producer either way, or it keeps its ptrace grant until the timeout
                self._send(_pack_fds(meta.frame_id))

        t1 = time.perf_counter()
        try:
            if meta.target == "nvmm":
                geom, close = _open_nvmm(meta, handle, fd, self.memory_view)
            elif meta.target == "cuda":
                ptr, close = _open_cuda(handle)
                uv = meta.extra.get("uv_offset")
                geom = (ptr, meta.pitch0, 0 if uv is None else ptr + uv, meta.pitch1, False)
            else:
                raise RuntimeError(f"unknown target {meta.target!r}")
        finally:
            if fd is not None:
                os.close(fd)

        t2 = time.perf_counter()
        return IpcFrame(
            meta,
            *geom,
            close,
            self._ack,
            (t1 - t0) * 1e6,
            (t2 - t1) * 1e6,
            (t0 - t_wait) * 1e6,
        )

    def frames(self, n: int | None = None) -> Iterator[IpcFrame]:
        """Yield frames until `n` were received, or, with `n=None` (the default), for as long
        as the producer runs"""
        received = 0
        while n is None or received < n:
            try:
                frame = self.recv()
            except EOFError:
                return
            received += 1
            try:
                yield frame
            finally:
                frame.release()

    def close(self) -> None:
        """Close the connection (frames still held are released by the producer)"""
        if self._sock is not None:
            self._sock.close()
            self._sock = None
