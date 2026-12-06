#!/usr/bin/env python3
# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""End-to-end acceptance of the zero-copy round trip, with the negative cases.

    videotestsrc -> GPU -> zcgpu sink --(callback: edit the tensor in place)--> zcgpu src -> encoder

Per frame the callback takes a zero-copy tensor (``strict`` asserts ``data_ptr() == ptr0``), paints a
frame-id marker block (or runs ``--model``) and injects it. Afterwards the output
JPEGs must carry each frame's marker. Prints a JSON verdict; exit 0 iff ok

  --caps-format I420 --expect-reject   the sink must refuse an unsupported format
  --slow-policy drop --slow-worker-ms 200 --sink-only   a slow consumer must drop, not stall
  --hold-shutdown                      stop with frames held and never released: must not hang
"""

import argparse
import json
import signal
import sys
import time

import torch

import pyzcgpu
import pyzcgpu_helpers

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
# fmt: off
ap.add_argument("--target", choices=["cuda", "nvmm"], default="cuda")
ap.add_argument("--frames", type=int, default=300)
ap.add_argument("--width", type=int, default=None, help="default 128, nvmm 1280 (VPU floor)")
ap.add_argument("--height", type=int, default=None, help="default 128 (cuda) / 720 (nvmm)")
ap.add_argument("--format", choices=["RGBA", "NV12"], default="RGBA", dest="fmt")
ap.add_argument("--model", default=None, help="TorchScript (.pt) model instead of the R-channel shift")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--memory-view", choices=["cpu", "cuda"], default=None, help="nvmm: cpu window or cuda device pointer (EGL); default: the elements' default (cuda)")  # noqa: E501
ap.add_argument("--slow-policy", choices=["wait", "drop"], default="wait", help="the sink's slow-policy; wait = block the source, drop = drop frames")  # noqa: E501
ap.add_argument("--max-in-flight", type=int, default=None, help="default 4; nvmm 2 (below nvvidconv's pool of 4)")  # noqa: E501
ap.add_argument("--slow-worker-ms", type=int, default=0, help="release one frame per N ms (drop test)")
ap.add_argument("--hold-shutdown", action="store_true", help="never release; shutdown must not hang")
ap.add_argument("--caps-format", default=None, help="format fed to the sink (default: --format)")
ap.add_argument("--expect-reject", action="store_true", help="the sink must reject the caps; exit 0 if it does")  # noqa: E501
ap.add_argument("--sink-only", action="store_true", help="no transform, no inject (drop-policy test)")
ap.add_argument("--stage-messages", action="store_true", help="include the elements' rust_* stage timings")
ap.add_argument("--keep", action="store_true", help="keep the output files")
# fmt: on
args = ap.parse_args()

nvmm = args.target == "nvmm"
w, h = args.width or (1280 if nvmm else 128), args.height or (720 if nvmm else 128)
pyzcgpu_helpers.WORKDIR.mkdir(exist_ok=True)
prefix = str(pyzcgpu_helpers.WORKDIR / f"out-{args.target}-{args.fmt.lower()}")
pyzcgpu_helpers.clean_outputs(prefix)
verdict = dict(target=args.target, fmt=args.fmt, size=(w, h), fps=args.fps, out_prefix=prefix)
drop_test = bool(args.slow_worker_ms) or args.slow_policy == "drop"
verdict |= dict(expect_reject=args.expect_reject, drop_test=drop_test)

pair = pyzcgpu_helpers.zerocopy_pair(args.target, w, h, args.fmt, prefix, args.fps, sink_fmt=args.caps_format)
try:  # a caps rejection surfaces as a parse failure: that IS the reject test's expected outcome
    bridge = pyzcgpu.Bridge(
        pair.sink,
        None if args.sink_only or args.hold_shutdown or args.expect_reject else pair.src,
        target=args.target,
        stage_messages=args.stage_messages,
        auto_release=not (args.slow_worker_ms or args.hold_shutdown),
    )
except Exception as e:  # noqa: BLE001
    print(json.dumps(summary := pyzcgpu_helpers.e2e_summary(None, reject_error=str(e), **verdict), indent=2))
    sys.exit(0 if summary["ok"] else 1)

bridge.sink.slow_policy = args.slow_policy
if args.memory_view:  # else leave the elements' default
    bridge.sink.memory_view = args.memory_view
    if bridge.source is not None:
        bridge.source.memory_view = args.memory_view
bridge.sink.max_in_flight = 1 if args.hold_shutdown else args.max_in_flight or (2 if nvmm else 4)
model = torch.jit.load(args.model) if args.model else None
pending = []


@bridge.on_frame
def step(frame: pyzcgpu.Frame, inject: pyzcgpu.Inject) -> None:
    if args.hold_shutdown:
        return
    if args.slow_worker_ms:  # record only; the worker releases later (a held frame is never evicted)
        pending.append(frame.frame_id)
        return
    if args.sink_only:
        return
    tensor = frame.to_torch(strict=True)
    if model is not None:
        out = model(tensor)
    else:
        pyzcgpu_helpers.mark_frame(tensor, frame.frame_id)
        out = tensor
    inject(out, pts=frame.pts, duration=frame.duration)  # the output keeps the input timestamps


if args.slow_worker_ms:
    pyzcgpu_helpers.release_slowly(bridge, pending, args.slow_worker_ms)

if args.hold_shutdown:  # wait policy, one slot, nothing released: render() blocks, then we stop
    signal.alarm(30)  # a hang is the failure this test exists for
    t0 = time.monotonic()
    bridge.run(duration=2)
    took = time.monotonic() - t0
    print(json.dumps({"ok": took < 6, "run_s": round(took, 2), **verdict}, indent=2))
    sys.exit(0 if took < 6 else 1)

stats = bridge.run(frames=args.frames)

summary = pyzcgpu_helpers.e2e_summary(stats, **verdict)
print(json.dumps(summary, indent=2))
if not args.keep:
    pyzcgpu_helpers.clean_outputs(prefix)

sys.exit(0 if summary["ok"] else 1)
