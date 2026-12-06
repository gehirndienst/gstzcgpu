#!/usr/bin/env python3
# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0

"""What does zero-copy buy on a real detector, for every pixel format and hand-off

Same source, geometry, detector and encoder in every run; only the frame hand-off differs
  zerocopy  GPU buffer -> zcgpu sink -> torch view -> detector -> boxes in place -> zcgpu src
  cpucopy   the conventional path: GPU -> appsink -> numpy -> H2D -> detector -> D2H -> appsrc
  ipc       zerocopy across two processes

Each mode runs once per pixel format, and on the Jetson the zerocopy mode once per sink/source
memory view (cuda: EGL device pointers; cpu: the CPU window plus one H2D copy). The detector
always gets RGB: RGBA is a view, BGRx is flipped (a copy), GRAY8 is broadcast (a view), NV12 is
converted to RGB on the GPU by ``to_torch()`` (cpucopy converts after the upload)

Stages per frame, µs (the table shows p50 of acquire/model/emit/total and the p99 of total):
  acquire   frame -> tensor the detector can use (zerocopy: the view; cpucopy: map + numpy + H2D)
  model     the detector, synchronised
  post      boxes drawn into the frame (cpucopy: plus the D2H copy)
  emit      the result handed to the source element (zerocopy: inject's GPU copy)
  total     the whole callback
  rust_*    the elements' own timings (with stage messages on)
  ipc runs: export/send/hold on the producer; wait (idle until the next frame arrives, not in
            total), recv, open (map the frame), to_torch, model on the consumer

CLI:
  --target cuda|nvmm        backend (default: detect this host)
  --modes M [M ...]         zerocopy, cpucopy, ipc, or all (default: all)
  --formats F [F ...]       RGBA, BGRx, GRAY8, NV12, or all (default: all the target accepts;
                            GRAY8 is NVMM only)
  --memory-views V [V ...]  nvmm zerocopy only: cuda, cpu, or all (default: all). The CUDA
                            target has device memory only and ignores it
  --frames N                measured frames per run (default 300)
  --warmup N                frames dropped from the statistics at the start of each run (20)
  --model SPEC              torchvision:<fn> | ultralytics:<weights> | a TorchScript .pt/.ts
                            (default torchvision:fasterrcnn_mobilenet_v3_large_320_fpn)
  --half                    run the detector in fp16
  --fps N                   source frame rate (default 30)
  --stages                  also print every stage's p50/p99 per run
  --keep                    keep the encoder output files
  --json PATH               where to write the full results (default ~/gstzcgpu-e2e/bench-<target>.json)

Exit 0 iff every run delivered at least 90% of its frames without errors, no tensor that
should alias its buffer did not, and every non-IPC run kept at least half the rate it can reach

example:
   `just test-bench --target cuda -- --formats RGBA NV12 --modes zerocopy cpucopy --frames 120`
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import pyzcgpu
import pyzcgpu_helpers

MODES = ("zerocopy", "cpucopy", "ipc")
VIEWS = ("cuda", "cpu")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--target", choices=["cuda", "nvmm"], default=None)
ap.add_argument("--modes", nargs="+", choices=[*MODES, "all"], default=["all"])
ap.add_argument("--formats", nargs="+", choices=[*pyzcgpu.FORMATS, "all"], default=["all"])
ap.add_argument("--memory-views", nargs="+", choices=[*VIEWS, "all"], default=["all"])
ap.add_argument("--frames", type=int, default=300)
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--model", default=pyzcgpu_helpers.DEFAULT_MODEL)
ap.add_argument("--half", action="store_true")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--stages", action="store_true")
ap.add_argument("--keep", action="store_true")
ap.add_argument("--json", default=None)
args = ap.parse_args()

target = args.target or pyzcgpu.detect_target()
accepted = pyzcgpu.get_formats(target)
formats = accepted if "all" in args.formats else tuple(args.formats)
if rejected := [f for f in formats if f not in accepted]:
    sys.exit(f"{target} does not take {', '.join(rejected)} (it takes {', '.join(accepted)})")
modes = MODES if "all" in args.modes else tuple(dict.fromkeys(args.modes))
views = VIEWS if "all" in args.memory_views else tuple(dict.fromkeys(args.memory_views))

w, h = pyzcgpu_helpers.default_size(target)
base = pyzcgpu_helpers.BenchConfig(target, w, h, args.frames, args.warmup, args.fps, args.half, args.model)

pyzcgpu_helpers.WORKDIR.mkdir(exist_ok=True)
pyzcgpu.init_cuda()
detector = pyzcgpu_helpers.load_detector(args.model, half=args.half)
pyzcgpu_helpers.warmup(detector, w, h)

results = []
for fmt in formats:
    for mode in modes:
        # the memory view is a choice only for nvmm zerocopy; every other run has one hand-off
        for view in views if (mode == "zerocopy" and target == "nvmm") else (None,):
            cfg = replace(base, fmt=fmt, memory_view=view)
            prefix = str(pyzcgpu_helpers.WORKDIR / f"bench-{target}-{fmt}-{mode}-{view or 'default'}")
            result = pyzcgpu_helpers.run_mode(mode, cfg, detector, prefix)
            print(f"done: {result.label}  fps={result.fps:.1f}  errors={len(result.errors)}", flush=True)
            results.append(result)
            if not args.keep:
                pyzcgpu_helpers.clean_outputs(prefix)

host = pyzcgpu_helpers.host_info(target) | {
    "model": detector.name,
    "weights": detector.weights,
    "size": [w, h],
}

summary = pyzcgpu_helpers.summarize(results, host)
print(pyzcgpu_helpers.render_table(summary, stages=args.stages))

out = args.json or str(pyzcgpu_helpers.WORKDIR / f"bench-{target}.json")
Path(out).write_text(json.dumps(summary, indent=2))
print(f"json: {out}")

sys.exit(0 if pyzcgpu_helpers.bench_ok(results, base) else 1)
