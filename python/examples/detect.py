#!/usr/bin/env python3
# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import sys

import pyzcgpu
import pyzcgpu_helpers

ap = argparse.ArgumentParser()
ap.add_argument("--target", choices=["cuda", "nvmm"], default=None, help="default: detect")
ap.add_argument("--frames", type=int, default=120)
ap.add_argument("--model", default=pyzcgpu_helpers.DEFAULT_MODEL)
ap.add_argument("--half", action="store_true")
args = ap.parse_args()

target = args.target or pyzcgpu.detect_target()
w, h = pyzcgpu_helpers.default_size(target)
pyzcgpu_helpers.WORKDIR.mkdir(exist_ok=True)
pair = pyzcgpu_helpers.zerocopy_pair(target, w, h, "RGBA", str(pyzcgpu_helpers.WORKDIR / "detect"))
detector = pyzcgpu_helpers.load_detector(args.model, half=args.half)
pyzcgpu_helpers.warmup(detector, w, h)

bridge = pyzcgpu.Bridge(pair.sink, pair.src, target=target)


@bridge.on_frame
def step(frame: pyzcgpu.Frame, inject: pyzcgpu.Inject) -> None:
    tensor = frame.to_torch(strict=True)  # a view of the GStreamer buffer, not a copy
    pyzcgpu_helpers.draw_boxes(tensor, detector(tensor))  # draw the boxes in-place
    inject(tensor, pts=frame.pts, duration=frame.duration)  # same memory, same timestamps


stats = bridge.run(frames=args.frames)
print(json.dumps({"model": detector.name, "weights": detector.weights, **stats.summary()}, indent=2))
sys.exit(0 if stats.frames >= args.frames and not stats.errors else 1)
