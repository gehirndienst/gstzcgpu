#!/usr/bin/env python3
# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""IPC consumer: receive zero-copy GPU frames from ipc_producer.py, wrap each as a tensor,
optionally run the detector, release (close the mapping, then ACK). With ``--frames 0`` it runs
for as long as the producer does and exits when the producer closes the connection."""

import argparse
import json
import sys

import pyzcgpu
import pyzcgpu_helpers

ap = argparse.ArgumentParser()
# fmt: off
ap.add_argument("--target", choices=["cuda", "nvmm"], default=None, help="default: detect")
ap.add_argument("--frames", type=int, default=5, help="frames to take; 0 = until the producer stops")
ap.add_argument("--socket-path", required=True)
ap.add_argument("--memory-view", choices=["cpu", "cuda"], default=None, help="NVMM: CUDA device memory (default) or the CPU window")  # noqa: E501
ap.add_argument("--detect", default=None, help="detector spec (see pyzcgpu_helpers.load_detector)")
ap.add_argument("--half", action="store_true")
ap.add_argument("--raw-stages", action="store_true", help="full per-frame stage lists (for bench.py)")
# fmt: on
args = ap.parse_args()

detector = pyzcgpu_helpers.load_detector(args.detect, half=args.half) if args.detect else None
frames = args.frames or None

consumer = pyzcgpu.IpcConsumer(
    args.socket_path,
    args.target or pyzcgpu.detect_target(),
    **({"memory_view": args.memory_view} if args.memory_view else {}),
)
consumer.connect()
report = pyzcgpu_helpers.recv_ipc(consumer, frames, detector)
consumer.close()

if not args.raw_stages:
    report["stages"] = {k: pyzcgpu.percentiles(v) for k, v in report["stages"].items() if v}
print(json.dumps({"consumer": report}, indent=None if args.raw_stages else 2))
sys.exit(0 if report["ok"] else 1)
