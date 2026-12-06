#!/usr/bin/env python3
# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""IPC producer: GStreamer GPU frames -> zcgpu sink -> one persistent Unix socket (CUDA: 64-byte IPC
handle; NVMM: dmabuf fd via pidfd_getfd). Each frame stays held in the sink until the consumer ACKs it.

    python examples/ipc_producer.py --frames 5 --spawn-consumer      5 frames, then stop
    python examples/ipc_producer.py --frames 0 --spawn-consumer      run until Ctrl-C

The consumer is always a fresh process (ipc_consumer.py), never a fork.
"""

import argparse
import json
import sys

import pyzcgpu
import pyzcgpu_helpers

ap = argparse.ArgumentParser()
# fmt: off
ap.add_argument("--target", choices=["cuda", "nvmm"], default=None, help="default: detect")
ap.add_argument("--frames", type=int, default=5, help="frames to send; 0 = until Ctrl-C (default 5)")
ap.add_argument("--spawn-consumer", action="store_true", help="run examples/ipc_consumer.py for you")
ap.add_argument("--socket-path", default=None, help="to connect your own consumer")
ap.add_argument("--format", choices=list(pyzcgpu.FORMATS), default="RGBA", dest="fmt")
ap.add_argument("--checksum", action="store_true", help="the producer sends the raw plane sums of each frame and the consumer verifies its bytes match")  # noqa: E501
ap.add_argument("--consumer-memory-view", choices=["cpu", "cuda"], default=None, help="NVMM consumer: map frames as CUDA device memory (default) or the CPU window")  # noqa: E501
# fmt: on
args = ap.parse_args()

target = args.target or pyzcgpu.detect_target()
w, h = pyzcgpu_helpers.default_size(target)
consumer_args = None
if args.spawn_consumer:
    consumer_args = ["--memory-view", args.consumer_memory_view] if args.consumer_memory_view else []

run = pyzcgpu_helpers.run_ipc(
    target,
    w,
    h,
    args.frames or None,
    consumer_args=consumer_args,
    socket_path=args.socket_path,
    checksum=args.checksum,
    fmt=args.fmt,
)

ok = run.producer["released"] >= max(args.frames, 1) and not run.errors
print(
    json.dumps(
        {"target": target, "released": run.producer["released"], "errors": run.errors, "ok": ok},
        indent=2,
    )
)
sys.exit(0 if ok else 1)
