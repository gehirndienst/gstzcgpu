# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0
"""PyGObject is a system package and is absent on dev machines without GStreamer: install
an inert stand-in so `import pyzcgpu` works. Tests that need Gst/GLib behaviour patch
`pyzcgpu.Gst` / `pyzcgpu.GLib` themselves."""

import sys
import types

try:
    import gi  # noqa: F401
except ImportError:
    fake_gi = types.SimpleNamespace(require_version=lambda *_a: None)
    fake_repo = types.SimpleNamespace(
        GLib=types.SimpleNamespace(),
        Gst=types.SimpleNamespace(is_initialized=lambda: True),
    )
    fake_gi.repository = fake_repo
    sys.modules["gi"] = fake_gi  # pyright: ignore[reportArgumentType]
    sys.modules["gi.repository"] = fake_repo  # pyright: ignore[reportArgumentType]
