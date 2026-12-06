# Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
# SPDX-License-Identifier: Apache-2.0
import ctypes
from typing import cast

import numpy as np
import pytest
import torch

from pyzcgpu import Frame, Sink, _export_dlpack, nv12_to_rgb, rgb_to_nv12


def test_rgba_contiguous_cai():
    f = Frame(1, "RGBA", 4, 2, ptr0=0x1000, pitch0=16)
    cai = f.__cuda_array_interface__
    assert cai["shape"] == (2, 4, 4)
    assert cai["typestr"] == "|u1"
    assert cai["data"] == (0x1000, False)
    assert cai["strides"] == (16, 4, 1)
    assert f.shape == (2, 4, 4)


def test_rgba_padded_cai_expresses_the_pitch_as_strides():
    f = Frame(1, "RGBA", 4, 2, ptr0=0x1000, pitch0=32)
    assert f.__cuda_array_interface__["strides"] == (32, 4, 1)


def test_host_frame_is_not_cuda_memory():
    f = Frame(1, "RGBA", 4, 2, ptr0=0x1000, pitch0=16, host_memory=True)
    with pytest.raises(AttributeError, match="NVMM"):
        _ = f.__cuda_array_interface__


@pytest.mark.parametrize(("fmt", "channels"), [("RGBA", 4), ("BGRx", 4), ("GRAY8", 1)])
def test_packed_formats_shape_and_strides_follow_the_channel_count(fmt, channels):
    f = Frame(1, fmt, 4, 2, ptr0=0x1000, pitch0=32)
    assert f.shape == (2, 4, channels)
    cai = f.__cuda_array_interface__
    assert cai["shape"] == (2, 4, channels)
    assert cai["strides"] == (32, channels, 1)


def test_gray8_host_tensor_is_a_zero_copy_view_with_the_pitch():
    buf = (ctypes.c_uint8 * 32)(*range(32))
    f = Frame(1, "GRAY8", 4, 2, ptr0=ctypes.addressof(buf), pitch0=16, host_memory=True)
    t = f.to_torch(strict=True)
    assert tuple(t.shape) == (2, 4, 1)
    assert t[1, :, 0].tolist() == [16, 17, 18, 19]  # row 1 starts one pitch in


def test_nv12_cai_is_y_plane():
    f = Frame(1, "NV12", 4, 2, ptr0=0x1000, pitch0=4, ptr1=0x2000, pitch1=4)
    assert f.__cuda_array_interface__["shape"] == (2, 4)
    assert f.shape == (2, 4, 3)


def test_bad_format_and_null_ptr():
    with pytest.raises(ValueError, match="unsupported format"):
        Frame(1, "I420", 4, 2, ptr0=0x1000, pitch0=4)
    with pytest.raises(ValueError, match="non-zero"):
        Frame(1, "RGBA", 4, 2, ptr0=0, pitch0=16)


def test_release_requires_sink():
    f = Frame(1, "RGBA", 4, 2, ptr0=0x1000, pitch0=16)
    with pytest.raises(RuntimeError, match="no sink"):
        f.release()


def test_context_manager_releases_via_sink():
    class FakeSink:
        def __init__(self):
            self.released = []

        def release(self, frame_id):
            self.released.append(frame_id)

    s = FakeSink()
    with Frame(7, "RGBA", 4, 2, ptr0=0x1000, pitch0=16) as f:
        f.sink = s  # pyright: ignore[reportAttributeAccessIssue]
    assert s.released == [7]


# -- to_torch over real host memory (torch CPU is enough; no GPU) -------------


def _host_frame(nbytes):
    buf = (ctypes.c_uint8 * nbytes)()
    for i in range(nbytes):
        buf[i] = i % 251
    return buf, ctypes.addressof(buf)


def test_rgba_to_torch_host_is_zero_copy_with_pitch_padding():
    buf, ptr = _host_frame(32 * 2)
    f = Frame(1, "RGBA", 4, 2, ptr0=ptr, pitch0=32, host_memory=True)
    t = f.to_torch(strict=True)
    assert t.shape == (2, 4, 4) and t.dtype == torch.uint8
    assert t.data_ptr() == ptr
    assert t[1, 0, 0].item() == buf[32]  # row 1 starts at the pitch, not at w*4
    t[0, 0, 0] = 200  # writable alias of the buffer
    assert buf[0] == 200


def test_nv12_to_torch_host_gives_rgb():
    y = (ctypes.c_uint8 * 32)(*([128] * 32))  # 4x8? (h=4,w=8) pitch 8
    uv = (ctypes.c_uint8 * 16)(*([128] * 16))  # (h/2=2, w=8)
    f = Frame(
        1,
        "NV12",
        8,
        4,
        ptr0=ctypes.addressof(y),
        pitch0=8,
        ptr1=ctypes.addressof(uv),
        pitch1=8,
        host_memory=True,
    )
    t = f.to_torch()
    assert t.shape == (4, 8, 3) and t.dtype == torch.uint8
    # neutral chroma, mid luma -> grey (R == G == B)
    assert torch.equal(t[..., 0], t[..., 1]) and torch.equal(t[..., 1], t[..., 2])


def test_to_torch_rejects_bad_geometry():
    pytest.importorskip("torch")
    f = Frame(1, "RGBA", 4, 2, ptr0=0x1000, pitch0=8, host_memory=True)  # pitch < w*4
    with pytest.raises(ValueError, match="pitch"):
        f.to_torch()
    g = Frame(1, "RGBA", 100000, 2, ptr0=0x1000, pitch0=400000, host_memory=True)
    with pytest.raises(ValueError, match="implausible"):
        g.to_torch()


def test_rgb_nv12_roundtrip_is_close():
    h, w = 32, 48
    rgb = torch.zeros((h, w, 3), dtype=torch.uint8)
    rgb[:16, :16] = torch.tensor(
        [200, 0, 0],
        dtype=torch.uint8,
    )  # block-aligned: chroma subsampling is lossless
    rgb[16:, :] = torch.tensor([30, 120, 140], dtype=torch.uint8)
    nv12 = rgb_to_nv12(rgb)
    assert nv12.shape == (h * 3 // 2, w) and nv12.is_contiguous()
    back = nv12_to_rgb(nv12[:h], nv12[h:])
    assert (back.to(torch.int16) - rgb.to(torch.int16)).abs()[4:12, 4:12].max() <= 4


def test_rgb_to_nv12_rejects_odd_size():
    with pytest.raises(ValueError, match="even"):
        rgb_to_nv12(torch.zeros((5, 4, 3), dtype=torch.uint8))


class _RecordingSink:
    def __init__(self):
        self.released = []

    def release(self, frame_id):
        self.released.append(frame_id)


def _held_frame() -> tuple[Frame, _RecordingSink]:
    f = Frame(7, "RGBA", 4, 2, ptr0=0x1000, pitch0=16)
    rec = _RecordingSink()
    f.sink = cast("Sink", rec)  # the frame only calls .release(frame_id) on it
    return f, rec


def test_released_frame_refuses_to_alias_the_buffer_again():
    f, _ = _held_frame()
    f.release()
    assert f.released
    with pytest.raises(RuntimeError, match="released"):
        f.to_torch()
    with pytest.raises(RuntimeError, match="released"):
        _ = f.__cuda_array_interface__


def test_frame_release_is_idempotent():
    f, rec = _held_frame()
    f.release()
    f.release()
    assert rec.released == [7]  # the element would warn about an unknown id the second time


def test_context_manager_releases_once_even_after_an_explicit_release():
    f, rec = _held_frame()
    with f:
        f.release()
    assert rec.released == [7]


def test_planes_of_a_host_nv12_frame_are_zero_copy_views_with_their_pitches():
    w, h, pitch = 4, 2, 8
    y = (ctypes.c_uint8 * (pitch * h))(*range(pitch * h))
    uv = (ctypes.c_uint8 * (pitch * h // 2))(*range(100, 100 + pitch * h // 2))
    f = Frame(1, "NV12", w, h, ptr0=ctypes.addressof(y), pitch0=pitch,
              ptr1=ctypes.addressof(uv), pitch1=pitch, host_memory=True)  # fmt: skip
    yt, uvt = f.planes()
    assert tuple(yt.shape) == (2, 4) and yt.data_ptr() == ctypes.addressof(y)
    assert yt[1].tolist() == [8, 9, 10, 11]  # row 1 starts one pitch in
    assert tuple(uvt.shape) == (1, 2, 2) and uvt.data_ptr() == ctypes.addressof(uv)
    assert uvt[0, :, 0].tolist() == [100, 102] and uvt[0, :, 1].tolist() == [101, 103]  # U, V


def test_planes_of_a_packed_frame_is_the_to_torch_view():
    buf = (ctypes.c_uint8 * 32)(*range(32))
    f = Frame(1, "RGBA", 2, 2, ptr0=ctypes.addressof(buf), pitch0=16, host_memory=True)
    (only,) = f.planes()
    assert only.data_ptr() == f.to_torch().data_ptr() and tuple(only.shape) == (2, 2, 4)


def test_planes_after_release_raise():
    buf = (ctypes.c_uint8 * 32)()
    f = Frame(1, "RGBA", 2, 2, ptr0=ctypes.addressof(buf), pitch0=16, host_memory=True)
    f.released = True
    with pytest.raises(RuntimeError):
        f.planes()


def test_dlpack_shares_the_buffer_of_a_packed_frame():
    buf = (ctypes.c_uint8 * 32)(*range(32))
    f = Frame(1, "RGBA", 2, 2, ptr0=ctypes.addressof(buf), pitch0=16, host_memory=True)
    assert f.__dlpack_device__()[0] == 1  # kDLCPU: the NVMM CPU window
    t = torch.from_dlpack(f)
    a = np.from_dlpack(f)
    assert t.data_ptr() == ctypes.addressof(buf) and tuple(a.shape) == (2, 2, 4)
    buf[16] = 222  # row 1, pixel 0, channel 0: both consumers see the buffer itself
    assert int(t[1, 0, 0]) == 222 and int(a[1, 0, 0]) == 222


def test_dlpack_refuses_nv12_and_points_at_planes():
    y = (ctypes.c_uint8 * 8)()
    uv = (ctypes.c_uint8 * 4)()
    f = Frame(1, "NV12", 4, 2, ptr0=ctypes.addressof(y), pitch0=4,
              ptr1=ctypes.addressof(uv), pitch1=4, host_memory=True)  # fmt: skip
    with pytest.raises(TypeError, match="planes"):
        torch.from_dlpack(f)
    yt, _uvt = f.planes()
    assert torch.from_dlpack(yt).data_ptr() == ctypes.addressof(y)  # each plane exports


def test_dlpack_after_release_raises():
    buf = (ctypes.c_uint8 * 32)()
    f = Frame(1, "RGBA", 2, 2, ptr0=ctypes.addressof(buf), pitch0=16, host_memory=True)
    f.released = True
    with pytest.raises(RuntimeError, match="released"):
        f.__dlpack__()


def test_dlpack_retries_without_max_version_for_an_older_torch():
    class OldTensor:  # torch 2.4: __dlpack__(stream=None) only
        def __dlpack__(self, stream=None):
            return ("capsule", stream)

    assert _export_dlpack(OldTensor(), {"stream": 5, "max_version": (1, 0)}) == ("capsule", 5)  # pyright: ignore[reportArgumentType]
    with pytest.raises(TypeError):
        _export_dlpack(OldTensor(), {"bogus": 1})  # pyright: ignore[reportArgumentType]
