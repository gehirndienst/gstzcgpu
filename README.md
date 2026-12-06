# gstzcgpu

Zerocopy GStreamer <-> Python GPU frame bridge

One Rust GStreamer plugin exposes sink/source element pairs for NVMM (Jetson) and CUDA that hand GPU frames to Python as raw pointers and take them back. The Python side is one module that turns the frame into a PyTorch tensor or export via DLPack aliasing the GStreamer buffer. A model runs on it, and the edited frame goes back into the GStreamer pipeline

The elements themselves:

| elements | role | caps | backend |
|---|---|---|---|
| `zcgpucudasink` / `zcgpucudasrc` | sink / source | `video/x-raw(memory:CUDAMemory), format={NV12,RGBA,BGRx}` | `--features cuda` |
| `zcgpunvmmsink` / `zcgpunvmmsrc` | sink / source | `video/x-raw(memory:NVMM), format={NV12,RGBA,BGRx,GRAY8}` | `--features nvmm` |

## Zerocopy

Zerocopy = no GPU-to-CPU, no any pixel copy on the way to the model. The result going back is always one copy (GPU-to-GPU by default, up to 0.3 ms per 720p frame); zerocopy injection so far deferred because this last copy is very cheap

| target / format | frame into torch (default) | result out (`inject`) |
|---|---|---|
| CUDA, RGBA / BGRx | zerocopy CUDA tensor | GPU-to-GPU copy (`src/cuda.rs`) |
| CUDA, NV12 | zerocopy planes (`frame.planes()`); `to_torch() / __dlpack__()` builds RGB on the GPU (~0.25 ms at 720p) | RGB-to-NV12 on the GPU + copy |
| NVMM, RGBA / BGRx / GRAY8 | zerocopy CUDA tensor (EGL interop, `memory-view=cuda`, default) | GPU-to-GPU copy (`src/nvmm_egl.rs`) |
| NVMM, NV12 (needs `nvvidconv bl-output=false`) | zerocopy planes; `to_torch() / __dlpack__()` builds RGB on the device (~1.1 - 1.5 ms) | RGB-to-NV12 on the GPU + copy (`src/nvmm.rs`) |
| NVMM, `memory-view=cpu` | writable CPU window; a GPU model pays the H2D copy (~2 ms at 720p) | CPU copy |
| IPC, CUDA | zerocopy CUDA tensor in the consumer | - |
| IPC, NVMM | CUDA tensor over a **local copy** of the surface (the imported one cannot be mapped); `memory_view="cpu"` gives the CPU window | - |

# Build & Run

## Requirements

OS: only MAC and Debian-like Linux distros are supported:
  - Debian 12+ / Ubuntu 24.04+ (or 22.04 with backports) or macOS 14+
  - Jetson: JetPack 6.x or 7.x

Runtime deps:
- GStreamer >= 1.20
- Rust >= 1.92
- [`just`](https://github.com/casey/just) >= 1.46 for the recipes

if CUDA:
- CUDA backend: NVIDIA GPU with CUDA IPC, `gst-plugins-bad`s `cuda*` elements

if NVMM:
- NVMM backend: Jetson, JetPack 6.x or 7.x (`nvv4l2*` / `nvvidconv` elements)

Python setup: see [below](#python-setup)

## Build & install the Rust-based GStreamer plugin

Run the recipes on the machine where you want the elements to do the final work. To copy source to another machine, pass its SSH destination to `just sync --host <user@host>` and then run the recipes on that machine

```bash
just build
just test
```

To install the plugin, choose the backend:

```bash
just install --features <cuda|nvmm>
```

By default, this installs to GStreamer's plugin directory from `pkg-config`. If it isn't writable, use a user directory and set `GST_PLUGIN_PATH`:

```bash
just install --features <cuda|nvmm> --dir "$HOME/.local/lib/gstreamer-1.0"
export GST_PLUGIN_PATH="$HOME/.local/lib/gstreamer-1.0${GST_PLUGIN_PATH:+:$GST_PLUGIN_PATH}"
```

## Python setup

Install `uv` package and deps manager here: [https://docs.astral.sh/uv/getting-started/installation/](https://docs.astral.sh/uv/getting-started/installation/)

Then

```bash
just py
```

This prepares the environment, installs prerequisites with brew or apt on and uses JetPack's system Python packages on Jetson. Jetson also needs NVIDIA-compatible `torch` and `torchvision` installed

GPU test recipes use the same environment

## Quickstart

```python
import pyzcgpu
import pyzcgpu_helpers

def main():
    target = pyzcgpu.detect_target()  # "cuda" or "nvmm"
    width, height = pyzcgpu_helpers.default_size(target)
    gst_pair = pyzcgpu_helpers.zerocopy_pair(target, width, height, "RGBA", "quickstart")
    bridge = pyzcgpu.Bridge(gst_pair.sink, gst_pair.src, target=target)

    detector = pyzcgpu_helpers.load_detector(device="cuda") # load a torchvision detector on the GPU
    pyzcgpu_helpers.warmup(detector, width, height)

    @bridge.on_frame
    def on_step(frame: pyzcgpu.Frame, inject: pyzcgpu.Inject) -> None:
        image = frame.to_torch(strict=True) # GPU tensor, contiguous, RGBA, uint8
        boxes = detector(image)  # (N, 4) tensor on the same device
        pyzcgpu_helpers.draw_boxes(image, boxes)  # render detections on the GPU
        inject(image, pts=frame.pts, duration=frame.duration)  # send IP annotated frame downstream

    bridge.run(frames=300)  # process 300 frames, then stop

if __name__ == "__main__":
    main()
```

**Model output:** The models usually return boxes, labels, masks, embeddings. They may be neededed to be rendered on a frame (here in example we render the boxes) or not. Also, an image-to-image model can inject its output instead, as a contiguous CUDA `uint8` tensor matching the source dimensions and format

**Throughput limitation:** The callback runs on the sink's streaming thread; the frame is released when it returns; so per-frame latency bounds throughput. This is a deliberate trade-off for now to avoid frame-lifetime and GPU-synchronization hazards; asynchronous inference would require explicit buffer ownership and stream synchronization

Full API and internals: [docs/python.md](docs/python.md)

## Recommendations

- **Use RGBA, BGRx or GRAY8 for a torch model** (GRAY8 on NVMM only): packed formats are zero-copy CUDA tensors on both targets; BGRx saves the channel swap for BGR-trained models; GRAY8 is a quarter of the bytes for monochrome. Let `cudaconvert`/`nvvidconv` do the YUV conversion - the VIC/GPU does it nearly for free; NV12 into torch costs a GPU conversion either way
- **On the Jetson keep both legs RGBA** and let `nvvidconv` (the VIC) convert to and from NV12. NV12 is for when you want the raw planes (`frame.planes()`, zerocopy)
- **Batching:** a batch of N frames is N separate zerocopy tensors; `torch.stack` copies them. NVIDIA batched surfaces are strided, not contiguous, so they cannot be one tensor either
- The default view is already the best per target; nothing needs tuning

## Examples

`python/examples/`:

| file | shows |
|---|---|
| `detect.py` | the minimal ip round trip: frame -> detector -> boxes drawn in place -> encoder |
| `e2e.py` | acceptance check of the round trip, plus the negative cases (`just test-e2e --target <cuda|nvmm>`) |
| `ipc_producer.py`, `ipc_consumer.py` | cross-process zero copy (`just test-ipc --target <cuda|nvmm>`; the producer can spawn the consumer) |
| `bench.py` | latency/throughput: zero-copy vs CPU copy vs IPC on a real detector (`just test-bench --target <cuda|nvmm>`) |

### IPC

`IpcProducer` holds each sink frame while it ships it over a 0600 same-uid Unix socket (CUDA: 64-byte IPC handle; NVMM: the surface's dmabuf fd, duplicated by the consumer with `pidfd_getfd`); the frame is released on the consumer's ACK. The consumer must be a fresh process - a forked CUDA child fails in the driver. Usage: [docs/python.md](docs/python.md#ipc-frames-to-another-process)

### Bench

`just test-bench --target <cuda|nvmm` runs `bench.py` on a real detector (`fasterrcnn_mobilenet_v3_large_320_fpn`) at 1280x720, 300 frames after warm-up, over everyformat x hand-off: our zerocopy, a cpucopy through cudadownload, appsink, or nvvidconv, ipc (separate consumer process). Per-frame total, p50 ms (fps). Use to check the GPU load and the cost of the last copy

## Docs

- [docs/cuda-pointer-model.md](docs/cuda-pointer-model.md), [docs/nvmm-pointer-model.md](docs/nvmm-pointer-model.md) - the pointer models
- [docs/python.md](docs/python.md) - the Python side: full API, how frames move, the rules that bit

## License

Copyright 2026 Nikita Smirnov. Licensed under the Apache License, Version 2.0; see [LICENSE](LICENSE)
