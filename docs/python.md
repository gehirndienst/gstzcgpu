# Python side: `pyzcgpu`

The library is one file (`python/pyzcgpu.py`); `python/pyzcgpu_helpers.py` is scaffolding for the examples only

Public names are documented below; underscore names are the wire protocol, ctypes mirrors of NVIDIA structs and OS plumbing, and can change in any release

## The shortest program

```python
import pyzcgpu
from pyzcgpu import Frame, Inject

target = pyzcgpu.detect_target()            # "cuda" or "nvmm"
sink, src = pyzcgpu.get_elements(target)    # element factory names
bridge = pyzcgpu.Bridge(
    f"videotestsrc ! nvvidconv ! video/x-raw(memory:NVMM),format=RGBA ! {sink} name=zsink",
    f"{src} name=zsrc width=1280 height=720 format=RGBA ! nvvidconv ! nvv4l2h264enc ! fakesink",
    target=target,
)

@bridge.on_frame
def step(frame: Frame, inject: Inject) -> None:
    t = frame.to_torch()                    # zero-copy tensor over the buffer
    t[..., 0] = 255                         # edit in place
    inject(t, pts=frame.pts)                # the source copies it GPU to GPU and pushes it

stats = bridge.run(frames=300)
print(stats.summary())
```

The callback runs on the sink's streaming thread; the frame is released when it returns (`auto_release=True`). Finish all GPU work on the frame before returning

## Layers

| layer | what it does |
|---|---|
| elements (Rust) | hand out frames as pointers (`frame-ready`), hold them until `release-frame`, take a pointer back (`inject-pointer`), export IPC handles (`get-frame-export`) |
| `Sink`, `Source` | typed wrappers over those elements' signals and properties |
| `Frame` | the pointers as a Torch tensor |
| `Bridge` | two pipelines, one callback, one main loop, timing, shutdown |
| IPC | `IpcProducer` / `IpcConsumer` / `IpcFrame`: one persistent connection, frames one way, `FDS` / `ACK` back |

`pyzcgpu.py` imports `gi`, `torch` and `numpy` at the top: frames *are* tensors, so torch is a hard dependency

## Run the GPU examples

Run the recipes on the GPU host from the project directory with `just` installed.
If you need to copy the source tree from your workstation, use
`just sync --host user@gpu-host` to copy it to `~/gstzcgpu`. The recipes build
the plugin and set `GST_PLUGIN_PATH` and `PYTHONPATH` for the examples.

```bash
just test-e2e --target cuda -- --frames 300
just test-ipc --target cuda -- --format NV12 --checksum
just test-bench --target cuda -- --formats RGBA NV12 --modes zerocopy cpucopy
```

Use `--target nvmm` on a Jetson. Everything after `--` goes to the Python example.

## Public API

### Module level

| name | what |
|---|---|
| `get_elements(target)` | `(sink, source)` element factory names, e.g. `("zcgpunvmmsink", "zcgpunvmmsrc")` |
| `get_formats(target)` | the formats that target's elements accept (no `GRAY8` on `cuda`) |
| `FORMATS`, `PACKED_CHANNELS` | pixel formats `RGBA`, `BGRx`, `GRAY8` (NVMM only), `NV12`; bytes per pixel of the packed ones |
| `init_gst()` | `Gst.init` once with `$ZCGPU_PLUGIN_PATH` (default `~/gstzcgpu/target/release`) on the plugin path; idempotent |
| `detect_target()` | `nvmm` on a Jetson, `cuda` on a CUDA host, else an error |
| `init_cuda()` | CUDA primary context on the calling thread; `Bridge.run` does it for you |
| `nv12_to_rgb(y, uv)` / `rgb_to_nv12(rgb)` | BT.601 limited-range conversion on the tensors' device; exact inverses |
| `percentiles(values)`, `plane_checksum(...)` | µs stats; raw plane byte sums (the IPC integrity check) |
| `ZeroCopyError` | raised by `to_torch(strict=True)` when the tensor does not alias the buffer |

### `Frame`

One frame the sink holds; built for you by `Sink.on_frame` / `Bridge`.

| member | what |
|---|---|
| `frame_id`, `format`, `w`, `h`, `pts`, `duration` | identity, geometry, timestamps in ns (`None` if the buffer had none) |
| `ptr0`, `pitch0`, `ptr1`, `pitch1` | plane pointers and pitches (`ptr1` = 0 for packed formats) |
| `host_memory` | `False`: device memory (CUDA; NVMM in the default `memory_view="cuda"`). `True`: the NVMM CPU window |
| `shape` | shape of `to_torch()`: `(h, w, channels)`; NV12 gives `(h, w, 3)` RGB |
| `planes()` | zero-copy tensors of the raw planes: packed `((h, w, channels),)`, NV12 `(Y (h, w), UV (h/2, w/2, 2))` - no RGB conversion |
| `to_torch(strict=False)` | packed: a zero-copy view (`strict=True` raises `ZeroCopyError` unless `data_ptr() == ptr0`). NV12: a **new** RGB tensor built on the planes' device |
| `__cuda_array_interface__` | CAI v3 of the first plane (CuPy / Numba / `torch.as_tensor`); raises on a CPU window |
| `__dlpack__()` | DLPack export of a packed frame (zero-copy); NV12 raises `TypeError`, export `planes()` instead |
| `release()`, `with frame:` | give the buffer back (idempotent); after it, the frame refuses new views and old tensors point at recycled memory - do not use them |

### `Sink` and `Source`

`Sink(element)` / `Source(element)`, `.element`, `.target`. The element properties
(width, height, format, pool-size, timeout, ...) are set in the pipeline string; see
the README's property table.

| member | what |
|---|---|
| `Sink.on_frame(callback)` | connect `callback(frame)` to `frame-ready` (streaming thread); you release |
| `Sink.release(frame or frame_id)` | `release-frame` |
| `Sink.drops`, `Sink.max_in_flight` | frames the drop policy skipped; frames Python may hold at once |
| `Sink.slow_policy` | `"wait"` (default) or `"drop"` when the queue is full |
| `Sink.memory_view` | NVMM: `"cuda"` (default) or `"cpu"`; ignored on CUDA |
| `Sink.stage_messages`, `Source.stage_messages` | per-frame Rust timings as `zcgpu-stage` bus messages |
| `Sink.size_upstream_pool()` | under `drop`, raise a directly upstream `nvvidconv`'s pool to `max_in_flight + 2` so the policy can act |
| `Sink.on_error` | optional `callable(str)` for frames that could not be wrapped |
| `Source.inject(obj, pts, duration) -> int` | copy `obj` (contiguous tensor, CAI object or int pointer) into a pool buffer and push it; returns the pointer used. For an NV12 source pass `(h, w, 3)` RGB: converted to NV12 here on the GPU (CPU only in the nvmm `cpu` view) |
| `Source.memory_view`, `Source.gpu_id` | NVMM: `"cuda"` (default) / `"cpu"`; CUDA device of the pool (NVMM: only 0) |

### `Bridge`

`Bridge(sink_pipeline, src_pipeline | None, *, target, sink_name="zsink", src_name="zsrc", stage_messages=False, auto_release=True, raw_sink=False)`

| member | what |
|---|---|
| `on_frame(fn)` | the callback `fn(frame, inject)`, usable as a decorator |
| `run(*, frames=None, duration=None, timeout=10.0) -> BridgeStats` | play until `frames` frames or `duration` s; with neither, until `stop()`, Ctrl-C or SIGTERM. `timeout` s without a frame is an error |
| `stop()` | stop the loop from any GLib callback |
| `sink`, `source`, `sink_pipe`, `src_pipe`, `stats` | the parts |

`auto_release=False`: release yourself with `bridge.sink.release(frame)`.
`raw_sink=True`: the sink is not a zcgpu element (`bridge.sink_element`), for baselines.
`BridgeStats`: `frames`, `fps`, `drops`, `errors`, `zero_copy` (False once a
`to_torch(strict=True)` raised), `elapsed_s`, `stages` (µs lists), `summary()`.
Type aliases: `Inject`, `FrameCallback`.

### IPC: frames to another process

Producer (owns the pipeline):

```python
bridge = pyzcgpu.Bridge(f"... ! {sink} name=zsink", None, target=target)
prod = pyzcgpu.IpcProducer(bridge.sink, "/tmp/zcgpu.sock", checksum=False)
prod.attach(bridge)          # takes over the callback (auto_release off): export each frame, release on ACK
bridge.run()                 # until Ctrl-C / SIGTERM; bridge.run(frames=300) stops by itself
prod.close()                 # the consumer's frames() loop then ends cleanly
```

Consumer (a separate, freshly started process; never a fork of the producer):

```python
cons = pyzcgpu.IpcConsumer("/tmp/zcgpu.sock", pyzcgpu.detect_target(), memory_view="cuda")
for frame in cons.frames():       # until the producer stops; frames(300) takes 300 and returns
    out = model(frame.to_torch())   # each frame is released (mapping closed, then ACKed) as the loop moves on
cons.close()
```

| member | what |
|---|---|
| `IpcProducer(sink, socket_path, checksum=False)` | serve one consumer over a 0600 same-uid Unix socket; `checksum=True` sends plane sums |
| `.attach(bridge)`, `.done(n)`, `.close()`, `.stats` | hook into a sink-only Bridge; frames acked; shut down; counters |
| `IpcConsumer(socket_path, target, timeout_s=15.0, memory_view="cuda")` | connect lazily |
| `.recv() -> IpcFrame`, `.frames(n=None)`, `.connect()`, `.close()` | one frame (`EOFError` once the producer has stopped); an iterator that releases for you |
| `IpcFrame.meta` | format, width, height, pitches, `frame_id`, target, `pts`, `duration` |
| `IpcFrame.wait_us`, `.recv_us`, `.open_us` | idle until arrival, receiving, mapping (µs) |
| `IpcFrame.to_torch()`, `.release()` | as `Frame`. CUDA: the producer's memory. NVMM: a view of a local copy of the surface |
| `IpcFrame.checksum()`, `.checksum_matches()` | this process's plane sums; compared with the producer's |

On the Jetson the consumer duplicates the dmabuf fd with `pidfd_getfd` under a ptrace
grant covering one frame exchange (`nvmm-pointer-model.md`).

### Frames in other libraries

A frame is torch memory, but nothing forces you to stay in torch. Every way below
shares the buffer (no copy) and is valid only until the frame is released.

| library | how |
|---|---|
| CuPy | `cupy.from_dlpack(frame)` or `cupy.asarray(frame)` (CAI) - checked on the Jetson (CuPy 13.6, real EGL frames): same pointer, same pixels |
| NumPy | `np.from_dlpack(frame)` - CPU memory only (the NVMM `cpu` view) |
| JAX, Numba | `jax.dlpack.from_dlpack(frame)`; `numba.cuda.as_cuda_array(frame)` (CAI) - not tested here |
| NV12, any library | `frame.planes()`, then the library's DLPack import per plane (a packed export would need an RGB conversion, so `__dlpack__` refuses NV12) |

The frame is `uint8`, `(h, w, channels)`, row padding as strides, so the importing
library sees a strided array (call its `ascontiguousarray` if a kernel needs that).
For `transformers`: models take `frame.to_torch()` on the GPU directly, but the
classic image processors go through NumPy/PIL and silently move the frame to the CPU
- the fast ones (`use_fast=True`) take tensors, or preprocess yourself
(`permute` + `F.interpolate` + normalise on the GPU).

## How frames move

**One frame.** The sink's streaming thread emits `frame-ready`; `Sink.on_frame`
validates the geometry, builds the `Frame` and calls your callback **on that thread**
(the pipeline is blocked while you run). The element holds one buffer ref until
`release-frame`; under `drop` it refuses NEW frames when the queue is full, a held
frame is never taken away. `Bridge` releases the frame after the callback returns
(`auto_release=True`).

**`inject`.** `Source.inject` validates (contiguity, device, null) and, for a CUDA
tensor, waits for torch's **current** stream, then emits `inject-pointer`. The
element copies the frame into a pool buffer **during the emit**; `create()` pushes it
later - which is what makes it safe to inject a tensor that aliases the sink frame
and release that frame.

**`Bridge.run`.** Parses the pipelines, finds the named elements, connects the
callback and bus watches, then a GLib main loop with a 50 ms poll (stops on
`frames`/`duration`, a pipeline error before 5 frames, or `timeout` s without a
frame). Pipelines go to PLAYING **source branch first** - otherwise the sink's first
frames are injected before the source runs and are lost, and on the Jetson the
encoder's first PLAYING can deadlock against the sink thread. A callback exception is
counted in `stats.errors`; the frame is still released and the run continues.

**IPC.** The producer's `frame-ready` only enqueues; a daemon exporter thread takes
frames in order, exports each (`get-frame-export`: CUDA 64-byte handle; NVMM 520-byte
descriptor plus its fd) and sends `_MAGIC` + meta length + JSON meta + handle padded
to 520 bytes on the one persistent stream (NVMM meta also carries `{pid, fd}`). The
reader accepts one consumer at a time; the consumer's messages come back 11 bytes
each - `FDS` (fd duplicated, revoke the ptrace grant) and `ACK` (release) - and a
failed export or a disconnect releases the unacknowledged frames.

## Rules that bit during bring-up

| rule | why |
|---|---|
| keep CUDA init on the main thread, before PLAYING | the elements use the primary context |
| `frame-ready` callbacks run on the streaming thread; no GStreamer from a second Python thread | GIL deadlock against the streaming thread |
| a tensor from `to_torch()` is valid until release; sync your own streams before `inject`/`release` | `inject` waits only for torch's current stream |
| exec the CUDA IPC consumer, never fork | a forked child of an initialised CUDA process gets rc=3 |
| pass the CUDA IPC handle by value as a `Structure` | `c_char * 64` marshals as a pointer, rc=1 |
| a null second plane is address 0, not `None` | an RGBA NVMM surface has one plane |
| source pipeline to PLAYING first | lost first frames; Jetson startup deadlock |
| do not ship `.venv` and caches to the hosts | a Mac venv (~1 GB) filled the Jetson's disk; `just sync` excludes them |
