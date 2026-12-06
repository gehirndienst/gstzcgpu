# NVMM pointer model

## Where the pointer comes from

There is **no device-pointer import for NvBufSurface** - all dmabuf import paths fail against the surface's real dmabuf

So a `CUdeviceptr` comes from **EGL interop** (`memory-view=cuda`, default): a pitch-linear surface yields a real device pointer (one registration per surface, cached; `src/nvmm_egl.rs`), a block-linear one exposes CUDA arrays and is refused. The **CPU-mapped window** is what `memory-view=cpu` uses

- `gst_buffer_map(READ)` on an NVMM buffer yields the `NvBufSurface*` itself (nvfilter convention; `nvmm.rs::surface_from_map`)
- `NvBufSurfaceParams.dataPtr` is **invalid** for `NVBUF_MEM_SURFACE_ARRAY` (stale garbage). Pixels exist only at `mappedAddr.addr[i]` after `NvBufSurfaceMap` + `NvBufSurfaceSyncForCpu`
- Runtime memory type is `"nvfilter"`; caps feature is `NVMM`. The sink compares the runtime name
- NVIDIA never registers its allocator by name (`gst_allocator_find("nvfilter")` returns nothing), so the plugin brings its own allocator following the same convention
- Decoder output without `nvvidconv` is `V4l2Memory` (raw dmabuf), not an `nvfilter` surface: it is refused at the memory-type gate with an actionable error

## Sink: the window and its lifetime

- `extract` MAA-maps the surface `NVBUF_MAP_READ_WRITE` + `SyncForCpu` and publishes `mappedAddr.addr[i]` / `planeParams.pitch[i]` (cpu view) or `CUeglFrame.pPitch[i]` (cuda view; NV12 gives two plane pointers). The map is READ_WRITE on purpose: Python wraps the window as a writable tensor; an in-place torch write through a READ mapping segfaults
- The MAA map stays until the frame leaves the queue: `release-frame` and the `stop()` drain re-map and call `NvBufSurfaceUnMap` before the held ref drops. `mappedAddr` survives `gst_buffer_unmap`, dies after `UnMap`; a second `UnMap` is harmless
- EGL registrations are dropped just before the surface is freed: a weak ref on the buffer's `GstMemory` for upstream surfaces, the allocator's `free` for the source's own
- **Block-linear NV12 is refused** `nvvidconv` emits NV12 block-linear by default (`bl-output=true`); the CPU window would show tiled bytes and EGL gives CUDA arrays. The sink fails with `set bl-output=false on nvvidconv upstream`. Cost if you de-tile with the VIC (`NvBufSurfTransform`): 720p 0.6 ms, 1080p 1.5 ms, 4K 3.6 ms per frame (`NvBufSurfaceCopy` is 1.1 / 2.5 / 8.7 ms)

## Source fill

- Pool: stock `VideoBufferPool` + our `NvmmAllocator` (one `NvBufSurface` per `GstMemory`; `NvBufSurfaceCreate(NVBUF_MEM_SURFACE_ARRAY, PITCH, batch 1, contiguous, size = 0)`, then `numFilled = batchSize` or transforms fail). `pool-size` clamped 1..64; memories are `NO_SHARE`
- Fill runs **inside the `inject-pointer` handler** (`src.rs::inject_fill`), not in `create()`: the Python callback emits `inject-pointer(ptr)` then `release-frame`, and the latter unmaps the window `ptr` points into - a copy deferred to `create()` is a use-after-unmap. Action handlers are synchronous, so the copy completes before `release-frame` returns
- `memory-view=cuda` (default): every format is copied GPU to GPU into the pool surface's EGL registration; NV12 arrives as contiguous NV12 bytes (`Source.inject` converts RGB with `rgb_to_nv12` on the GPU). The `cpu` view copies rows honouring the surface pitch, then `NvBufSurfaceSyncForDevice`
- NV12 needs an even width and height (odd sizes are refused when the pool is created, not left half-written). `gpu-id` accepts only 0 - the Jetson has one GPU
- `nvv4l2h264enc` refuses below ~720p ("Resolution ... is less than minimum support resolution", error 4109; a zcgpu-free pipeline fails identically - a VPU property). The NVMM e2e and examples default to 1280x720

## Inter-process (IPC)

Flow: `NvBufSurfaceGetMapParams` -> 520-byte descriptor + `{pid, fd}` -> consumer `pidfd_getfd` -> patch `params.fd` -> `NvBufSurfaceImport` -> local surface + `NvBufSurfaceCopy` -> EGL (default) or CPU map

- `NvBufSurfaceFromFd` is **same-process only** (the MAA dmabuf registry is per process). Cross-process zero copy uses `GetMapParams` + fd duplication
- The fd does not travel on the socket: the meta carries the producer's `{pid, fd}` and the consumer duplicates it with `pidfd_open` + the `pidfd_getfd` syscall (438 on x86_64/aarch64; Linux >= 5.6). Yama `ptrace_scope=1` allows that only on descendants, so the consumer is the producer's child, and the producer grants `PR_SET_PTRACER` to exactly the connected consumer for ONE frame exchange (revoked on the consumer's `FDS` message, on a 10 s timeout, or when the connection ends). The socket is 0600, same-uid only, one consumer at a time
- After import, `numFilled` must be set or the transform fails with -3
- The imported surface cannot be CPU-mapped (its NVMAP handle lives in the producer's kernel state) but is a valid copy source: the consumer creates a local pitch-linear surface in the producer's own colour format and `NvBufSurfaceCopy`s into it - **bit-exact** (plane sums match; `IpcProducer(checksum=True)` + `IpcFrame.checksum_matches()` verify). `NvBufSurfTransform` is the VIC and converts colour matrix/range - it shifted NV12 by Y +3.9% / UV +5.2% when the old consumer used it. A block-linear source is de-tiled with the VIC into the same-format surface (Copy would move the tiled bytes)
- Consumer view: `memory_view="cuda"` (default) registers the local surface through EGL - it works for NV12 too, because this is a surface we created pitch-linear; `"cpu"` maps the window
- RGBA surfaces have a single plane: `mappedAddr.addr[1]` is NULL -> address 0
- Lifetime: the producer keeps the frame until the consumer's ACK; the consumer destroys the imported surface, then unmaps and destroys the local one. The consumer may fork (no CUDA runtime involved); the examples exec anyway for symmetry with CUDA

## Verified constants

Measured with gcc `offsetof` on L4T R36.3.0; asserted at registration except `NvBufSurfaceMapParams` (asserted against the ctypes mirror in `pyzcgpu.py`)

| struct | size | offsets |
|---|---|---|
| `NvBufSurface` | 64 | `memType`@16, `surfaceList`@24 |
| `NvBufSurfaceParams` | 384 | `dataPtr`@40, `planeParams`@48, `mappedAddr`@280 |
| `NvBufSurfacePlaneParams` | 232 | `pitch`@36, `offset`@52, `psize`@68 |
| `NvBufSurfaceMappedAddr` | 72 | `addr`@0 |
| `NvBufSurfaceCreateParams` | 32 | `colorFormat`@20, `memType`@28 |
| `NvBufSurfaceMapParams` | 520 | `fd`@8 (u64), `planes`@40 (4 x `NvBufSurfaceMapPlaneParams`, 104 each), reserved@456 |

Enums: `NVBUF_MEM_SURFACE_ARRAY = 4` (sequential, not bit flags), `NVBUF_LAYOUT_PITCH = 0`, `NVBUF_LAYOUT_BLOCK_LINEAR = 1`, `NVBUF_COLOR_FORMAT_NV12 = 6`, `NVBUF_COLOR_FORMAT_RGBA = 19`, `NVBUF_MAP_READ_WRITE = 2`. Libraries: `libnvbufsurface`, `libnvbufsurftransform` (Python only) [`build.rs`, `pyzcgpu.py`]

Regenerate the layout numbers on the Jetson:

```c
// gcc -I/usr/src/jetson_multimedia_api/include layout.c -o layout && ./layout
#include <stdio.h>
#include <stddef.h>
#include <nvbufsurface.h>
#define P(T,F) printf("%s.%s=%zu\n", #T, #F, offsetof(T,F))
int main(){
  printf("NvBufSurface=%zu\n", sizeof(NvBufSurface)); P(NvBufSurface,memType); P(NvBufSurface,surfaceList);
  printf("NvBufSurfaceParams=%zu\n", sizeof(NvBufSurfaceParams)); P(NvBufSurfaceParams,dataPtr); P(NvBufSurfaceParams,planeParams); P(NvBufSurfaceParams,mappedAddr);
  printf("NvBufSurfaceMapParams=%zu\n", sizeof(NvBufSurfaceMapParams)); P(NvBufSurfaceMapParams,fd);
  return 0;
}
```
