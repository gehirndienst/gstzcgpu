# CUDA pointer model

## Where the device pointer comes from

- `gst_buffer_map(buf, GST_MAP_READ | GST_MAP_CUDA)` (`GST_MAP_CUDA = 1 << 17`); `info.data` is the `CUdeviceptr`. No copy, no import
- Plane geometry comes from the buffer's `GstVideoMeta` (the CUDA pool pads rows beyond the packed stride), falling back to the negotiated caps (`VideoInfo::offset/stride`). Pitched (`cudaconvert`) and packed layouts both work; NV12 is Y then interleaved UV in one allocation [`cuda.rs::extract`]
- Two names, not interchangeable: the runtime memory type `Memory::allocator().memory_type()` is `"gst.cuda.memory"`; the caps feature is `CUDAMemory`. The sink validates by runtime name; offered caps and the source's expected memory use the feature. Mixing them rejects every frame

## Pointer lifecycle

- Valid only while the sink holds the buffer ref: `render()` keeps one extra `GstBuffer` ref until `release-frame` (`sink.rs::render`). After release the buffer returns to the upstream pool and may be reused - Python must not keep the pointer past `Frame.release()`
- `extract` calls `gst_cuda_memory_sync` first: the mapping does not wait, and memory written on a non-default stream carries `GST_CUDA_MEMORY_TRANSFER_NEED_SYNC` until the consumer syncs (an idle stream makes it free) [`cuda.rs::sync_upstream_writes`]
- The elements take the **primary** device context - the one PyTorch/CuPy initialise. Python must initialise CUDA on the main thread before the pipeline reaches PLAYING (`pyzcgpu.init_cuda()`, which `Bridge.run` calls). One context and copy stream per `gpu-id` (source property, default 0), created on first use; `fill_buffer` calls `cudaSetDevice(gpu-id)` first because runtime copies run on the thread's current device
- A pipeline that holds only a zcgpu CUDA element must load the CUDA library itself (the stock `cuda*` elements do it as a side effect): `CudaRes::device` calls `gst_cuda_load_library()` first, and a failed load becomes a `make_pool` error
- `memory-view` is ignored on the CUDA elements: the pointers are always device pointers
- Python: `torch.as_tensor(frame, device="cuda")` over `__cuda_array_interface__` aliases the pointer - `data_ptr() == ptr0` for every packed format, the pitch becoming the row stride. `to_torch(strict=True)` raises `ZeroCopyError` otherwise

## Source fill (D2D)

- Pool: `gst_cuda_buffer_pool_new(ctx)` with `set_params(fixed caps, size, 1, pool-size)` (clamped 1..64) and the element copy stream; `set_params` asserts fixed caps, so the source builds single-format caps from its `format` property [`cuda.rs::make_pool`]
- Fill: per plane `cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, w*bpp, h, cudaMemcpyDeviceToDevice = 3, stream)`, then `cudaStreamSynchronize`, then push [`cuda.rs::fill_buffer`]
- The copy runs **inside the `inject-pointer` handler** (`src.rs::inject_fill`); `create()` only pushes the stashed buffer (`Inbox.ready`). It must not be deferred to `create()`: the injected tensor usually aliases the sink frame, and the callback's `release-frame` returns that buffer to the upstream pool, where it can be overwritten before a deferred copy reads it. Action handlers are synchronous, so the copy finishes before `release-frame` returns

## Inter-process (IPC)

- Export: `cudaIpcGetMemHandle` on the base device pointer gives an opaque 64-byte handle, returned by `get-frame-export`; it fails unless the allocation is `cudaMalloc`-backed [`cuda.rs::frame_export`]. The handle crosses the Unix socket as plain bytes
- Open: `cudaIpcOpenMemHandle(&ptr, handle, cudaIpcMemLazyEnablePeerAccess = 1)` returns a zero-copy device view; `cudaIpcCloseMemHandle` releases it [`pyzcgpu.py::_open_cuda`]
- The handle is passed **by value**: the ctypes argtype must be a scalar-array `Structure` (`c_int32 * 16`); a `c_char * 64` argtype marshals as a pointer and fails with rc=1
- The consumer must be a freshly exec'd process: a forked child of a process with initialised CUDA gets rc=3 from the runtime. `ipc_producer.py --spawn-consumer` execs
- Lifetime: the producer keeps the frame in the sink until the consumer's ACK; the consumer drops its mapping before ACKing
- Every format works: packed formats use `pitch0` as the row stride; for NV12 the handle covers the whole buffer and the producer sends the chroma offset (`extra["uv_offset"]`) so the consumer locates the UV plane
- The listening socket is mode 0600 under `umask 0177` and a peer with a different uid is dropped on accept - the handle grants device memory to whoever holds it

## Verified constants

| item | value | where |
|---|---|---|
| `GST_MAP_CUDA` | `1 << 17` | `cuda.rs` |
| `cudaMemcpyDeviceToDevice` | 3 | `cuda.rs` |
| `cudaIpcMemHandle_t` | 64 bytes (`_HANDLE_LEN_CUDA`) | `pyzcgpu.py` |
| `cudaIpcMemLazyEnablePeerAccess` | 1 | `pyzcgpu.py::_open_cuda` |
| runtime memory type / caps feature | `gst.cuda.memory` / `CUDAMemory` | `cuda.rs` |
| libs | `libgstcuda-1.0`, `libgstallocators-1.0` (linked by name), `libcudart` from `$ZCGPU_CUDA_HOME/lib64` (default `/usr/local/cuda`) | `build.rs` |

Pipeline notes: `cudaconvert` needs `memory:CUDAMemory` on both pads, so `cudaupload` goes first after a system-memory source; `nvjpegenc` accepts CUDAMemory I420 directly (no `cudadownload`)
