// Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
// SPDX-License-Identifier: Apache-2.0

//! CUDA backend
//!
//! `zcgpucudasink`: verify the buffer is `CUDAMemory`, wait for the stream upstream wrote it on
//! (`gst_cuda_memory_sync`: a `GST_MAP_CUDA` map does not wait), extract the device pointer via
//! `gst_buffer_map(buf, READ | GST_MAP_CUDA)`, build the `FrameDescriptor`, hold one buffer
//! ref, emit `frame-ready` (with the buffer's pts and duration). The pointers are always device
//! pointers, so the `memory-view` property has no effect here
//!
//! `zcgpucudasrc`: own a `GstCudaBufferPool` + a `GstCudaStream` (the element copy stream), one
//! context and stream per GPU (`gpu-id`). `inject-pointer` D2D-copies the pointer into a fresh
//! pool buffer with `cudaMemcpy2DAsync` and syncs the stream (inside the action handler, shared
//! plumbing); `create()` pushes that buffer downstream. The buffer carries the pts and duration
//! `inject-pointer` was given; without a pts BaseSrc's `do-timestamp` stamps the running time
//!
//! NOTE: `gst_cuda_context_new(gpu_id)` grabs that device's *primary* context - the one
//! PyTorch/CuPy already initialized on the main thread. That init MUST happen
//! before the pipeline reaches PLAYING

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::{LazyLock, Mutex, OnceLock};

use glib::translate::{FromGlibPtrFull, ToGlibPtr};
use gst::prelude::*;

use crate::common::{FrameDescriptor, FrameFormat, MemoryView, ZcgpuError, caps_size};
use crate::define_sink_element;
use crate::define_src_element;
use crate::sink::ZcgpuSinkBackend;
use crate::src::{FillCtx, SrcState, ZcgpuSourceBackend};

//
// FFI
//
type CudaError = i32;
const CUDA_SUCCESS: CudaError = 0;
type CudaStream = *mut core::ffi::c_void;
type CudaMemcpyKind = i32;
const CUDA_MEMORY_DEVICE_TO_DEVICE: CudaMemcpyKind = 3;
const GST_MAP_CUDA: u32 = 1 << 17;
const GST_MAP_READ_CUDA: u32 = 1 | GST_MAP_CUDA;
const GST_MAP_READWRITE_CUDA: u32 = 3 | GST_MAP_CUDA;

unsafe extern "C" {
    fn cudaMemcpy2DAsync(
        dst: *mut core::ffi::c_void,
        dpitch: u64,
        src: *const core::ffi::c_void,
        spitch: u64,
        width: u64,
        height: u64,
        kind: CudaMemcpyKind,
        stream: CudaStream,
    ) -> CudaError;
    fn cudaStreamSynchronize(stream: CudaStream) -> CudaError;
    fn cudaSetDevice(device: i32) -> CudaError;
    fn cudaIpcGetMemHandle(
        handle: *mut core::ffi::c_void,
        dev_ptr: *mut core::ffi::c_void,
    ) -> CudaError;
    // gst-cuda (libgstcuda-1.0 / libgstallocators-1.0 - linked by name)
    fn gst_cuda_load_library() -> i32;
    fn gst_cuda_memory_sync(mem: *mut gst::ffi::GstMemory);
    fn gst_cuda_context_new(device_id: u32) -> *mut core::ffi::c_void;
    fn gst_cuda_stream_new(ctx: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
    fn gst_cuda_stream_get_handle(stream: *mut core::ffi::c_void) -> CudaStream;
    fn gst_cuda_buffer_pool_new(ctx: *mut core::ffi::c_void) -> *mut gst::ffi::GstBufferPool;
    fn gst_buffer_pool_config_set_cuda_stream(
        config: *mut gst::ffi::GstStructure,
        stream: *mut core::ffi::c_void,
    );
}

/// Wait for whatever stream upstream wrote this buffer on
fn sync_upstream_writes(buffer: &gst::Buffer) {
    for i in 0..buffer.n_memory() {
        let mem = buffer.peek_memory(i);
        if mem.is_type("gst.cuda.memory") {
            // `mem` is a live GstCudaMemory (checked by type), which starts with its
            // GstMemory; the function only waits on the memory's own stream
            unsafe { gst_cuda_memory_sync(mem.as_ptr() as *mut gst::ffi::GstMemory) };
        }
    }
}

/// Map a buffer with the CUDA flag; returns `(device_ptr, size)`
fn cuda_device_ptr(buffer: &gst::Buffer, readwrite: bool) -> Result<(*mut u8, usize), ZcgpuError> {
    unsafe {
        let mut info: gst::ffi::GstMapInfo = std::mem::zeroed();
        let flags = if readwrite {
            GST_MAP_READWRITE_CUDA
        } else {
            GST_MAP_READ_CUDA
        };
        let buf_ptr = buffer.to_glib_none().0;
        let ok = gst::ffi::gst_buffer_map(buf_ptr, &mut info, flags as gst::ffi::GstMapFlags);
        if ok == 0 {
            Err(ZcgpuError::Backend(
                "gst_buffer_map(GST_MAP_READ_CUDA) failed - buffer is not CUDAMemory".into(),
            ))
        } else {
            let out = (info.data, info.size as usize);
            gst::ffi::gst_buffer_unmap(buf_ptr, &mut info);
            Ok(out)
        }
    }
}

//
// Backend trait impls
//
pub struct CudaBackend;

impl ZcgpuSinkBackend for CudaBackend {
    fn allocator_memory_type(&self) -> &'static str {
        "gst.cuda.memory"
    }

    fn frame_export(&self, buffer: &gst::Buffer, _frame_id: u64) -> Result<Vec<u8>, ZcgpuError> {
        let (dev_ptr, _size) = cuda_device_ptr(buffer, false)?;
        let mut handle = [0u8; 64];
        let rc = unsafe { cudaIpcGetMemHandle(handle.as_mut_ptr().cast(), dev_ptr.cast()) };
        if rc != CUDA_SUCCESS {
            return Err(ZcgpuError::Backend(format!(
                "cudaIpcGetMemHandle failed (rc={rc}) - the allocation is not \
                 IPC-exportable (must be cudaMalloc-backed; check the upstream \
                 allocator)"
            )));
        }
        Ok(handle.to_vec())
    }

    fn extract(
        &self,
        buffer: &gst::Buffer,
        info: &gst_video::VideoInfo,
        frame_id: u64,
        _view: MemoryView, // always device memory
    ) -> Result<FrameDescriptor, ZcgpuError> {
        sync_upstream_writes(buffer);
        let (ptr0, _size) = cuda_device_ptr(buffer, false)?;
        let w = info.width() as i32;

        // The buffer's own video meta wins over the caps: a CUDA pool may pad rows beyond the
        // packed stride (same rule as `fill_buffer`)
        let (strides, offsets) = match buffer.meta::<gst_video::VideoMeta>() {
            Some(m) => (m.stride().to_vec(), m.offset().to_vec()),
            None => (info.stride().to_vec(), info.offset().to_vec()),
        };
        let y_off = offsets.first().copied().unwrap_or(0) as u64;
        let y_pitch = strides.first().copied().unwrap_or(w).max(1) as u64;

        match FrameFormat::from_video(info.format()) {
            Some(format) if format.packed_bpp().is_some() => Ok(FrameDescriptor {
                frame_id,
                format,
                width: info.width(),
                height: info.height(),
                ptr0: (ptr0 as u64) + y_off,
                pitch0: y_pitch,
                ptr1: 0,
                pitch1: 0,
            }),
            Some(FrameFormat::Nv12) => {
                let uv_off = offsets.get(1).copied().unwrap_or(0) as u64;
                let uv_pitch = strides.get(1).copied().unwrap_or(w).max(1) as u64;
                Ok(FrameDescriptor {
                    frame_id,
                    format: FrameFormat::Nv12,
                    width: info.width(),
                    height: info.height(),
                    ptr0: (ptr0 as u64) + y_off,
                    pitch0: y_pitch,
                    ptr1: (ptr0 as u64) + uv_off,
                    pitch1: uv_pitch,
                })
            }
            _ => Err(ZcgpuError::UnsupportedFormat(format!(
                "{:?}",
                info.format()
            ))),
        }
    }
}

impl ZcgpuSourceBackend for CudaBackend {
    fn expected_memory(&self) -> &'static str {
        "CUDAMemory"
    }

    fn make_pool(
        &self,
        caps: &gst::Caps,
        pool_size: u32,
        gpu_id: u32,
    ) -> Result<gst::BufferPool, ZcgpuError> {
        let vi = gst_video::VideoInfo::from_caps(caps)
            .map_err(|e| ZcgpuError::Backend(format!("caps are not video: {e}")))?;
        if vi.format() == gst_video::VideoFormat::Gray8 {
            return Err(ZcgpuError::Backend(
                "GRAY8 is not supported on CUDA (GStreamer's CUDA allocator cannot allocate it); use NVMM or RGBA/BGRx".into(),
            ));
        }
        let (ctx, stream) = CudaRes::device(gpu_id)?;

        let pool_ptr = unsafe { gst_cuda_buffer_pool_new(ctx) };
        if pool_ptr.is_null() {
            return Err(ZcgpuError::NoPool);
        }

        let pool = unsafe { gst::BufferPool::from_glib_full(pool_ptr) };
        let nbufs = pool_size.clamp(1, 64);
        let mut config = pool.config();
        config.set_params(Some(caps), caps_size(caps), 1, nbufs);

        // `config` is alive for the whole scope; the FFI only
        // stashes a ref-counted stream ref inside the structure
        unsafe {
            gst_buffer_pool_config_set_cuda_stream(config.as_mut_ptr(), stream);
        }

        pool.set_config(config)
            .map_err(|e| ZcgpuError::Backend(format!("set_config failed: {e}")))?;
        pool.set_active(true)
            .map_err(|e| ZcgpuError::Backend(format!("set_active failed: {e}")))?;
        Ok(pool)
    }

    fn fill_buffer(
        &self,
        pool: &gst::BufferPool,
        desc: &FrameDescriptor,
        ctx: &FillCtx, // the injected pointer is always a device pointer: `ctx.view` is unused
    ) -> Result<gst::Buffer, ZcgpuError> {
        // the runtime API copies on the thread's current device
        let rc = unsafe { cudaSetDevice(ctx.gpu_id as i32) };
        if rc != CUDA_SUCCESS {
            return Err(ZcgpuError::Backend(format!(
                "cudaSetDevice({}) rc={rc}",
                ctx.gpu_id
            )));
        }
        let buffer = pool.acquire_buffer(None).map_err(|_| ZcgpuError::NoPool)?;
        let (dst_base, _dst_size) = cuda_device_ptr(&buffer, true)?;
        let stream = ctx.stream; // null = the default stream, which is synchronised below too

        // dst geometry: the pool buffer's own video meta (the CUDA pool may pad rows beyond the
        // packed caps stride, e.g. NV12 at 128 wide), else the packed layout from the caps;
        // src pitch from the descriptor (pitch0 == 0 means the injected tensor is contiguous)
        let di = gst_video::VideoInfo::builder(desc.format.to_video(), desc.width, desc.height)
            .fps(30)
            .build()
            .expect("packed VideoInfo");
        let (strides, offsets) = match buffer.meta::<gst_video::VideoMeta>() {
            Some(m) => (m.stride().to_vec(), m.offset().to_vec()),
            None => (di.stride().to_vec(), di.offset().to_vec()),
        };
        let w = desc.width as i32;
        let h = desc.height as u64;
        let dst_pitch0 = strides.first().copied().unwrap_or(w).max(1) as u64;
        let dst_off0 = offsets.first().copied().unwrap_or(0) as u64;
        let dst_pitch1 = strides.get(1).copied().unwrap_or(w).max(1) as u64;
        let dst_off1 = offsets.get(1).copied().unwrap_or(0) as u64;

        match desc.format {
            FrameFormat::Rgba | FrameFormat::Bgrx | FrameFormat::Gray8 => {
                let row = desc.width as u64 * desc.format.packed_bpp().unwrap_or(4);
                let sp = desc.pitch0.max(row);
                let rc = unsafe {
                    cudaMemcpy2DAsync(
                        dst_base.add(dst_off0 as usize) as *mut core::ffi::c_void,
                        dst_pitch0,
                        desc.ptr0 as *const core::ffi::c_void,
                        sp,
                        row,
                        h,
                        CUDA_MEMORY_DEVICE_TO_DEVICE,
                        stream,
                    )
                };
                if rc != CUDA_SUCCESS {
                    return Err(ZcgpuError::Backend(format!("cudaMemcpy2DAsync rc={rc}")));
                }
            }
            FrameFormat::Nv12 => {
                let sp0 = desc.pitch0.max(desc.width as u64);
                let rc = unsafe {
                    cudaMemcpy2DAsync(
                        dst_base.add(dst_off0 as usize) as *mut core::ffi::c_void,
                        dst_pitch0,
                        desc.ptr0 as *const core::ffi::c_void,
                        sp0,
                        desc.width as u64,
                        h,
                        CUDA_MEMORY_DEVICE_TO_DEVICE,
                        stream,
                    )
                };
                if rc != CUDA_SUCCESS {
                    return Err(ZcgpuError::Backend(format!("cudaMemcpy2DAsync(Y) rc={rc}")));
                }

                let uv_src = if desc.ptr1 != 0 {
                    desc.ptr1
                } else {
                    desc.ptr0 + sp0 * h
                };

                let sp1 = if desc.pitch1 != 0 {
                    desc.pitch1
                } else {
                    desc.width as u64
                };

                let rc = unsafe {
                    cudaMemcpy2DAsync(
                        dst_base.add(dst_off1 as usize) as *mut core::ffi::c_void,
                        dst_pitch1,
                        uv_src as *const core::ffi::c_void,
                        sp1,
                        desc.width as u64,
                        h / 2,
                        CUDA_MEMORY_DEVICE_TO_DEVICE,
                        stream,
                    )
                };
                if rc != CUDA_SUCCESS {
                    return Err(ZcgpuError::Backend(format!(
                        "cudaMemcpy2DAsync(UV) rc={rc}"
                    )));
                }
            }
        }

        let rc = unsafe { cudaStreamSynchronize(stream) };
        if rc != CUDA_SUCCESS {
            return Err(ZcgpuError::Backend(format!(
                "cudaStreamSynchronize rc={rc}"
            )));
        }

        Ok(buffer)
    }
}

/// Backend GPU resources: one gst CUDA context and copy stream per GPU, created on first use
/// and kept for the process lifetime
struct CPtr(*mut core::ffi::c_void);
unsafe impl Send for CPtr {}
unsafe impl Sync for CPtr {}

static DEVICES: LazyLock<Mutex<HashMap<u32, (CPtr, CPtr)>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

struct CudaRes;

impl CudaRes {
    /// `(GstCudaContext*, GstCudaStream*)` of GPU `gpu_id`
    fn device(gpu_id: u32) -> Result<(*mut core::ffi::c_void, *mut core::ffi::c_void), ZcgpuError> {
        static LOADED: OnceLock<bool> = OnceLock::new();
        if !*LOADED.get_or_init(|| unsafe { gst_cuda_load_library() != 0 }) {
            return Err(ZcgpuError::Backend(
                "gst_cuda_load_library failed: the CUDA driver (libcuda) is not available".into(),
            ));
        }

        let mut devices = DEVICES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((ctx, stream)) = devices.get(&gpu_id) {
            return Ok((ctx.0, stream.0));
        }

        let ctx = unsafe { gst_cuda_context_new(gpu_id) };
        if ctx.is_null() {
            return Err(ZcgpuError::Backend(format!(
                "gst_cuda_context_new({gpu_id}) failed: no CUDA device {gpu_id}, or its context \
                 could not be created"
            )));
        }

        let stream = unsafe { gst_cuda_stream_new(ctx) };
        devices.insert(gpu_id, (CPtr(ctx), CPtr(stream)));
        Ok((ctx, stream))
    }

    fn stream_handle(stream: *mut core::ffi::c_void) -> CudaStream {
        if stream.is_null() {
            core::ptr::null_mut()
        } else {
            unsafe { gst_cuda_stream_get_handle(stream) }
        }
    }
}

//
// Elements
//

fn cuda_on_start(state: &SrcState) {
    if let Ok((_, stream)) = CudaRes::device(state.gpu_id()) {
        state
            .stream
            .store(CudaRes::stream_handle(stream), Ordering::Release);
    }
}

fn cuda_on_stop(state: &SrcState) {
    state.stream.store(core::ptr::null_mut(), Ordering::Release);
}

define_sink_element! {
    ty: CudaSink,
    imp_mod: cuda_sink,
    gobject_name: "ZcgpuCudaSink",
    element_name: "zcgpucudasink",
    backend: CudaBackend,
    mem_feature: "CUDAMemory",
    long_name: "Zero-copy CUDA sink",
    klass: "Sink/Video/CUDA",
    description: "Holds the upstream CUDAMemory buffer, emits frame-ready with the device pointers, releases via the release-frame action",
}

define_src_element! {
    ty: CudaSrc,
    imp_mod: cuda_src,
    gobject_name: "ZcgpuCudaSrc",
    element_name: "zcgpucudasrc",
    backend: CudaBackend,
    mem_feature: "CUDAMemory",
    long_name: "Zero-copy CUDA source",
    klass: "Source/Video/CUDA",
    description: "Live source owning a CUDA buffer pool; D2D-copies the injected device pointer into it and pushes downstream",
    on_start: cuda_on_start,
    on_stop: cuda_on_stop,
}

pub fn register_elements(plugin: &gst::Plugin) -> Result<(), glib::BoolError> {
    cuda_sink::register(plugin)?;
    cuda_src::register(plugin)
}
