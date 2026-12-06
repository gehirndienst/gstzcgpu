// Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
// SPDX-License-Identifier: Apache-2.0

//! NVMM backend (JetPack)
//!
//! There are two ways to reach the pixels of an `NVBUF_MEM_SURFACE_ARRAY` surface (what
//! `nvvidconv` / `nvv4l2decoder` produce). The elements' `memory-view` property picks one
//! (`common::MemoryView`):
//!
//! - `cuda` (the default): a CUDA device pointer through EGL interop (`nvmm_egl.rs`). The sink
//!   registers the surface per delivered frame and publishes `CUeglFrame.pPitch[i]`; the source
//!   copies GPU to GPU into its pool surface's cached registration. torch gets a real CUDA tensor.
//!   Both planes of an NV12 surface are device pointers too, as long as the surface is pitch-linear
//!   (`nvvidconv bl-output=false`); a block-linear surface is refused (EGL gives CUDA arrays)
//! - `cpu`: the CPU-mapped window, described below
//!
//! `zcgpunvmmsink`, cpu view: `extract` does `gst_buffer_map(READ)` -> cast `NvBufSurface*` ->
//! `NvBufSurfaceMap(READ_WRITE)` + `SyncForCpu` -> publish `surfaceList[0].mappedAddr.addr[i]`,
//! and **releases only the GStreamer map** (a probe proved `mappedAddr` survives
//! `gst_buffer_unmap` but dies after `NvBufSurfaceUnMap`).
//! The surface must therefore **stay MAA-mapped while Python reads/writes it**
//! and is unmapped when it leaves the queue (`on_release`: `release-frame` and the `stop()`
//! drain). Because `NvBufSurfaceDestroy` on a still-mapped surface is safe (probe: rc=0, no
//! crash), a buffer that is dropped without a chance to unmap cannot crash
//!
//! In the cuda view `extract` publishes the surface's EGL registration (`nvmm_egl::publish`: one
//! per surface, kept while the surface lives) instead, and `on_release` only waits for the
//! consumer's kernels
//!
//! `zcgpunvmmsrc`: cpu view, `fill_buffer` MAA-maps READWRITE and **row-copies the injected
//! host pointer into the `mappedAddr` planes respecting the surface pitch** (NV12: converts packed
//! RGB to NV12 on the CPU). cuda view (every format; NV12 as contiguous NV12 bytes, which `Source.inject`
//! makes on the GPU from an RGB tensor), it copies the injected device pointer GPU to GPU into the
//! pool surface's EGL registration - the NVMM analog of the CUDA D2D copy

use std::alloc::{self, Layout};
use std::ptr;
use std::sync::Mutex;

use glib::prelude::*;
use glib::subclass::prelude::*;
use glib::translate::ToGlibPtr;
use gst::prelude::*;
use gst::subclass::prelude::*;
use gst_base::prelude::*;
use gst_base::subclass::prelude::*;

use crate::common::{FrameDescriptor, FrameFormat, MemoryView, ZcgpuError, caps_size};
use crate::define_sink_element;
use crate::define_src_element;
use crate::nvbufsurface;
use crate::nvbufsurface::{
    NVBUF_COLOR_FORMAT_BGRX, NVBUF_COLOR_FORMAT_GRAY8, NVBUF_COLOR_FORMAT_NV12,
    NVBUF_COLOR_FORMAT_RGBA, NVBUF_LAYOUT_BLOCK_LINEAR, NVBUF_LAYOUT_PITCH, NVBUF_MAP_READ_WRITE,
    NVBUF_MAX_PLANES, NVBUF_MEM_SURFACE_ARRAY, NvBufSurface, NvBufSurfaceCreate,
    NvBufSurfaceCreateParams, NvBufSurfaceDestroy, NvBufSurfaceGetMapParams, NvBufSurfaceMap,
    NvBufSurfaceMapParams, NvBufSurfaceSyncForCpu, NvBufSurfaceSyncForDevice, NvBufSurfaceUnMap,
};
use crate::nvmm_egl;
use crate::sink::ZcgpuSinkBackend;
use crate::src::{FillCtx, SrcState, ZcgpuSourceBackend};

const MAP_READ: u32 = 1;
const MAP_READWRITE: u32 = 3;

/// `buffer` is a live `GstBuffer`; the map lives only as long as the caller holds `info` and unmaps before return
fn map_buffer(buffer: &gst::Buffer, flags: u32) -> Result<gst::ffi::GstMapInfo, ZcgpuError> {
    let mut info: gst::ffi::GstMapInfo = unsafe { std::mem::zeroed() };
    let buf_ptr = buffer.to_glib_none().0;
    let ok =
        unsafe { gst::ffi::gst_buffer_map(buf_ptr, &mut info, flags as gst::ffi::GstMapFlags) };
    if ok == 0 {
        Err(ZcgpuError::Backend(
            "gst_buffer_map failed - buffer is not map-able NVMM memory".into(),
        ))
    } else {
        Ok(info)
    }
}

/// `info` came from a still-live `buffer`'s `map_buffer`
fn unmap_buffer(buffer: &gst::Buffer, info: &gst::ffi::GstMapInfo) {
    let buf_ptr = buffer.to_glib_none().0;
    unsafe {
        gst::ffi::gst_buffer_unmap(buf_ptr, info as *const _ as *mut _);
    }
}

fn surface_from_map(info: &gst::ffi::GstMapInfo) -> Option<*mut NvBufSurface> {
    let s = info.data as *mut NvBufSurface;
    (!s.is_null()).then_some(s)
}

/// MAA-map a surface READ_WRITE and sync for CPU; returns (plane0_ptr,
/// plane1_ptr, pitch0, pitch1, num_planes). The surface STAYS MAA-mapped -
/// the caller unmaps it
///
/// READ_WRITE (not READ) on purpose: the published `mappedAddr` window is
/// what Python wraps as a (CPU) tensor and may write into in-place (the
/// reference transform mutates `tensor[..., 0]`). A torch in-place write
/// through a READ mapping SEGFAULTS; through RW works
fn surface_map_read(surf: *mut NvBufSurface) -> Result<(u64, u64, u64, u64, u32), ZcgpuError> {
    unsafe {
        let rc = NvBufSurfaceMap(surf, 0, -1, NVBUF_MAP_READ_WRITE);
        if rc != 0 {
            return Err(ZcgpuError::Backend(format!(
                "NvBufSurfaceMap(READ_WRITE) rc={rc}"
            )));
        }

        let rs = NvBufSurfaceSyncForCpu(surf, 0, -1);
        if rs != 0 {
            NvBufSurfaceUnMap(surf, 0, -1);
            return Err(ZcgpuError::Backend(format!(
                "NvBufSurfaceSyncForCpu rc={rs}"
            )));
        }

        let params = (*surf).surface_list;
        if params.is_null() {
            NvBufSurfaceUnMap(surf, 0, -1);
            return Err(ZcgpuError::Backend("null surfaceList".into()));
        }

        let p = &*params;
        Ok((
            p.mapped_addr.addr[0] as u64,
            p.mapped_addr.addr[1] as u64,
            p.plane_params.pitch[0] as u64,
            p.plane_params.pitch[1] as u64,
            p.plane_params.num_planes,
        ))
    }
}

/// Create a `NVBUF_MEM_SURFACE_ARRAY`, `NVBUF_LAYOUT_PITCH` surface (batch 1)
fn surface_create(
    width: u32,
    height: u32,
    color_format: i32,
) -> Result<*mut NvBufSurface, ZcgpuError> {
    let mut params = NvBufSurfaceCreateParams {
        width,
        height,
        // PITCH layout: planes are separate; a contiguous flag here makes the Y plane's
        // psize span Y+UV, which NvBufSurfaceCopy-based consumers (nvvidconv) reject with
        // "buffer size mismatch" and then convert stale data
        is_contiguous: false,
        color_format,
        layout: NVBUF_LAYOUT_PITCH,
        mem_type: NVBUF_MEM_SURFACE_ARRAY,
        ..Default::default()
    };
    let mut surf: *mut NvBufSurface = ptr::null_mut();
    let rc = unsafe { NvBufSurfaceCreate(&mut surf, 1, &mut params) };
    if rc != 0 || surf.is_null() {
        return Err(ZcgpuError::Backend(format!(
            "NvBufSurfaceCreate({width}x{height} cf={color_format}) rc={rc}"
        )));
    }
    unsafe {
        (*surf).num_filled = (*surf).batch_size;
    }
    Ok(surf)
}

/// `GstMemory` extended with the surface it fronts
#[repr(C)]
struct NvmmMem {
    mem: gst::ffi::GstMemory,
    surface: *mut NvBufSurface,
}

const MEM_LAYOUT: Layout = Layout::new::<NvmmMem>();

/// Allocator whose memories are single `NvBufSurface`s: `mem_map` hands back the surface
/// pointer itself, not pixels
///
/// Memories are flagged `NO_SHARE`: the sink holds buffers by reference in its in-flight
/// queue and never needs a sub-region, so no `mem_share` is implemented
mod nvmm_alloc {
    use super::*;

    mod imp {
        use super::*;

        #[derive(Default)]
        pub struct NvmmAllocator {
            pub geometry: Mutex<Option<(u32, u32, i32)>>,
        }

        #[glib::object_subclass]
        impl ObjectSubclass for NvmmAllocator {
            const NAME: &'static str = "ZcgpuNvmmAllocator";
            type Type = super::NvmmAllocator;
            type ParentType = gst::Allocator;

            fn instance_init(obj: &glib::subclass::InitializingObject<Self>) {
                unsafe {
                    let a = obj.as_ptr() as *mut gst::ffi::GstAllocator;
                    static MEM_TYPE: &[u8] = b"nvfilter\0";
                    (*a).mem_type = MEM_TYPE.as_ptr() as *const _;
                    (*a).mem_map = Some(mem_map);
                    (*a).mem_unmap = Some(mem_unmap);
                }
            }
        }

        impl ObjectImpl for NvmmAllocator {}
        impl GstObjectImpl for NvmmAllocator {}

        unsafe impl AllocatorImpl for NvmmAllocator {
            unsafe fn alloc(
                &self,
                size: usize,
                _params: &gst::AllocationParams,
            ) -> *mut gst::ffi::GstMemory {
                let geometry = *self
                    .geometry
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let Some((width, height, color)) = geometry else {
                    return ptr::null_mut();
                };
                let Ok(surface) = surface_create(width, height, color) else {
                    return ptr::null_mut();
                };

                unsafe {
                    let mem = alloc::alloc(MEM_LAYOUT) as *mut NvmmMem;
                    ptr::write(ptr::addr_of_mut!((*mem).surface), surface);
                    gst::ffi::gst_memory_init(
                        ptr::addr_of_mut!((*mem).mem),
                        gst::ffi::GST_MEMORY_FLAG_NO_SHARE,
                        self.obj().as_ptr() as *mut gst::ffi::GstAllocator,
                        ptr::null_mut(),
                        size,
                        1,
                        0,
                        size,
                    );
                    mem as *mut gst::ffi::GstMemory
                }
            }

            // Destroying a still-mapped surface is safe so buffers dropped while mapped cannot crash
            unsafe fn free(&self, memory: *mut gst::ffi::GstMemory) {
                unsafe {
                    let mem = memory as *mut NvmmMem;
                    nvmm_egl::forget((*mem).surface); // its EGL registration, if any
                    let _ = NvBufSurfaceDestroy((*mem).surface);
                    alloc::dealloc(mem as *mut u8, MEM_LAYOUT);
                }
            }
        }

        unsafe extern "C" fn mem_map(
            mem: *mut gst::ffi::GstMemory,
            _maxsize: usize,
            _flags: gst::ffi::GstMapFlags,
        ) -> glib::ffi::gpointer {
            unsafe { (*(mem as *mut NvmmMem)).surface as glib::ffi::gpointer }
        }

        unsafe extern "C" fn mem_unmap(_mem: *mut gst::ffi::GstMemory) {}
    }

    glib::wrapper! {
        pub struct NvmmAllocator(ObjectSubclass<imp::NvmmAllocator>)
            @extends gst::Allocator, gst::Object;
    }

    impl NvmmAllocator {
        pub fn new(width: u32, height: u32, color: i32) -> Self {
            let allocator: Self = glib::Object::new();
            *allocator
                .imp()
                .geometry
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((width, height, color));
            allocator
        }
    }
}

/// Overwrite the buffer's `GstVideoMeta` offsets/strides with the surface's own `planeParams`
fn stamp_surface_layout(buffer: &mut gst::Buffer, surf: *mut NvBufSurface) {
    let Some(buf) = buffer.get_mut() else { return };
    let Some(mut meta) = buf.meta_mut::<gst_video::VideoMeta>() else {
        return;
    };

    unsafe {
        let planes = &(*(*surf).surface_list).plane_params;
        let m = meta.as_mut_ptr();
        let n = (*m)
            .n_planes
            .min(planes.num_planes)
            .min(NVBUF_MAX_PLANES as u32);
        for i in 0..n as usize {
            (*m).offset[i] = planes.offset[i] as usize;
            (*m).stride[i] = planes.pitch[i] as i32;
        }
    }
}

fn clamp8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

pub struct NvmmBackend;

//
// Sink
//
impl ZcgpuSinkBackend for NvmmBackend {
    /// The RUNTIME allocator memory-type name. NOT the caps feature "NVMM"
    fn allocator_memory_type(&self) -> &'static str {
        "nvfilter"
    }

    /// IPC export: the surface's full `NvBufSurfaceMapParams` import descriptor (520 bytes),
    /// whose `.fd` is the dmabuf fd. The consumer duplicates that fd with `pidfd_getfd`, patches
    /// it into the descriptor and rebuilds the surface with `NvBufSurfaceImport`. Non-owning:
    /// the buffer stays in the in-flight queue
    fn frame_export(&self, buffer: &gst::Buffer, _frame_id: u64) -> Result<Vec<u8>, ZcgpuError> {
        let map_info = map_buffer(buffer, MAP_READ)?;
        let surf = surface_from_map(&map_info);
        let payload = surf.and_then(|s| {
            let mut params: NvBufSurfaceMapParams = unsafe { std::mem::zeroed() };
            let rc = unsafe { NvBufSurfaceGetMapParams(s, 0, &mut params) };
            (rc == 0).then_some(params)
        });
        unmap_buffer(buffer, &map_info);
        let params = payload.ok_or_else(|| {
            ZcgpuError::Backend(
                "NvBufSurfaceGetMapParams failed - cannot build import descriptor".into(),
            )
        })?;

        Ok(unsafe {
            std::slice::from_raw_parts(
                &params as *const _ as *const u8,
                std::mem::size_of::<NvBufSurfaceMapParams>(),
            )
            .to_vec()
        })
    }

    /// Remap a held buffer to recover its surface and MAA-unmap it, so the surface goes back
    /// to its pool (or is destroyed) unmapped. Runs for `release-frame`
    /// and the `stop()` drain alike
    fn on_release(&self, buffer: &gst::Buffer) {
        let Ok(map_info) = map_buffer(buffer, MAP_READ) else {
            return;
        };
        if let Some(surf) = surface_from_map(&map_info) {
            // a `memory-view=cuda` frame is EGL-registered, not MAA-mapped
            if !nvmm_egl::release(surf) {
                unsafe {
                    let _ = NvBufSurfaceUnMap(surf, 0, -1);
                }
            }
        }
        unmap_buffer(buffer, &map_info);
    }

    fn extract(
        &self,
        buffer: &gst::Buffer,
        info: &gst_video::VideoInfo,
        frame_id: u64,
        view: MemoryView,
    ) -> Result<FrameDescriptor, ZcgpuError> {
        let map_info = map_buffer(buffer, MAP_READ)?;
        let surf = match surface_from_map(&map_info) {
            Some(s) => s,
            None => {
                unmap_buffer(buffer, &map_info);
                return Err(ZcgpuError::Backend(
                    "mapped data is not an NvBufSurface*".into(),
                ));
            }
        };

        // Reject BLOCK_LINEAR NVMM input: the CPU window and EGL both expose the tiled bytes (or CUDA
        // arrays), so the frame would be silently wrong
        let layout = unsafe {
            let s = (*surf).surface_list;
            if s.is_null() { None } else { Some((*s).layout) }
        };
        if layout == Some(NVBUF_LAYOUT_BLOCK_LINEAR) {
            unmap_buffer(buffer, &map_info);
            return Err(ZcgpuError::BlockLinear);
        }
        if layout.is_none() {
            unmap_buffer(buffer, &map_info);
            return Err(ZcgpuError::Backend("null surfaceList".into()));
        }

        let planes = match view {
            MemoryView::Cpu => {
                surface_map_read(surf).map(|(p0, p1, pitch0, pitch1, _np)| nvmm_egl::Planes {
                    p0,
                    p1,
                    pitch0,
                    pitch1,
                })
            }
            MemoryView::Cuda => {
                // the weak ref that drops the registration hangs on the buffer's memory
                let memory = buffer.peek_memory(0).as_ptr() as *mut gst::ffi::GstMemory;
                nvmm_egl::publish(surf, memory)
            }
        };

        let nvmm_egl::Planes {
            p0,
            p1,
            pitch0,
            pitch1,
        } = match planes {
            Ok(v) => v,
            Err(e) => {
                unmap_buffer(buffer, &map_info);
                return Err(e);
            }
        };

        // Release ONLY the GStreamer map; the surface stays MAA-mapped (cpu view) or
        // EGL-registered (cuda view) so the published pointers remain valid while py reads them
        unmap_buffer(buffer, &map_info);

        let w = info.width();
        let h = info.height();

        match FrameFormat::from_video(info.format()) {
            Some(format) if format.packed_bpp().is_some() => Ok(FrameDescriptor {
                frame_id,
                format,
                width: w,
                height: h,
                ptr0: p0,
                pitch0,
                ptr1: 0,
                pitch1: 0,
            }),
            Some(FrameFormat::Nv12) => Ok(FrameDescriptor {
                frame_id,
                format: FrameFormat::Nv12,
                width: w,
                height: h,
                ptr0: p0,
                pitch0,
                ptr1: p1,
                pitch1,
            }),
            _ => Err(ZcgpuError::UnsupportedFormat(format!(
                "{:?}",
                info.format()
            ))),
        }
    }
}

//
// Src
//
impl ZcgpuSourceBackend for NvmmBackend {
    fn expected_memory(&self) -> &'static str {
        "NVMM"
    }

    fn make_pool(
        &self,
        caps: &gst::Caps,
        pool_size: u32,
        gpu_id: u32,
    ) -> Result<gst::BufferPool, ZcgpuError> {
        if gpu_id != 0 {
            return Err(ZcgpuError::Backend(format!(
                "gpu-id {gpu_id}: the Jetson has one GPU, NVMM accepts only gpu-id 0"
            )));
        }

        let nbufs = pool_size.clamp(1, 64);
        let vi = gst_video::VideoInfo::from_caps(caps)
            .map_err(|e| ZcgpuError::Backend(format!("caps are not video: {e}")))?;

        // NV12 chroma is 2x2-subsampled: an odd size would leave the last chroma row/column unwritten
        if vi.format() == gst_video::VideoFormat::Nv12
            && (vi.width() % 2 != 0 || vi.height() % 2 != 0)
        {
            return Err(ZcgpuError::Backend(format!(
                "NV12 needs an even width and height (got {}x{})",
                vi.width(),
                vi.height()
            )));
        }

        let color = match vi.format() {
            gst_video::VideoFormat::Rgba => NVBUF_COLOR_FORMAT_RGBA,
            gst_video::VideoFormat::Bgrx => NVBUF_COLOR_FORMAT_BGRX,
            gst_video::VideoFormat::Gray8 => NVBUF_COLOR_FORMAT_GRAY8,
            gst_video::VideoFormat::Nv12 => NVBUF_COLOR_FORMAT_NV12,
            other => return Err(ZcgpuError::Backend(format!("unsupported format {other:?}"))),
        };

        let allocator = nvmm_alloc::NvmmAllocator::new(vi.width(), vi.height(), color);
        let pool = gst_video::VideoBufferPool::new();
        let mut config = pool.config();
        config.set_params(Some(caps), caps_size(caps), 1, nbufs);
        config.set_allocator(Some(allocator.upcast_ref::<gst::Allocator>()), None);
        config.add_option(gst_video::BUFFER_POOL_OPTION_VIDEO_META);
        pool.set_config(config)
            .map_err(|e| ZcgpuError::Backend(format!("set_config failed: {e}")))?;
        pool.set_active(true)
            .map_err(|e| ZcgpuError::Backend(format!("set_active failed: {e}")))?;
        Ok(pool.upcast())
    }

    fn fill_buffer(
        &self,
        pool: &gst::BufferPool,
        desc: &FrameDescriptor,
        ctx: &FillCtx,
    ) -> Result<gst::Buffer, ZcgpuError> {
        let view = ctx.view;
        let mut buffer = pool.acquire_buffer(None).map_err(|_| ZcgpuError::NoPool)?;

        // Map the pool buffer -> surface; MAA-map READWRITE; row-copy the
        // injected host pointer into the mapped planes -> sync for device-> unmap
        let map_info = map_buffer(&buffer, MAP_READWRITE)?;
        let surf = match surface_from_map(&map_info) {
            Some(s) => s,
            None => {
                unmap_buffer(&buffer, &map_info);
                return Err(ZcgpuError::Backend(
                    "mapped data is not an NvBufSurface*".into(),
                ));
            }
        };

        stamp_surface_layout(&mut buffer, surf);
        if view == MemoryView::Cuda {
            // `ptr0` is a device pointer: copy GPU -> GPU into the surface's EGL-registered
            // planes. No CPU map, no row loop, no `SyncForDevice` (the copy is waited for)
            let res = fill_from_device(surf, desc);
            unmap_buffer(&buffer, &map_info);
            return res.map(|()| buffer);
        }

        let w = desc.width as usize;
        let h = desc.height as usize;
        let src = desc.ptr0 as *const u8;
        let map_rw = unsafe { NvBufSurfaceMap(surf, 0, -1, NVBUF_MAP_READ_WRITE) };
        if map_rw != 0 {
            unmap_buffer(&buffer, &map_info);
            return Err(ZcgpuError::Backend(format!(
                "NvBufSurfaceMap(RW) rc={map_rw}"
            )));
        }

        let rc = unsafe {
            let pp = &*(*surf).surface_list;
            let dst0 = pp.mapped_addr.addr[0] as *mut u8;
            let pitch0 = pp.plane_params.pitch[0] as usize;
            match desc.format {
                FrameFormat::Rgba | FrameFormat::Bgrx | FrameFormat::Gray8 => {
                    let row = w * desc.format.packed_bpp().unwrap_or(4) as usize;
                    let spitch = (desc.pitch0 as usize).max(row);
                    for r in 0..h {
                        ptr::copy_nonoverlapping(src.add(r * spitch), dst0.add(r * pitch0), row);
                    }
                }
                FrameFormat::Nv12 => {
                    // The injected pointer is a contiguous packed (h, w, 3)
                    // RGB tensor; convert to BT.601 limited-range Y +
                    // interleaved UV, respecting the surface pitch. Integer
                    // fixed-point (denom 256). Source row stride is w*3
                    // (packed RGB), NOT w or w*4
                    let src_pitch = w * 3;
                    for r in 0..h {
                        let srow = src.add(r * src_pitch);
                        for c in 0..w {
                            let r_ = *srow.add(c * 3) as i32;
                            let g_ = *srow.add(c * 3 + 1) as i32;
                            let b_ = *srow.add(c * 3 + 2) as i32;
                            let y = clamp8(16 + (66 * r_ + 130 * g_ + 25 * b_) / 256);
                            *dst0.add(r * pitch0 + c) = y;
                        }
                    }

                    let dst1 = pp.mapped_addr.addr[1] as *mut u8;
                    let pitch1 = pp.plane_params.pitch[1] as usize;
                    for r in 0..(h / 2) {
                        for c in 0..(w / 2) {
                            // Average the 2x2 block (rows 2r,2r+1 x cols
                            // 2c,2c+1) of the packed RGB source for Cb/Cr
                            let mut rs = 0i32;
                            let mut gs = 0i32;
                            let mut bs = 0i32;
                            for (rr, cc) in [
                                (2 * r, 2 * c),
                                (2 * r, 2 * c + 1),
                                (2 * r + 1, 2 * c),
                                (2 * r + 1, 2 * c + 1),
                            ] {
                                let p = src.add(rr * src_pitch + cc * 3);
                                rs += *p as i32;
                                gs += *p.add(1) as i32;
                                bs += *p.add(2) as i32;
                            }
                            let r_ = rs / 4;
                            let g_ = gs / 4;
                            let b_ = bs / 4;
                            let u = clamp8(128 + (-38 * r_ - 74 * g_ + 112 * b_) / 256);
                            let v = clamp8(128 + (112 * r_ - 94 * g_ - 18 * b_) / 256);
                            *dst1.add(r * pitch1 + c * 2) = u;
                            *dst1.add(r * pitch1 + c * 2 + 1) = v;
                        }
                    }
                }
            };
            let rs = NvBufSurfaceSyncForDevice(surf, 0, -1);
            let _ = NvBufSurfaceUnMap(surf, 0, -1);
            rs
        };
        unmap_buffer(&buffer, &map_info);
        if rc != 0 {
            return Err(ZcgpuError::Backend(format!(
                "NvBufSurfaceSyncForDevice rc={rc}"
            )));
        }
        Ok(buffer)
    }
}

/// Device-side fill for `memory-view=cuda`: `ptr0` is a device pointer, copied GPU to GPU into the
/// pool surface's EGL-registered planes. NV12 arrives as contiguous NV12 bytes (the luma plane,
/// then the interleaved chroma plane right after it, `h * w` bytes in; what `rgb_to_nv12` makes),
/// so both planes are plain row copies too
fn fill_from_device(surf: *mut NvBufSurface, desc: &FrameDescriptor) -> Result<(), ZcgpuError> {
    let dst = nvmm_egl::register_owned(surf)?;
    let (w, h) = (u64::from(desc.width), u64::from(desc.height));
    let Some(bpp) = desc.format.packed_bpp() else {
        let y_pitch = desc.pitch0.max(w);
        nvmm_egl::copy_rows(dst.p0, dst.pitch0, desc.ptr0, y_pitch, w, h)?;
        let uv = if desc.ptr1 != 0 {
            desc.ptr1
        } else {
            desc.ptr0 + y_pitch * h
        };
        let uv_pitch = if desc.pitch1 != 0 { desc.pitch1 } else { w };
        return nvmm_egl::copy_rows(dst.p1, dst.pitch1, uv, uv_pitch, w, h / 2);
    };
    let row = w * bpp;
    nvmm_egl::copy_rows(dst.p0, dst.pitch0, desc.ptr0, desc.pitch0.max(row), row, h)
}

//
// Elements
//

fn nvmm_noop(_: &SrcState) {}

define_sink_element! {
    ty: NvmmSink,
    imp_mod: nvmm_sink,
    gobject_name: "ZcgpuNvmmSink",
    element_name: "zcgpunvmmsink",
    backend: NvmmBackend,
    mem_feature: "NVMM",
    long_name: "Zero-copy NVMM sink (NvBufSurface handoff to Python)",
    klass: "Sink/Video/NVMM",
    description: "Holds the upstream NVMM buffer and emits frame-ready with its plane pointers (a CUDA device pointer via EGL by default, or the CPU-mapped window with memory-view=cpu), then releases it via the release-frame action",
}

define_src_element! {
    ty: NvmmSrc,
    imp_mod: nvmm_src,
    gobject_name: "ZcgpuNvmmSrc",
    element_name: "zcgpunvmmsrc",
    backend: NvmmBackend,
    mem_feature: "NVMM",
    long_name: "Zero-copy NVMM source (pointer injection from Python)",
    klass: "Source/Video/NVMM",
    description: "Live source owning a pool of NvBufSurface-backed buffers; copies the injected frame into one inside the inject-pointer handler (GPU to GPU by default, a CPU copy with memory-view=cpu) and pushes it downstream",
    on_start: nvmm_noop,
    on_stop: nvmm_noop,
}

pub fn register_elements(plugin: &gst::Plugin) -> Result<(), glib::BoolError> {
    nvbufsurface::assert_layout();
    nvmm_egl::assert_layout();
    nvmm_sink::register(plugin)?;
    nvmm_src::register(plugin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maa_struct_layouts_match_jetson() {
        nvbufsurface::assert_layout();
        nvmm_egl::assert_layout();
    }
}
