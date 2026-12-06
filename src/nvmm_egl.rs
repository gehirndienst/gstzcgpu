// Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
// SPDX-License-Identifier: Apache-2.0

//! CUDA device pointers for `NvBufSurface` frames through EGL interop (`memory-view=cuda`)
//!
//! The other NVMM route (`NvBufSurfaceMap` -> `mappedAddr`, see `nvmm.rs`) is a CPU window
//! This one is how NVIDIA's own Jetson samples get CUDA pointers for a SURFACE_ARRAY surface:
//!
//! ```text
//! NvBufSurfaceMapEglImage -> mappedAddr.eglImage
//! cuGraphicsEGLRegisterImage -> CUgraphicsResource
//! cuGraphicsResourceGetMappedEglFrame -> CUeglFrame { pPitch[plane], pitch }
//! ... torch reads/writes pPitch[i] as ordinary device memory ...
//! cuCtxSynchronize; cuGraphicsUnregisterResource; NvBufSurfaceUnMapEglImage
//! ```
//!

use std::collections::HashSet;
use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ptr;
use std::sync::{LazyLock, Mutex, OnceLock};

use crate::common::{CAT, ZcgpuError};
use crate::common::{Geometry, Lookup, RegCache};
use crate::nvbufsurface::NvBufSurface;

type CuResult = i32;
type CuContext = *mut c_void;
type CuGraphicsResource = *mut c_void;
const CU_EGL_FRAME_TYPE_PITCH: u32 = 1;

#[repr(C)]
struct CuEglFrame {
    p_pitch: [*mut c_void; 3],
    width: u32,
    height: u32,
    depth: u32,
    pitch: u32,
    plane_count: u32,
    num_channels: u32,
    frame_type: u32,
    egl_color_format: u32,
    cu_format: u32,
}

const CU_MEMORYTYPE_DEVICE: u32 = 2;

#[repr(C)]
struct CudaMemcpy2D {
    src_x_in_bytes: usize,
    src_y: usize,
    src_memory_type: u32,
    src_host: *const c_void,
    src_device: u64,
    src_array: *mut c_void,
    src_pitch: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_memory_type: u32,
    dst_host: *mut c_void,
    dst_device: u64,
    dst_array: *mut c_void,
    dst_pitch: usize,
    width_in_bytes: usize,
    height: usize,
}

unsafe extern "C" {
    fn cuInit(flags: u32) -> CuResult;
    fn cuDeviceGet(device: *mut i32, ordinal: i32) -> CuResult;
    fn cuDevicePrimaryCtxRetain(ctx: *mut CuContext, device: i32) -> CuResult;
    fn cuCtxPushCurrent_v2(ctx: CuContext) -> CuResult;
    fn cuCtxPopCurrent_v2(ctx: *mut CuContext) -> CuResult;
    fn cuCtxSynchronize() -> CuResult;
    fn cuGraphicsEGLRegisterImage(
        res: *mut CuGraphicsResource,
        image: *mut c_void,
        flags: u32,
    ) -> CuResult;
    fn cuGraphicsResourceGetMappedEglFrame(
        frame: *mut CuEglFrame,
        res: CuGraphicsResource,
        index: u32,
        mip_level: u32,
    ) -> CuResult;
    fn cuGraphicsUnregisterResource(res: CuGraphicsResource) -> CuResult;
    fn cuMemcpy2D_v2(copy: *const CudaMemcpy2D) -> CuResult;
    fn NvBufSurfaceMapEglImage(surf: *mut NvBufSurface, index: i32) -> i32;
    fn NvBufSurfaceUnMapEglImage(surf: *mut NvBufSurface, index: i32) -> i32;
}

/// Device pointers and pitches of one registered frame (plane 1 is 0 for single-plane formats)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Planes {
    pub p0: u64,
    pub p1: u64,
    pub pitch0: u64,
    pub pitch1: u64,
}

#[derive(Debug, Clone, Copy)]
struct Registered {
    res: usize,
    planes: Planes,
}

/// surface address -> its registration, for every surface registered right now
static CACHE: LazyLock<RegCache<Registered>> = LazyLock::new(RegCache::new);

/// Surfaces whose CURRENT frame was published through EGL, so `release` can tell an EGL frame from
/// a CPU-window one
static DELIVERED: LazyLock<Mutex<HashSet<usize>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

fn delivered() -> std::sync::MutexGuard<'static, HashSet<usize>> {
    DELIVERED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn cu(what: &str, rc: CuResult) -> Result<(), ZcgpuError> {
    if rc == 0 {
        Ok(())
    } else {
        Err(ZcgpuError::Backend(format!("{what} rc={rc}")))
    }
}

fn primary_ctx() -> Result<CuContext, ZcgpuError> {
    static CTX: OnceLock<Result<usize, String>> = OnceLock::new();
    CTX.get_or_init(|| unsafe {
        let mut dev = 0i32;
        let mut ctx: CuContext = ptr::null_mut();
        cu("cuInit", cuInit(0))
            .and_then(|()| cu("cuDeviceGet", cuDeviceGet(&mut dev, 0)))
            .and_then(|()| {
                cu(
                    "cuDevicePrimaryCtxRetain",
                    cuDevicePrimaryCtxRetain(&mut ctx, dev),
                )
            })
            .map(|()| ctx as usize)
            .map_err(|e| format!("{e}; the default memory-view=cuda needs the CUDA driver, set memory-view=cpu to use the CPU window"))
    })
    .clone()
    .map(|c| c as CuContext)
    .map_err(ZcgpuError::Backend)
}

struct CtxGuard;
impl CtxGuard {
    fn enter() -> Result<Self, ZcgpuError> {
        cu("cuCtxPushCurrent", unsafe {
            cuCtxPushCurrent_v2(primary_ctx()?)
        })?;
        Ok(Self)
    }
}

impl Drop for CtxGuard {
    fn drop(&mut self) {
        let mut popped: CuContext = ptr::null_mut();
        unsafe { cuCtxPopCurrent_v2(&mut popped) };
    }
}

/// Undo `NvBufSurfaceMapEglImage` (+ the CUDA registration when `res` is set)
unsafe fn teardown(surf: *mut NvBufSurface, res: Option<CuGraphicsResource>) {
    unsafe {
        if let Some(res) = res {
            let rc = cuGraphicsUnregisterResource(res);
            if rc != 0 {
                gst::warning!(CAT, "cuGraphicsUnregisterResource rc={rc}");
            }
        }
        let rc = NvBufSurfaceUnMapEglImage(surf, 0);
        if rc != 0 {
            gst::warning!(CAT, "NvBufSurfaceUnMapEglImage rc={rc}");
        }
    }
}

/// Map the surface's EGLImage, register it with CUDA and read its device planes. The caller
/// owns the returned resource and must `teardown` it. Needs the primary context current
unsafe fn register(surf: *mut NvBufSurface) -> Result<(CuGraphicsResource, Planes), ZcgpuError> {
    unsafe {
        cu("NvBufSurfaceMapEglImage", NvBufSurfaceMapEglImage(surf, 0))?;
        let params = (*surf).surface_list;
        let egl = if params.is_null() {
            ptr::null_mut()
        } else {
            (*params).mapped_addr.egl_image
        };
        if egl.is_null() {
            teardown(surf, None);
            return Err(ZcgpuError::Backend("surface has no EGLImage".into()));
        }

        let mut res: CuGraphicsResource = ptr::null_mut();
        if let Err(e) = cu(
            "cuGraphicsEGLRegisterImage",
            cuGraphicsEGLRegisterImage(&mut res, egl, 0),
        ) {
            teardown(surf, None);
            return Err(e);
        }

        let mut frame: CuEglFrame = std::mem::zeroed();
        if let Err(e) = cu(
            "cuGraphicsResourceGetMappedEglFrame",
            cuGraphicsResourceGetMappedEglFrame(&mut frame, res, 0, 0),
        ) {
            teardown(surf, Some(res));
            return Err(e);
        }

        let planes = &(*params).plane_params;
        if frame.frame_type != CU_EGL_FRAME_TYPE_PITCH || frame.pitch != planes.pitch[0] {
            let msg = format!(
                "EGL gives CUDA no pitch-linear device pointer for this surface (frameType={} \
                 eglColorFormat={} planes={} pitch={} surface pitch={}); use a pitch-linear surface (nvvidconv bl-output=false) or memory-view=cpu",
                frame.frame_type,
                frame.egl_color_format,
                frame.plane_count,
                frame.pitch,
                planes.pitch[0]
            );
            teardown(surf, Some(res));
            return Err(ZcgpuError::Backend(msg));
        }

        Ok((
            res,
            Planes {
                p0: frame.p_pitch[0] as u64,
                p1: if frame.plane_count >= 2 {
                    frame.p_pitch[1] as u64
                } else {
                    0
                },
                pitch0: u64::from(planes.pitch[0]),
                pitch1: u64::from(planes.pitch[1]),
            },
        ))
    }
}

fn geometry_of(surf: *mut NvBufSurface) -> Result<Geometry, ZcgpuError> {
    // `surf` is live (the caller holds its buffer / owns it) and its list has one entry
    unsafe {
        let params = (*surf).surface_list;
        if params.is_null() {
            return Err(ZcgpuError::Backend("null surfaceList".into()));
        }
        let p = &*params;
        Ok(Geometry {
            width: p.width,
            height: p.height,
            color_format: p.color_format,
            pitch0: p.plane_params.pitch[0],
        })
    }
}

fn drop_registration(surf: *mut NvBufSurface, r: Registered) {
    match CtxGuard::enter() {
        Ok(_ctx) => unsafe { teardown(surf, Some(r.res as CuGraphicsResource)) },
        Err(e) => gst::warning!(CAT, "cannot drop an EGL registration: {e}"),
    }
}

fn cached_planes(
    surf: *mut NvBufSurface,
    memory: Option<*mut gst::ffi::GstMemory>,
) -> Result<Planes, ZcgpuError> {
    let geometry = geometry_of(surf)?;
    let key = surf as usize;
    match CACHE.lookup(key, geometry) {
        Lookup::Hit(r) => return Ok(r.planes),
        Lookup::Stale(old) => drop_registration(surf, old),
        Lookup::Miss => {}
    }
    let _ctx = CtxGuard::enter()?;
    let (res, planes) = unsafe { register(surf)? };
    let new = Registered {
        res: res as usize,
        planes,
    };
    if let Some(replaced) = CACHE.insert(key, geometry, new) {
        drop_registration(surf, replaced); // two threads registered the same surface at once
    }
    if let Some(memory) = memory {
        unsafe { watch(memory, key) };
    }
    Ok(planes)
}

/// Called by GStreamer just before the memory that carries the surface is freed (so before the
/// surface is destroyed): the registration must not outlive it
unsafe extern "C" fn memory_freed(data: glib::ffi::gpointer, _obj: *mut gst::ffi::GstMiniObject) {
    forget(data as usize as *mut NvBufSurface);
}

/// `memory` is a live GstMemory
unsafe fn watch(memory: *mut gst::ffi::GstMemory, key: usize) {
    unsafe {
        gst::ffi::gst_mini_object_weak_ref(
            memory.cast(),
            Some(memory_freed),
            key as glib::ffi::gpointer,
        );
    }
}

/// Drop the registration of a surface, if it has one (a no-op the second time). Runs when the
/// surface is about to be destroyed, from whichever of the allocator's `free` or the memory's weak
/// ref gets there first
pub(crate) fn forget(surf: *mut NvBufSurface) {
    delivered().remove(&(surf as usize));
    if let Some(r) = CACHE.remove(surf as usize) {
        drop_registration(surf, r);
    }
}

/// Device planes of a frame the sink was handed, registering its surface on first sight. `memory`
/// is the buffer's `GstMemory` (the weak ref that invalidates the registration hangs on it). Pair
/// with `release`
pub(crate) fn publish(
    surf: *mut NvBufSurface,
    memory: *mut gst::ffi::GstMemory,
) -> Result<Planes, ZcgpuError> {
    let planes = cached_planes(surf, Some(memory))?;
    delivered().insert(surf as usize);
    Ok(planes)
}

pub(crate) fn register_owned(surf: *mut NvBufSurface) -> Result<Planes, ZcgpuError> {
    cached_planes(surf, None)
}

/// Copy `height` rows of `width_bytes` between two device pointers
pub(crate) fn copy_rows(
    dst: u64,
    dst_pitch: u64,
    src: u64,
    src_pitch: u64,
    width_bytes: u64,
    height: u64,
) -> Result<(), ZcgpuError> {
    let _ctx = CtxGuard::enter()?;
    let copy = CudaMemcpy2D {
        src_x_in_bytes: 0,
        src_y: 0,
        src_memory_type: CU_MEMORYTYPE_DEVICE,
        src_host: ptr::null(),
        src_device: src,
        src_array: ptr::null_mut(),
        src_pitch: src_pitch as usize,
        dst_x_in_bytes: 0,
        dst_y: 0,
        dst_memory_type: CU_MEMORYTYPE_DEVICE,
        dst_host: ptr::null_mut(),
        dst_device: dst,
        dst_array: ptr::null_mut(),
        dst_pitch: dst_pitch as usize,
        width_in_bytes: width_bytes as usize,
        height: height as usize,
    };
    cu("cuMemcpy2D", unsafe { cuMemcpy2D_v2(&copy) })?;
    cu("cuCtxSynchronize", unsafe { cuCtxSynchronize() })
}

/// End the frame `publish` handed out for `surf`. Returns false when that frame did not use EGL
/// (a CPU-window frame), so the caller falls back to the MAA unmap
///
/// Waits for the context: the consumer's kernels on torch's stream may still be reading the
/// surface, and once the buffer goes back upstream it is overwritten. The registration stays
pub(crate) fn release(surf: *mut NvBufSurface) -> bool {
    if !delivered().remove(&(surf as usize)) {
        return false;
    }
    match CtxGuard::enter() {
        Ok(_ctx) => {
            let rc = unsafe { cuCtxSynchronize() };
            if rc != 0 {
                gst::warning!(CAT, "cuCtxSynchronize rc={rc}");
            }
        }
        Err(e) => gst::warning!(CAT, "cannot wait for the CUDA context: {e}"),
    }
    true
}

// J. 6.x, 7.x
pub(crate) fn assert_layout() {
    assert_eq!(size_of::<CudaMemcpy2D>(), 128);
    assert_eq!(size_of::<CuEglFrame>(), 64);
    assert_eq!(offset_of!(CuEglFrame, width), 24);
    assert_eq!(offset_of!(CuEglFrame, pitch), 36);
    assert_eq!(offset_of!(CuEglFrame, plane_count), 40);
    assert_eq!(offset_of!(CuEglFrame, frame_type), 48);
}
