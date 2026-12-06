// Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
// SPDX-License-Identifier: Apache-2.0

//! The `NvBufSurface` C API as this crate uses it: `repr(C)` mirrors of NVIDIA's structs:
//! `nvbufsurface.h` and the `extern` functions

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::mem::{offset_of, size_of};

pub(crate) const NVBUF_MAX_PLANES: usize = 4;
pub(crate) const NVBUF_MEM_SURFACE_ARRAY: i32 = 4;
pub(crate) const NVBUF_LAYOUT_PITCH: i32 = 0;
pub(crate) const NVBUF_LAYOUT_BLOCK_LINEAR: i32 = 1;
pub(crate) const NVBUF_COLOR_FORMAT_GRAY8: i32 = 1;
pub(crate) const NVBUF_COLOR_FORMAT_NV12: i32 = 6;
pub(crate) const NVBUF_COLOR_FORMAT_RGBA: i32 = 19;
pub(crate) const NVBUF_COLOR_FORMAT_BGRX: i32 = 24;
pub(crate) const NVBUF_MAP_READ_WRITE: i32 = 2;

#[repr(C)]
#[derive(Debug)]
pub(crate) struct NvBufSurfacePlaneParams {
    pub(crate) num_planes: u32,
    pub(crate) width: [u32; NVBUF_MAX_PLANES],
    pub(crate) height: [u32; NVBUF_MAX_PLANES],
    pub(crate) pitch: [u32; NVBUF_MAX_PLANES],
    pub(crate) offset: [u32; NVBUF_MAX_PLANES],
    pub(crate) psize: [u32; NVBUF_MAX_PLANES],
    pub(crate) bytes_per_pix: [u32; NVBUF_MAX_PLANES],
    pub(crate) _reserved: [*mut c_void; 16],
}

#[repr(C)]
#[derive(Debug)]
pub(crate) struct NvBufSurfaceMappedAddr {
    pub(crate) addr: [*mut c_void; NVBUF_MAX_PLANES],
    pub(crate) egl_image: *mut c_void,
    pub(crate) _reserved: [*mut c_void; 4],
}

#[repr(C)]
#[derive(Debug)]
pub(crate) struct NvBufSurfaceParams {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pitch: u32,
    pub(crate) color_format: i32,
    pub(crate) layout: i32,
    pub(crate) buffer_desc: u64,
    pub(crate) data_size: u32,
    pub(crate) data_ptr: *mut c_void,
    pub(crate) plane_params: NvBufSurfacePlaneParams,
    pub(crate) mapped_addr: NvBufSurfaceMappedAddr,
    pub(crate) paramex: *mut c_void,
    pub(crate) _reserved: [*mut c_void; 3],
}

#[repr(C)]
#[derive(Debug)]
pub(crate) struct NvBufSurface {
    pub(crate) gpu_id: u32,
    pub(crate) batch_size: u32,
    pub(crate) num_filled: u32,
    pub(crate) is_contiguous: bool,
    pub(crate) mem_type: i32,
    pub(crate) surface_list: *mut NvBufSurfaceParams,
    pub(crate) _reserved: [*mut c_void; 4],
}

#[repr(C)]
#[derive(Debug, Default)]
pub(crate) struct NvBufSurfaceCreateParams {
    pub(crate) gpu_id: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) size: u32,
    pub(crate) is_contiguous: bool,
    pub(crate) color_format: i32,
    pub(crate) layout: i32,
    pub(crate) mem_type: i32,
}

#[repr(C)]
#[derive(Debug, Default)]
pub(crate) struct NvBufSurfaceChromaSubsamplingParams {
    pub(crate) chroma_loc_horiz: u8,
    pub(crate) chroma_loc_vert: u8,
}

#[repr(C)]
#[derive(Debug)]
pub(crate) struct NvBufSurfaceMapPlaneParams {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pitch: u32,
    pub(crate) offset: u32,
    pub(crate) psize: u32,
    pub(crate) secondfieldoffset: u32,
    pub(crate) blockheightlog2: u32,
    pub(crate) flags: u64,
    pub(crate) _reserved: [u8; 64],
}

#[repr(C)]
#[derive(Debug)]
pub(crate) struct NvBufSurfaceMapParams {
    pub(crate) num_planes: u32,
    pub(crate) gpu_id: u32,
    pub(crate) fd: u64,
    pub(crate) total_size: u32,
    pub(crate) mem_type: i32,
    pub(crate) layout: i32,
    pub(crate) scanformat: i32,
    pub(crate) color_format: i32,
    pub(crate) chroma_subsampling: NvBufSurfaceChromaSubsamplingParams,
    pub(crate) planes: [NvBufSurfaceMapPlaneParams; NVBUF_MAX_PLANES],
    pub(crate) _reserved: [u8; 64],
}

unsafe extern "C" {
    pub(crate) fn NvBufSurfaceCreate(
        surf: *mut *mut NvBufSurface,
        batch_size: u32,
        params: *mut NvBufSurfaceCreateParams,
    ) -> i32;
    pub(crate) fn NvBufSurfaceDestroy(surf: *mut NvBufSurface) -> i32;
    pub(crate) fn NvBufSurfaceMap(
        surf: *mut NvBufSurface,
        index: i32,
        plane: i32,
        map_type: i32,
    ) -> i32;
    pub(crate) fn NvBufSurfaceUnMap(surf: *mut NvBufSurface, index: i32, plane: i32) -> i32;
    pub(crate) fn NvBufSurfaceSyncForCpu(surf: *mut NvBufSurface, index: i32, plane: i32) -> i32;
    pub(crate) fn NvBufSurfaceSyncForDevice(surf: *mut NvBufSurface, index: i32, plane: i32)
    -> i32;
    pub(crate) fn NvBufSurfaceGetMapParams(
        surf: *const NvBufSurface,
        index: i32,
        out_params: *mut NvBufSurfaceMapParams,
    ) -> i32;
}

/// J. 6.x, 7.x
pub(crate) fn assert_layout() {
    // NvBufSurface
    assert_eq!(size_of::<NvBufSurface>(), 64);
    assert_eq!(offset_of!(NvBufSurface, mem_type), 16);
    assert_eq!(offset_of!(NvBufSurface, surface_list), 24);
    // NvBufSurfaceParams
    assert_eq!(size_of::<NvBufSurfaceParams>(), 384);
    assert_eq!(offset_of!(NvBufSurfaceParams, data_ptr), 40);
    assert_eq!(offset_of!(NvBufSurfaceParams, plane_params), 48);
    assert_eq!(offset_of!(NvBufSurfaceParams, mapped_addr), 280);
    // NvBufSurfacePlaneParams
    assert_eq!(size_of::<NvBufSurfacePlaneParams>(), 232);
    assert_eq!(offset_of!(NvBufSurfacePlaneParams, pitch), 36);
    assert_eq!(offset_of!(NvBufSurfacePlaneParams, offset), 52);
    assert_eq!(offset_of!(NvBufSurfacePlaneParams, psize), 68);
    // NvBufSurfaceMappedAddr
    assert_eq!(size_of::<NvBufSurfaceMappedAddr>(), 72);
    assert_eq!(offset_of!(NvBufSurfaceMappedAddr, addr), 0);
    // NvBufSurfaceCreateParams
    assert_eq!(size_of::<NvBufSurfaceCreateParams>(), 32);
    assert_eq!(offset_of!(NvBufSurfaceCreateParams, color_format), 20);
    assert_eq!(offset_of!(NvBufSurfaceCreateParams, mem_type), 28);
}
