// Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
// SPDX-License-Identifier: Apache-2.0
#![cfg_attr(not(any(feature = "cuda", feature = "nvmm")), allow(dead_code))]

pub(crate) mod common;
pub(crate) mod sink;
pub(crate) mod src;

#[cfg(feature = "cuda")]
pub(crate) mod cuda;
#[cfg(feature = "nvmm")]
pub(crate) mod nvbufsurface;
#[cfg(feature = "nvmm")]
pub(crate) mod nvmm;
#[cfg(feature = "nvmm")]
pub(crate) mod nvmm_egl;

fn register_elements(plugin: &gst::Plugin) -> Result<(), glib::BoolError> {
    let _ = plugin;
    #[cfg(feature = "cuda")]
    cuda::register_elements(plugin)?;
    #[cfg(feature = "nvmm")]
    nvmm::register_elements(plugin)?;
    #[allow(unreachable_code)]
    Ok(())
}

fn plugin_init(plugin: &gst::Plugin) -> Result<(), glib::BoolError> {
    register_elements(plugin)
}

gst::plugin_define!(
    zcgpu,
    "Zerocopy GStreamer <-> Python GPU frame bridge (NVMM/CUDA)",
    plugin_init,
    env!("CARGO_PKG_VERSION"),
    "Apache 2.0",
    env!("CARGO_PKG_NAME"),
    env!("CARGO_PKG_REPOSITORY"),
    "https://github.com/gehirndienst/gstzcgpu"
);
