// Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
// SPDX-License-Identifier: Apache-2.0

//! Shared GstBaseSrc plumbing
//!
//! The backend supplies the pool creation and the per-frame copy (`fill_buffer`: GPU to GPU, or a
//! CPU row copy for the NVMM cpu view); everything else (`inject-pointer`, the `create()` wait,
//! timestamps, state) is shared
//!

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use glib::subclass::Signal;
use gst::prelude::*;
use gst_base::subclass::base_src::CreateSuccess;

use crate::common::{
    FrameDescriptor, FrameFormat, MemoryView, StageTimer, ZcgpuError, post_error, post_stage,
    u64_to_clock,
};

pub const DEFAULT_POOL_SIZE: u32 = 4;
/// 0 = wait for a frame until one arrives or the element flushes (like `appsrc`)
pub const DEFAULT_TIMEOUT_MS: u32 = 0;
/// The GPU ordinal; the Jetson has one GPU, so NVMM accepts only 0
pub const DEFAULT_GPU_ID: u32 = 0;

pub const PROP_WIDTH: &str = "width";
pub const PROP_HEIGHT: &str = "height";
pub const PROP_FORMAT: &str = "format";
pub const PROP_POOL_SIZE: &str = "pool-size";
pub const PROP_TIMEOUT: &str = "timeout";
pub const PROP_GPU_ID: &str = "gpu-id";
pub const PROP_STAGE_MESSAGES: &str = "stage-messages";
pub const PROP_MEMORY_VIEW: &str = "memory-view";

/// What `fill_buffer` needs besides the pool and the frame
pub struct FillCtx {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub stream: *mut core::ffi::c_void,
    #[cfg_attr(not(feature = "nvmm"), allow(dead_code))]
    pub view: MemoryView,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub gpu_id: u32,
}

pub trait ZcgpuSourceBackend: Send + Sync {
    /// Create and start a pool of `pool_size` GPU buffers matching the
    /// negotiated caps on GPU `gpu_id`. The returned pool is already started (ready to
    /// `acquire_buffer`)
    fn make_pool(
        &self,
        caps: &gst::Caps,
        pool_size: u32,
        gpu_id: u32,
    ) -> Result<gst::BufferPool, ZcgpuError>;

    /// Copy the injected frame (`desc`) into a fresh pool buffer: GPU to GPU, or a CPU row copy for
    /// the NVMM cpu view (`ctx.view`). Returns the prepared buffer, the caller pushes it
    /// downstream. Timestamps are not the backend's job: `inject_fill` sets the pts and duration
    /// it was given, and otherwise BaseSrc's `do-timestamp` stamps the running time
    fn fill_buffer(
        &self,
        pool: &gst::BufferPool,
        desc: &FrameDescriptor,
        ctx: &FillCtx,
    ) -> Result<gst::Buffer, ZcgpuError>;

    /// Expected memory-type name ("CUDAMemory" / "NVMM") - the src caps feature
    fn expected_memory(&self) -> &'static str;
}

#[derive(Default)]
struct Inbox {
    ready: Option<gst::Buffer>,
}

pub struct SrcState {
    inbox: std::sync::Mutex<Inbox>,
    inbox_cond: std::sync::Condvar,
    pub pool: std::sync::Mutex<Option<gst::BufferPool>>,
    pub caps: std::sync::Mutex<Option<gst::Caps>>,
    pub video_info: std::sync::Mutex<Option<gst_video::VideoInfo>>,
    width: AtomicU32,
    height: AtomicU32,
    format: AtomicU8,
    pool_size: AtomicU32,
    timeout_ms: AtomicU32,
    gpu_id: AtomicU32,
    stage_messages: AtomicBool,
    memory_view: AtomicU8,
    flushing: AtomicBool,
    pub stream: AtomicPtr<core::ffi::c_void>,
}

impl Default for SrcState {
    fn default() -> Self {
        Self::new(
            128,
            128,
            FrameFormat::Rgba,
            DEFAULT_POOL_SIZE,
            DEFAULT_TIMEOUT_MS,
        )
    }
}

impl SrcState {
    pub fn new(
        width: u32,
        height: u32,
        format: FrameFormat,
        pool_size: u32,
        timeout_ms: u32,
    ) -> Self {
        Self {
            inbox: std::sync::Mutex::new(Inbox::default()),
            inbox_cond: std::sync::Condvar::new(),
            pool: std::sync::Mutex::new(None),
            caps: std::sync::Mutex::new(None),
            video_info: std::sync::Mutex::new(None),
            width: AtomicU32::new(width),
            height: AtomicU32::new(height),
            format: AtomicU8::new(format as u8),
            pool_size: AtomicU32::new(pool_size),
            timeout_ms: AtomicU32::new(timeout_ms),
            gpu_id: AtomicU32::new(DEFAULT_GPU_ID),
            stage_messages: AtomicBool::new(false),
            memory_view: AtomicU8::new(MemoryView::default() as u8),
            flushing: AtomicBool::new(false),
            stream: AtomicPtr::new(core::ptr::null_mut()),
        }
    }

    pub(crate) fn lock<'a, T>(
        &'a self,
        m: &'a std::sync::Mutex<T>,
    ) -> std::sync::MutexGuard<'a, T> {
        m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn width(&self) -> u32 {
        self.width.load(Ordering::Acquire)
    }
    pub fn height(&self) -> u32 {
        self.height.load(Ordering::Acquire)
    }
    pub fn format(&self) -> FrameFormat {
        match self.format.load(Ordering::Acquire) {
            1 => FrameFormat::Rgba,
            2 => FrameFormat::Bgrx,
            3 => FrameFormat::Gray8,
            _ => FrameFormat::Nv12,
        }
    }
    pub fn pool_size(&self) -> u32 {
        self.pool_size.load(Ordering::Acquire)
    }
    pub fn timeout_ms(&self) -> u32 {
        self.timeout_ms.load(Ordering::Acquire)
    }

    fn inbox(&self) -> std::sync::MutexGuard<'_, Inbox> {
        self.inbox
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn stash_ready(&self, buffer: gst::Buffer) {
        self.inbox().ready = Some(buffer);
        self.inbox_cond.notify_one();
    }

    pub fn take_ready(&self) -> Option<gst::Buffer> {
        self.inbox().ready.take()
    }

    pub fn stage_messages(&self) -> bool {
        self.stage_messages.load(Ordering::Relaxed)
    }
    pub fn set_stage_messages(&self, v: bool) {
        self.stage_messages.store(v, Ordering::Relaxed);
    }

    pub fn gpu_id(&self) -> u32 {
        self.gpu_id.load(Ordering::Acquire)
    }
    pub fn set_gpu_id(&self, v: u32) {
        self.gpu_id.store(v, Ordering::Release);
    }

    pub fn memory_view(&self) -> MemoryView {
        match self.memory_view.load(Ordering::Acquire) {
            1 => MemoryView::Cuda,
            _ => MemoryView::Cpu,
        }
    }
    pub fn set_memory_view(&self, v: MemoryView) {
        self.memory_view.store(v as u8, Ordering::Release);
    }

    pub fn clone_pool(&self) -> Option<gst::BufferPool> {
        self.lock(&self.pool).clone()
    }

    pub fn set_width(&self, v: u32) {
        self.width.store(v, Ordering::Release);
    }
    pub fn set_height(&self, v: u32) {
        self.height.store(v, Ordering::Release);
    }
    pub fn set_format(&self, f: FrameFormat) {
        self.format.store(f as u8, Ordering::Release);
    }
    pub fn set_pool_size(&self, v: u32) {
        self.pool_size.store(v, Ordering::Release);
    }
    pub fn set_timeout_ms(&self, v: u32) {
        self.timeout_ms.store(v, Ordering::Release);
    }
    pub fn set_video_info(&self, info: gst_video::VideoInfo) {
        let mut g = self.lock(&self.video_info);
        *g = Some(info);
    }

    pub fn fixed_caps_for(&self, mem: &str) -> gst::Caps {
        let s = format!(
            "video/x-raw(memory:{mem}), format=(string){}, width=(int){}, height=(int){}",
            self.format().as_str(),
            self.width(),
            self.height()
        );
        s.parse::<gst::Caps>()
            .unwrap_or_else(|_| panic!("fixed caps template must parse: {s}"))
    }
}

pub(crate) fn properties() -> Vec<glib::ParamSpec> {
    vec![
        glib::ParamSpecUInt::builder(PROP_WIDTH)
            .minimum(1)
            .default_value(128)
            .blurb("Frame width for the source pool")
            .build(),
        glib::ParamSpecUInt::builder(PROP_HEIGHT)
            .minimum(1)
            .default_value(128)
            .blurb("Frame height for the source pool")
            .build(),
        glib::ParamSpecString::builder(PROP_FORMAT)
            .default_value("RGBA")
            .blurb("Pixel format (NV12, RGBA, BGRx or GRAY8)")
            .build(),
        glib::ParamSpecUInt::builder(PROP_POOL_SIZE)
            .minimum(1)
            .maximum(64)
            .default_value(DEFAULT_POOL_SIZE)
            .blurb("Number of buffers in the source's GPU pool")
            .build(),
        glib::ParamSpecUInt::builder(PROP_TIMEOUT)
            .minimum(0)
            .default_value(DEFAULT_TIMEOUT_MS)
            .blurb(
                "Watchdog: ms without an injected frame before create() fails (0 = wait forever)",
            )
            .build(),
        glib::ParamSpecUInt::builder(PROP_GPU_ID)
            .default_value(DEFAULT_GPU_ID)
            .blurb("GPU ordinal for the pool (cuda: the CUDA device; nvmm: the Jetson has one GPU, so 0)")
            .build(),
        glib::ParamSpecBoolean::builder(PROP_STAGE_MESSAGES)
            .default_value(false)
            .blurb("Post per-frame zcgpu-stage latency messages on the bus")
            .build(),
        glib::ParamSpecEnum::builder::<MemoryView>(PROP_MEMORY_VIEW)
            .blurb("Where the injected pointer lives (nvmm: cuda = a device pointer, NV12 as NV12 bytes; cpu = host memory, NV12 as packed RGB)")
            .build(),
    ]
}

pub(crate) fn signals() -> Vec<glib::subclass::Signal> {
    vec![inject_pointer_signal()]
}

pub fn inject_pointer_signal() -> Signal {
    // (pointer, pts, duration): the timestamps are optional, GST_CLOCK_TIME_NONE (u64::MAX) = none
    Signal::builder("inject-pointer")
        .param_types([
            <u64 as glib::prelude::StaticType>::static_type(),
            <u64 as glib::prelude::StaticType>::static_type(),
            <u64 as glib::prelude::StaticType>::static_type(),
        ])
        .action()
        .build()
}

impl SrcState {
    pub fn set_property(&self, name: &str, value: &glib::Value) {
        match name {
            PROP_WIDTH => {
                if let Ok(v) = value.get::<u32>() {
                    self.set_width(v)
                }
            }
            PROP_HEIGHT => {
                if let Ok(v) = value.get::<u32>() {
                    self.set_height(v)
                }
            }
            PROP_FORMAT => {
                if let Ok(v) = value.get::<glib::GString>()
                    && let Some(f) = FrameFormat::from_caps_string(v.as_str())
                {
                    self.set_format(f);
                }
            }
            PROP_POOL_SIZE => {
                if let Ok(v) = value.get::<u32>() {
                    self.set_pool_size(v)
                }
            }
            PROP_TIMEOUT => {
                if let Ok(v) = value.get::<u32>() {
                    self.set_timeout_ms(v)
                }
            }
            PROP_GPU_ID => {
                if let Ok(v) = value.get::<u32>() {
                    self.set_gpu_id(v)
                }
            }
            PROP_STAGE_MESSAGES => {
                if let Ok(v) = value.get::<bool>() {
                    self.set_stage_messages(v)
                }
            }
            PROP_MEMORY_VIEW => {
                if let Ok(v) = value.get::<MemoryView>() {
                    self.set_memory_view(v)
                }
            }
            _ => {}
        }
    }

    pub fn property(&self, pspec: &glib::ParamSpec) -> glib::Value {
        match pspec.name() {
            PROP_WIDTH => self.width().to_value(),
            PROP_HEIGHT => self.height().to_value(),
            PROP_FORMAT => self.format().as_str().to_value(),
            PROP_POOL_SIZE => self.pool_size().to_value(),
            PROP_TIMEOUT => self.timeout_ms().to_value(),
            PROP_GPU_ID => self.gpu_id().to_value(),
            PROP_STAGE_MESSAGES => self.stage_messages().to_value(),
            PROP_MEMORY_VIEW => self.memory_view().to_value(),
            _ => glib::Value::from_type(pspec.value_type()),
        }
    }
}

pub fn caps<B: ZcgpuSourceBackend>(state: &SrcState, backend: &B) -> Option<gst::Caps> {
    state
        .lock(&state.caps)
        .clone()
        .or_else(|| Some(state.fixed_caps_for(backend.expected_memory())))
}

/// `BaseSrcImpl::start` body: build fixed caps from properties, create and
/// start the backend pool, remember both
pub fn start<B: ZcgpuSourceBackend>(
    element: &gst::Element,
    state: &SrcState,
    backend: &B,
) -> Result<(), gst::ErrorMessage> {
    let caps = state.fixed_caps_for(backend.expected_memory());
    let pool = backend
        .make_pool(&caps, state.pool_size(), state.gpu_id())
        .map_err(|e| {
            post_error(element, &e);
            gst::error_msg!(
                ZcgpuError::NoPool.core_code(),
                ("failed to create buffer pool: {e}")
            )
        })?;

    if let Ok(info) = gst_video::VideoInfo::from_caps(&caps) {
        state.set_video_info(info);
    }
    *state.lock(&state.pool) = Some(pool);
    *state.lock(&state.caps) = Some(caps);
    Ok(())
}

pub fn unlock(state: &SrcState) {
    let _guard = state.inbox(); // set the flag under the lock: no lost wakeup
    state.flushing.store(true, Ordering::Release);
    state.inbox_cond.notify_all();
}

pub fn unlock_stop(state: &SrcState) {
    state.flushing.store(false, Ordering::Release);
}

pub fn stop(state: &SrcState) {
    *state.lock(&state.pool) = None;
    let mut g = state.inbox();
    g.ready = None;
}

pub fn set_caps(state: &SrcState, caps: &gst::Caps) {
    *state.lock(&state.caps) = Some(caps.clone());
    if let Ok(info) = gst_video::VideoInfo::from_caps(caps) {
        state.set_video_info(info);
    }
}

/// `inject-pointer` body: copy the injected frame into a pool buffer **right now**, inside
/// the action handler, and stash it for `create()`
///
/// It must not be deferred: the caller emits `inject-pointer` and then `release-frame`, and
/// the injected pointer usually aliases the sink's frame (a zero-copy tensor). Once
/// `release-frame` returns, the buffer goes back to its upstream pool and can be overwritten
/// (CUDA), or its CPU mapping / EGL registration dropped (NVMM). Action signals are synchronous, so a copy made
/// here always finishes before that `release-frame` returns
fn inject_fill<B: ZcgpuSourceBackend>(
    element: &gst::Element,
    state: &SrcState,
    backend: &B,
    ptr: u64,
    pts: Option<gst::ClockTime>,
    duration: Option<gst::ClockTime>,
) -> Result<(), ZcgpuError> {
    if ptr == 0 {
        return Err(ZcgpuError::InvalidPointer(0));
    }
    let info = state
        .lock(&state.video_info)
        .clone()
        .ok_or(ZcgpuError::NoPool)?;
    let format = FrameFormat::from_video(info.format())
        .ok_or_else(|| ZcgpuError::UnsupportedFormat(format!("{:?}", info.format())))?;
    let desc = FrameDescriptor {
        frame_id: 0,
        format,
        width: info.width(),
        height: info.height(),
        ptr0: ptr,
        pitch0: 0,
        ptr1: 0,
        pitch1: 0,
    };
    let pool = state.clone_pool().ok_or(ZcgpuError::NoPool)?;
    let stream = state.stream.load(Ordering::Acquire);
    let buffer = {
        let _t = StageTimer::start(element, "rust_src_fill", None, state.stage_messages());
        backend.fill_buffer(
            &pool,
            &desc,
            &FillCtx {
                stream,
                view: state.memory_view(),
                gpu_id: state.gpu_id(),
            },
        )?
    };
    let mut buffer = buffer;

    // the fill gave us the only reference to a fresh pool buffer, so it is writable. Without a
    // pts, `do-timestamp` (set in `constructed`) stamps the running time when it is pushed
    if let Some(b) = buffer.get_mut() {
        if let Some(pts) = pts {
            b.set_pts(pts);
        }
        if let Some(duration) = duration {
            b.set_duration(duration);
        }
    }
    state.stash_ready(buffer);
    Ok(())
}

pub fn connect_inject<B: ZcgpuSourceBackend + 'static>(
    element: &gst::Element,
    state: &Arc<SrcState>,
    backend: &'static B,
) {
    let st = state.clone();
    let el = element.downgrade();
    element.connect("inject-pointer", false, move |args| {
        let arg = |i: usize| args.get(i).and_then(|v| v.get::<u64>().ok());
        if let Some(ptr) = arg(1)
            && let Some(el) = el.upgrade()
            && let Err(e) = inject_fill(
                &el,
                &st,
                backend,
                ptr,
                arg(2).and_then(u64_to_clock),
                arg(3).and_then(u64_to_clock),
            )
        {
            post_error(&el, &e);
        }
        None
    });
}

/// The shared `create` body. Sleeps on the inbox condvar until `inject-pointer` has stashed a
/// filled buffer, the element flushes, or (only when `timeout` > 0) the watchdog expires
pub fn create(
    element: &gst::Element,
    state: &Arc<SrcState>,
) -> Result<CreateSuccess, gst::FlowError> {
    let stages = state.stage_messages();
    let t_wait = Instant::now();
    let deadline = match state.timeout_ms() {
        0 => None,
        ms => Some(t_wait + Duration::from_millis(u64::from(ms))),
    };
    let mut g = state.inbox();

    loop {
        if let Some(buffer) = g.ready.take() {
            drop(g);
            if stages {
                post_stage(element, "rust_src_wait", None, t_wait.elapsed());
            }
            return Ok(CreateSuccess::NewBuffer(buffer));
        }

        if state.flushing.load(Ordering::Acquire) {
            return Err(gst::FlowError::Flushing);
        }

        g = match deadline {
            None => state
                .inbox_cond
                .wait(g)
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            Some(deadline) => {
                let now = Instant::now();
                if now >= deadline {
                    // gst >= 0.25.4 has no NotEnoughData; NotNegotiated = "nothing yet"
                    return Err(gst::FlowError::NotNegotiated);
                }
                state
                    .inbox_cond
                    .wait_timeout(g, deadline - now)
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .0
            }
        };
    }
}

//
// Element macro
//

/// Define one zero-copy SOURCE element
///
/// `on_start` / `on_stop` are `fn(&SrcState)` hooks run after the shared
/// start body / before the shared stop body (CUDA stores/clears its stream)
#[macro_export]
macro_rules! define_src_element {
    (
        ty: $ty:ident,
        imp_mod: $imp_mod:ident,
        gobject_name: $gname:literal,
        element_name: $ename:literal,
        backend: $backend:ident,
        mem_feature: $mem:literal,
        long_name: $long:literal,
        klass: $klass:literal,
        description: $desc:literal,
        on_start: $on_start:expr,
        on_stop: $on_stop:expr $(,)?
    ) => {
        #[allow(unused_imports)]
        pub mod $imp_mod {
            use super::*;
            use ::glib::prelude::*;
            use ::glib::subclass::prelude::*;
            use ::gst::prelude::*;
            use ::gst::subclass::prelude::*;
            use ::gst_base::prelude::*;
            use ::gst_base::subclass::prelude::*;
            use ::std::sync::{Arc, OnceLock};

            use $crate::common::{AUTHOR, pad_template};
            use $crate::src::{SrcState, caps, connect_inject, create, properties as element_properties, set_caps, signals as element_signals, start, stop, unlock, unlock_stop};

            static BACKEND: $backend = $backend;

            mod imp {
                use super::*;

                pub struct $ty {
                    pub state: Arc<SrcState>,
                }

                impl Default for $ty {
                    fn default() -> Self {
                        Self { state: Arc::new(SrcState::default()) }
                    }
                }

                #[::glib::object_subclass]
                impl ObjectSubclass for $ty {
                    const NAME: &'static str = $gname;
                    type Type = super::$ty;
                    type ParentType = ::gst_base::BaseSrc;
                }

                impl ObjectImpl for $ty {
                    fn signals() -> &'static [::glib::subclass::Signal] {
                        static S: OnceLock<Vec<::glib::subclass::Signal>> = OnceLock::new();
                        S.get_or_init(element_signals)
                    }
                    fn properties() -> &'static [::glib::ParamSpec] {
                        static P: OnceLock<Vec<::glib::ParamSpec>> = OnceLock::new();
                        P.get_or_init(element_properties)
                    }
                    fn set_property(&self, _id: usize, value: &::glib::Value, pspec: &::glib::ParamSpec) {
                        self.state.set_property(pspec.name(), value)
                    }
                    fn property(&self, _id: usize, pspec: &::glib::ParamSpec) -> ::glib::Value {
                        self.state.property(pspec)
                    }
                    fn constructed(&self) {
                        self.parent_constructed();
                        let base = self.obj();
                        let base = base.upcast_ref::<::gst_base::BaseSrc>();
                        base.set_live(true);
                        base.set_do_timestamp(true);
                        connect_inject(self.obj().upcast_ref(), &self.state, &BACKEND);
                    }
                }

                impl GstObjectImpl for $ty {}

                impl ElementImpl for $ty {
                    fn metadata() -> Option<&'static ::gst::subclass::ElementMetadata> {
                        static M: OnceLock<::gst::subclass::ElementMetadata> = OnceLock::new();
                        Some(M.get_or_init(|| ::gst::subclass::ElementMetadata::new($long, $klass, $desc, AUTHOR)))
                    }
                    fn pad_templates() -> &'static [::gst::PadTemplate] {
                        static T: OnceLock<Vec<::gst::PadTemplate>> = OnceLock::new();
                        T.get_or_init(|| vec![pad_template("src", ::gst::PadDirection::Src, $mem)])
                    }
                }

                impl BaseSrcImpl for $ty {
                    fn caps(&self, _filter: Option<&::gst::Caps>) -> Option<::gst::Caps> {
                        caps(&self.state, &BACKEND)
                    }
                    fn start(&self) -> Result<(), ::gst::ErrorMessage> {
                        self.parent_start()?;
                        start(self.obj().upcast_ref(), &self.state, &BACKEND)?;
                        let hook: fn(&SrcState) = $on_start;
                        hook(&self.state);
                        Ok(())
                    }
                    fn unlock(&self) -> Result<(), ::gst::ErrorMessage> {
                        unlock(&self.state);
                        Ok(())
                    }
                    fn unlock_stop(&self) -> Result<(), ::gst::ErrorMessage> {
                        unlock_stop(&self.state);
                        Ok(())
                    }
                    fn stop(&self) -> Result<(), ::gst::ErrorMessage> {
                        let hook: fn(&SrcState) = $on_stop;
                        hook(&self.state);
                        stop(&self.state);
                        self.parent_stop()
                    }
                    fn set_caps(&self, caps: &::gst::Caps) -> Result<(), ::gst::LoggableError> {
                        self.parent_set_caps(caps)?;
                        set_caps(&self.state, caps);
                        Ok(())
                    }
                    fn create(
                        &self,
                        _offset: u64,
                        _buffer: Option<&mut ::gst::BufferRef>,
                        _length: u32,
                    ) -> Result<::gst_base::subclass::base_src::CreateSuccess, ::gst::FlowError> {
                        create(self.obj().upcast_ref(), &self.state)
                    }
                }
            }

            ::glib::wrapper! {
                pub struct $ty(ObjectSubclass<imp::$ty>) @extends ::gst_base::BaseSrc, ::gst::Element, ::gst::Object;
            }

            pub fn register(plugin: &::gst::Plugin) -> Result<(), ::glib::BoolError> {
                ::gst::Element::register(Some(plugin), $ename, ::gst::Rank::NONE, $ty::static_type())
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn element() -> gst::Element {
        gst::init().unwrap();
        gst::Bin::new().upcast()
    }

    fn state(timeout_ms: u32) -> Arc<SrcState> {
        Arc::new(SrcState::new(
            4,
            4,
            FrameFormat::Rgba,
            DEFAULT_POOL_SIZE,
            timeout_ms,
        ))
    }

    #[test]
    fn src_state_carries_the_memory_view() {
        let st = SrcState::default();
        assert_eq!(st.memory_view(), MemoryView::Cuda);
        st.set_memory_view(MemoryView::Cpu);
        assert_eq!(st.memory_view(), MemoryView::Cpu);
    }

    #[test]
    fn inject_pointer_takes_a_pointer_a_pts_and_a_duration() {
        assert_eq!(inject_pointer_signal().param_types().len(), 3);
    }

    #[test]
    fn src_state_carries_the_gpu_id_and_defaults_to_zero() {
        let st = SrcState::default();
        assert_eq!(st.gpu_id(), 0);
        st.set_gpu_id(1);
        assert_eq!(st.gpu_id(), 1);
    }

    #[test]
    fn src_properties_include_gpu_id() {
        let p = properties()
            .into_iter()
            .find(|p| p.name() == PROP_GPU_ID)
            .expect("gpu-id property");
        let u = p
            .downcast_ref::<glib::ParamSpecUInt>()
            .expect("an unsigned int");
        assert_eq!(u.default_value(), 0);
    }

    #[test]
    fn src_properties_include_memory_view() {
        assert!(properties().iter().any(|p| p.name() == PROP_MEMORY_VIEW));
    }

    #[test]
    fn default_timeout_is_off() {
        assert_eq!(DEFAULT_TIMEOUT_MS, 0);
        assert_eq!(SrcState::default().timeout_ms(), 0);
    }

    #[test]
    fn create_with_timeout_zero_waits_for_a_late_frame() {
        let (el, st) = (element(), state(0));
        let st2 = st.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300)); // longer than any short watchdog
            st2.stash_ready(gst::Buffer::new());
        });
        let got = create(&el, &st);
        t.join().unwrap();
        assert!(matches!(got, Ok(CreateSuccess::NewBuffer(_))), "{got:?}");
    }

    #[test]
    fn unlock_wakes_a_create_waiting_without_a_timeout() {
        let (el, st) = (element(), state(0));
        let st2 = st.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            unlock(&st2);
        });
        let got = create(&el, &st);
        t.join().unwrap();
        assert_eq!(got.unwrap_err(), gst::FlowError::Flushing);
    }

    #[test]
    fn nonzero_timeout_stays_an_opt_in_watchdog() {
        let (el, st) = (element(), state(50));
        let got = create(&el, &st);
        assert_eq!(got.unwrap_err(), gst::FlowError::NotNegotiated);
    }
}
