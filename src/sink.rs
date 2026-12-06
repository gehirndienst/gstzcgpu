// Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
// SPDX-License-Identifier: Apache-2.0

//! Shared GstBaseSink plumbing
//!
//! The backend supplies `extract` (buffer -> FrameDescriptor) and the expected memory-type
//! name, and optionally `frame_export` (IPC) and `on_release`; everything else (the `frame-ready`
//! signal, the `release-frame` action, the in-flight queue, `render`, state) is shared
//!

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use glib::prelude::*;
use glib::subclass::Signal;
use gst::prelude::*;

use crate::common::{
    CAT, FrameDescriptor, InFlightQueue, InFlightSlot, MemoryView, ReleasePolicy, StageTimer,
    ZcgpuError, clock_to_u64, post_error,
};

pub const DEFAULT_MAX_IN_FLIGHT: u32 = 4;

pub const PROP_MAX_IN_FLIGHT: &str = "max-in-flight";
pub const PROP_SLOW_POLICY: &str = "slow-policy";
pub const PROP_FRAMES_DROPPED: &str = "frames-dropped";
pub const PROP_STAGE_MESSAGES: &str = "stage-messages";
pub const PROP_MEMORY_VIEW: &str = "memory-view";

pub trait ZcgpuSinkBackend: Send + Sync {
    /// Extract the frame descriptor from a GPU buffer
    /// `frame_id` is the element-assigned monotonic id to stamp on the result
    /// `info` is the negotiated VideoInfo (width/height/format/stride/offset)
    /// `view` is the element's `memory-view`; a backend with only one kind of pointer ignores it
    fn extract(
        &self,
        buffer: &gst::Buffer,
        info: &gst_video::VideoInfo,
        frame_id: u64,
        view: MemoryView,
    ) -> Result<FrameDescriptor, ZcgpuError>;

    /// The RUNTIME allocator memory-type name as returned by
    /// `Memory::allocator().memory_type()` (e.g. `"gst.cuda.memory"`)
    fn allocator_memory_type(&self) -> &'static str;

    /// Raw shareable handle for inter-process zero-copy export,
    /// emitted by the `get-frame-export` signal as a `GBytes` payload
    fn frame_export(&self, buffer: &gst::Buffer, frame_id: u64) -> Result<Vec<u8>, ZcgpuError> {
        let _ = (buffer, frame_id);
        Err(ZcgpuError::Backend("get-frame-export not supported".into()))
    }

    /// Runs on every held buffer just BEFORE its last ref drops, whichever way it leaves the
    /// queue: `release-frame` or the `stop()` drain (NVMM unmaps the surface here; CUDA needs
    /// nothing)
    fn on_release(&self, buffer: &gst::Buffer) {
        let _ = buffer;
    }
}

pub struct SinkState {
    queue: InFlightQueue<gst::Buffer>,
    next_frame_id: AtomicU64,
    stopped: AtomicBool,
    frames_dropped: AtomicU64,
    memory_view: AtomicU8,
    video_info: std::sync::Mutex<Option<gst_video::VideoInfo>>,
    stage_messages: AtomicBool,
    frame_ready: OnceLock<glib::subclass::SignalId>,
}

impl SinkState {
    pub fn new(max_in_flight: u32, policy: ReleasePolicy) -> Self {
        Self {
            queue: InFlightQueue::new(max_in_flight.max(1) as usize, policy),
            next_frame_id: AtomicU64::new(1),
            stopped: AtomicBool::new(false),
            frames_dropped: AtomicU64::new(0),
            memory_view: AtomicU8::new(MemoryView::default() as u8),
            video_info: std::sync::Mutex::new(None),
            stage_messages: AtomicBool::new(false),
            frame_ready: OnceLock::new(),
        }
    }

    pub fn video_info_lock(&self) -> std::sync::MutexGuard<'_, Option<gst_video::VideoInfo>> {
        self.video_info
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub fn queue(&self) -> &InFlightQueue<gst::Buffer> {
        &self.queue
    }

    pub fn reset(&self) {
        let _ = self.queue.drain();
        self.queue.reset();
        self.frames_dropped.store(0, Ordering::Relaxed);
        self.stopped.store(false, Ordering::Release);
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    /// `BaseSinkImpl::unlock` body: wake a `render()` blocked in the wait policy, so a state
    /// change to READY/NULL does not hang on frames the consumer never released
    pub fn unlock(&self) {
        self.queue.shutdown();
    }

    /// `BaseSinkImpl::unlock_stop` body: `render()` may block again, held frames stay
    pub fn unlock_stop(&self) {
        if !self.is_stopped() {
            self.queue.resume();
        }
    }

    /// The queue's capacity is the single source of truth for `max-in-flight`
    pub fn max_in_flight(&self) -> u32 {
        self.queue.capacity() as u32
    }

    pub fn set_max_in_flight(&self, v: u32) {
        self.queue.set_capacity(v.max(1) as usize);
    }

    /// Next element-assigned frame id: monotonic for the life of the element
    pub fn alloc_frame_id(&self) -> u64 {
        self.next_frame_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Count a frame the `drop` policy refused
    pub fn record_drop(&self) {
        self.frames_dropped.fetch_add(1, Ordering::Relaxed);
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

    pub fn slow_policy(&self) -> ReleasePolicy {
        self.queue.policy()
    }

    pub fn set_slow_policy(&self, p: ReleasePolicy) {
        self.queue.set_policy(p);
    }
}

pub(crate) fn properties() -> Vec<glib::ParamSpec> {
    vec![
        glib::ParamSpecUInt::builder(PROP_MAX_IN_FLIGHT)
            .minimum(1)
            .maximum(256)
            .default_value(DEFAULT_MAX_IN_FLIGHT)
            .blurb("Max GPU frames held before render() blocks or drops")
            .build(),
        glib::ParamSpecEnum::builder::<ReleasePolicy>(PROP_SLOW_POLICY)
            .blurb("Behavior when the in-flight queue is full")
            .build(),
        glib::ParamSpecBoolean::builder(PROP_STAGE_MESSAGES)
            .default_value(false)
            .blurb("Post per-frame zcgpu-stage latency messages on the bus")
            .build(),
        glib::ParamSpecUInt64::builder(PROP_FRAMES_DROPPED)
            .read_only()
            .blurb("Frames the drop policy skipped in the current run")
            .build(),
        glib::ParamSpecEnum::builder::<MemoryView>(PROP_MEMORY_VIEW)
            .blurb("Pointer published in frame-ready (nvmm: cuda = device pointers through EGL, cpu = the cpu window)")
            .build(),
    ]
}

pub(crate) fn signals() -> Vec<glib::subclass::Signal> {
    vec![
        frame_ready_signal(),
        release_frame_signal(),
        get_frame_export_signal(),
    ]
}

pub fn frame_ready_signal() -> Signal {
    Signal::builder("frame-ready")
        .param_types([
            <u64 as StaticType>::static_type(),
            <glib::GString as StaticType>::static_type(),
            <u32 as StaticType>::static_type(),
            <u32 as StaticType>::static_type(),
            <u64 as StaticType>::static_type(),
            <u64 as StaticType>::static_type(),
            <u64 as StaticType>::static_type(),
            <u64 as StaticType>::static_type(),
            <u64 as StaticType>::static_type(),
            <u64 as StaticType>::static_type(),
        ])
        .run_last()
        .build()
}

pub fn release_frame_signal() -> Signal {
    Signal::builder("release-frame")
        .param_types([<u64 as StaticType>::static_type()])
        .run_last()
        .build()
}

pub fn get_frame_export_signal() -> Signal {
    Signal::builder("get-frame-export")
        .param_types([<u64 as StaticType>::static_type()])
        .return_type::<Option<glib::Bytes>>()
        .run_last()
        .build()
}

pub fn get_frame_export<T: ZcgpuSinkBackend>(
    element: &gst::Element,
    state: &Arc<SinkState>,
    backend: &T,
    frame_id: u64,
) -> Option<glib::Bytes> {
    let buffer = state.queue.peek(frame_id)?;
    match backend.frame_export(&buffer, frame_id) {
        Ok(bytes) => Some(glib::Bytes::from(&bytes)),
        Err(e) => {
            post_error(element, &e);
            None
        }
    }
}

pub fn release_frame(state: &Arc<SinkState>, frame_id: u64) -> Option<gst::Buffer> {
    state.queue.release(frame_id)
}

/// Count a frame the drop policy refused and tell the bus (`frames-dropped`)
fn post_dropped(element: &gst::Element, state: &SinkState, frame_id: u64) {
    state.record_drop();
    let mut s = gst::Structure::new_empty("frames-dropped");
    s.set("frame-id", frame_id);
    s.set(
        "detail",
        format!("queue full under drop policy; skipped frame {frame_id}"),
    );
    let _ = element.post_message(gst::message::Application::builder(s).src(element).build());
}

pub fn render<T: ZcgpuSinkBackend>(
    element: &gst::Element,
    state: &Arc<SinkState>,
    backend: &T,
    buffer: &gst::Buffer,
) -> Result<gst::FlowSuccess, gst::FlowError> {
    if state.is_stopped() {
        return Err(gst::FlowError::Flushing);
    }
    let info = {
        let g = state.video_info_lock();
        g.clone()
    }
    .ok_or(gst::FlowError::NotNegotiated)?;

    let mem = buffer.memory(0).ok_or(gst::FlowError::Flushing)?;
    let mem_type = mem
        .allocator()
        .map(|a| a.memory_type().to_string())
        .unwrap_or_default();

    if !mem_type.eq(backend.allocator_memory_type()) {
        post_error(
            element,
            &ZcgpuError::WrongMemory {
                expected: backend.allocator_memory_type(),
                got: mem_type,
            },
        );
        return Err(gst::FlowError::NotSupported);
    }

    let frame_id = state.alloc_frame_id();

    // Under `drop`, decide before `extract`: only this thread pushes, so a free slot now is still
    // free at `push`, and a rejected frame never gets its surface mapped for nothing
    if state.slow_policy() == ReleasePolicy::Drop && state.queue.is_full() {
        post_dropped(element, state, frame_id);
        return Ok(gst::FlowSuccess::Ok);
    }

    let desc = {
        let _t = StageTimer::start(
            element,
            "rust_extract",
            Some(frame_id),
            state.stage_messages(),
        );
        backend
            .extract(buffer, &info, frame_id, state.memory_view())
            .map_err(|e| {
                post_error(element, &e);
                gst::FlowError::NotSupported
            })?
    };

    let held = buffer.clone();
    let slot = InFlightSlot {
        desc,
        payload: held,
    };

    match state.queue.push(slot) {
        Ok(()) => {}
        Err(_) if state.queue.is_shutdown() => return Err(gst::FlowError::Flushing),
        // Fallback if the queue filled between the pre-check and here (a shrunk capacity)
        Err(rejected) => {
            backend.on_release(&rejected.payload);
            post_dropped(element, state, rejected.desc.frame_id);
            return Ok(gst::FlowSuccess::Ok);
        }
    }

    // `desc` is `Copy`: it went into the queue slot above, the signal reads the same fields
    let sid = state.frame_ready.get_or_init(|| {
        glib::subclass::SignalId::lookup("frame-ready", element.type_())
            .expect("frame-ready is registered by `signals()` for every sink type")
    });
    element.emit::<()>(
        *sid,
        &[
            &desc.frame_id,
            &glib::GString::from(desc.format.as_str()),
            &desc.width,
            &desc.height,
            &desc.ptr0,
            &desc.pitch0,
            &desc.ptr1,
            &desc.pitch1,
            &clock_to_u64(buffer.pts()),
            &clock_to_u64(buffer.duration()),
        ],
    );

    Ok(gst::FlowSuccess::Ok)
}

impl Default for SinkState {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_IN_FLIGHT, ReleasePolicy::default())
    }
}

impl SinkState {
    pub fn stage_messages(&self) -> bool {
        self.stage_messages.load(Ordering::Relaxed)
    }

    pub fn set_stage_messages(&self, v: bool) {
        self.stage_messages.store(v, Ordering::Relaxed);
    }

    pub fn set_property(&self, name: &str, value: &glib::Value) {
        match name {
            PROP_MAX_IN_FLIGHT => {
                if let Ok(v) = value.get::<u32>() {
                    self.set_max_in_flight(v);
                }
            }
            PROP_SLOW_POLICY => {
                if let Ok(p) = value.get::<ReleasePolicy>() {
                    self.set_slow_policy(p);
                }
            }
            PROP_STAGE_MESSAGES => {
                if let Ok(v) = value.get::<bool>() {
                    self.set_stage_messages(v);
                }
            }
            PROP_MEMORY_VIEW => {
                if let Ok(v) = value.get::<MemoryView>() {
                    self.set_memory_view(v);
                }
            }
            _ => {}
        }
    }

    pub fn property(&self, pspec: &glib::ParamSpec) -> glib::Value {
        match pspec.name() {
            PROP_MAX_IN_FLIGHT => self.max_in_flight().to_value(),
            PROP_SLOW_POLICY => self.slow_policy().to_value(),
            PROP_STAGE_MESSAGES => self.stage_messages().to_value(),
            PROP_MEMORY_VIEW => self.memory_view().to_value(),
            PROP_FRAMES_DROPPED => self.frames_dropped.load(Ordering::Relaxed).to_value(),
            _ => glib::Value::from_type(pspec.value_type()),
        }
    }

    /// `BaseSinkImpl::stop` body: hand every still-held buffer to `on_release`, then shut down
    pub fn stop(&self, on_release: impl Fn(&gst::Buffer)) {
        for buffer in self.queue.drain() {
            on_release(&buffer);
        }
        self.queue.shutdown();
        self.stopped.store(true, Ordering::Release);
    }

    pub fn set_caps(&self, caps: &gst::Caps) {
        if let Ok(info) = gst_video::VideoInfo::from_caps(caps) {
            *self.video_info_lock() = Some(info);
        }
    }
}

/// Connect the instance-level `release-frame` and `get-frame-export`
/// handlers. The backend's `on_release` runs on the released buffer BEFORE its final unref
pub fn connect_actions<B: ZcgpuSinkBackend + 'static>(
    element: &gst::Element,
    state: &Arc<SinkState>,
    backend: &'static B,
) {
    let st = state.clone();
    let weak = element.downgrade();
    element.connect("release-frame", false, move |args| {
        let el = weak.upgrade()?;
        if let Some(id) = args.get(1).and_then(|v| v.get::<u64>().ok()) {
            match release_frame(&st, id) {
                Some(buffer) => backend.on_release(&buffer), // buffer drops after this
                None => gst::warning!(CAT, obj = &el, "release-frame: unknown frame id {id}"),
            }
        }
        None
    });

    let st = state.clone();
    let weak = element.downgrade();
    element.connect("get-frame-export", false, move |args| {
        let el = weak.upgrade()?;
        args.get(1)
            .and_then(|v| v.get::<u64>().ok())
            .and_then(|id| get_frame_export(&el, &st, backend, id))
            .map(|b| b.to_value())
    });
}

//
// Element macro
//

/// Define one zero-copy SINK element
///
/// `backend` must be a unit struct implementing `ZcgpuSinkBackend` (used as a `&'static` value)
#[macro_export]
macro_rules! define_sink_element {
    (
        ty: $ty:ident,
        imp_mod: $imp_mod:ident,
        gobject_name: $gname:literal,
        element_name: $ename:literal,
        backend: $backend:ident,
        mem_feature: $mem:literal,
        long_name: $long:literal,
        klass: $klass:literal,
        description: $desc:literal $(,)?
    ) => {
        #[allow(unused_imports)]
        pub mod $imp_mod {
            use super::*;
            use ::glib::prelude::*;
            use ::glib::subclass::prelude::*;
            use ::gst::prelude::*;
            use ::gst::subclass::prelude::*;
            use ::gst_base::subclass::prelude::*;
            use ::std::sync::{Arc, OnceLock};

            use $crate::common::{AUTHOR, pad_template};
            use $crate::sink::{SinkState, connect_actions, properties as element_properties, render, signals as element_signals};

            static BACKEND: $backend = $backend;

            mod imp {
                use super::*;

                pub struct $ty {
                    pub state: Arc<SinkState>,
                }

                impl Default for $ty {
                    fn default() -> Self {
                        Self { state: Arc::new(SinkState::default()) }
                    }
                }

                #[::glib::object_subclass]
                impl ObjectSubclass for $ty {
                    const NAME: &'static str = $gname;
                    type Type = super::$ty;
                    type ParentType = ::gst_base::BaseSink;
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
                        connect_actions(self.obj().upcast_ref(), &self.state, &BACKEND);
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
                        T.get_or_init(|| vec![pad_template("sink", ::gst::PadDirection::Sink, $mem)])
                    }
                }

                impl BaseSinkImpl for $ty {
                    fn start(&self) -> Result<(), ::gst::ErrorMessage> {
                        self.parent_start()?;
                        self.state.reset();
                        Ok(())
                    }
                    fn unlock(&self) -> Result<(), ::gst::ErrorMessage> {
                        self.state.unlock();
                        Ok(())
                    }
                    fn unlock_stop(&self) -> Result<(), ::gst::ErrorMessage> {
                        self.state.unlock_stop();
                        Ok(())
                    }
                    fn stop(&self) -> Result<(), ::gst::ErrorMessage> {
                        self.state.stop(|b| BACKEND.on_release(b));
                        self.parent_stop()
                    }
                    fn set_caps(&self, caps: &::gst::Caps) -> Result<(), ::gst::LoggableError> {
                        self.parent_set_caps(caps)?;
                        self.state.set_caps(caps);
                        Ok(())
                    }
                    fn render(&self, buffer: &::gst::Buffer) -> Result<::gst::FlowSuccess, ::gst::FlowError> {
                        render(self.obj().upcast_ref(), &self.state, &BACKEND, buffer)
                    }
                }
            }

            ::glib::wrapper! {
                pub struct $ty(ObjectSubclass<imp::$ty>) @extends ::gst_base::BaseSink, ::gst::Element, ::gst::Object;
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

    #[test]
    fn memory_view_defaults_to_cuda_and_has_cpu_and_cuda_nicks() {
        assert_eq!(MemoryView::default(), MemoryView::Cuda);
        let class = glib::EnumClass::with_type(MemoryView::static_type()).unwrap();
        let nicks: Vec<_> = class.values().iter().map(|v| v.nick()).collect();
        assert_eq!(nicks, ["cpu", "cuda"]);
    }

    #[test]
    fn frame_ready_carries_pts_and_duration_after_the_pitches() {
        let sig = frame_ready_signal();
        assert_eq!(sig.param_types().len(), 10);
    }

    #[test]
    fn max_in_flight_is_the_queue_capacity_and_never_below_one() {
        let st = SinkState::new(4, ReleasePolicy::Wait);
        assert_eq!(st.max_in_flight(), 4);
        assert_eq!(st.queue().capacity(), 4);
        st.set_max_in_flight(7);
        assert_eq!((st.max_in_flight(), st.queue().capacity()), (7, 7));
        st.set_max_in_flight(0);
        assert_eq!((st.max_in_flight(), st.queue().capacity()), (1, 1));
    }

    #[test]
    fn frame_ids_keep_increasing_across_a_restart() {
        // a late release-frame for an old run must not name a frame of the next run
        let st = SinkState::default();
        let a = st.alloc_frame_id();
        let b = st.alloc_frame_id();
        st.reset();
        let c = st.alloc_frame_id();
        assert!(a < b && b < c, "{a} {b} {c}");
    }

    #[test]
    fn dropped_frames_are_counted_exposed_and_restart_with_the_run() {
        let st = SinkState::default();
        let pspec = properties()
            .into_iter()
            .find(|p| p.name() == PROP_FRAMES_DROPPED)
            .expect("frames-dropped property");
        assert_eq!(st.property(&pspec).get::<u64>().unwrap(), 0);
        st.record_drop();
        st.record_drop();
        assert_eq!(st.property(&pspec).get::<u64>().unwrap(), 2);
        st.reset(); // BaseSink::start: a new run counts from zero
        assert_eq!(st.property(&pspec).get::<u64>().unwrap(), 0);
    }

    #[test]
    fn sink_state_carries_the_memory_view() {
        let st = SinkState::default();
        assert_eq!(st.memory_view(), MemoryView::Cuda);
        st.set_memory_view(MemoryView::Cpu);
        assert_eq!(st.memory_view(), MemoryView::Cpu);
    }
}
