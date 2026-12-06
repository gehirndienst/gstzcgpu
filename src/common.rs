// Copyright 2026 Nikita Smirnov <nktsmirnov@gmail.com>
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use gst::prelude::*;
use thiserror::Error;

pub(crate) const AUTHOR: &str = "Nikita Smirnov";

pub(crate) const FALLBACK_POOL_BYTES: u32 = 1920 * 1080 * 4;

pub(crate) static CAT: LazyLock<gst::DebugCategory> = LazyLock::new(|| {
    gst::DebugCategory::new(
        "zcgpu",
        gst::DebugColorFlags::empty(),
        Some("zero-copy GPU bridge elements"),
    )
});

//
// Errors
//

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ZcgpuError {
    #[error(
        "wrong memory type: expected {expected}, got {got} (feed the element {expected}-memory, e.g. insert nvvidconv upstream to convert to pitch-linear NVMM)"
    )]
    WrongMemory { expected: &'static str, got: String },

    #[cfg_attr(not(feature = "nvmm"), allow(dead_code))]
    #[error(
        "block-linear NVMM surface (nvvidconv's NV12 default): set bl-output=false on nvvidconv upstream"
    )]
    BlockLinear,

    #[error("invalid pointer: {0:#x} (zero or not device memory)")]
    InvalidPointer(u64),

    #[error("no pool available (element not in PLAYING or caps not negotiated)")]
    NoPool,

    #[error("unsupported format: {0} (supported: NV12, RGBA, BGRx, GRAY8)")]
    UnsupportedFormat(String),

    #[error("backend error: {0}")]
    Backend(String),
}

impl ZcgpuError {
    pub fn core_code(&self) -> gst::CoreError {
        match self {
            ZcgpuError::WrongMemory { .. } => gst::CoreError::Negotiation,
            ZcgpuError::BlockLinear => gst::CoreError::Negotiation,
            ZcgpuError::InvalidPointer(_) => gst::CoreError::Failed,
            ZcgpuError::NoPool => gst::CoreError::Failed,
            ZcgpuError::UnsupportedFormat(_) => gst::CoreError::Negotiation,
            ZcgpuError::Backend(_) => gst::CoreError::Failed,
        }
    }
}

//
// Frames: formats and the descriptor `frame-ready` carries
//

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrameFormat {
    Nv12,
    Rgba,
    Bgrx,
    Gray8,
}

impl FrameFormat {
    pub fn from_caps_string(s: &str) -> Option<Self> {
        match s {
            "NV12" => Some(Self::Nv12),
            "RGBA" => Some(Self::Rgba),
            "BGRx" => Some(Self::Bgrx),
            "GRAY8" => Some(Self::Gray8),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Nv12 => "NV12",
            Self::Rgba => "RGBA",
            Self::Bgrx => "BGRx",
            Self::Gray8 => "GRAY8",
        }
    }

    pub fn packed_bpp(&self) -> Option<u64> {
        match self {
            Self::Rgba | Self::Bgrx => Some(4),
            Self::Gray8 => Some(1),
            Self::Nv12 => None,
        }
    }

    pub fn from_video(f: gst_video::VideoFormat) -> Option<Self> {
        match f {
            gst_video::VideoFormat::Rgba => Some(Self::Rgba),
            gst_video::VideoFormat::Bgrx => Some(Self::Bgrx),
            gst_video::VideoFormat::Gray8 => Some(Self::Gray8),
            gst_video::VideoFormat::Nv12 => Some(Self::Nv12),
            _ => None,
        }
    }

    pub fn to_video(self) -> gst_video::VideoFormat {
        match self {
            Self::Rgba => gst_video::VideoFormat::Rgba,
            Self::Bgrx => gst_video::VideoFormat::Bgrx,
            Self::Gray8 => gst_video::VideoFormat::Gray8,
            Self::Nv12 => gst_video::VideoFormat::Nv12,
        }
    }
}

/// One GPU frame as handed to python: per-plane device pointer + pitch.
/// For single-plane (packed) formats `ptr1`/`pitch1` are 0
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameDescriptor {
    pub frame_id: u64,
    pub format: FrameFormat,
    pub width: u32,
    pub height: u32,
    pub ptr0: u64,
    pub pitch0: u64,
    pub ptr1: u64,
    pub pitch1: u64,
}

//
// In-flight queue
//
// The refcount invariant lives here: the streaming thread pushes a slot holding ONE extra
// `GstBuffer` ref in `render()`; Python releases slots by `frame_id` (out of order allowed). A
// buffer is never recycled while Python may still read it
//

/// Behavior of `render()` when the in-flight queue is full
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, glib::Enum)]
#[enum_type(name = "SlowPolicy")]
pub enum ReleasePolicy {
    /// Block in `render()` until a slot frees (pipeline runs at model speed)
    #[default]
    Wait,
    /// Reject the NEW frame when full and keep the held ones: a consumer is most likely reading
    /// the oldest held frame, and evicting it would hand its buffer back upstream mid-read
    Drop,
}

/// One held frame: descriptor + payload whose ref keeps the GPU memory alive
pub struct InFlightSlot<M> {
    pub desc: FrameDescriptor,
    pub payload: M,
}

impl<M> std::fmt::Debug for InFlightSlot<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InFlightSlot")
            .field("desc", &self.desc)
            .finish_non_exhaustive()
    }
}

pub struct InFlightQueue<M> {
    inner: Mutex<Inner<M>>,
    cond: Condvar,
    capacity: AtomicUsize,
    policy: AtomicU8,
    shutdown: AtomicBool,
}

struct Inner<M> {
    slots: BTreeMap<u64, InFlightSlot<M>>,
}

impl<M> InFlightQueue<M> {
    pub fn new(capacity: usize, policy: ReleasePolicy) -> Self {
        assert!(capacity >= 1, "capacity must be >= 1");
        Self {
            inner: Mutex::new(Inner {
                slots: BTreeMap::new(),
            }),
            cond: Condvar::new(),
            capacity: AtomicUsize::new(capacity),
            policy: AtomicU8::new(policy as u8),
            shutdown: AtomicBool::new(false),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity.load(Ordering::Acquire)
    }

    pub fn policy(&self) -> ReleasePolicy {
        match self.policy.load(Ordering::Acquire) {
            1 => ReleasePolicy::Drop,
            _ => ReleasePolicy::Wait,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner<M>> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn shutdown_flag(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    /// Enqueue a frame.
    ///
    /// - `Ok(())` - accepted
    /// - `Err(rejected)` - `rejected` is the just-pushed slot, not accepted; the caller drops it
    ///   Either the queue is shutting down, or policy `Drop` and the queue was full (held frames
    ///   are never touched)
    pub fn push(&self, slot: InFlightSlot<M>) -> Result<(), InFlightSlot<M>> {
        let id = slot.desc.frame_id;
        let mut g = self.lock();
        loop {
            if self.shutdown_flag() {
                return Err(slot);
            }
            if g.slots.len() < self.capacity() {
                g.slots.insert(id, slot);
                self.cond.notify_one();
                return Ok(());
            }
            match self.policy() {
                ReleasePolicy::Wait => {
                    g = self
                        .cond
                        .wait(g)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                ReleasePolicy::Drop => return Err(slot),
            }
        }
    }

    pub fn release(&self, frame_id: u64) -> Option<M> {
        let released = self.lock().slots.remove(&frame_id).map(|s| s.payload);
        if released.is_some() {
            self.cond.notify_one();
        }
        released
    }

    /// Non-owning peek as an OWNED clone of the payload for `frame_id` (IPC
    /// export: the buffer must stay in the queue - `get-frame-export` holds
    /// only a temporary extra ref, released when the clone drops)
    pub fn peek(&self, frame_id: u64) -> Option<M>
    where
        M: Clone,
    {
        self.lock().slots.get(&frame_id).map(|s| s.payload.clone())
    }

    pub fn len(&self) -> usize {
        self.lock().slots.len()
    }

    pub fn is_full(&self) -> bool {
        self.len() >= self.capacity()
    }

    pub fn shutdown(&self) {
        let _g = self.lock();
        self.shutdown.store(true, Ordering::Release);
        self.cond.notify_all();
    }

    /// Undo `shutdown` without touching the held frames (`BaseSink::unlock_stop`: a flush
    /// wakes a blocked `push`, then streaming resumes with the queue intact)
    pub fn resume(&self) {
        let _g = self.lock();
        self.shutdown.store(false, Ordering::Release);
    }

    pub fn reset(&self) {
        let g = self.lock();
        assert!(g.slots.is_empty(), "reset on non-empty queue; drain first");
        drop(g);
        self.shutdown.store(false, Ordering::Release);
        self.cond.notify_all();
    }

    pub fn is_shutdown(&self) -> bool {
        self.shutdown_flag()
    }

    pub fn set_capacity(&self, capacity: usize) {
        if capacity >= 1 {
            self.capacity.store(capacity, Ordering::Release);
            self.cond.notify_all();
        }
    }

    pub fn set_policy(&self, policy: ReleasePolicy) {
        self.policy.store(policy as u8, Ordering::Release);
    }

    pub fn drain(&self) -> Vec<M> {
        let mut g = self.lock();
        std::mem::take(&mut g.slots)
            .into_values()
            .map(|s| s.payload)
            .collect()
    }
}

/////
// EGL registration cache: a keyed registry of GPU registrations, one per surface address
//
// The caller guarantees that `remove` runs before the surface is destroyed; `nvmm_egl` does that
// with `GstMiniObject` weak refs (surfaces from an upstream pool) and the allocator's `free`
// (surfaces owned)
/////

/// What identifies a surface's layout; a registration is only valid for the layout it was made for
#[cfg_attr(not(feature = "nvmm"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Geometry {
    pub width: u32,
    pub height: u32,
    pub color_format: i32,
    pub pitch0: u32,
}

#[cfg_attr(not(feature = "nvmm"), allow(dead_code))]
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Lookup<V> {
    /// Registered, same geometry: use it
    Hit(V),
    /// Registered for a different geometry (removed): unregister the value, then register again
    Stale(V),
    Miss,
}

#[cfg_attr(not(feature = "nvmm"), allow(dead_code))]
pub(crate) struct RegCache<V> {
    map: Mutex<HashMap<usize, (Geometry, V)>>,
}

#[cfg_attr(not(feature = "nvmm"), allow(dead_code))]
impl<V: Copy> RegCache<V> {
    pub(crate) fn new() -> Self {
        Self {
            map: Mutex::new(HashMap::new()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<usize, (Geometry, V)>> {
        self.map
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn lookup(&self, key: usize, geometry: Geometry) -> Lookup<V> {
        let mut map = self.lock();
        match map.get(&key) {
            Some((g, v)) if *g == geometry => Lookup::Hit(*v),
            Some(_) => Lookup::Stale(map.remove(&key).map(|(_, v)| v).expect("just found")),
            None => Lookup::Miss,
        }
    }

    /// Record a registration; returns the entry it replaced, if any (to unregister)
    pub(crate) fn insert(&self, key: usize, geometry: Geometry, value: V) -> Option<V> {
        self.lock().insert(key, (geometry, value)).map(|(_, v)| v)
    }

    /// Take an entry out: `Some` the first time, `None` for every later call
    pub(crate) fn remove(&self, key: usize) -> Option<V> {
        self.lock().remove(&key).map(|(_, v)| v)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.lock().len()
    }
}

//
// Element helpers
//

/// Where the pointer an element publishes (sink) or takes (source) lives. Only the NVMM backend
/// has a choice; the CUDA backend always uses device pointers whatever this says
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, glib::Enum)]
#[enum_type(name = "ZcgpuMemoryView")]
pub enum MemoryView {
    /// NVMM: the CPU-mapped window (`mappedAddr`); a GPU model has to copy it to the device
    Cpu,
    /// NVMM, the default: a CUDA device pointer for the surface through EGL interop, so torch
    /// reads and writes it in place. The sink needs a pitch-linear surface; the source takes NV12 as contiguous NV12 bytes
    #[default]
    Cuda,
}

pub(crate) fn clock_to_u64(t: Option<gst::ClockTime>) -> u64 {
    t.map_or(u64::MAX, gst::ClockTime::nseconds)
}

pub(crate) fn u64_to_clock(v: u64) -> Option<gst::ClockTime> {
    (v != u64::MAX).then(|| gst::ClockTime::from_nseconds(v))
}

pub(crate) fn post_error(element: &gst::Element, err: &ZcgpuError) {
    gst::warning!(CAT, obj = element, "{err}");
    // the element must be the message's source, or the bus prints "from element /(nil)"
    let msg = gst::message::Error::builder(err.core_code(), &err.to_string())
        .src(element)
        .build();
    let _ = element.post_message(msg);
}

pub(crate) fn post_stage(
    element: &gst::Element,
    stage: &'static str,
    frame_id: Option<u64>,
    elapsed: Duration,
) {
    let mut s = gst::Structure::new_empty("zcgpu-stage");
    s.set("stage", stage);
    s.set("us", elapsed.as_micros() as i64);
    if let Some(id) = frame_id {
        s.set("frame_id", id as i64);
    }
    let _ = element.post_message(gst::message::Application::builder(s).src(element).build());
}

/// RAII stage timer: measures from `start` to drop, posts when `enabled`
pub(crate) struct StageTimer<'a> {
    element: &'a gst::Element,
    stage: &'static str,
    frame_id: Option<u64>,
    enabled: bool,
    t0: Instant,
}

impl<'a> StageTimer<'a> {
    pub(crate) fn start(
        element: &'a gst::Element,
        stage: &'static str,
        frame_id: Option<u64>,
        enabled: bool,
    ) -> Self {
        Self {
            element,
            stage,
            frame_id,
            enabled,
            t0: Instant::now(),
        }
    }
}

impl Drop for StageTimer<'_> {
    fn drop(&mut self) {
        if self.enabled {
            post_stage(self.element, self.stage, self.frame_id, self.t0.elapsed());
        }
    }
}

/// Bytesize of one frame for the given FIXED caps or `FALLBACK_POOL_BYTES`
pub(crate) fn caps_size(caps: &gst::Caps) -> u32 {
    if !caps.is_fixed() {
        return FALLBACK_POOL_BYTES;
    }
    gst_video::VideoInfo::from_caps(caps)
        .map(|i| u32::try_from(i.size()).unwrap_or(FALLBACK_POOL_BYTES))
        .unwrap_or(FALLBACK_POOL_BYTES)
}

pub(crate) fn pad_template(
    name: &str,
    dir: gst::PadDirection,
    mem_feature: &str,
) -> gst::PadTemplate {
    let formats: &[&str] = if mem_feature == "NVMM" {
        &["NV12", "RGBA", "BGRx", "GRAY8"]
    } else {
        &["NV12", "RGBA", "BGRx"]
    };
    let caps = gst::Caps::builder("video/x-raw")
        .features([format!("memory:{mem_feature}")])
        .field("format", gst::List::new(formats.iter().copied()))
        .build();
    gst::PadTemplate::new(name, dir, gst::PadPresence::Always, &caps)
        .expect("static pad template is valid")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn no_pool_is_a_failure_not_a_missing_plugin() {
        assert_eq!(ZcgpuError::NoPool.core_code(), gst::CoreError::Failed);
    }

    #[test]
    fn formats_round_trip_through_caps_names_and_video_formats() {
        for f in [
            FrameFormat::Nv12,
            FrameFormat::Rgba,
            FrameFormat::Bgrx,
            FrameFormat::Gray8,
        ] {
            assert_eq!(FrameFormat::from_caps_string(f.as_str()), Some(f));
            assert_eq!(FrameFormat::from_video(f.to_video()), Some(f));
            assert_eq!(f.to_video().to_str(), f.as_str());
        }
        assert_eq!(FrameFormat::from_caps_string("I420"), None);
    }

    #[test]
    fn packed_bytes_per_pixel() {
        assert_eq!(FrameFormat::Rgba.packed_bpp(), Some(4));
        assert_eq!(FrameFormat::Bgrx.packed_bpp(), Some(4));
        assert_eq!(FrameFormat::Gray8.packed_bpp(), Some(1));
        assert_eq!(FrameFormat::Nv12.packed_bpp(), None);
    }

    fn slot(id: u64) -> InFlightSlot<u64> {
        InFlightSlot {
            desc: FrameDescriptor {
                frame_id: id,
                format: FrameFormat::Rgba,
                width: 4,
                height: 2,
                ptr0: 1,
                pitch0: 16,
                ptr1: 0,
                pitch1: 0,
            },
            payload: id,
        }
    }

    #[test]
    fn shutdown_wakes_a_push_blocked_in_the_wait_policy() {
        let q = Arc::new(InFlightQueue::new(1, ReleasePolicy::Wait));
        q.push(slot(1)).unwrap();
        let q2 = q.clone();
        let t = std::thread::spawn(move || q2.push(slot(2)));
        std::thread::sleep(Duration::from_millis(50));
        q.shutdown();
        let rejected = t.join().unwrap().expect_err("push must be rejected");
        assert_eq!(rejected.desc.frame_id, 2);
        assert_eq!(q.len(), 1, "the held frame stays until drain");
    }

    #[test]
    fn drop_policy_rejects_the_new_slot_and_keeps_held_frames() {
        let q = InFlightQueue::new(2, ReleasePolicy::Drop);
        q.push(slot(1)).unwrap();
        q.push(slot(2)).unwrap();
        assert!(q.is_full());
        let rejected = q
            .push(slot(3))
            .expect_err("a full queue under drop rejects");
        assert_eq!(
            rejected.desc.frame_id, 3,
            "the NEW slot is the one rejected"
        );
        assert!(!q.is_shutdown());
        assert_eq!(q.drain(), vec![1, 2], "held frames are untouched");
    }

    #[test]
    fn drop_policy_accepts_again_after_a_release() {
        let q = InFlightQueue::new(1, ReleasePolicy::Drop);
        q.push(slot(1)).unwrap();
        assert!(q.push(slot(2)).is_err());
        assert_eq!(q.release(1), Some(1));
        assert!(!q.is_full());
        q.push(slot(3)).unwrap();
        assert_eq!(q.drain(), vec![3]);
    }

    #[test]
    fn resume_keeps_held_frames_and_accepts_pushes_again() {
        let q = InFlightQueue::new(2, ReleasePolicy::Wait);
        q.push(slot(1)).unwrap();
        q.shutdown();
        assert!(q.push(slot(2)).is_err());
        q.resume();
        q.push(slot(2)).unwrap();
        assert_eq!(q.drain(), vec![1, 2]);
    }

    #[test]
    fn post_error_names_the_element_that_failed() {
        gst::init().unwrap();
        let pipeline = gst::Pipeline::new();
        let element: gst::Element = gst::Bin::new().upcast();
        pipeline.add(&element).unwrap();
        post_error(&element, &ZcgpuError::NoPool);
        let msg = pipeline
            .bus()
            .unwrap()
            .pop_filtered(&[gst::MessageType::Error])
            .expect("an error message on the bus");
        assert_eq!(msg.src(), Some(element.upcast_ref::<gst::Object>()));
    }

    #[test]
    fn clock_times_cross_the_wire_with_none_as_u64_max() {
        assert_eq!(clock_to_u64(None), u64::MAX);
        assert_eq!(clock_to_u64(Some(gst::ClockTime::from_nseconds(5))), 5);
        assert_eq!(clock_to_u64(Some(gst::ClockTime::ZERO)), 0);
        assert_eq!(u64_to_clock(u64::MAX), None);
        assert_eq!(u64_to_clock(5), Some(gst::ClockTime::from_nseconds(5)));
        assert_eq!(u64_to_clock(0), Some(gst::ClockTime::ZERO));
    }

    const G: Geometry = Geometry {
        width: 1280,
        height: 720,
        color_format: 19,
        pitch0: 5120,
    };

    #[test]
    fn first_lookup_misses_then_hits_without_registering_again() {
        let c = RegCache::<u32>::new();
        assert_eq!(c.lookup(0x10, G), Lookup::Miss);
        assert_eq!(c.insert(0x10, G, 7), None);
        assert_eq!(c.lookup(0x10, G), Lookup::Hit(7));
        assert_eq!(c.lookup(0x10, G), Lookup::Hit(7)); // and again: still one registration
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn a_geometry_change_at_the_same_address_is_stale_and_hands_back_the_old_value() {
        let c = RegCache::<u32>::new();
        c.insert(0x10, G, 7);
        let other = Geometry { width: 640, ..G };
        assert_eq!(c.lookup(0x10, other), Lookup::Stale(7));
        assert_eq!(c.len(), 0, "the stale entry is gone: register again");
        assert_eq!(c.lookup(0x10, G), Lookup::Miss);
    }

    #[test]
    fn every_geometry_field_matters() {
        for other in [
            Geometry { width: 1, ..G },
            Geometry { height: 1, ..G },
            Geometry {
                color_format: 6,
                ..G
            },
            Geometry { pitch0: 1, ..G },
        ] {
            let c = RegCache::<u32>::new();
            c.insert(0x10, G, 1);
            assert_eq!(c.lookup(0x10, other), Lookup::Stale(1), "{other:?}");
        }
    }

    #[test]
    fn remove_hands_an_entry_out_exactly_once() {
        // the allocator's free and the weak-ref notify can both try to drop a surface
        let c = RegCache::<u32>::new();
        c.insert(0x10, G, 7);
        assert_eq!(c.remove(0x10), Some(7));
        assert_eq!(c.remove(0x10), None);
        assert_eq!(c.lookup(0x10, G), Lookup::Miss);
    }

    #[test]
    fn surfaces_are_independent() {
        let c = RegCache::<u32>::new();
        c.insert(0x10, G, 1);
        c.insert(0x20, G, 2);
        assert_eq!(c.remove(0x10), Some(1));
        assert_eq!(c.lookup(0x20, G), Lookup::Hit(2));
    }

    #[test]
    fn inserting_over_an_entry_returns_the_one_to_unregister() {
        let c = RegCache::<u32>::new();
        c.insert(0x10, G, 1);
        assert_eq!(c.insert(0x10, G, 2), Some(1));
        assert_eq!(c.lookup(0x10, G), Lookup::Hit(2));
    }
}
