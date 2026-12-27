//! DRM syncobj protocol
//!
//! This module implement the `linux-drm-syncobj-v1` protocol, used to support
//! explicit sync.
//!
//! The protocol is independent of how timelines are imported, signalled and waited on:
//! that is the job of a [`SyncBackend`]. With the `backend_drm` feature, [`DrmBackend`]
//! does it with DRM syncobjs, and it is the default backend of every type here.
//!
//! Currently, the implementation here assumes acquire fences are already signalled
//! when the surface transaction is ready. Use [`DrmSyncPointBlocker`].
//!
//! The server should only expose the protocol if [`supports_syncobj_eventfd`] returns
//! `true`. Or it won't be possible to create the blocker. This is similar to other
//! implementations.
//!
//! The release fence is signalled when all references to a
//! [`Buffer`][crate::backend::renderer::utils::Buffer] are dropped.
//!
//! ```no_run
//! # use smithay::delegate_drm_syncobj;
//! # use smithay::wayland::drm_syncobj::*;
//!
//! pub struct State {
//!     syncobj_state: Option<DrmSyncobjState>,
//! }
//!
//! impl DrmSyncobjHandler for State {
//!     fn drm_syncobj_state(&mut self) -> Option<&mut DrmSyncobjState> {
//!         self.syncobj_state.as_mut()
//!     }
//! }
//!
//! # let mut display = wayland_server::Display::<State>::new().unwrap();
//! # let display_handle = display.handle();
//! # let import_device = todo!();
//! let syncobj_state = if supports_syncobj_eventfd(&import_device) {
//!     Some(DrmSyncobjState::new::<State>(&display_handle, import_device))
//! } else {
//!     None
//! };
//!
//! delegate_drm_syncobj!(State);
//! ```

use std::{
    cell::RefCell,
    io,
    os::unix::io::OwnedFd,
    sync::{Arc, Weak},
};
use tracing::warn;
use wayland_protocols::wp::linux_drm_syncobj::v1::server::{
    wp_linux_drm_syncobj_manager_v1::{self, WpLinuxDrmSyncobjManagerV1},
    wp_linux_drm_syncobj_surface_v1::{self, WpLinuxDrmSyncobjSurfaceV1},
    wp_linux_drm_syncobj_timeline_v1::{self, WpLinuxDrmSyncobjTimelineV1},
};
use wayland_server::{
    backend::GlobalId, protocol::wl_surface::WlSurface, Client, DataInit, Dispatch, DisplayHandle,
    GlobalDispatch, New, Resource, Weak as WlWeak,
};

use super::{
    compositor::{self, with_states, BufferAssignment, Cacheable, HookId, SurfaceAttributes},
    dmabuf::get_dmabuf,
};

/// Gives a generic type a default parameter only when the DRM backend is built.
macro_rules! default_to_drm {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident<$param:ident: $bound:ident> $body:tt, $default:ident
    ) => {
        #[cfg(feature = "backend_drm")]
        $(#[$meta])*
        $vis struct $name<$param: $bound = $default> $body

        #[cfg(not(feature = "backend_drm"))]
        $(#[$meta])*
        $vis struct $name<$param: $bound> $body
    };
}

#[cfg(feature = "backend_drm")]
mod drm;
#[cfg(feature = "backend_drm")]
pub use drm::*;

mod sync_point;
pub use sync_point::*;


/// A timeline imported by a [`SyncBackend`].
pub trait SyncTimeline: std::fmt::Debug + Send + Sync + 'static {
    /// Query the last signalled timeline point
    fn query_signalled_point(&self) -> io::Result<u64>;

    /// Signal `point`
    fn signal(&self, point: u64) -> io::Result<()>;

    /// Wait for `point`, for at most `timeout_nsec` nanoseconds
    fn wait(&self, point: u64, timeout_nsec: i64) -> io::Result<()>;

    /// Create a pollable file descriptor that becomes readable once `point` is signalled
    fn eventfd(&self, point: u64) -> io::Result<Arc<OwnedFd>>;

    /// Export a sync file for `point`
    fn export_sync_file(&self, point: u64) -> io::Result<OwnedFd>;

    /// Release the backend resources behind the timeline and wake every pending eventfd
    fn invalidate(&self);
}

/// Imports timelines for [`DrmSyncobjState`].
pub trait SyncBackend: std::fmt::Debug + 'static {
    /// The timeline this backend imports
    type Timeline: SyncTimeline;

    /// Import a timeline from a file descriptor sent by a client
    fn import_timeline(&self, fd: OwnedFd) -> io::Result<Arc<Self::Timeline>>;

    /// Move an already imported timeline over to this backend
    fn adopt_timeline(&self, timeline: &Self::Timeline) -> io::Result<()>;
}

/// Handler trait for DRM syncobj protocol.
#[cfg(feature = "backend_drm")]
pub trait DrmSyncobjHandler<B: SyncBackend = DrmBackend> {
    /// Returns a mutable reference to the [`DrmSyncobjState`] delegate type
    fn drm_syncobj_state(&mut self) -> Option<&mut DrmSyncobjState<B>>;
}

/// Handler trait for DRM syncobj protocol.
#[cfg(not(feature = "backend_drm"))]
pub trait DrmSyncobjHandler<B: SyncBackend> {
    /// Returns a mutable reference to the [`DrmSyncobjState`] delegate type
    fn drm_syncobj_state(&mut self) -> Option<&mut DrmSyncobjState<B>>;
}

/// Data associated with a drm syncobj global
#[allow(missing_debug_implementations)]
pub struct DrmSyncobjGlobalData {
    filter: Box<dyn for<'c> Fn(&'c Client) -> bool + Send + Sync>,
}

default_to_drm! {
    /// Pending DRM syncobj sync point state
    #[derive(Debug)]
    pub struct DrmSyncobjCachedState<T: SyncTimeline> {
        /// Timeline point signaled when buffer is ready to read
        pub acquire_point: Option<DrmSyncPoint<T>>,
        /// Timeline point to be signaled when server is done with buffer
        pub release_point: Option<DrmSyncPoint<T>>,
    },
    DrmTimeline
}

impl<T: SyncTimeline> Default for DrmSyncobjCachedState<T> {
    fn default() -> Self {
        Self {
            acquire_point: None,
            release_point: None,
        }
    }
}

impl<T: SyncTimeline> Cacheable for DrmSyncobjCachedState<T> {
    fn commit(&mut self, _dh: &DisplayHandle) -> Self {
        Self {
            acquire_point: self.acquire_point.take(),
            release_point: self.release_point.take(),
        }
    }

    fn merge_into(self, into: &mut Self, _dh: &DisplayHandle) {
        if self.acquire_point.is_some() && self.release_point.is_some() {
            if let Some(release_point) = &into.release_point {
                if let Err(err) = release_point.signal() {
                    tracing::error!("Failed to signal syncobj release point: {}", err);
                }
            }
            into.acquire_point = self.acquire_point;
            into.release_point = self.release_point;
        }
    }
}

default_to_drm! {
    /// Delegate type for a `wp_linux_drm_syncobj_manager_v1` global
    #[derive(Debug)]
    pub struct DrmSyncobjState<B: SyncBackend> {
        global: GlobalId,
        backend: B,
        known_timelines: Vec<Weak<B::Timeline>>,
    },
    DrmBackend
}

impl<B: SyncBackend> DrmSyncobjState<B> {
    /// Create a new `wp_linux_drm_syncobj_manager_v1` global
    ///
    /// The `backend` will be used to import the syncobj fds, and wait on them.
    pub fn with_backend<D>(display: &DisplayHandle, backend: B) -> Self
    where
        D: GlobalDispatch<WpLinuxDrmSyncobjManagerV1, DrmSyncobjGlobalData>,
        D: 'static,
    {
        Self::with_backend_and_filter::<D, _>(display, backend, |_| true)
    }

    /// Create a new `wp_linuxdrm_syncobj_manager_v1` global with a client filter
    ///
    /// The `backend` will be used to import the syncobj fds, and wait on them.
    pub fn with_backend_and_filter<D, F>(display: &DisplayHandle, backend: B, filter: F) -> Self
    where
        D: GlobalDispatch<WpLinuxDrmSyncobjManagerV1, DrmSyncobjGlobalData>,
        D: 'static,
        F: for<'c> Fn(&'c Client) -> bool + Send + Sync + 'static,
    {
        let global = display.create_global::<D, WpLinuxDrmSyncobjManagerV1, DrmSyncobjGlobalData>(
            1,
            DrmSyncobjGlobalData {
                filter: Box::new(filter),
            },
        );

        Self {
            global,
            backend,
            known_timelines: Vec::new(),
        }
    }

    /// Sets a new `backend` to import the syncobj fds and wait on them.
    ///
    /// Existing timelines are moved over to the new backend.
    pub fn update_backend(&mut self, backend: B) {
        for timeline in self.known_timelines.iter().filter_map(Weak::upgrade) {
            if let Err(err) = backend.adopt_timeline(&timeline) {
                warn!(?err, "Failed to update existing timeline");
            }
        }
        self.backend = backend;
    }

    /// Destroys the state and returns the `GlobalId` for compositors to disable/destroy.
    ///
    /// Note: This will cause any future timeline import to raise a protocol error for
    /// clients that have bound this protocol until [`DrmSyncobjHandler::drm_syncobj_state`] returns `Some` again.
    pub fn into_global(self) -> GlobalId {
        for timeline in self.known_timelines.iter().filter_map(Weak::upgrade) {
            timeline.invalidate();
        }
        self.global
    }
}

impl<D, B> GlobalDispatch<WpLinuxDrmSyncobjManagerV1, DrmSyncobjGlobalData, D> for DrmSyncobjState<B>
where
    B: SyncBackend,
    D: Dispatch<WpLinuxDrmSyncobjManagerV1, ()>,
{
    fn bind(
        _state: &mut D,
        _dh: &DisplayHandle,
        _client: &Client,
        resource: New<WpLinuxDrmSyncobjManagerV1>,
        _global_data: &DrmSyncobjGlobalData,
        data_init: &mut DataInit<'_, D>,
    ) {
        data_init.init::<_, _>(resource, ());
    }

    fn can_view(client: Client, global_data: &DrmSyncobjGlobalData) -> bool {
        (global_data.filter)(&client)
    }
}

fn commit_hook<D, T: SyncTimeline>(_data: &mut D, _dh: &DisplayHandle, surface: &WlSurface) {
    compositor::with_states(surface, |states| {
        let mut cached = states.cached_state.get::<SurfaceAttributes>();
        let pending = cached.pending();
        let new_buffer = pending.buffer.as_ref().and_then(|buffer| match buffer {
            BufferAssignment::NewBuffer(buffer) => Some(buffer),
            _ => None,
        });
        if let Some(data) = states
            .data_map
            .get::<RefCell<Option<WpLinuxDrmSyncobjSurfaceV1>>>()
        {
            if let Some(syncobj_surface) = data.borrow().as_ref() {
                let mut cached = states.cached_state.get::<DrmSyncobjCachedState<T>>();
                let pending = cached.pending();
                if pending.acquire_point.is_some() && new_buffer.is_none() {
                    syncobj_surface.post_error(
                        wp_linux_drm_syncobj_surface_v1::Error::NoBuffer as u32,
                        "acquire point without buffer".to_string(),
                    );
                } else if pending.acquire_point.is_some() && pending.release_point.is_none() {
                    syncobj_surface.post_error(
                        wp_linux_drm_syncobj_surface_v1::Error::NoReleasePoint as u32,
                        "acquire point without release point".to_string(),
                    );
                } else if pending.acquire_point.is_none() && pending.release_point.is_some() {
                    syncobj_surface.post_error(
                        wp_linux_drm_syncobj_surface_v1::Error::NoAcquirePoint as u32,
                        "release point without acquire point".to_string(),
                    );
                } else if let (Some(acquire), Some(release)) =
                    (pending.acquire_point.as_ref(), pending.release_point.as_ref())
                {
                    if acquire.timeline_id() == release.timeline_id() && release.point <= acquire.point {
                        syncobj_surface.post_error(
                            wp_linux_drm_syncobj_surface_v1::Error::ConflictingPoints as u32,
                            format!(
                                "release point {} is not greater than acquire point {}",
                                release.point, acquire.point
                            ),
                        );
                    }
                    if let Some(buffer) = new_buffer {
                        if get_dmabuf(buffer).is_err() {
                            syncobj_surface.post_error(
                                wp_linux_drm_syncobj_surface_v1::Error::UnsupportedBuffer as u32,
                                "sync points with non-dmabuf buffer".to_string(),
                            );
                        }
                    }
                }
            }
        }
    });
}

fn destruction_hook<D, T: SyncTimeline>(_data: &mut D, surface: &WlSurface) {
    compositor::with_states(surface, |states| {
        let mut cached = states.cached_state.get::<DrmSyncobjCachedState<T>>();
        if let Some(release_point) = &cached.pending().release_point {
            if let Err(err) = release_point.signal() {
                tracing::error!("Failed to signal syncobj release point: {}", err);
            }
        }
        if let Some(release_point) = &cached.current().release_point {
            if let Err(err) = release_point.signal() {
                tracing::error!("Failed to signal syncobj release point: {}", err);
            }
        }
    });
}

impl<D, B> Dispatch<WpLinuxDrmSyncobjManagerV1, (), D> for DrmSyncobjState<B>
where
    B: SyncBackend,
    D: Dispatch<WpLinuxDrmSyncobjSurfaceV1, DrmSyncobjSurfaceData<B::Timeline>>,
    D: Dispatch<WpLinuxDrmSyncobjTimelineV1, DrmSyncobjTimelineData<B::Timeline>>,
    D: DrmSyncobjHandler<B>,
    D: 'static,
{
    fn request(
        state: &mut D,
        _client: &Client,
        resource: &WpLinuxDrmSyncobjManagerV1,
        request: wp_linux_drm_syncobj_manager_v1::Request,
        _data: &(),
        _dh: &DisplayHandle,
        data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_linux_drm_syncobj_manager_v1::Request::GetSurface { id, surface } => {
                let already_exists = with_states(&surface, |states| {
                    states
                        .data_map
                        .get::<RefCell<Option<WpLinuxDrmSyncobjSurfaceV1>>>()
                        .map(|v| v.borrow().is_some())
                        .unwrap_or(false)
                });
                if already_exists {
                    resource.post_error(
                        wp_linux_drm_syncobj_manager_v1::Error::SurfaceExists as u32,
                        "the surface already has a syncobj_surface object associated".to_string(),
                    );
                    return;
                }
                let commit_hook_id =
                    compositor::add_pre_commit_hook::<D, _>(&surface, commit_hook::<D, B::Timeline>);
                let destruction_hook_id =
                    compositor::add_destruction_hook::<D, _>(&surface, destruction_hook::<D, B::Timeline>);
                let syncobj_surface = data_init.init::<_, _>(
                    id,
                    DrmSyncobjSurfaceData {
                        surface: surface.downgrade(),
                        commit_hook_id,
                        destruction_hook_id,
                        timeline: std::marker::PhantomData,
                    },
                );
                with_states(&surface, |states| {
                    states
                        .data_map
                        .insert_if_missing(|| RefCell::new(Some(syncobj_surface)))
                });
            }
            wp_linux_drm_syncobj_manager_v1::Request::ImportTimeline { id, fd } => {
                if let Some(state) = state.drm_syncobj_state() {
                    match state.backend.import_timeline(fd) {
                        Ok(timeline) => {
                            state.known_timelines.push(Arc::downgrade(&timeline));
                            data_init.init::<_, _>(id, DrmSyncobjTimelineData { timeline });
                        }
                        Err(err) => {
                            resource.post_error(
                                wp_linux_drm_syncobj_manager_v1::Error::InvalidTimeline as u32,
                                format!("failed to import syncobj timeline: {err}"),
                            );
                        }
                    }
                } else {
                    resource.post_error(
                        wp_linux_drm_syncobj_manager_v1::Error::InvalidTimeline as u32,
                        "global orphaned",
                    )
                }
            }
            wp_linux_drm_syncobj_manager_v1::Request::Destroy => {}
            _ => unreachable!(),
        }
    }
}

/// Data attached to wp_linux_drm_syncobj_surface_v1 objects
#[derive(Debug)]
pub struct DrmSyncobjSurfaceData<T> {
    surface: WlWeak<WlSurface>,
    commit_hook_id: HookId,
    destruction_hook_id: HookId,
    timeline: std::marker::PhantomData<fn() -> T>,
}

impl<D, B> Dispatch<WpLinuxDrmSyncobjSurfaceV1, DrmSyncobjSurfaceData<B::Timeline>, D> for DrmSyncobjState<B>
where
    B: SyncBackend,
    D: DrmSyncobjHandler<B>,
{
    fn request(
        _state: &mut D,
        _client: &Client,
        resource: &WpLinuxDrmSyncobjSurfaceV1,
        request: wp_linux_drm_syncobj_surface_v1::Request,
        data: &DrmSyncobjSurfaceData<B::Timeline>,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_linux_drm_syncobj_surface_v1::Request::Destroy => {
                if let Ok(surface) = data.surface.upgrade() {
                    compositor::remove_pre_commit_hook(&surface, data.commit_hook_id.clone());
                    compositor::remove_destruction_hook(&surface, data.destruction_hook_id.clone());
                    with_states(&surface, |states| {
                        *states
                            .data_map
                            .get::<RefCell<Option<WpLinuxDrmSyncobjSurfaceV1>>>()
                            .unwrap()
                            .borrow_mut() = None;
                        // Committed sync points should still be used, but pending points can
                        // be cleared.
                        let mut cached = states.cached_state.get::<DrmSyncobjCachedState<B::Timeline>>();
                        cached.pending().acquire_point = None;
                        if let Some(release_point) = cached.pending().release_point.take() {
                            if let Err(err) = release_point.signal() {
                                tracing::error!("Failed to signal syncobj release point: {}", err);
                            }
                        }
                    });
                }
            }
            wp_linux_drm_syncobj_surface_v1::Request::SetAcquirePoint {
                timeline,
                point_hi,
                point_lo,
            } => {
                let Ok(surface) = data.surface.upgrade() else {
                    resource.post_error(
                        wp_linux_drm_syncobj_surface_v1::Error::NoSurface,
                        "Set acquire point for destroyed surface.",
                    );
                    return;
                };

                let sync_point = DrmSyncPoint::new(
                    timeline
                        .data::<DrmSyncobjTimelineData<B::Timeline>>()
                        .unwrap()
                        .timeline
                        .clone(),
                    ((point_hi as u64) << 32) + (point_lo as u64),
                );
                with_states(&surface, |states| {
                    let mut cached = states.cached_state.get::<DrmSyncobjCachedState<B::Timeline>>();
                    let cached_state = cached.pending();
                    cached_state.acquire_point = Some(sync_point);
                });
            }
            wp_linux_drm_syncobj_surface_v1::Request::SetReleasePoint {
                timeline,
                point_hi,
                point_lo,
            } => {
                let Ok(surface) = data.surface.upgrade() else {
                    resource.post_error(
                        wp_linux_drm_syncobj_surface_v1::Error::NoSurface,
                        "Set release point for destroyed surface.",
                    );
                    return;
                };

                let sync_point = DrmSyncPoint::new(
                    timeline
                        .data::<DrmSyncobjTimelineData<B::Timeline>>()
                        .unwrap()
                        .timeline
                        .clone(),
                    ((point_hi as u64) << 32) + (point_lo as u64),
                );
                with_states(&surface, |states| {
                    let mut cached = states.cached_state.get::<DrmSyncobjCachedState<B::Timeline>>();
                    let cached_state = cached.pending();
                    cached_state.release_point = Some(sync_point);
                });
            }
            _ => unreachable!(),
        }
    }
}

/// Data attached to wp_linux_drm_syncobj_timeline_v1 objects
#[derive(Debug)]
pub struct DrmSyncobjTimelineData<T> {
    timeline: Arc<T>,
}

impl<D, B> Dispatch<WpLinuxDrmSyncobjTimelineV1, DrmSyncobjTimelineData<B::Timeline>, D> for DrmSyncobjState<B>
where
    B: SyncBackend,
    D: DrmSyncobjHandler<B>,
{
    fn request(
        _state: &mut D,
        _client: &Client,
        _resource: &WpLinuxDrmSyncobjTimelineV1,
        request: wp_linux_drm_syncobj_timeline_v1::Request,
        _data: &DrmSyncobjTimelineData<B::Timeline>,
        _dh: &DisplayHandle,
        _data_init: &mut DataInit<'_, D>,
    ) {
        match request {
            wp_linux_drm_syncobj_timeline_v1::Request::Destroy => {}
            _ => unreachable!(),
        }
    }

    fn destroyed(
        state: &mut D,
        _client: wayland_server::backend::ClientId,
        _resource: &WpLinuxDrmSyncobjTimelineV1,
        data: &DrmSyncobjTimelineData<B::Timeline>,
    ) {
        if let Some(state) = state.drm_syncobj_state() {
            state
                .known_timelines
                .retain(|t| t.upgrade().is_some_and(|t| !Arc::ptr_eq(&t, &data.timeline)))
        }
    }
}

/// Macro to delegate implementation of the drm syncobj protocol to [`DrmSyncobjState`].
///
/// You must also implement [`DrmSyncobjHandler`] to use this. A second argument names the
/// [`SyncBackend`]; without it the DRM backend is used.
#[macro_export]
macro_rules! delegate_drm_syncobj {
    ($(@<$( $lt:tt $( : $clt:tt $(+ $dlt:tt )* )? ),+>)? $ty: ty) => {
        $crate::delegate_drm_syncobj!($(@<$( $lt $( : $clt $(+ $dlt )* )? ),+>)? $ty, $crate::wayland::drm_syncobj::DrmBackend);
    };
    ($(@<$( $lt:tt $( : $clt:tt $(+ $dlt:tt )* )? ),+>)? $ty: ty, $backend: ty) => {
        const _: () = {
            use $crate::{
                reexports::{
                    wayland_protocols::wp::linux_drm_syncobj::v1::server::{
                        wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1,
                        wp_linux_drm_syncobj_surface_v1::WpLinuxDrmSyncobjSurfaceV1,
                        wp_linux_drm_syncobj_timeline_v1::WpLinuxDrmSyncobjTimelineV1,
                    },
                    wayland_server::{delegate_dispatch, delegate_global_dispatch},
                },
                wayland::drm_syncobj::{
                    DrmSyncobjGlobalData, DrmSyncobjState, DrmSyncobjSurfaceData, DrmSyncobjTimelineData,
                    SyncBackend,
                },
            };

            delegate_global_dispatch!(
                $(@< $( $lt $( : $clt $(+ $dlt )* )? ),+ >)?
                $ty: [WpLinuxDrmSyncobjManagerV1: DrmSyncobjGlobalData] => DrmSyncobjState<$backend>
            );

            delegate_dispatch!(
                $(@< $( $lt $( : $clt $(+ $dlt )* )? ),+ >)?
                $ty: [WpLinuxDrmSyncobjManagerV1: ()] => DrmSyncobjState<$backend>
            );
            delegate_dispatch!(
                $(@< $( $lt $( : $clt $(+ $dlt )* )? ),+ >)?
                $ty: [WpLinuxDrmSyncobjSurfaceV1: DrmSyncobjSurfaceData<<$backend as SyncBackend>::Timeline>] => DrmSyncobjState<$backend>
            );
            delegate_dispatch!(
                $(@< $( $lt $( : $clt $(+ $dlt )* )? ),+ >)?
                $ty: [WpLinuxDrmSyncobjTimelineV1: DrmSyncobjTimelineData<<$backend as SyncBackend>::Timeline>] => DrmSyncobjState<$backend>
            );
        };
    };
}

#[cfg(test)]
mod tests {
    use std::{
        io,
        os::fd::{AsFd, OwnedFd},
        sync::{
            atomic::{AtomicBool, Ordering},
            Arc, Mutex,
        },
        time::Duration,
    };

    use calloop::EventLoop;

    use super::{DrmSyncPoint, SyncBackend, SyncTimeline};
    use crate::wayland::compositor::{Blocker, BlockerState};

    const EVENT_WORD: [u8; 8] = 1u64.to_ne_bytes();

    #[derive(Debug, Default)]
    struct MockTimeline {
        signalled: Mutex<u64>,
        waiters: Mutex<Vec<(u64, Arc<OwnedFd>)>>,
        invalidated: AtomicBool,
    }

    impl SyncTimeline for MockTimeline {
        fn query_signalled_point(&self) -> io::Result<u64> {
            Ok(*self.signalled.lock().unwrap())
        }

        fn signal(&self, point: u64) -> io::Result<()> {
            let mut signalled = self.signalled.lock().unwrap();
            *signalled = (*signalled).max(point);
            for (waiting_for, fd) in self.waiters.lock().unwrap().iter() {
                if *waiting_for <= *signalled {
                    rustix::io::write(fd, &EVENT_WORD)?;
                }
            }
            Ok(())
        }

        fn wait(&self, point: u64, _timeout_nsec: i64) -> io::Result<()> {
            if *self.signalled.lock().unwrap() >= point {
                Ok(())
            } else {
                Err(io::ErrorKind::TimedOut.into())
            }
        }

        fn eventfd(&self, point: u64) -> io::Result<Arc<OwnedFd>> {
            let fd = Arc::new(rustix::event::eventfd(
                0,
                rustix::event::EventfdFlags::CLOEXEC | rustix::event::EventfdFlags::NONBLOCK,
            )?);
            if *self.signalled.lock().unwrap() >= point {
                rustix::io::write(&fd, &EVENT_WORD)?;
            }
            self.waiters.lock().unwrap().push((point, fd.clone()));
            Ok(fd)
        }

        fn export_sync_file(&self, point: u64) -> io::Result<OwnedFd> {
            self.eventfd(point).and_then(|fd| Ok(fd.as_fd().try_clone_to_owned()?))
        }

        fn invalidate(&self) {
            self.invalidated.store(true, Ordering::SeqCst);
        }
    }

    #[derive(Debug, Default)]
    struct MockBackend {
        adopted: Mutex<usize>,
    }

    impl SyncBackend for MockBackend {
        type Timeline = MockTimeline;

        fn import_timeline(&self, _fd: OwnedFd) -> io::Result<Arc<MockTimeline>> {
            Ok(Arc::new(MockTimeline::default()))
        }

        fn adopt_timeline(&self, _timeline: &MockTimeline) -> io::Result<()> {
            *self.adopted.lock().unwrap() += 1;
            Ok(())
        }
    }

    #[test]
    fn a_sync_point_signals_queries_and_waits_through_its_timeline() {
        let timeline = Arc::new(MockTimeline::default());
        let point = DrmSyncPoint::new(timeline.clone(), 3);
        assert!(point.wait(0).is_err());
        point.signal().unwrap();
        assert_eq!(timeline.query_signalled_point().unwrap(), 3);
        point.wait(0).unwrap();
    }

    #[test]
    fn a_sync_point_exports_a_sync_file_from_its_timeline() {
        let timeline = Arc::new(MockTimeline::default());
        let point = DrmSyncPoint::new(timeline.clone(), 1);
        timeline.signal(1).unwrap();
        let file = point.export_sync_file().unwrap();
        let mut word = [0u8; 8];
        assert_eq!(rustix::io::read(&file, &mut word).unwrap(), word.len());
    }

    #[test]
    fn the_blocker_releases_once_the_timeline_reaches_the_point() {
        let timeline = Arc::new(MockTimeline::default());
        let point = DrmSyncPoint::new(timeline.clone(), 2);
        let (blocker, source) = point.generate_blocker().unwrap();
        let mut event_loop: EventLoop<()> = EventLoop::try_new().unwrap();
        event_loop
            .handle()
            .insert_source(source, |_, _, _| Ok(()))
            .unwrap();
        event_loop.dispatch(Some(Duration::ZERO), &mut ()).unwrap();
        assert_eq!(blocker.state(), BlockerState::Pending);
        timeline.signal(2).unwrap();
        event_loop.dispatch(Some(Duration::ZERO), &mut ()).unwrap();
        assert_eq!(blocker.state(), BlockerState::Released);
    }

    #[test]
    fn points_on_the_same_timeline_compare_equal_and_others_do_not() {
        let timeline = Arc::new(MockTimeline::default());
        let other = Arc::new(MockTimeline::default());
        assert_eq!(
            DrmSyncPoint::new(timeline.clone(), 1).timeline_id(),
            DrmSyncPoint::new(timeline, 9).timeline_id()
        );
        assert_ne!(
            DrmSyncPoint::new(other, 1).timeline_id(),
            DrmSyncPoint::new(Arc::new(MockTimeline::default()), 1).timeline_id()
        );
    }

    #[test]
    fn a_backend_imports_timelines_and_adopts_existing_ones() {
        let backend = MockBackend::default();
        let timeline = backend.import_timeline(rustix::event::eventfd(0, rustix::event::EventfdFlags::CLOEXEC).unwrap()).unwrap();
        backend.adopt_timeline(&timeline).unwrap();
        assert_eq!(*backend.adopted.lock().unwrap(), 1);
        timeline.invalidate();
        assert!(timeline.invalidated.load(Ordering::SeqCst));
    }
}
