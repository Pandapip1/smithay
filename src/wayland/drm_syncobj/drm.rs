use std::{
    io,
    os::unix::io::{AsFd, BorrowedFd, OwnedFd},
    sync::{Arc, Mutex, Weak},
};

use drm::control::Device;

use wayland_protocols::wp::linux_drm_syncobj::v1::server::wp_linux_drm_syncobj_manager_v1::WpLinuxDrmSyncobjManagerV1;
use wayland_server::{Client, DisplayHandle, GlobalDispatch};

use super::{DrmSyncobjGlobalData, DrmSyncobjState, SyncBackend, SyncTimeline};
use crate::backend::drm::{DrmDeviceFd, WeakDrmDeviceFd};

/// Test if DRM device supports `syncobj_eventfd`.
// Similar to test used in Mutter
pub fn supports_syncobj_eventfd(device: &DrmDeviceFd) -> bool {
    // Pass device as palceholder for eventfd as well, since `drm_ffi` requires
    // a valid fd.
    match drm_ffi::syncobj::eventfd(device.as_fd(), 0, 0, device.as_fd(), false) {
        Ok(_) => unreachable!(),
        Err(err) => err.kind() == std::io::ErrorKind::NotFound,
    }
}

#[derive(Debug)]
struct DrmTimelineDeviceSpecific {
    device: WeakDrmDeviceFd,
    syncobj: drm::control::syncobj::Handle,
    event_fds: Vec<(u64, Weak<OwnedFd>)>,
}

impl DrmTimelineDeviceSpecific {
    fn import(fd: BorrowedFd<'_>, device: &DrmDeviceFd) -> io::Result<Self> {
        let syncobj = device.fd_to_syncobj(fd, false)?;
        Ok(DrmTimelineDeviceSpecific {
            device: device.downgrade(),
            syncobj,
            event_fds: Vec::new(),
        })
    }

    fn invalidate(&mut self) {
        if let Some(device) = self.device.upgrade() {
            let _ = device.destroy_syncobj(self.syncobj);
        }
        self.device = WeakDrmDeviceFd::new();
        // trigger event fds
        for eventfd in self.event_fds.drain(..).filter_map(|(_, x)| Weak::upgrade(&x)) {
            let _ = rustix::io::write(&eventfd, &[1]);
        }
    }
}

#[derive(Debug)]
struct DrmTimelineInner {
    timeline_fd: OwnedFd,
    dev_ctx: Mutex<DrmTimelineDeviceSpecific>,
}

/// DRM timeline syncobj
#[derive(Clone, Debug)]
pub struct DrmTimeline(Arc<DrmTimelineInner>);

impl PartialEq for DrmTimeline {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl DrmTimeline {
    /// Import DRM timeline from file descriptor
    pub fn new(device: &DrmDeviceFd, fd: OwnedFd) -> io::Result<Self> {
        let dev_ctx = Mutex::new(DrmTimelineDeviceSpecific::import(fd.as_fd(), device)?);
        Ok(Self(Arc::new(DrmTimelineInner {
            timeline_fd: fd,
            dev_ctx,
        })))
    }

    /// Query the last signalled timeline point
    pub fn query_signalled_point(&self) -> io::Result<u64> {
        SyncTimeline::query_signalled_point(self)
    }

    /// Import the timeline again on `device`, keeping the event fds that are still alive
    pub fn update_device(&self, device: &DrmDeviceFd) -> io::Result<()> {
        let mut ctx = self.0.dev_ctx.lock().unwrap();
        let mut new = DrmTimelineDeviceSpecific::import(self.0.timeline_fd.as_fd(), device)?;
        for (point, eventfd) in ctx
            .event_fds
            .iter()
            .flat_map(|(p, fd)| fd.upgrade().map(|fd| (p, fd)))
        {
            device.syncobj_eventfd(new.syncobj, *point, eventfd.as_fd(), false)?;
            new.event_fds.push((*point, Arc::downgrade(&eventfd)));
        }
        *ctx = new;
        Ok(())
    }
}

impl SyncTimeline for DrmTimelineInner {
    fn query_signalled_point(&self) -> io::Result<u64> {
        let ctx = self.dev_ctx.lock().unwrap();
        let device = ctx
            .device
            .upgrade()
            .ok_or::<io::Error>(io::ErrorKind::InvalidInput.into())?;

        let mut points = [0];
        device.syncobj_timeline_query(&[ctx.syncobj], &mut points, false)?;
        Ok(points[0])
    }

    fn signal(&self, point: u64) -> io::Result<()> {
        let ctx = self.dev_ctx.lock().unwrap();
        ctx.device
            .upgrade()
            .ok_or::<io::Error>(io::ErrorKind::InvalidInput.into())?
            .syncobj_timeline_signal(&[ctx.syncobj], &[point])
    }

    fn wait(&self, point: u64, timeout_nsec: i64) -> io::Result<()> {
        let ctx = self.dev_ctx.lock().unwrap();
        ctx.device
            .upgrade()
            .ok_or::<io::Error>(io::ErrorKind::InvalidInput.into())?
            .syncobj_timeline_wait(&[ctx.syncobj], &[point], timeout_nsec, false, false, false)?;
        Ok(())
    }

    fn eventfd(&self, point: u64) -> io::Result<Arc<OwnedFd>> {
        let fd = rustix::event::eventfd(
            0,
            rustix::event::EventfdFlags::CLOEXEC | rustix::event::EventfdFlags::NONBLOCK,
        )?;
        let mut ctx = self.dev_ctx.lock().unwrap();
        ctx.device
            .upgrade()
            .ok_or::<io::Error>(io::ErrorKind::InvalidInput.into())?
            .syncobj_eventfd(ctx.syncobj, point, fd.as_fd(), false)?;

        let fd = Arc::new(fd);
        ctx.event_fds.retain(|(_, fd)| fd.upgrade().is_some());
        ctx.event_fds.push((point, Arc::downgrade(&fd)));
        Ok(fd)
    }

    fn export_sync_file(&self, point: u64) -> io::Result<OwnedFd> {
        let ctx = self.dev_ctx.lock().unwrap();
        let Some(device) = ctx.device.upgrade() else {
            return Err(io::ErrorKind::InvalidInput.into());
        };

        let syncobj = device.create_syncobj(false)?;
        if let Err(err) = device.syncobj_timeline_transfer(ctx.syncobj, syncobj, point, 0) {
            let _ = device.destroy_syncobj(syncobj);
            return Err(err);
        };

        let res = device.syncobj_to_fd(syncobj, true);
        let _ = device.destroy_syncobj(syncobj);
        res
    }

    fn invalidate(&self) {
        self.dev_ctx.lock().unwrap().invalidate()
    }
}

impl SyncTimeline for DrmTimeline {
    fn query_signalled_point(&self) -> io::Result<u64> {
        self.0.query_signalled_point()
    }

    fn signal(&self, point: u64) -> io::Result<()> {
        self.0.signal(point)
    }

    fn wait(&self, point: u64, timeout_nsec: i64) -> io::Result<()> {
        self.0.wait(point, timeout_nsec)
    }

    fn eventfd(&self, point: u64) -> io::Result<Arc<OwnedFd>> {
        self.0.eventfd(point)
    }

    fn export_sync_file(&self, point: u64) -> io::Result<OwnedFd> {
        self.0.export_sync_file(point)
    }

    fn invalidate(&self) {
        self.0.invalidate()
    }
}

/// Imports timelines as DRM syncobjs of one device
#[derive(Debug)]
pub struct DrmBackend {
    device: DrmDeviceFd,
}

impl DrmBackend {
    /// Import timelines on `device`
    pub fn new(device: DrmDeviceFd) -> Self {
        Self { device }
    }
}

impl SyncBackend for DrmBackend {
    type Timeline = DrmTimeline;

    fn import_timeline(&self, fd: OwnedFd) -> io::Result<Arc<DrmTimeline>> {
        DrmTimeline::new(&self.device, fd).map(Arc::new)
    }

    fn adopt_timeline(&self, timeline: &DrmTimeline) -> io::Result<()> {
        timeline.update_device(&self.device)
    }
}

impl DrmSyncobjState<DrmBackend> {
    /// Create a new `wp_linux_drm_syncobj_manager_v1` global
    ///
    /// The `import_device` will be used to import the syncobj fds, and wait on them.
    pub fn new<D>(display: &DisplayHandle, import_device: DrmDeviceFd) -> Self
    where
        D: GlobalDispatch<WpLinuxDrmSyncobjManagerV1, DrmSyncobjGlobalData>,
        D: 'static,
    {
        Self::with_backend::<D>(display, DrmBackend::new(import_device))
    }

    /// Create a new `wp_linuxdrm_syncobj_manager_v1` global with a client filter
    ///
    /// The `import_device` will be used to import the syncobj fds, and wait on them.
    pub fn new_with_filter<D, F>(display: &DisplayHandle, import_device: DrmDeviceFd, filter: F) -> Self
    where
        D: GlobalDispatch<WpLinuxDrmSyncobjManagerV1, DrmSyncobjGlobalData>,
        D: 'static,
        F: for<'c> Fn(&'c Client) -> bool + Send + Sync + 'static,
    {
        Self::with_backend_and_filter::<D, F>(display, DrmBackend::new(import_device), filter)
    }

    /// Sets a new `import_device` to import the syncobj fds and wait on them.
    ///
    /// Existing timelines are moved over to the new device.
    pub fn update_device(&mut self, import_device: DrmDeviceFd) {
        self.update_backend(DrmBackend::new(import_device))
    }
}
