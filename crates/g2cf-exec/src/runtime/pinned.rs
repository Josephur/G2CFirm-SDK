// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pinned host memory lent to the caller. SCAL owns the mapping and unmaps
//! it when the device closes, but a buffer can be on any thread by then. The
//! device therefore counts its lent buffers. A close with buffers still out
//! hands the teardown over to the last of them.
use super::{Allocation, Api, Device, Handle, Result, STAGING, check, ptr, scal};
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

const PAGE: u64 = 4096;

/// The largest single transfer that uploads have always used.
pub(in crate::runtime) const MAX_BYTES: u64 = STAGING;

type Teardown = Box<dyn FnOnce() + Send>;

#[derive(Default)]
struct State {
    /// Buffers that can still reach the mapping.
    live: usize,
    /// Device addresses of dropped buffers. Only the owner of the session
    /// calls SCAL, so it frees them later.
    returned: Vec<u64>,
    parked: Option<Teardown>,
}

/// Shared by one device and all buffers lent from it.
#[derive(Default)]
pub(in crate::runtime) struct Lent(Mutex<State>);

impl Lent {
    pub(super) fn outstanding(&self) -> bool {
        self.state().live != 0
    }

    // Nothing panics while the lock is held, and each update is complete.
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn give_back(&self, device: u64) {
        let parked = {
            let mut state = self.state();
            state.returned.push(device);
            state.live -= 1;
            if state.live == 0 {
                state.parked.take()
            } else {
                None
            }
        };
        if let Some(teardown) = parked {
            teardown();
        }
    }

    /// Run `teardown` now, or after the last buffer is gone.
    fn close(&self, teardown: impl FnOnce() -> Result<()> + Send + 'static) -> Result<()> {
        let mut state = self.state();
        if state.live == 0 {
            drop(state);
            return teardown();
        }
        state.parked = Some(Box::new(|| {
            if let Err(e) = teardown() {
                eprintln!("device cleanup failed {e}");
            }
        }));
        Err(format!(
            "{} upload buffers are still in use. The card stays open until the last one is dropped",
            state.live
        )
        .into())
    }
}

/// Pinned host memory that the card can read. Fill it on any thread and
/// pass it to [DagSession::upload_from](super::dag::DagSession::upload_from).
///
/// Holds zeros at first and the last upload when it comes back. Dropping a
/// buffer, also during a panic, returns its memory to the session. If
/// buffers outlive the session, the card stays open until the last one is
/// dropped. A forgotten buffer keeps it open until the process ends.
///
/// ```compile_fail
/// fn copy(b: g2cf_exec::runtime::dag::UploadBuffer) {
///     let _ = b.clone();
/// }
/// ```
///
/// A buffer on its way to the card cannot be written:
///
/// ```compile_fail
/// # use g2cf_exec::runtime::dag::{DagSession, ResidentBuffer, UploadBuffer};
/// fn refill(s: &mut DagSession, dst: ResidentBuffer, mut b: UploadBuffer) {
///     s.upload_from(dst, 0, b, 64).unwrap();
///     b[0] = 1;
/// }
/// ```
pub struct UploadBuffer {
    host: NonNull<u8>,
    bytes: usize,
    device: u64,
    home: Arc<Lent>,
}

// SAFETY: the buffer is the only owner of its host range. The mapping lives
// until `give_back`, which can run on any thread. All other fields are Send.
unsafe impl Send for UploadBuffer {}
// SAFETY: a shared buffer only gives out shared slices of plain bytes.
unsafe impl Sync for UploadBuffer {}

impl UploadBuffer {
    /// # Safety
    /// `host` must start `bytes` initialized, exclusively owned bytes that
    /// stay valid until `home` ran the teardown given to [Lent::close].
    unsafe fn new(host: NonNull<u8>, bytes: usize, device: u64, home: &Arc<Lent>) -> Self {
        home.state().live += 1;
        Self {
            host,
            bytes,
            device,
            home: home.clone(),
        }
    }

    pub(in crate::runtime) fn device_address(&self) -> u64 {
        self.device
    }

    pub(in crate::runtime) fn belongs_to(&self, home: &Arc<Lent>) -> bool {
        Arc::ptr_eq(&self.home, home)
    }
}

impl Deref for UploadBuffer {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        // SAFETY: see UploadBuffer::new. The card only reads this range.
        unsafe { std::slice::from_raw_parts(self.host.as_ptr(), self.bytes) }
    }
}

impl DerefMut for UploadBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in deref, and `self` is exclusive. The session owns the
        // buffer during a transfer, so no transfer reads it now.
        unsafe { std::slice::from_raw_parts_mut(self.host.as_ptr(), self.bytes) }
    }
}

impl fmt::Debug for UploadBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UploadBuffer")
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl Drop for UploadBuffer {
    fn drop(&mut self) {
        self.home.give_back(self.device);
    }
}

/// Everything that ends the life of a device.
pub(super) struct Closing {
    pub api: Arc<Api>,
    pub scal: Handle,
    pub fd: i32,
    pub buffers: Vec<Handle>,
    /// SCAL can use this until scal_destroy.
    pub _firmware: Box<[u32; 16]>,
}

// SAFETY: SCAL and hl-thunk handles are process-wide and not tied to a
// thread. This value is their only owner once the device has given them up,
// and the last user of the libraries unloads them.
unsafe impl Send for Closing {}

impl Closing {
    fn run(self) -> Result<()> {
        let mut errors = Vec::new();
        let mut restored = Ok(());
        // SAFETY: runtime methods are synchronous or drain before a close.
        // All work has drained before either mappings or their parent
        // instance can be destroyed.
        for h in self.buffers.iter().rev() {
            let rc = unsafe { (self.api.scal_free_buffer)(*h) };
            if rc != 0 {
                errors.push(format!("scal_free_buffer returned {rc}"));
            }
        }
        if !self.scal.is_null() {
            // SAFETY: this is the sole owner of the live SCAL handle.
            unsafe { (self.api.scal_destroy)(self.scal) };
            restored = scal::restore_signals();
        }
        if self.fd >= 0 {
            // SAFETY: device shutdown precedes the single descriptor close.
            let rc = unsafe { (self.api.hlthunk_close)(self.fd) };
            restored = restored.and(scal::restore_signals());
            if rc != 0 {
                errors.push(format!("hlthunk_close returned {rc}"));
            }
        }
        if let Err(e) = restored {
            errors.push(e.to_owned());
        }
        if !errors.is_empty() {
            return Err(errors.join(". ").into());
        }
        Ok(())
    }
}

/// Check a request and give its size in whole pages per buffer.
fn plan(count: usize, bytes: u64, free: u64, total: u64) -> Result<u64> {
    if count == 0 || !(1..=MAX_BYTES).contains(&bytes) {
        return Err(format!(
            "ask for at least one upload buffer of 1 to {MAX_BYTES} bytes, not {count} of {bytes}"
        )
        .into());
    }
    let each = bytes.next_multiple_of(PAGE);
    if u64::try_from(count)?
        .checked_mul(each)
        .is_none_or(|n| n > free)
    {
        return Err(format!(
            "{count} upload buffers of {bytes} bytes do not fit: {free} of {total} bytes of pinned host memory are free, enough for {}",
            free / each
        )
        .into());
    }
    Ok(each)
}

impl Device {
    fn take_down(&mut self) -> Closing {
        Closing {
            api: self.api.clone(),
            scal: std::mem::replace(&mut self.scal, ptr::null_mut()),
            fd: std::mem::replace(&mut self.fd, -1),
            buffers: std::mem::take(&mut self.buffers),
            _firmware: std::mem::take(&mut self.firmware),
        }
    }

    /// Never close. The card can still write to memory of this device, so
    /// SCAL, the descriptor and all buffers stay until the process ends.
    pub(super) fn hold(&mut self) {
        std::mem::forget(self.take_down());
    }

    pub(super) fn close(&mut self) -> Result<()> {
        let closing = self.take_down();
        if closing.scal.is_null() && closing.fd < 0 {
            return Ok(());
        }
        self.lent.close(move || closing.run())
    }

    fn free(&mut self, handle: Handle) -> Result<()> {
        self.buffers.retain(|&h| h != handle);
        // SAFETY: the handle came from this live instance, is freed once and
        // its last user is gone.
        check("scal_free_buffer", unsafe {
            (self.api.scal_free_buffer)(handle)
        })
    }

    /// Free the memory of dropped upload buffers.
    fn reclaim(&mut self) -> Result<()> {
        let returned = std::mem::take(&mut self.lent.state().returned);
        for device in returned {
            let at = self.upload_handles.iter().position(|&(d, _)| d == device);
            let (_, handle) = self
                .upload_handles
                .swap_remove(at.ok_or("unknown upload buffer")?);
            self.free(handle)?;
        }
        Ok(())
    }

    /// Free and total bytes of the pinned pool.
    pub(super) fn upload_space(&mut self) -> Result<(u64, u64)> {
        self.reclaim()?;
        let (_, pool) = self.pool_info(c"host_shared")?;
        Ok((pool.free_size, pool.total_size))
    }

    pub(super) fn upload_buffers(&mut self, count: usize, bytes: u64) -> Result<Vec<UploadBuffer>> {
        let (free, total) = self.upload_space()?;
        let each = plan(count, bytes, free, total)?;
        let first = self.buffers.len();
        let mut parts: Vec<Allocation> = Vec::with_capacity(count);
        for _ in 0..count {
            match self.allocate(c"host_shared", each, PAGE) {
                Ok(part) => parts.push(part),
                Err(e) => {
                    // `allocate` records a buffer even if its checks fail.
                    let mut error = format!(
                        "upload buffer {} of {count} with {bytes} bytes failed, {free} of {total} bytes of pinned host memory were free: {e}",
                        parts.len() + 1
                    );
                    for handle in self.buffers.split_off(first) {
                        if let Err(e) = self.free(handle) {
                            error.push_str(&format!(". {e}"));
                        }
                    }
                    return Err(error.into());
                }
            }
        }
        let mut buffers = Vec::with_capacity(count);
        for part in parts {
            let host = NonNull::new(part.info.host_address.cast::<u8>()).ok_or("null host map")?;
            self.upload_handles
                .push((part.info.device_address, part.handle));
            // SAFETY: `allocate` checked that the pool maps these bytes and
            // gave them to nobody else. Zeros replace whatever they held.
            // Device::close and `free` are the only ways to unmap them, and
            // both wait for the buffer to be dropped.
            buffers.push(unsafe {
                ptr::write_bytes(host.as_ptr(), 0, each as usize);
                UploadBuffer::new(host, bytes as usize, part.info.device_address, &self.lent)
            });
        }
        Ok(buffers)
    }
}

#[cfg(test)]
#[path = "pinned/tests.rs"]
pub(in crate::runtime) mod tests;
