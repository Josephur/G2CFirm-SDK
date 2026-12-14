// SPDX-License-Identifier: MIT OR Apache-2.0
//! Safe wrapper around `libsignal_probe.so` loaded inside isolated child test
//! processes. Uses host `<signal.h>` ABI via the compiled C11 helper with zero
//! external Cargo dependencies.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::OnceLock;

pub const KIND_DFL: u32 = 1;
pub const KIND_IGN: u32 = 2;
pub const KIND_APP_INT: u32 = 3;
pub const KIND_APP_TERM_SIGINFO: u32 = 4;
pub const KIND_APP_USR1: u32 = 5;
pub const KIND_FAKE_LOGGER: u32 = 6;

pub const MASK_WINCH: u32 = 1 << 0;
pub const MASK_USR2: u32 = 1 << 1;
pub const MASK_ALRM: u32 = 1 << 2;

pub const FLAG_RESTART: u64 = 1 << 0;
pub const FLAG_SIGINFO: u64 = 1 << 1;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SigState {
    pub handler_addr: u64,
    pub flags: u64,
    pub raw_flags: u64,
    pub handler_kind: u32,
    pub mask_bits: u32,
    pub mask_extra_count: u32,
    pub has_altstack: u32,
    pub altstack_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Delivery {
    pub sigint_count: u32,
    pub sigterm_count: u32,
    pub sigusr1_count: u32,
    pub sigint_seen_mask_bits: u32,
    pub sigterm_seen_mask_bits: u32,
    pub sigusr1_seen_mask_bits: u32,
    pub sigterm_last_signo: i32,
    pub sigterm_last_pid: i32,
}

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

pub struct Probe {
    sigint_fn: unsafe extern "C" fn() -> c_int,
    sigterm_fn: unsafe extern "C" fn() -> c_int,
    sigpipe_fn: unsafe extern "C" fn() -> c_int,
    sigusr1_fn: unsafe extern "C" fn() -> c_int,
    sighup_fn: unsafe extern "C" fn() -> c_int,
    install_full_fn: unsafe extern "C" fn() -> c_int,
    restore_service_fn: unsafe extern "C" fn() -> c_int,
    snapshot_fn: unsafe extern "C" fn(c_int, *mut SigState) -> c_int,
    raise_if_app_owned_fn: unsafe extern "C" fn(c_int) -> c_int,
    closed_pipe_epipe_fn: unsafe extern "C" fn() -> c_int,
    delivery_fn: unsafe extern "C" fn(*mut Delivery),
}

static PROBE: OnceLock<Probe> = OnceLock::new();

fn resolve<T: Copy>(handle: NonNull<c_void>, name: &CStr) -> T {
    assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
    // SAFETY: handle is a live dlopen handle and name is NUL-terminated.
    let addr = unsafe {
        dlerror();
        dlsym(handle.as_ptr(), name.as_ptr())
    };
    let ptr = NonNull::new(addr).unwrap_or_else(|| {
        // SAFETY: dlerror returns a valid C string or null.
        let err = unsafe { dlerror() };
        let detail = if err.is_null() {
            "null symbol".to_owned()
        } else {
            // SAFETY: err is non-null and NUL-terminated.
            unsafe { CStr::from_ptr(err).to_string_lossy().into_owned() }
        };
        panic!("dlsym({name:?}) failed: {detail}");
    });
    // SAFETY: T is a thin extern "C" function pointer matching signal_probe.c.
    unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr.as_ptr()) }
}

impl Probe {
    pub fn global() -> &'static Self {
        PROBE.get_or_init(|| {
            let path = std::env::var_os("G2CF_SIGNAL_PROBE_SO")
                .expect("G2CF_SIGNAL_PROBE_SO must be set in child process");
            Self::load(Path::new(&path))
        })
    }

    fn load(path: &Path) -> Self {
        const RTLD_NOW: c_int = 2;
        let c_path = CString::new(path.to_string_lossy().as_bytes()).expect("valid probe path");
        // SAFETY: c_path is NUL-terminated; kept loaded for child lifetime so
        // installed signal handlers always stay mapped.
        let raw = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        let handle = NonNull::new(raw).unwrap_or_else(|| {
            // SAFETY: dlerror returns a valid C string or null.
            let err = unsafe { dlerror() };
            let detail = if err.is_null() {
                "unknown dlopen failure".to_owned()
            } else {
                // SAFETY: err is non-null and NUL-terminated.
                unsafe { CStr::from_ptr(err).to_string_lossy().into_owned() }
            };
            panic!("dlopen({}) failed: {detail}", path.display());
        });
        Self {
            sigint_fn: resolve(handle, c"probe_sigint"),
            sigterm_fn: resolve(handle, c"probe_sigterm"),
            sigpipe_fn: resolve(handle, c"probe_sigpipe"),
            sigusr1_fn: resolve(handle, c"probe_sigusr1"),
            sighup_fn: resolve(handle, c"probe_sighup"),
            install_full_fn: resolve(handle, c"probe_install_full_app_policy"),
            restore_service_fn: resolve(handle, c"probe_restore_service_signals"),
            snapshot_fn: resolve(handle, c"probe_snapshot_signal"),
            raise_if_app_owned_fn: resolve(handle, c"probe_raise_self_if_app_owned"),
            closed_pipe_epipe_fn: resolve(handle, c"probe_test_closed_pipe_epipe"),
            delivery_fn: resolve(handle, c"probe_get_delivery"),
        }
    }

    pub fn sigint(&self) -> c_int {
        // SAFETY: pure constant getter in libsignal_probe.so.
        unsafe { (self.sigint_fn)() }
    }

    pub fn sigterm(&self) -> c_int {
        // SAFETY: pure constant getter in libsignal_probe.so.
        unsafe { (self.sigterm_fn)() }
    }

    pub fn sigpipe(&self) -> c_int {
        // SAFETY: pure constant getter in libsignal_probe.so.
        unsafe { (self.sigpipe_fn)() }
    }

    pub fn sigusr1(&self) -> c_int {
        // SAFETY: pure constant getter in libsignal_probe.so.
        unsafe { (self.sigusr1_fn)() }
    }

    pub fn sighup(&self) -> c_int {
        // SAFETY: pure constant getter in libsignal_probe.so.
        unsafe { (self.sighup_fn)() }
    }

    pub fn install_full_app_policy(&self) {
        // SAFETY: configures POSIX sigaction handlers belonging to libsignal_probe.so.
        let rc = unsafe { (self.install_full_fn)() };
        assert_eq!(rc, 0, "probe_install_full_app_policy failed");
    }

    pub fn restore_service_signals(&self) {
        // SAFETY: re-applies only SIGINT, SIGTERM and SIGPIPE handlers.
        let rc = unsafe { (self.restore_service_fn)() };
        assert_eq!(rc, 0, "probe_restore_service_signals failed");
    }

    pub fn snapshot(&self, signo: c_int) -> SigState {
        let mut out = SigState::default();
        // SAFETY: out is a valid writable ProbeSigState.
        let rc = unsafe { (self.snapshot_fn)(signo, &mut out) };
        assert_eq!(rc, 0, "probe_snapshot_signal({signo}) failed");
        out
    }

    /// Raises `signo` in the current process ONLY after verifying the active
    /// disposition belongs to our own test handler or is `SIG_IGN`.
    pub fn raise_self_if_app_owned(&self, signo: c_int) {
        // SAFETY: C helper enforces app-owned handler check before raise().
        let rc = unsafe { (self.raise_if_app_owned_fn)(signo) };
        assert_eq!(
            rc, 0,
            "probe_raise_self_if_app_owned({signo}) refused or failed with rc={rc}"
        );
    }

    pub fn verify_closed_pipe_epipe(&self) {
        // SAFETY: C helper verifies SIGPIPE == SIG_IGN before writing to a closed pipe.
        let rc = unsafe { (self.closed_pipe_epipe_fn)() };
        assert_eq!(
            rc, 1,
            "probe_test_closed_pipe_epipe failed with rc={rc} (expected EPIPE with SIG_IGN)"
        );
    }

    pub fn delivery(&self) -> Delivery {
        let mut out = Delivery::default();
        // SAFETY: out is a valid writable ProbeDelivery.
        unsafe { (self.delivery_fn)(&mut out) };
        out
    }

    /// Assert all five tracked dispositions match the full application policy.
    pub fn assert_full_app_policy_intact(&self, ctx: &str) {
        let int_s = self.snapshot(self.sigint());
        assert_eq!(
            int_s.handler_kind, KIND_APP_INT,
            "{ctx}: SIGINT handler {int_s:?}"
        );
        assert_eq!(int_s.flags, FLAG_RESTART, "{ctx}: SIGINT flags {int_s:?}");
        assert_eq!(
            int_s.mask_bits,
            MASK_WINCH | MASK_USR2,
            "{ctx}: SIGINT mask {int_s:?}"
        );
        assert_eq!(
            int_s.mask_extra_count, 0,
            "{ctx}: SIGINT extra mask {int_s:?}"
        );

        let term_s = self.snapshot(self.sigterm());
        assert_eq!(
            term_s.handler_kind, KIND_APP_TERM_SIGINFO,
            "{ctx}: SIGTERM handler {term_s:?}"
        );
        assert_eq!(
            term_s.flags,
            FLAG_SIGINFO | FLAG_RESTART,
            "{ctx}: SIGTERM flags {term_s:?}"
        );
        assert_eq!(
            term_s.mask_bits,
            MASK_WINCH | MASK_USR2,
            "{ctx}: SIGTERM mask {term_s:?}"
        );
        assert_eq!(
            term_s.mask_extra_count, 0,
            "{ctx}: SIGTERM extra mask {term_s:?}"
        );

        let pipe_s = self.snapshot(self.sigpipe());
        assert_eq!(
            pipe_s.handler_kind, KIND_IGN,
            "{ctx}: SIGPIPE handler {pipe_s:?}"
        );
        assert_eq!(
            pipe_s.flags, FLAG_RESTART,
            "{ctx}: SIGPIPE flags {pipe_s:?}"
        );
        assert_eq!(
            pipe_s.mask_bits, MASK_WINCH,
            "{ctx}: SIGPIPE mask {pipe_s:?}"
        );
        assert_eq!(
            pipe_s.mask_extra_count, 0,
            "{ctx}: SIGPIPE extra mask {pipe_s:?}"
        );

        self.assert_unrelated_intact(ctx);
    }

    /// Assert unrelated signals (`SIGUSR1`, `SIGHUP`) stayed untouched.
    pub fn assert_unrelated_intact(&self, ctx: &str) {
        let usr1_s = self.snapshot(self.sigusr1());
        assert_eq!(
            usr1_s.handler_kind, KIND_APP_USR1,
            "{ctx}: SIGUSR1 handler {usr1_s:?}"
        );
        assert_eq!(
            usr1_s.flags, FLAG_RESTART,
            "{ctx}: SIGUSR1 flags {usr1_s:?}"
        );
        assert_eq!(
            usr1_s.mask_bits, MASK_ALRM,
            "{ctx}: SIGUSR1 mask {usr1_s:?}"
        );
        assert_eq!(
            usr1_s.mask_extra_count, 0,
            "{ctx}: SIGUSR1 extra mask {usr1_s:?}"
        );

        let hup_s = self.snapshot(self.sighup());
        assert_eq!(
            hup_s.handler_kind, KIND_IGN,
            "{ctx}: SIGHUP handler {hup_s:?}"
        );
        assert_eq!(hup_s.flags, 0, "{ctx}: SIGHUP flags {hup_s:?}");
        assert_eq!(hup_s.mask_bits, 0, "{ctx}: SIGHUP mask {hup_s:?}");
        assert_eq!(
            hup_s.mask_extra_count, 0,
            "{ctx}: SIGHUP extra mask {hup_s:?}"
        );
    }

    /// Assert that SIGINT, SIGTERM and SIGPIPE were clobbered by `libfake_hl_logger.so`
    /// (with flags=0, mask=0) while unrelated signals remained untouched.
    /// Does NOT send any signal.
    pub fn assert_clobbered_by_fake_logger(&self, ctx: &str) {
        for (label, signo) in [
            ("SIGINT", self.sigint()),
            ("SIGTERM", self.sigterm()),
            ("SIGPIPE", self.sigpipe()),
        ] {
            let st = self.snapshot(signo);
            assert_eq!(
                st.handler_kind, KIND_FAKE_LOGGER,
                "{ctx}: expected {label} to be clobbered by fake logger, got {st:?}"
            );
            assert_eq!(
                st.flags, 0,
                "{ctx}: {label} flags should be cleared: {st:?}"
            );
            assert_eq!(
                st.mask_bits, 0,
                "{ctx}: {label} mask should be cleared: {st:?}"
            );
            assert_ne!(st.handler_kind, KIND_DFL);
        }
        self.assert_unrelated_intact(ctx);
    }

    /// Deliver SIGINT, SIGTERM, SIGUSR1 and SIGPIPE (plus a closed-pipe write)
    /// to ourselves and verify handlers ran with the kernel enforcing each custom `sa_mask`.
    pub fn verify_live_delivery(&self, expected_round: u32, ctx: &str) {
        self.raise_self_if_app_owned(self.sigint());
        self.raise_self_if_app_owned(self.sigterm());
        self.raise_self_if_app_owned(self.sigusr1());
        self.raise_self_if_app_owned(self.sigpipe());
        self.verify_closed_pipe_epipe();

        let d = self.delivery();
        assert_eq!(
            d.sigint_count, expected_round,
            "{ctx}: SIGINT delivery {d:?}"
        );
        assert_eq!(
            d.sigterm_count, expected_round,
            "{ctx}: SIGTERM delivery {d:?}"
        );
        assert_eq!(
            d.sigusr1_count, expected_round,
            "{ctx}: SIGUSR1 delivery {d:?}"
        );
        assert_eq!(
            d.sigint_seen_mask_bits & (MASK_WINCH | MASK_USR2),
            MASK_WINCH | MASK_USR2,
            "{ctx}: SIGINT active kernel sa_mask missing expected signals: {d:?}"
        );
        assert_eq!(
            d.sigterm_seen_mask_bits & (MASK_WINCH | MASK_USR2),
            MASK_WINCH | MASK_USR2,
            "{ctx}: SIGTERM active kernel sa_mask missing expected signals: {d:?}"
        );
        assert_eq!(
            d.sigusr1_seen_mask_bits & MASK_ALRM,
            MASK_ALRM,
            "{ctx}: SIGUSR1 active kernel sa_mask missing SIGALRM: {d:?}"
        );
        assert_eq!(
            d.sigterm_last_signo,
            self.sigterm(),
            "{ctx}: si_signo {d:?}"
        );
        assert_eq!(
            d.sigterm_last_pid,
            std::process::id() as i32,
            "{ctx}: si_pid {d:?}"
        );
    }
}
