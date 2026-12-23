// SPDX-License-Identifier: MIT OR Apache-2.0
//! Application-owned signal policy around the host loader. No signal numbers,
//! native signal structures or application handler addresses are stored here.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static RESTORE: OnceLock<fn()> = OnceLock::new();
static FAILED: AtomicBool = AtomicBool::new(false);
thread_local! {
    static IN_HOOK: Cell<bool> = const { Cell::new(false) };
}

const FAILED_HOOK: &str = "SCAL signal restore hook panicked";
const REENTRY: &str = "recursive SCAL load from signal restore hook";

/// Register the application's existing, idempotent signal setup function.
///
/// Loading SCAL 1.24.2 can change process-wide dispositions, even during
/// preflight or a failed open. A service may lose its SIGINT/SIGTERM stop
/// flag or SIGPIPE policy for disconnected clients. Install that policy in
/// your application and register this hook **before** any SCAL use.
///
/// The hook runs synchronously on the calling thread after each library
/// open attempt and library close. The high-level runtime also invokes it
/// after each device open attempt, SCAL initialization, destruction and
/// descriptor close, including errors and repeated sessions. Direct calls
/// through raw function pointers in [`super::Api`] remain the caller's
/// responsibility.
///
/// Register once per linked SDK instance. Registration does not invoke the
/// hook. A second registration fails and leaves the original hook in place.
/// With no registration the SDK makes no change to the vendor's policy.
/// The SDK itself never calls `signal` or `sigaction`.
///
/// The function runs in ordinary code, never as a signal handler. It must
/// be thread-safe, quick, infallible and independent of SCAL. Restore only
/// dispositions your application owns. Preserve any pending stop request.
/// Do not call the SDK, close a session or acquire locks held across loader
/// operations. If an unwind is caught, later loads fail closed. A build
/// with `panic = "abort"` terminates the process on any hook panic. See
/// [`signal_restore_status`] for destructor-only errors.
///
/// This is a post-call hook. It cannot prevent delivery to a vendor handler
/// *inside* an operation. Coordinate startup and shutdown with your worker
/// threads and signal delivery policy. Drain and close in ordinary code.
///
/// ```no_run
/// use g2cf_exec::scal::{install_signal_restore_hook, signal_restore_status};
/// fn startup(reapply: fn()) -> Result<(), &'static str> {
///     // The application supplies its existing setup routine.
///     reapply();
///     install_signal_restore_hook(reapply)?;
///     // Run preflight and start the service after registration.
///     signal_restore_status()
/// }
/// ```
pub fn install_signal_restore_hook(hook: fn()) -> Result<(), &'static str> {
    RESTORE
        .set(hook)
        .map_err(|_| "SCAL signal restore hook already installed")
}

/// Report any panic caught in the registered hook, including during drop.
///
/// A failure is permanent for this SDK instance. This reports callback
/// health only. Only the application knows whether its OS calls succeeded.
pub fn signal_restore_status() -> Result<(), &'static str> {
    if FAILED.load(Ordering::Acquire) {
        Err(FAILED_HOOK)
    } else {
        Ok(())
    }
}

pub(super) fn before_load() -> Result<(), &'static str> {
    if RESTORE.get().is_some() && IN_HOOK.get() {
        return Err(REENTRY);
    }
    signal_restore_status()
}

pub(crate) fn restore() -> Result<(), &'static str> {
    let Some(hook) = RESTORE.get() else {
        return Ok(());
    };
    signal_restore_status()?;
    if IN_HOOK.replace(true) {
        return Err(REENTRY);
    }
    if let Err(payload) = std::panic::catch_unwind(hook) {
        // A user panic payload can itself panic on drop. Never let it
        // interrupt a partially completed device close or dlclose.
        FAILED.store(true, Ordering::Release);
        std::mem::forget(payload);
    }
    IN_HOOK.set(false);
    signal_restore_status()
}
