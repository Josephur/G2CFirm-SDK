// SPDX-License-Identifier: MIT OR Apache-2.0
//! What this crate needs of the host beyond portable code, in one place:
//! the C library's `errno` and environment, child processes, the SFENCE
//! instruction and entry from a signal.
//!
//! `errno` is always read from the C library. By default the rest comes from
//! `std` and `core::arch`. With the native driver's `host-adapter` setting it comes from the
//! C library and from `adapter/g2cf_exec_host.c`, which the final link must
//! then contain. That is for a compiler whose standard library does not sit
//! on the C library: it may keep its own copy of the environment, start no
//! processes, have no `core::arch`, and forbid entry from a signal. Either
//! way the same instruction runs, the same programs are started, and the
//! same dispositions are installed.

use std::ffi::{OsStr, OsString};
use std::io;

#[cfg(feature = "host-adapter")]
unsafe extern "C" {
    fn getenv(name: *const std::ffi::c_char) -> *const std::ffi::c_char;
    fn g2cf_exec_host_spawn(
        argv: *const *const std::ffi::c_char,
        envp: *const *const std::ffi::c_char,
        capture: std::ffi::c_int,
        out_fd: *mut std::ffi::c_int,
    ) -> std::ffi::c_int;
    fn g2cf_exec_host_wait(child: std::ffi::c_int) -> std::ffi::c_int;
    #[cfg(target_arch = "x86_64")]
    safe fn g2cf_exec_host_sfence();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    safe fn g2cf_exec_host_install_stop_handlers();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    safe fn g2cf_exec_host_stop_requested() -> std::ffi::c_int;
}

/// The calling thread's C `errno` as an error, for use right after a failed
/// call into the C library. `std::io::Error::last_os_error` reports what the
/// standard library noted last, which is `errno` only where that library
/// itself sits on the C library.
#[cfg(target_os = "linux")]
pub(crate) fn last_os_error() -> io::Error {
    unsafe extern "C" {
        fn __errno_location() -> *mut std::ffi::c_int;
    }
    // SAFETY: Linux libc gives each thread readable errno storage.
    io::Error::from_raw_os_error(unsafe { *__errno_location() })
}

/// A variable of the environment as the C libraries in this process read
/// it. Use it for a variable that a loaded library acts on, so that a check
/// here and that library see one value.
#[cfg(not(feature = "host-adapter"))]
pub(crate) fn library_env(name: &str) -> Option<OsString> {
    std::env::var_os(name)
}

/// A variable of the environment as the C libraries in this process read
/// it. Use it for a variable that a loaded library acts on, so that a check
/// here and that library see one value.
#[cfg(feature = "host-adapter")]
pub(crate) fn library_env(name: &str) -> Option<OsString> {
    use std::os::unix::ffi::OsStringExt;
    let name = std::ffi::CString::new(name).ok()?;
    // SAFETY: a terminated name. As for the libraries' own reads, nothing
    // may change the C environment during the call. The value is copied at
    // once.
    let bytes = unsafe {
        let value = getenv(name.as_ptr());
        if value.is_null() {
            return None;
        }
        std::ffi::CStr::from_ptr(value).to_bytes().to_vec()
    };
    Some(OsString::from_vec(bytes))
}

/// How a program ended and what it wrote to its standard output.
pub(crate) struct Finished {
    /// It exited with status 0.
    pub(crate) success: bool,
    pub(crate) stdout: Vec<u8>,
}

/// Run a program from `PATH` to its end as `std::process::Command::output`
/// does: no input, standard output kept, standard error dropped.
#[cfg(not(feature = "host-adapter"))]
pub(crate) fn output(program: &str, args: &[&OsStr]) -> io::Result<Finished> {
    let out = std::process::Command::new(program).args(args).output()?;
    Ok(Finished {
        success: out.status.success(),
        stdout: out.stdout,
    })
}

/// Run a program from `PATH` to its end with this process's own streams, as
/// `std::process::Command::status` does. `true` if it exited with status 0.
#[cfg(not(feature = "host-adapter"))]
pub(crate) fn status(program: &str) -> io::Result<bool> {
    Ok(std::process::Command::new(program).status()?.success())
}

#[cfg(feature = "host-adapter")]
fn start(
    program: &OsStr,
    args: &[&OsStr],
    environment: Option<&[std::ffi::CString]>,
    capture: bool,
) -> io::Result<(std::ffi::c_int, std::ffi::c_int)> {
    use std::os::unix::ffi::OsStrExt;
    let mut words = Vec::with_capacity(args.len() + 1);
    for word in std::iter::once(program.as_bytes()).chain(args.iter().map(|a| a.as_bytes())) {
        words.push(std::ffi::CString::new(word).map_err(|_| io::ErrorKind::InvalidInput)?);
    }
    let mut argv: Vec<_> = words.iter().map(|w| w.as_ptr()).collect();
    argv.push(std::ptr::null());
    let envp = environment.map(|vars| {
        let mut pointers: Vec<_> = vars.iter().map(|s| s.as_ptr()).collect();
        pointers.push(std::ptr::null());
        pointers
    });
    let env = envp.as_ref().map_or(std::ptr::null(), |v| v.as_ptr());
    let mut fd = -1;
    // SAFETY: a terminated argument vector, a null or terminated environment
    // vector and one writable integer. All strings outlive the call.
    let child = unsafe { g2cf_exec_host_spawn(argv.as_ptr(), env, capture.into(), &mut fd) };
    if child < 0 {
        return Err(last_os_error());
    }
    Ok((child, fd))
}

#[cfg(feature = "host-adapter")]
fn finish(child: std::ffi::c_int) -> io::Result<bool> {
    // SAFETY: the id of a child that `start` made and nothing has reaped.
    match unsafe { g2cf_exec_host_wait(child) } {
        ended if ended < 0 => Err(last_os_error()),
        ended => Ok(ended == 1),
    }
}

/// Run a program from `PATH` to its end as `std::process::Command::output`
/// does: no input, standard output kept, standard error dropped.
#[cfg(feature = "host-adapter")]
pub(crate) fn output(program: &str, args: &[&OsStr]) -> io::Result<Finished> {
    use std::io::Read;
    use std::os::fd::FromRawFd;
    let (child, fd) = start(OsStr::new(program), args, None, true)?;
    let mut stdout = Vec::new();
    // SAFETY: the adapter hands over the only descriptor of the pipe's read
    // end. Close it before the wait, so that the child can't block on it.
    let read = unsafe { std::fs::File::from_raw_fd(fd) }.read_to_end(&mut stdout);
    let success = finish(child)?;
    read?;
    Ok(Finished { success, stdout })
}

/// Run a program from `PATH` to its end with this process's own streams, as
/// `std::process::Command::status` does. `true` if it exited with status 0.
#[cfg(feature = "host-adapter")]
pub(crate) fn status(program: &str) -> io::Result<bool> {
    finish(start(OsStr::new(program), &[], None, false)?.0)
}

/// Run a fresh deployment command with inherited streams, working directory
/// and environment plus the verified per-child edits. Only the deployment
/// constructs the command. There is no user-supplied stdio or env_clear.
#[cfg(all(unix, not(feature = "host-adapter")))]
pub(crate) fn run_configured(child: &mut std::process::Command) -> io::Result<bool> {
    Ok(child.status()?.success())
}

#[cfg(feature = "host-adapter")]
pub(crate) fn run_configured(child: &mut std::process::Command) -> io::Result<bool> {
    use std::collections::BTreeMap;
    use std::ffi::CString;
    use std::os::unix::ffi::OsStringExt;

    let mut vars: BTreeMap<_, _> = std::env::vars_os().collect();
    for (name, value) in child.get_envs() {
        match value {
            Some(v) => {
                vars.insert(name.to_owned(), v.to_owned());
            }
            None => {
                vars.remove(name);
            }
        }
    }
    let mut environment = Vec::with_capacity(vars.len());
    for (mut key, value) in vars {
        key.push("=");
        key.push(value);
        environment.push(CString::new(key.into_vec()).map_err(|_| io::ErrorKind::InvalidInput)?);
    }
    let args: Vec<_> = child.get_args().collect();
    finish(start(child.get_program(), &args, Some(&environment), false)?.0)
}

/// Order every earlier store of this thread, non-temporal ones included,
/// before any later one. Callers add their own `fence(SeqCst)`.
#[cfg(all(target_arch = "x86_64", not(feature = "host-adapter")))]
#[inline(always)]
pub(crate) fn sfence() {
    // SAFETY: SSE is part of the x86-64 baseline.
    unsafe { core::arch::x86_64::_mm_sfence() }
}

/// Order every earlier store of this thread, non-temporal ones included,
/// before any later one. Callers add their own `fence(SeqCst)`.
#[cfg(all(target_arch = "x86_64", feature = "host-adapter"))]
#[inline(always)]
pub(crate) fn sfence() {
    g2cf_exec_host_sfence()
}

/// The process-wide SIGINT/SIGTERM stop request of the card tools.
#[cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    not(feature = "host-adapter")
))]
pub(crate) mod stop {
    use std::ffi::c_int;
    use std::ptr;
    use std::sync::atomic::{AtomicBool, Ordering};

    static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

    extern "C" fn handle_stop_signal(_sig: c_int) {
        STOP_REQUESTED.store(true, Ordering::SeqCst);
    }

    /// Install the handlers. Idempotent, and never clears a pending request.
    pub(crate) fn install() {
        const SIGINT: c_int = 2;
        const SIGTERM: c_int = 15;
        #[repr(C)]
        struct SigAction {
            sa_handler: usize,
            sa_flags: usize,
            sa_restorer: usize,
            sa_mask: [u64; 16],
        }
        unsafe extern "C" {
            fn sigaction(signum: c_int, act: *const SigAction, oldact: *mut SigAction) -> c_int;
        }
        let act = SigAction {
            sa_handler: handle_stop_signal as *const () as usize,
            sa_flags: 0,
            sa_restorer: 0,
            sa_mask: [0; 16],
        };
        // SAFETY: valid POSIX sigaction installing an async-signal-safe AtomicBool store.
        unsafe {
            let _ = sigaction(SIGINT, &act, ptr::null_mut());
            let _ = sigaction(SIGTERM, &act, ptr::null_mut());
        }
    }

    pub(crate) fn requested() -> bool {
        STOP_REQUESTED.load(Ordering::SeqCst)
    }
}

/// The process-wide SIGINT/SIGTERM stop request of the card tools.
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "host-adapter"))]
pub(crate) mod stop {
    /// Install the handlers. Idempotent, and never clears a pending request.
    pub(crate) fn install() {
        super::g2cf_exec_host_install_stop_handlers()
    }

    pub(crate) fn requested() -> bool {
        super::g2cf_exec_host_stop_requested() != 0
    }
}
