// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exercise the private host boundary in a separate process, with no device.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

#[path = "../src/host.rs"]
mod host;

use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;

// SAFETY: only Linux C library functions, with the platform's int ABI.
unsafe extern "C" {
    fn close(fd: i32) -> i32;
    fn raise(signal: i32) -> i32;
    fn sigemptyset(set: *mut SigSet) -> i32;
    fn sigaddset(set: *mut SigSet, signal: i32) -> i32;
    fn pthread_sigmask(how: i32, set: *const SigSet, old: *mut SigSet) -> i32;
}

// Linux x86-64 glibc sigset_t. The C functions own its bit layout.
type SigSet = [u64; 16];

fn blocked(status: &str) -> &str {
    status
        .lines()
        .find(|line| line.starts_with("SigBlk:"))
        .unwrap()
}

fn inherited_mask() {
    const SIG_BLOCK: i32 = 0;
    const SIG_SETMASK: i32 = 2;
    const SIGUSR1: i32 = 10;
    let mut saved = [0; 16];
    let mut mask = [0; 16];
    // SAFETY: these are distinct, aligned sigset_t buffers. Change only
    // the calling thread and restore it before checking the child result.
    unsafe {
        assert_eq!(sigemptyset(&mut mask), 0);
        assert_eq!(sigaddset(&mut mask, SIGUSR1), 0);
        assert_eq!(pthread_sigmask(SIG_BLOCK, &mask, &mut saved), 0);
    }
    let parent = std::fs::read_to_string("/proc/thread-self/status").unwrap();
    let captured = host::output("cat", &[OsStr::new("/proc/thread-self/status")]);
    let mut configured = std::process::Command::new("grep");
    configured.args(["-Fqx", blocked(&parent), "/proc/thread-self/status"]);
    let inherited = host::run_configured(&mut configured);
    let after = std::fs::read_to_string("/proc/thread-self/status").unwrap();
    // SAFETY: saved holds the original signal mask from this same thread.
    unsafe {
        assert_eq!(
            pthread_sigmask(SIG_SETMASK, &saved, std::ptr::null_mut()),
            0
        );
    }
    let captured = captured.unwrap();
    assert!(captured.success);
    assert_eq!(blocked(&parent), blocked(&after));
    assert_eq!(
        blocked(&parent),
        blocked(std::str::from_utf8(&captured.stdout).unwrap())
    );
    assert!(inherited.unwrap());
}

#[cfg_attr(test, test)]
fn host_contract() {
    // SAFETY: -1 is never an open descriptor. Check errno immediately.
    assert_eq!(unsafe { close(-1) }, -1);
    assert_eq!(host::last_os_error().raw_os_error(), Some(9));
    host::sfence();
    inherited_mask();
    let path = host::library_env("PATH").expect("PATH for child tools");
    assert!(!path.is_empty());
    let arg = OsStr::from_bytes(b"with space \xff");
    let result = host::output("printf", &[OsStr::new("%s"), arg]).unwrap();
    assert!(result.success);
    assert_eq!(result.stdout, arg.as_bytes());
    let script = OsStr::new("printf ok; printf skipped >&2; exit 7");
    let failed = host::output("sh", &[OsStr::new("-c"), script]).unwrap();
    assert!(!failed.success);
    assert_eq!(failed.stdout, b"ok");
    // Fill more than the pipe buffer. The parent must drain before it waits.
    let script = OsStr::new("head -c 262144 /dev/zero");
    let big = host::output("sh", &[OsStr::new("-c"), script]).unwrap();
    assert!(big.success);
    assert_eq!(big.stdout, vec![0; 262144]);
    assert!(host::status("true").unwrap());
    assert!(!host::status("false").unwrap());
    assert!(host::status("/dev/null/not-a-command").is_err());
    assert!(host::output("printf", &[OsStr::new("a\0b")]).is_err());

    let original_home = std::env::var_os("HOME");
    let mut configured = std::process::Command::new("/bin/sh");
    configured.env_remove("HOME").env("SDK_VALUE", arg);
    configured.args([
        "-c",
        r#"test "$SDK_VALUE" = "$1" && test -z "${HOME+x}""#,
        "check",
    ]);
    configured.arg(arg);
    assert!(host::run_configured(&mut configured).unwrap());
    assert_eq!(std::env::var_os("HOME"), original_home);

    host::stop::install();
    assert!(!host::stop::requested());
    for signal in [2, 15] {
        // SAFETY: SIGINT and SIGTERM go to this test process alone.
        assert_eq!(unsafe { raise(signal) }, 0);
        assert!(host::stop::requested());
        host::stop::install();
        assert!(host::stop::requested());
    }
}

#[cfg(not(test))]
fn main() {
    host_contract();
    println!("offline host adapter checks passed");
}
