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
}

#[cfg_attr(test, test)]
fn host_contract() {
    // SAFETY: -1 is never an open descriptor. Check errno immediately.
    assert_eq!(unsafe { close(-1) }, -1);
    assert_eq!(host::last_os_error().raw_os_error(), Some(9));
    host::sfence();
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
