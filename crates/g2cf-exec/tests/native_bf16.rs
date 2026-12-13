// SPDX-License-Identifier: MIT OR Apache-2.0
//! Installed command boundary with no SDK, lease, table or device.
use std::{env, fs, process::Command};

#[test]
fn native_bf16_cli_emits_only_the_reviewed_manifest() {
    let dir = env::temp_dir().join(format!("g2cf-bf16-test-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_g2cf-bf16"))
            .env_clear()
            .current_dir(&dir)
            .args(args)
            .output()
            .unwrap()
    };
    for line in include_str!("../src/tpc/native/bf16/manifest.sha384").lines() {
        let (_, name) = line.split_once("  ").unwrap();
        let (base, n) = name.strip_suffix(".bin").unwrap().rsplit_once('-').unwrap();
        let (op, k) = base.rsplit_once('-').unwrap();
        for action in ["emit", "check"] {
            let result = run(&[action, op, k, n, name]);
            assert!(result.status.success(), "{result:?}");
            assert_eq!(
                String::from_utf8(result.stdout).unwrap().lines().last(),
                Some(line)
            );
        }
        let path = dir.join(name);
        let bytes = fs::read(&path).unwrap();
        assert!(!run(&["emit", "silu", "128", "1", name]).status.success());
        assert_eq!(fs::read(&path).unwrap(), bytes);
        fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(!run(&["check", op, k, n, name]).status.success());
        fs::remove_file(path).unwrap();
    }
    for args in [
        ["emit", "silu", "512", "4", "bad.bin"],
        ["emit", "sum", "256", "3", "bad.bin"],
        ["emit", "rmsnorm", "0", "1", "bad.bin"],
        ["emit", "unknown", "128", "1", "bad.bin"],
    ] {
        assert!(!run(&args).status.success());
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        assert!(run(&["audit"]).status.success());
        assert!(!run(&["audit", "."]).status.success());
        assert!(
            !run(&["bench", "missing", ".", "--unknown"])
                .status
                .success()
        );
    }
    fs::remove_dir(dir).unwrap();
}
