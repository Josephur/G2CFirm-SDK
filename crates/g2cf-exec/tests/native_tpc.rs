// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exercise the installed command boundary without an SDK or a device.
use std::{env, fs, process::Command};

#[test]
fn native_cli_emits_exactly_the_manifest_and_refuses_overwrite() {
    let dir = env::temp_dir().join(format!("g2cf-native-test-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let run = |mode: &str, op: &str, width: &str, name: &str| {
        Command::new(env!("CARGO_BIN_EXE_g2cf-tpc"))
            .env_clear()
            .current_dir(&dir)
            .args([mode, op, width, name])
            .output()
            .unwrap()
    };
    for line in include_str!("../src/tpc/native/manifest.sha384").lines() {
        let (_, name) = line.split_once("  ").unwrap();
        let (op, width) = name.strip_suffix(".bin").unwrap().rsplit_once('-').unwrap();
        for mode in ["emit", "check"] {
            let output = run(mode, op, width, name);
            assert!(output.status.success(), "{output:?}");
            let stdout = String::from_utf8(output.stdout).unwrap();
            assert_eq!(stdout.lines().last(), Some(line));
        }
        let path = dir.join(name);
        let original = fs::read(&path).unwrap();
        assert!(!run("emit", "copy", "1", name).status.success());
        assert_eq!(fs::read(&path).unwrap(), original);
        fs::write(&path, &original[..original.len() - 1]).unwrap();
        assert!(!run("check", op, width, name).status.success());
        fs::remove_file(&path).unwrap();
    }
    for (op, width) in [("copy", "3"), ("add", "0"), ("unknown", "8")] {
        assert!(!run("emit", op, width, "bad.bin").status.success());
    }
    fs::remove_dir(dir).unwrap();
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn native_descriptor_check_needs_no_runtime_environment() {
    let output = Command::new(env!("CARGO_BIN_EXE_g2cf-direct"))
        .env_clear()
        .arg("--native-check")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert_eq!(stdout.matches("live=false").count(), 16);
    assert!(stdout.ends_with("PASS --native-check\n"));
}
