// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline Linux x86-64 child-process regression suite for the opt-in SCAL
//! signal-restoration hook (`runtime::install_signal_restore_hook` /
//! `scal::install_signal_restore_hook`).
//!
//! Each test spawns an isolated child copy of this test binary with
//! a clean environment (`env_clear`) and a private `LD_LIBRARY_PATH` containing
//! freshly compiled benign C11 fixtures. No hardware, container, host service,
//! or vendor library is accessed; no signal is ever sent to any non-app handler
//! or external process; all temporary directories are removed on drop.

use super::{Device, Images, OPEN_ATTEMPTS, OPEN_PAUSE_SECS, set_errno};
use crate::{runtime, scal};

mod fixtures;
mod probe;

use fixtures::{FixtureDir, FixtureKind};
use probe::Probe;
use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

const CHILD_ENV: &str = "G2CF_SIGNAL_TEST_CHILD";
const FULL_SRAM_JSON: &[u8] = include_bytes!("../../full-sram.json");
const STOCK_SRAM_JSON: &[u8] = include_bytes!("../../stock-sram.json");

fn is_child() -> bool {
    let Some(name) = std::env::var_os(CHILD_ENV) else {
        return false;
    };
    assert_eq!(std::thread::current().name(), name.to_str());
    true
}

fn minimal_path() -> String {
    std::env::var("PATH").unwrap_or_else(|_| "/usr/bin:/bin".to_owned())
}

fn run_isolated_child(test_name: &str, fixture: &FixtureDir, extra_env: &[(&str, &str)]) {
    let exe = std::env::current_exe().expect("locate current test executable");
    let test = format!("runtime::signal_restore::{test_name}");
    let mut cmd = Command::new(exe);
    cmd.env_clear()
        .env(CHILD_ENV, &test)
        .env("PATH", minimal_path())
        .env("LD_LIBRARY_PATH", fixture.lib_dir())
        .env("G2CF_SIGNAL_PROBE_SO", fixture.probe_so())
        .env("G2CF_TEST_TRACE_FILE", fixture.trace_file())
        .args(["--exact", &test, "--nocapture"]);
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    let output = cmd.output().expect("spawn isolated child test");
    assert!(
        output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "isolated child `{test_name}` failed ({}):\n--- stdout ---\n{}\n--- stderr ---\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn read_trace() -> Vec<String> {
    let path = std::env::var_os("G2CF_TEST_TRACE_FILE").expect("trace file env");
    match fs::read_to_string(path) {
        Ok(text) => text.lines().map(ToOwned::to_owned).collect(),
        Err(_) => Vec::new(),
    }
}

static HOOK_CALLS: AtomicU32 = AtomicU32::new(0);
static ALT_HOOK_CALLS: AtomicU32 = AtomicU32::new(0);
static PANIC_ON_CALL: AtomicU32 = AtomicU32::new(0);
static PANIC_DOUBLE_DROP: AtomicU32 = AtomicU32::new(0);
static REENTRY_RESULT: OnceLock<Mutex<Option<(String, String)>>> = OnceLock::new();

fn standard_restore_hook() {
    HOOK_CALLS.fetch_add(1, Ordering::SeqCst);
    Probe::global().restore_service_signals();
}

fn alternate_restore_hook() {
    ALT_HOOK_CALLS.fetch_add(1, Ordering::SeqCst);
    Probe::global().restore_service_signals();
}

fn reentry_restore_hook() {
    let call = HOOK_CALLS.fetch_add(1, Ordering::SeqCst) + 1;
    Probe::global().restore_service_signals();
    if call == 1 {
        let api_err = scal::Api::load()
            .err()
            .unwrap_or_else(|| "UNEXPECTED_OK".to_owned());
        let preflight_err = runtime::preflight()
            .err()
            .map(|e| e.to_string())
            .unwrap_or_else(|| "UNEXPECTED_OK".to_owned());
        let slot = REENTRY_RESULT.get_or_init(|| Mutex::new(None));
        *slot.lock().unwrap() = Some((api_err, preflight_err));
    }
}

struct PanicOnDropPayload;

impl Drop for PanicOnDropPayload {
    fn drop(&mut self) {
        panic!("double panic during panic-payload drop");
    }
}

fn panicking_restore_hook() {
    let call = HOOK_CALLS.fetch_add(1, Ordering::SeqCst) + 1;
    let trigger = PANIC_ON_CALL.load(Ordering::SeqCst);
    if call == trigger {
        if PANIC_DOUBLE_DROP.load(Ordering::SeqCst) != 0 {
            std::panic::panic_any(PanicOnDropPayload);
        }
        panic!("simulated signal restore hook panic on call {call}");
    }
    Probe::global().restore_service_signals();
}

#[test]
fn default_no_hook_leaves_vendor_clobber_and_unrelated_intact() {
    if !is_child() {
        let fixture = FixtureDir::build("no_hook", FixtureKind::Full);
        run_isolated_child(
            "default_no_hook_leaves_vendor_clobber_and_unrelated_intact",
            &fixture,
            &[("G2CF_TEST_LOGGER_ALTSTACK", "1")],
        );
        return;
    }

    let probe = Probe::global();
    probe.install_full_app_policy();
    probe.assert_full_app_policy_intact("startup");
    assert!(runtime::signal_restore_status().is_ok());
    assert!(scal::signal_restore_status().is_ok());

    let api = scal::Api::load().expect("load full fixture without hook");
    // Without a registered hook, the SDK must not touch the vendor's dispositions.
    // Never send a signal while the simulated logger handler is active.
    probe.assert_clobbered_by_fake_logger("after Api::load without hook");
    let snap = probe.snapshot(probe.sigterm());
    assert_eq!(snap.has_altstack, 1);
    assert_eq!(snap.altstack_size, 131_072);

    drop(api);
    assert!(runtime::signal_restore_status().is_ok());
    probe.assert_unrelated_intact("after drop without hook");
}

#[test]
fn registration_via_runtime_rejects_duplicates_and_skips_callback() {
    if !is_child() {
        let fixture = FixtureDir::build("reg_runtime", FixtureKind::Full);
        run_isolated_child(
            "registration_via_runtime_rejects_duplicates_and_skips_callback",
            &fixture,
            &[],
        );
        return;
    }

    let probe = Probe::global();
    probe.install_full_app_policy();
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 0);

    runtime::install_signal_restore_hook(standard_restore_hook)
        .expect("first registration via runtime::install_signal_restore_hook");
    assert_eq!(
        HOOK_CALLS.load(Ordering::SeqCst),
        0,
        "registration must not invoke the callback"
    );

    let err_runtime = runtime::install_signal_restore_hook(alternate_restore_hook)
        .expect_err("second registration via runtime must be rejected");
    assert!(!err_runtime.is_empty());

    let err_scal = scal::install_signal_restore_hook(standard_restore_hook)
        .expect_err("second registration via scal re-export must be rejected");
    assert!(!err_scal.is_empty());

    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(ALT_HOOK_CALLS.load(Ordering::SeqCst), 0);

    let api = scal::Api::load().expect("load after first registration");
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 2);
    assert_eq!(ALT_HOOK_CALLS.load(Ordering::SeqCst), 0);
    probe.assert_full_app_policy_intact("after load with original hook");
    probe.verify_live_delivery(1, "after load with original hook");

    drop(api);
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 4);
    assert_eq!(ALT_HOOK_CALLS.load(Ordering::SeqCst), 0);
}

#[test]
fn registration_via_scal_reexport_rejects_runtime_duplicate() {
    if !is_child() {
        let fixture = FixtureDir::build("reg_scal", FixtureKind::Full);
        run_isolated_child(
            "registration_via_scal_reexport_rejects_runtime_duplicate",
            &fixture,
            &[],
        );
        return;
    }

    let probe = Probe::global();
    probe.install_full_app_policy();

    scal::install_signal_restore_hook(standard_restore_hook)
        .expect("first registration via scal::install_signal_restore_hook");
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 0);

    let err = runtime::install_signal_restore_hook(alternate_restore_hook)
        .expect_err("runtime registration after scal registration must fail");
    assert!(!err.is_empty());
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 0);

    let api = scal::Api::load().expect("load after scal registration");
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 2);
    assert_eq!(ALT_HOOK_CALLS.load(Ordering::SeqCst), 0);
    probe.assert_full_app_policy_intact("after scal-registered load");
    drop(api);
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 4);
}

#[test]
fn api_load_and_drop_restores_flags_masks_sigpipe_and_delivers() {
    if !is_child() {
        let fixture = FixtureDir::build("full_lifecycle", FixtureKind::Full);
        run_isolated_child(
            "api_load_and_drop_restores_flags_masks_sigpipe_and_delivers",
            &fixture,
            &[
                ("G2CF_TEST_CLOBBER_ON_THUNK_INIT", "1"),
                ("G2CF_TEST_CLOBBER_ON_FINI", "1"),
                ("G2CF_TEST_LOGGER_ALTSTACK", "1"),
            ],
        );
        return;
    }

    let probe = Probe::global();
    probe.install_full_app_policy();
    probe.assert_full_app_policy_intact("before registration");
    runtime::install_signal_restore_hook(standard_restore_hook).expect("register restore hook");

    let api = scal::Api::load().expect("Api::load");
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 2);
    probe.assert_full_app_policy_intact("after Api::load");
    assert_eq!(probe.snapshot(probe.sigterm()).altstack_size, 131_072);
    probe.verify_live_delivery(1, "while Api is live");

    drop(api);
    // Both libscal.so and libhl-thunk.so destructors clobber signals on dlclose;
    // Library::drop must restore after each dlclose.
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 4);
    probe.assert_full_app_policy_intact("after drop(api) with fini clobber");
    probe.verify_live_delivery(2, "after drop(api)");
    assert!(runtime::signal_restore_status().is_ok());

    let trace = read_trace();
    assert!(trace.iter().any(|e| e == "thunk:ctor"), "{trace:?}");
    assert!(trace.iter().any(|e| e == "logger:ctor"), "{trace:?}");
    assert!(trace.iter().any(|e| e == "scal:dtor"), "{trace:?}");
    assert!(trace.iter().any(|e| e == "thunk:dtor"), "{trace:?}");
}

fn exercise_repeated_and_overlapping_opens() {
    let probe = Probe::global();
    probe.install_full_app_policy();
    runtime::install_signal_restore_hook(standard_restore_hook).expect("register restore hook");

    let api1 = scal::Api::load().expect("first Api::load");
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 2);
    probe.assert_full_app_policy_intact("after first load");

    let api2 = scal::Api::load().expect("overlapping second Api::load");
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 4);
    probe.assert_full_app_policy_intact("after overlapping load");
    probe.verify_live_delivery(1, "with two overlapping Api instances");

    drop(api2);
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 6);
    probe.assert_full_app_policy_intact("after dropping second handle");

    drop(api1);
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 8);
    probe.assert_full_app_policy_intact("after final close");
    probe.verify_live_delivery(2, "after final close");

    let api3 = scal::Api::load().expect("reopen Api::load");
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 10);
    probe.assert_full_app_policy_intact("after reopen");
    probe.verify_live_delivery(3, "after reopen");

    drop(api3);
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 12);
    probe.assert_full_app_policy_intact("after reopen close");
    probe.verify_live_delivery(4, "after reopen close");
    assert!(runtime::signal_restore_status().is_ok());
}

#[test]
fn repeated_and_overlapping_opens_normal_unload() {
    if !is_child() {
        let fixture = FixtureDir::build("repeat_unload", FixtureKind::Full);
        run_isolated_child(
            "repeated_and_overlapping_opens_normal_unload",
            &fixture,
            &[
                ("G2CF_TEST_CLOBBER_ON_THUNK_INIT", "1"),
                ("G2CF_TEST_CLOBBER_ON_FINI", "1"),
            ],
        );
        return;
    }

    exercise_repeated_and_overlapping_opens();
    let trace = read_trace();
    assert_eq!(
        trace.iter().filter(|e| *e == "logger:ctor").count(),
        2,
        "unloadable logger should run ctor on both first open and reopen: {trace:?}"
    );
    assert_eq!(
        trace.iter().filter(|e| *e == "logger:dtor").count(),
        2,
        "unloadable logger should run dtor on both final closes: {trace:?}"
    );
}

#[test]
fn repeated_and_overlapping_opens_nodelete_logger() {
    if !is_child() {
        let fixture = FixtureDir::build("repeat_nodelete", FixtureKind::FullNodeleteLogger);
        run_isolated_child(
            "repeated_and_overlapping_opens_nodelete_logger",
            &fixture,
            &[
                ("G2CF_TEST_CLOBBER_ON_FINI", "1"),
                ("G2CF_TEST_LOGGER_ALTSTACK", "1"),
            ],
        );
        return;
    }

    exercise_repeated_and_overlapping_opens();
    let trace = read_trace();
    assert_eq!(
        trace.iter().filter(|e| *e == "logger:ctor").count(),
        1,
        "nodelete logger should initialize once and stay resident: {trace:?}"
    );
}

#[test]
fn partial_failure_missing_scal_after_thunk_clobber() {
    if !is_child() {
        let fixture = FixtureDir::build("broken_scal", FixtureKind::BrokenScalDlopen);
        run_isolated_child(
            "partial_failure_missing_scal_after_thunk_clobber",
            &fixture,
            &[
                ("G2CF_TEST_CLOBBER_ON_THUNK_INIT", "1"),
                ("G2CF_TEST_CLOBBER_ON_FINI", "1"),
            ],
        );
        return;
    }

    let probe = Probe::global();
    probe.install_full_app_policy();
    runtime::install_signal_restore_hook(standard_restore_hook).expect("register restore hook");

    let err = scal::Api::load().err().expect("libscal.so load must fail");
    assert!(
        err.contains("libscal.so") && err.contains("libg2cf_missing_dep_86.so"),
        "unexpected error: {err}"
    );
    // open(thunk) + failed open(scal) + drop(thunk) = 3 restore hook calls.
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 3);
    probe.assert_full_app_policy_intact("after failed libscal.so dlopen");
    probe.verify_live_delivery(1, "after failed libscal.so dlopen");
    assert!(runtime::signal_restore_status().is_ok());
}

#[test]
fn partial_failure_missing_scal_symbol_after_logger_clobber() {
    if !is_child() {
        let fixture = FixtureDir::build("missing_sym", FixtureKind::MissingScalSymbol);
        run_isolated_child(
            "partial_failure_missing_scal_symbol_after_logger_clobber",
            &fixture,
            &[("G2CF_TEST_CLOBBER_ON_FINI", "1")],
        );
        return;
    }

    let probe = Probe::global();
    probe.install_full_app_policy();
    runtime::install_signal_restore_hook(standard_restore_hook).expect("register restore hook");

    let err = scal::Api::load()
        .err()
        .expect("Api::resolve must fail when scal_get_sm_info is missing");
    assert!(err.contains("scal_get_sm_info"), "unexpected error: {err}");
    // open(thunk) + open(scal) + drop(scal) + drop(thunk) = 4 restore hook calls.
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 4);
    probe.assert_full_app_policy_intact("after failed Api::resolve");
    probe.verify_live_delivery(1, "after failed Api::resolve");
    assert!(runtime::signal_restore_status().is_ok());

    let maps = fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
    assert!(
        !maps.contains("libscal.so") && !maps.contains("libhl-thunk.so"),
        "failed Api::resolve must release both loaded libraries"
    );
}

#[test]
fn partial_failure_broken_thunk_dlopen() {
    if !is_child() {
        let fixture = FixtureDir::build("broken_thunk", FixtureKind::BrokenThunkDlopen);
        run_isolated_child("partial_failure_broken_thunk_dlopen", &fixture, &[]);
        return;
    }

    let probe = Probe::global();
    probe.install_full_app_policy();
    runtime::install_signal_restore_hook(standard_restore_hook).expect("register restore hook");

    let err = scal::Api::load()
        .err()
        .expect("libhl-thunk.so load must fail");
    assert!(
        err.contains("libhl-thunk.so") && err.contains("libg2cf_missing_dep_86.so"),
        "unexpected error: {err}"
    );
    // Failed Library::open still invokes the hook once.
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 1);
    probe.assert_full_app_policy_intact("after failed libhl-thunk.so dlopen");
    probe.verify_live_delivery(1, "after failed libhl-thunk.so dlopen");
}

#[test]
fn runtime_preflight_failures_before_and_after_dlopen() {
    if !is_child() {
        let fixture = FixtureDir::build("preflight_fail", FixtureKind::Full);
        let full_cfg = fixture.write_file("full-sram.json", FULL_SRAM_JSON);
        let stock_cfg = fixture.write_file("stock-sram.json", STOCK_SRAM_JSON);
        // Sub-case A: preflight fails in validate_environment (no override set) -> 0 hook calls.
        run_isolated_child(
            "runtime_preflight_failures_before_and_after_dlopen",
            &fixture,
            &[("G2CF_PREFLIGHT_MODE", "no_cfg")],
        );
        // Sub-case B: valid full-sram.json -> dlopen clobbers -> sha256 pin rejects fixture -> restored.
        run_isolated_child(
            "runtime_preflight_failures_before_and_after_dlopen",
            &fixture,
            &[
                ("G2CF_PREFLIGHT_MODE", "full_sram_digest"),
                ("SCAL_CFG_OVERRIDE_PATH", full_cfg.to_str().unwrap()),
                ("G2CF_TEST_CLOBBER_ON_FINI", "1"),
            ],
        );
        // Sub-case C: valid stock-sram.json -> stock_sram_preflight rejects fixture -> restored.
        run_isolated_child(
            "runtime_preflight_failures_before_and_after_dlopen",
            &fixture,
            &[
                ("G2CF_PREFLIGHT_MODE", "stock_sram_digest"),
                ("SCAL_CFG_OVERRIDE_PATH", stock_cfg.to_str().unwrap()),
                ("G2CF_TEST_CLOBBER_ON_FINI", "1"),
            ],
        );
        return;
    }

    let mode = std::env::var("G2CF_PREFLIGHT_MODE").expect("preflight mode");
    let probe = Probe::global();
    probe.install_full_app_policy();
    runtime::install_signal_restore_hook(standard_restore_hook).expect("register restore hook");

    match mode.as_str() {
        "no_cfg" => {
            let err = runtime::preflight()
                .expect_err("preflight without SCAL_CFG_OVERRIDE_PATH must fail")
                .to_string();
            assert!(err.contains("SCAL_CFG_OVERRIDE_PATH"), "{err}");
            assert_eq!(
                HOOK_CALLS.load(Ordering::SeqCst),
                0,
                "validate_environment failure occurs before dlopen"
            );
            probe.assert_full_app_policy_intact("after config preflight failure");
            probe.verify_live_delivery(1, "after config preflight failure");
        }
        "full_sram_digest" => {
            let err = runtime::preflight()
                .expect_err("unpinned fixture library must fail runtime digest validation")
                .to_string();
            assert!(err.contains("unverified libscal.so build"), "{err}");
            assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 4);
            probe.assert_full_app_policy_intact("after preflight digest rejection");
            probe.verify_live_delivery(1, "after preflight digest rejection");

            // Repeated failed preflight must also restore signals on every open and drop.
            let err2 = runtime::preflight()
                .expect_err("repeated preflight must still reject unpinned fixture")
                .to_string();
            assert!(err2.contains("unverified libscal.so build"), "{err2}");
            assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 8);
            probe.assert_full_app_policy_intact("after repeated preflight rejection");
            probe.verify_live_delivery(2, "after repeated preflight rejection");

            // dag::queue_trace_preflight validates custom image env before dlopen.
            let err3 = runtime::dag::queue_trace_preflight()
                .expect_err("queue_trace_preflight without HABANA_SCAL_BIN_PATH must fail early")
                .to_string();
            assert!(err3.contains("no private image directory"), "{err3}");
            assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 8);
            probe.assert_full_app_policy_intact("after early queue_trace_preflight failure");
        }
        "stock_sram_digest" => {
            let err = runtime::stock_sram_preflight()
                .expect_err("stock_sram_preflight must reject unpinned fixture")
                .to_string();
            assert!(err.contains("unverified libscal.so build"), "{err}");
            assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 4);
            probe.assert_full_app_policy_intact("after stock_sram_preflight rejection");
            probe.verify_live_delivery(1, "after stock_sram_preflight rejection");

            // Naming both files as builds of the thunk opens no way for SCAL.
            let digests = ["libscal.so", "libhl-thunk.so"].map(fixture_sha256);
            runtime::accept_thunk_builds(&[&digests[0], &digests[1]]).unwrap();
            let err = runtime::stock_sram_preflight()
                .expect_err("libscal.so stays pinned")
                .to_string();
            assert!(
                err.contains("unverified libscal.so build") && err.contains(&digests[0]),
                "{err}"
            );
            assert!(runtime::accept_thunk_builds(&[]).is_err(), "set twice");
        }
        other => panic!("unknown mode {other}"),
    }
}

fn fixture_sha256(name: &str) -> String {
    let dir = std::env::var_os("LD_LIBRARY_PATH").expect("fixture directory");
    let file = std::env::split_paths(&dir)
        .map(|dir| dir.join(name))
        .find(|file| file.is_file())
        .expect("fixture library");
    let out = std::process::Command::new("sha256sum").arg(file).output();
    String::from_utf8(out.unwrap().stdout).unwrap()[..64].to_owned()
}

#[test]
fn caller_accepted_thunk_is_checked_live() {
    if !is_child() {
        let full = FixtureDir::build("thunk_build_full", FixtureKind::Full);
        run_isolated_child(
            "caller_accepted_thunk_is_checked_live",
            &full,
            &[("G2CF_THUNK_CASE", "full")],
        );
        let missing = FixtureDir::build("thunk_build_no_ts", FixtureKind::MissingTimeSyncSymbol);
        run_isolated_child(
            "caller_accepted_thunk_is_checked_live",
            &missing,
            &[("G2CF_THUNK_CASE", "missing_time_sync")],
        );
        return;
    }

    let api = simulated_api();
    let maps = fs::read_to_string("/proc/self/maps").unwrap();
    let scal_sha = fixture_sha256("libscal.so");
    let thunk_sha = fixture_sha256("libhl-thunk.so");
    let listed: [(&str, &[&str]); 2] = [
        ("libscal.so", &[scal_sha.as_str()]),
        (super::THUNK, &[]),
    ];

    match std::env::var("G2CF_THUNK_CASE").unwrap().as_str() {
        "full" => {
            let err = super::check_builds_with(&api, &maps, &listed)
                .expect_err("unaccepted thunk must be refused")
                .to_string();
            assert!(
                err.contains("unverified libhl-thunk.so build")
                    && err.contains(&thunk_sha)
                    && err.contains("not accepted by the caller")
                    && err.contains("\"1.24.2-\"")
                    && err.contains("all functions exported"),
                "{err}"
            );

            runtime::accept_thunk_builds(&[&thunk_sha]).unwrap();
            super::check_builds_with(&api, &maps, &listed)
                .expect("accepted 1.24.2- thunk with all exports must pass");

            // SAFETY: single-threaded isolated test child.
            unsafe { std::env::set_var("G2CF_TEST_THUNK_VERSION", "1.24.3-") };
            let err = super::check_builds_with(&api, &maps, &listed)
                .expect_err("wrong thunk version must be refused")
                .to_string();
            assert!(
                err.contains("accepted by the caller")
                    && err.contains("\"1.24.3-\" (needs \"1.24.2-\")")
                    && err.contains("all functions exported"),
                "{err}"
            );

            // SAFETY: single-threaded isolated test child.
            unsafe { std::env::set_var("G2CF_TEST_THUNK_VERSION", "null") };
            let err = super::check_builds_with(&api, &maps, &listed)
                .expect_err("null thunk version must be refused")
                .to_string();
            assert!(
                err.contains("accepted by the caller")
                    && err.contains("hlthunk_get_version returned null"),
                "{err}"
            );
        }
        "missing_time_sync" => {
            runtime::accept_thunk_builds(&[&thunk_sha]).unwrap();
            let err = super::check_builds_with(&api, &maps, &listed)
                .expect_err("thunk missing hlthunk_get_time_sync_info must be refused")
                .to_string();
            assert!(
                err.contains("accepted by the caller")
                    && err.contains("\"1.24.2-\"")
                    && err.contains("missing function")
                    && err.contains("hlthunk_get_time_sync_info"),
                "{err}"
            );
        }
        other => panic!("unknown thunk case {other}"),
    }
}

#[test]
fn nic_card_load_verified_api_checks_library_builds() {
    if !is_child() {
        let fixture = FixtureDir::build("nic_card_verify", FixtureKind::Full);
        run_isolated_child("nic_card_load_verified_api_checks_library_builds", &fixture, &[]);
        return;
    }

    let err = runtime::collective::nic_card::load_verified_api()
        .map(drop)
        .expect_err("nic_card::load_verified_api must reject unpinned fixture")
        .to_string();
    assert!(err.contains("unverified libscal.so build"), "{err}");
}

#[test]
fn runtime_preflight_rejects_synapse_and_probe_digest_while_restoring() {
    if !is_child() {
        let syn_fixture = FixtureDir::build("preflight_synapse", FixtureKind::WithSynapseMapping);
        let full_cfg = syn_fixture.write_file("full-sram.json", FULL_SRAM_JSON);
        run_isolated_child(
            "runtime_preflight_rejects_synapse_and_probe_digest_while_restoring",
            &syn_fixture,
            &[
                ("G2CF_RUNTIME_CASE", "synapse"),
                ("SCAL_CFG_OVERRIDE_PATH", full_cfg.to_str().unwrap()),
                ("G2CF_TEST_CLOBBER_ON_FINI", "1"),
            ],
        );

        let probe_fixture = FixtureDir::build("probe_digest", FixtureKind::Full);
        let probe_cfg = probe_fixture.write_file("full-sram.json", FULL_SRAM_JSON);
        run_isolated_child(
            "runtime_preflight_rejects_synapse_and_probe_digest_while_restoring",
            &probe_fixture,
            &[
                ("G2CF_RUNTIME_CASE", "probe"),
                ("SCAL_CFG_OVERRIDE_PATH", probe_cfg.to_str().unwrap()),
                ("G2CF_TEST_CLOBBER_ON_FINI", "1"),
            ],
        );
        return;
    }

    let case = std::env::var("G2CF_RUNTIME_CASE").expect("runtime case");
    let probe = Probe::global();
    probe.install_full_app_policy();
    runtime::install_signal_restore_hook(standard_restore_hook).expect("register restore hook");

    match case.as_str() {
        "synapse" => {
            let err = runtime::preflight()
                .expect_err("preflight must reject libSynapse.so mapping")
                .to_string();
            assert!(err.contains("unexpected Synapse mapping"), "{err}");
            assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 4);
            probe.assert_full_app_policy_intact("after Synapse mapping rejection");
            probe.verify_live_delivery(1, "after Synapse mapping rejection");
        }
        "probe" => {
            // runtime::probe() validates environment + calls libraries() (which pins real
            // libscal.so / libhl-thunk.so SHA-256) before Device::open reaches hlthunk_open.
            let err = runtime::probe()
                .expect_err("probe must reject unpinned fixture without spoofing digests")
                .to_string();
            assert!(err.contains("unverified libscal.so build"), "{err}");
            assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 4);
            probe.assert_full_app_policy_intact("after runtime::probe digest rejection");
            probe.verify_live_delivery(1, "after runtime::probe digest rejection");
        }
        other => panic!("unknown case {other}"),
    }
}

#[test]
fn hook_reentry_rejected_without_poisoning_status() {
    if !is_child() {
        let fixture = FixtureDir::build("reentry", FixtureKind::Full);
        let full_cfg = fixture.write_file("full-sram.json", FULL_SRAM_JSON);
        run_isolated_child(
            "hook_reentry_rejected_without_poisoning_status",
            &fixture,
            &[("SCAL_CFG_OVERRIDE_PATH", full_cfg.to_str().unwrap())],
        );
        return;
    }

    let probe = Probe::global();
    probe.install_full_app_policy();
    runtime::install_signal_restore_hook(reentry_restore_hook).expect("register reentry hook");

    let api = scal::Api::load().expect("outer Api::load succeeds");
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 2);
    let recorded = REENTRY_RESULT
        .get()
        .expect("reentry result initialized")
        .lock()
        .unwrap()
        .clone()
        .expect("reentry result populated");
    assert!(
        recorded
            .0
            .contains("recursive SCAL load from signal restore hook"),
        "expected recursive load rejection for Api::load, got: {}",
        recorded.0
    );
    assert!(
        recorded
            .1
            .contains("recursive SCAL load from signal restore hook"),
        "expected recursive load rejection for runtime::preflight, got: {}",
        recorded.1
    );
    assert!(
        runtime::signal_restore_status().is_ok(),
        "re-entry rejection must not permanently poison signal_restore_status"
    );
    probe.assert_full_app_policy_intact("after outer load with rejected re-entry");
    probe.verify_live_delivery(1, "after rejected re-entry");

    drop(api);
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 4);

    // Subsequent loads continue working cleanly.
    let api2 = scal::Api::load().expect("subsequent Api::load after re-entry");
    probe.assert_full_app_policy_intact("after subsequent load");
    drop(api2);
}

#[test]
fn hook_panic_on_open_fails_closed_and_unloads_libraries() {
    if !is_child() {
        let fixture = FixtureDir::build("panic_open", FixtureKind::Full);
        run_isolated_child(
            "hook_panic_on_open_fails_closed_and_unloads_libraries",
            &fixture,
            &[],
        );
        return;
    }

    let probe = Probe::global();
    probe.install_full_app_policy();
    // Panic on call #2 (right after dlopen("libscal.so")).
    PANIC_ON_CALL.store(2, Ordering::SeqCst);
    runtime::install_signal_restore_hook(panicking_restore_hook).expect("register panicking hook");

    let err = scal::Api::load()
        .err()
        .expect("Api::load must fail closed when hook panics");
    assert!(err.contains("panicked"), "unexpected error: {err}");
    assert_eq!(
        HOOK_CALLS.load(Ordering::SeqCst),
        2,
        "Library::drop must not re-invoke hook once panic is latched"
    );
    assert!(runtime::signal_restore_status().is_err());
    assert!(scal::signal_restore_status().is_err());

    // Both libraries must have been released on the error path (no handle leak).
    let maps = fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
    assert!(
        !maps.contains("libscal.so") && !maps.contains("libhl-thunk.so"),
        "panicking hook on open must still release dlopen handles"
    );

    let trace_before = read_trace().len();
    let err2 = scal::Api::load()
        .err()
        .expect("subsequent Api::load must fail closed");
    assert!(err2.contains("panicked"), "unexpected second error: {err2}");
    assert_eq!(
        HOOK_CALLS.load(Ordering::SeqCst),
        2,
        "latched panic must prevent future hook invocations"
    );
    assert_eq!(
        read_trace().len(),
        trace_before,
        "latched panic must fail before calling dlopen again"
    );
}

#[test]
fn hook_panic_on_drop_latches_status_and_survives_drop_panicking_payload() {
    if !is_child() {
        let fixture = FixtureDir::build("panic_drop", FixtureKind::Full);
        run_isolated_child(
            "hook_panic_on_drop_latches_status_and_survives_drop_panicking_payload",
            &fixture,
            &[],
        );
        return;
    }

    let probe = Probe::global();
    probe.install_full_app_policy();
    // Succeed on calls #1 and #2 (open thunk & scal), then panic on call #3 (drop scal)
    // with a payload whose own Drop panics (tests std::mem::forget(payload)).
    PANIC_ON_CALL.store(3, Ordering::SeqCst);
    PANIC_DOUBLE_DROP.store(1, Ordering::SeqCst);
    runtime::install_signal_restore_hook(panicking_restore_hook)
        .expect("register drop-panicking hook");

    let api = scal::Api::load().expect("Api::load succeeds before drop panic");
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 2);
    assert!(runtime::signal_restore_status().is_ok());
    probe.assert_full_app_policy_intact("before drop panic");

    // Drop catches the unwind without aborting on the double-panicking payload
    // and latches signal_restore_status().
    drop(api);
    assert_eq!(
        HOOK_CALLS.load(Ordering::SeqCst),
        3,
        "drop(thunk) must see latched panic and skip invoking hook #4"
    );
    let status_err = runtime::signal_restore_status()
        .expect_err("drop-time panic must latch signal_restore_status");
    assert!(status_err.contains("panicked"), "{status_err}");

    let load_err = scal::Api::load()
        .err()
        .expect("subsequent load after drop panic must fail closed");
    assert!(load_err.contains("panicked"), "{load_err}");
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 3);
}

#[test]
fn pending_stop_preserved_and_multithreaded_load_safety() {
    if !is_child() {
        let fixture = FixtureDir::build("mt_stop", FixtureKind::FullNodeleteLogger);
        run_isolated_child(
            "pending_stop_preserved_and_multithreaded_load_safety",
            &fixture,
            &[("G2CF_TEST_CLOBBER_ON_FINI", "1")],
        );
        return;
    }

    let probe = Probe::global();
    probe.install_full_app_policy();
    runtime::install_signal_restore_hook(standard_restore_hook).expect("register restore hook");

    // Simulate a graceful-shutdown request arriving BEFORE a loader cycle.
    probe.raise_self_if_app_owned(probe.sigterm());
    assert_eq!(probe.delivery().sigterm_count, 1);

    // Concurrently load and drop Api from multiple threads.
    let mut workers = Vec::new();
    for _ in 0..3 {
        workers.push(std::thread::spawn(|| {
            for _ in 0..4 {
                let api = scal::Api::load().expect("concurrent Api::load");
                std::thread::yield_now();
                drop(api);
            }
        }));
    }
    for worker in workers {
        worker.join().expect("worker thread joined cleanly");
    }

    assert!(runtime::signal_restore_status().is_ok());
    // 3 threads * 4 iterations * 4 hook calls = 48.
    assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 48);
    // Restoring dispositions must NOT clear the earlier pending stop count.
    assert_eq!(probe.delivery().sigterm_count, 1);
    probe.assert_full_app_policy_intact("after multithreaded load/drop storm");

    // A second shutdown signal still invokes our SA_SIGINFO handler cleanly.
    probe.raise_self_if_app_owned(probe.sigterm());
    probe.raise_self_if_app_owned(probe.sigint());
    probe.raise_self_if_app_owned(probe.sigusr1());
    probe.verify_closed_pipe_epipe();
    let d = probe.delivery();
    assert_eq!(d.sigterm_count, 2);
    assert_eq!(d.sigint_count, 1);
    assert_eq!(d.sigusr1_count, 1);
}

// Device::open validates the actual runtime and lease before this private
// initialization step. Never invoke a device function in the child unless
// every entry point this test can reach is in its own local fixture.
fn simulated_api() -> scal::Api {
    use std::os::unix::fs::MetadataExt;

    let api = scal::Api::load().unwrap();
    let root = std::path::PathBuf::from(std::env::var_os("G2CF_SIGNAL_PROBE_SO").unwrap());
    let lib = root.parent().unwrap().join("lib");
    assert_eq!(std::env::var_os("LD_LIBRARY_PATH").unwrap(), lib);
    let maps = fs::read_to_string("/proc/self/maps").unwrap();
    for (image, code) in [
        ("libhl-thunk.so", api.hlthunk_open as *const ()),
        (
            "libhl-thunk.so",
            api.hlthunk_get_device_name_from_fd as *const (),
        ),
        ("libhl-thunk.so", api.hlthunk_close as *const ()),
        ("libscal.so", api.scal_init as *const ()),
        ("libscal.so", api.scal_destroy as *const ()),
    ] {
        let path = lib.join(image);
        let ino = path.symlink_metadata().unwrap().ino();
        assert!(
            maps.lines().any(|line| {
                let mut fields = line.split_ascii_whitespace();
                let (a, b) = fields.next().unwrap().split_once('-').unwrap();
                let range =
                    usize::from_str_radix(a, 16).unwrap()..usize::from_str_radix(b, 16).unwrap();
                range.contains(&(code as usize))
                    && fields.next().unwrap().contains('x')
                    && fields.nth(2).unwrap().parse::<u64>().unwrap() == ino
                    && line.ends_with(path.to_str().unwrap())
            }),
            "foreign entry point for {image}"
        );
    }
    api
}

#[test]
fn simulated_device_lifetime() {
    if !is_child() {
        let fixture = FixtureDir::build("device", FixtureKind::Full);
        for scenario in [
            "close",
            "drop",
            "open",
            "open-code",
            "open-code-errno",
            "open-code-enomem",
            "model",
            "init",
            "null",
            "close-error",
            "both-errors",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
        ] {
            fs::write(fixture.trace_file(), b"").unwrap();
            run_device_child("simulated_device_lifetime", &fixture, scenario);
        }
        return;
    }
    device_child();
}

/// Real allocation and teardown code of upload buffers on the fixture's pool,
/// which starts with stale bytes and is unmapped by scal_destroy.
#[test]
fn upload_buffers_are_zeroed_reclaimed_and_outlive_the_device() {
    if !is_child() {
        let fixture = FixtureDir::build("upload_buffers", FixtureKind::Full);
        run_isolated_child(
            "upload_buffers_are_zeroed_reclaimed_and_outlive_the_device",
            &fixture,
            &[],
        );
        return;
    }
    const PAGE: u64 = 4096;
    const TOTAL: u64 = 64 * PAGE;
    let mut dev = Device::initialize(simulated_api(), Images::Stock).unwrap();
    let mut buffers = dev.upload_buffers(3, 5000).unwrap();
    assert_eq!(dev.upload_space().unwrap(), (TOTAL - 6 * PAGE, TOTAL));
    for buffer in &mut buffers {
        assert!(buffer.len() == 5000 && buffer.iter().all(|&b| b == 0));
        assert!(buffer.belongs_to(&dev.lent));
        buffer.fill(0x5a);
    }

    // Dropped buffers come back from any thread, and as zeros.
    std::thread::spawn(move || drop(buffers)).join().unwrap();
    assert_eq!(dev.upload_space().unwrap(), (TOTAL, TOTAL));
    let all = dev.upload_buffers(64, PAGE).unwrap();
    assert!(all.iter().all(|b| b.iter().all(|&b| b == 0)));
    let error = dev.upload_buffers(1, 1).unwrap_err().to_string();
    assert!(error.contains(" 0 of 262144 bytes"), "{error}");
    drop(all);

    // The fourth allocation fails although the pool has room.
    // SAFETY: no other thread runs in this child.
    unsafe { std::env::set_var("G2CF_BUFFER_LIMIT", "3") };
    let error = dev.upload_buffers(5, PAGE).unwrap_err().to_string();
    assert!(error.starts_with("upload buffer 4 of 5"), "{error}");
    assert_eq!(dev.upload_space().unwrap(), (TOTAL, TOTAL));

    let mut kept = dev.upload_buffers(3, PAGE).unwrap();
    drop(kept.pop());
    let frees = |trace: &[String]| trace.iter().filter(|e| *e == "scal:free").count();
    let before = frees(&read_trace());
    let error = dev.finish(Ok(())).unwrap_err().to_string();
    assert!(error.starts_with("2 upload buffers"), "{error}");
    for (left, mut buffer) in kept.into_iter().enumerate().rev() {
        assert_eq!(frees(&read_trace()), before);
        assert!(!read_trace().iter().any(|e| e == "scal:destroy"));
        std::thread::spawn(move || {
            buffer.fill(left as u8);
            assert!(buffer.iter().all(|&b| b == left as u8));
        })
        .join()
        .unwrap();
    }
    let trace = read_trace();
    assert_eq!(frees(&trace), before + 3);
    let last: Vec<_> = trace.iter().rev().filter(|e| !e.ends_with("tor")).collect();
    assert_eq!(last[..2], ["thunk:close", "scal:destroy"]);
    assert_eq!(trace.iter().filter(|e| *e == "scal:dtor").count(), 1);
}

/// An engine can still write its report: nothing is freed, closed or unloaded,
/// also not by the last upload buffer.
#[test]
fn a_held_device_is_never_taken_down() {
    if !is_child() {
        let fixture = FixtureDir::build("held_device", FixtureKind::Full);
        run_isolated_child("a_held_device_is_never_taken_down", &fixture, &[]);
        return;
    }
    let mut dev = Device::initialize(simulated_api(), Images::Stock).unwrap();
    let mut buffers = dev.upload_buffers(2, 4096).unwrap();
    drop(buffers.pop());
    let ended = |e: &String| {
        ["scal:free", "scal:destroy", "thunk:close", "scal:dtor"].contains(&e.as_str())
    };
    dev.hold();
    dev.close().unwrap();
    drop(dev);
    for mut buffer in buffers {
        buffer.fill(1);
        assert!(buffer.iter().all(|&b| b == 1));
    }
    let trace = read_trace();
    assert!(trace.iter().any(|e| e == "scal:init"), "{trace:?}");
    assert!(!trace.iter().any(ended), "{trace:?}");
}

// Each child waits out the shipped pauses, so run them side by side.
#[test]
fn enomem_open_is_retried() {
    if !is_child() {
        std::thread::scope(|scope| {
            for scenario in [
                "enomem-once",
                "open-enomem",
                "open-enomem-then-code",
                "open-enomem-then-unset",
                "open-enomem-stop",
                "open-enomem-blocked-stop",
                "open-enomem-hook-panic",
            ] {
                scope.spawn(move || {
                    let fixture = FixtureDir::build(scenario, FixtureKind::Full);
                    run_device_child("enomem_open_is_retried", &fixture, scenario);
                });
            }
        });
        return;
    }
    device_child();
}

fn run_device_child(test_name: &str, fixture: &FixtureDir, scenario: &str) {
    let mut env = vec![
        ("G2CF_SCENARIO", scenario),
        ("G2CF_TEST_CLOBBER_ON_THUNK_API", "1"),
        ("G2CF_TEST_CLOBBER_ON_SCAL_API", "1"),
        ("G2CF_TEST_CLOBBER_ON_FINI", "1"),
    ];
    match scenario {
        name if name.starts_with("open") || name == "enomem-once" => {
            env.push(("G2CF_FAIL_OPEN", scenario));
        }
        "model" => env.push(("G2CF_BAD_MODEL", "1")),
        "init" | "both-errors" => env.push(("G2CF_FAIL_INIT", "1")),
        "null" => env.push(("G2CF_NULL_HANDLE", "1")),
        _ => (),
    }
    if matches!(scenario, "close-error" | "both-errors") {
        env.push(("G2CF_FAIL_CLOSE", "1"));
    }
    run_isolated_child(test_name, fixture, &env);
}

unsafe extern "C" {
    fn pthread_self() -> usize;
    fn pthread_kill(thread: usize, signal: i32) -> i32;
    fn pthread_sigmask(how: i32, set: *const [u64; 16], old: *mut [u64; 16]) -> i32;
    fn sigaddset(set: *mut [u64; 16], signal: i32) -> i32;
}

fn mask_sigterm(blocked: bool) {
    let mut set = [0; 16];
    // SAFETY: x86-64 glibc sigset_t is 128 bytes and an all-zero set is empty.
    unsafe {
        assert_eq!(sigaddset(&mut set, Probe::global().sigterm()), 0);
        // SIG_BLOCK is 0 and SIG_UNBLOCK is 1.
        let how = i32::from(!blocked);
        assert_eq!(pthread_sigmask(how, &set, std::ptr::null_mut()), 0);
    }
}

// Send one SIGTERM to the opening thread during its first pause, after the
// hook has replaced the fixture's handler.
fn stop_during_first_pause() {
    // SAFETY: the opening thread outlives the pause that receives the signal.
    let opener = unsafe { pthread_self() };
    std::thread::spawn(move || {
        let probe = Probe::global();
        while HOOK_CALLS.load(Ordering::SeqCst) < 3 {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
        let state = probe.snapshot(probe.sigterm());
        assert_eq!(state.handler_kind, probe::KIND_APP_TERM_SIGINFO);
        // SAFETY: the test application owns the active handler.
        assert_eq!(unsafe { pthread_kill(opener, probe.sigterm()) }, 0);
    });
}

fn device_child() {
    let scenario = std::env::var("G2CF_SCENARIO").unwrap();
    let panic_at = match scenario.as_str() {
        "open-enomem-hook-panic" => 3, // After the first device open.
        name => name.parse::<u32>().unwrap_or_default(),
    };
    let opens = match scenario.as_str() {
        "open-enomem" => OPEN_ATTEMPTS,
        "enomem-once" | "open-enomem-then-code" | "open-enomem-then-unset" => 2,
        _ => 1,
    };
    let probe = Probe::global();
    probe.install_full_app_policy();
    PANIC_ON_CALL.store(panic_at, Ordering::SeqCst);
    let open_failure = scenario.starts_with("open");
    runtime::install_signal_restore_hook(|| {
        panicking_restore_hook();
        set_errno(4); // EINTR, distinct from the open failure.
    })
    .unwrap();
    let api = simulated_api();
    match scenario.as_str() {
        "open-enomem-stop" => stop_during_first_pause(),
        "open-enomem-blocked-stop" => {
            mask_sigterm(true);
            probe.raise_self_if_app_owned(probe.sigterm());
        }
        _ => (),
    }
    let started = std::time::Instant::now();
    set_errno(13); // Stale EACCES left by an unrelated operation.
    let result = Device::initialize(api, Images::Stock).and_then(|dev| {
        assert!(panic_at == 0 || panic_at > 4);
        probe.assert_full_app_policy_intact("inside device owner");
        assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 3 + opens);
        if scenario == "drop" {
            drop(dev);
            Ok(())
        } else {
            dev.finish(Ok(()))
        }
    });
    let waited = started.elapsed().as_secs();
    let pauses = u64::from(opens - 1) * OPEN_PAUSE_SECS as u64;
    assert!(waited >= pauses, "{waited} s for {opens} opens");
    let error = result.err().map(|e| e.to_string()).unwrap_or_default();
    match scenario.as_str() {
        "close" | "drop" | "enomem-once" => assert!(error.is_empty(), "{error}"),
        "open" => assert_eq!(error, "hlthunk_open failed (-1)"),
        "open-code" => assert_eq!(error, "hlthunk_open failed (-16)"),
        "open-code-enomem" => assert_eq!(
            error,
            format!(
                "hlthunk_open failed (-16), last OS error = {}",
                std::io::Error::from_raw_os_error(12)
            )
        ),
        "open-enomem" => assert_eq!(
            error,
            format!(
                "hlthunk_open failed (-1), last OS error = {}, attempts = 6",
                std::io::Error::from_raw_os_error(12)
            )
        ),
        "open-enomem-stop" | "open-enomem-blocked-stop" | "open-enomem-hook-panic" => assert_eq!(
            error,
            format!(
                "hlthunk_open failed (-1), last OS error = {}",
                std::io::Error::from_raw_os_error(12)
            )
        ),
        "open-enomem-then-code" => assert_eq!(
            error,
            format!(
                "hlthunk_open failed (-16), last OS error = {}, attempts = 2",
                std::io::Error::from_raw_os_error(2)
            )
        ),
        "open-enomem-then-unset" => {
            assert_eq!(error, "hlthunk_open failed (-1), attempts = 2");
        }
        "open-code-errno" => assert_eq!(
            error,
            format!(
                "hlthunk_open failed (-16), last OS error = {}",
                std::io::Error::from_raw_os_error(2)
            )
        ),
        "model" => assert!(error.contains("device enum"), "{error}"),
        "init" => assert!(error.contains("scal_init returned -1"), "{error}"),
        "null" => assert!(error.contains("null SCAL handle"), "{error}"),
        "close-error" => assert!(error.contains("hlthunk_close returned -5"), "{error}"),
        "both-errors" => assert!(
            error.contains("scal_init returned -1") && error.contains("hlthunk_close returned -5"),
            "{error}"
        ),
        _ => assert!(error.contains("signal restore hook panicked"), "{error}"),
    }

    // Check actual retirement independently of the return code. Failed
    // initialization must never destroy an unowned/null SCAL handle.
    let events = read_trace();
    let calls: Vec<_> = events
        .iter()
        .map(String::as_str)
        .filter(|e| !e.ends_with("tor"))
        .collect();
    let mut expected = vec!["thunk:open"; opens as usize];
    if !open_failure && !matches!(scenario.as_str(), "model" | "3") {
        expected.push("scal:init");
        if !matches!(scenario.as_str(), "init" | "null" | "both-errors") {
            expected.push("scal:destroy");
        }
    }
    if !open_failure {
        expected.push("thunk:close");
    }
    assert_eq!(calls, expected);
    for dtor in ["scal:dtor", "thunk:dtor", "logger:dtor"] {
        assert_eq!(
            events.iter().filter(|e| *e == dtor).count(),
            1,
            "{events:?}"
        );
    }
    if panic_at == 0 {
        assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), 4 + calls.len() as u32);
        runtime::signal_restore_status().unwrap();
        probe.assert_full_app_policy_intact("after device release");
        if scenario == "open-enomem-blocked-stop" {
            assert_eq!(probe.delivery().sigterm_count, 0);
            mask_sigterm(false);
        }
        let stops = u32::from(scenario.ends_with("-stop"));
        assert_eq!(probe.delivery().sigterm_count, stops);
    } else {
        assert_eq!(HOOK_CALLS.load(Ordering::SeqCst), panic_at);
        assert!(runtime::signal_restore_status().is_err());
        assert!(scal::Api::load().is_err());
    }
}
