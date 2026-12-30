// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compiles portable, clean-room C11 shared-library fixtures into a private
//! RAII-cleaned temporary directory for isolated child-process tests.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

const SIGNAL_PROBE_C: &str = include_str!("signal_probe.c");
const FAKE_LOGGER_C: &str = include_str!("fake_logger.c");
const FAKE_THUNK_C: &str = include_str!("fake_thunk.c");
const FAKE_SCAL_C: &str = include_str!("fake_scal.c");
const FAKE_SYNAPSE_C: &str = include_str!("fake_synapse.c");

#[derive(Clone, Copy, Debug)]
pub enum FixtureKind {
    /// Complete libhl-thunk.so + libscal.so -> DT_NEEDED libfake_hl_logger.so (unloadable).
    Full,
    /// Same as Full, but libfake_hl_logger.so is linked with -Wl,-z,nodelete to mirror
    /// real libhl_logger.so staying resident across dlclose and reopen.
    FullNodeleteLogger,
    /// Complete libhl-thunk.so + libscal.so that omits scal_get_sm_info so Api::resolve fails
    /// after libfake_hl_logger.so's constructor has already clobbered signals.
    MissingScalSymbol,
    /// Complete libscal.so + libhl-thunk.so that omits hlthunk_get_time_sync_info so
    /// Api::check_time_sync_symbol rejects a caller-accepted thunk build.
    MissingTimeSyncSymbol,
    /// Complete libhl-thunk.so + libscal.so that also links a benign empty libSynapse.so so
    /// runtime::preflight() rejects the mapping after dlopen has clobbered signals.
    WithSynapseMapping,
    /// Valid libhl-thunk.so + broken libscal.so (missing DT_NEEDED) so dlopen("libscal.so")
    /// fails deterministically without falling back to host library directories.
    BrokenScalDlopen,
    /// Broken libhl-thunk.so (missing DT_NEEDED) so dlopen("libhl-thunk.so") fails
    /// deterministically without falling back to host library directories.
    BrokenThunkDlopen,
}

pub struct FixtureDir {
    root: PathBuf,
    lib_dir: PathBuf,
    probe_so: PathBuf,
    trace_file: PathBuf,
}

impl FixtureDir {
    pub fn build(tag: &str, kind: FixtureKind) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "g2cf-signal-restore-{}-{}-{tag}",
            std::process::id(),
            id
        ));
        use std::os::unix::fs::DirBuilderExt;
        // Never reuse an existing directory or follow a link at a predictable name.
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .expect("private fixture directory");
        let root = root.canonicalize().expect("absolute fixture directory");
        let src_dir = root.join("src");
        let lib_dir = root.join("lib");
        fs::create_dir(&src_dir).expect("create fixture src dir");
        fs::create_dir(&lib_dir).expect("create fixture lib dir");

        let probe_c = src_dir.join("signal_probe.c");
        fs::write(&probe_c, SIGNAL_PROBE_C).expect("write signal_probe.c");
        let probe_so = root.join("libsignal_probe.so");
        compile_so(&probe_c, &probe_so, &["-ldl"]);

        let logger_c = src_dir.join("fake_logger.c");
        let thunk_c = src_dir.join("fake_thunk.c");
        let scal_c = src_dir.join("fake_scal.c");
        let synapse_c = src_dir.join("fake_synapse.c");

        fs::write(&logger_c, FAKE_LOGGER_C).expect("write fake_logger.c");
        fs::write(&thunk_c, FAKE_THUNK_C).expect("write fake_thunk.c");
        fs::write(&scal_c, FAKE_SCAL_C).expect("write fake_scal.c");
        fs::write(&synapse_c, FAKE_SYNAPSE_C).expect("write fake_synapse.c");

        match kind {
            FixtureKind::Full => {
                build_logger(&logger_c, &lib_dir, false);
                build_thunk(&thunk_c, &lib_dir, false);
                build_scal(&scal_c, &lib_dir, false, false);
            }
            FixtureKind::FullNodeleteLogger => {
                build_logger(&logger_c, &lib_dir, true);
                build_thunk(&thunk_c, &lib_dir, false);
                build_scal(&scal_c, &lib_dir, false, false);
            }
            FixtureKind::MissingScalSymbol => {
                build_logger(&logger_c, &lib_dir, false);
                build_thunk(&thunk_c, &lib_dir, false);
                build_scal(&scal_c, &lib_dir, true, false);
            }
            FixtureKind::MissingTimeSyncSymbol => {
                build_logger(&logger_c, &lib_dir, false);
                build_thunk(&thunk_c, &lib_dir, true);
                build_scal(&scal_c, &lib_dir, false, false);
            }
            FixtureKind::WithSynapseMapping => {
                build_logger(&logger_c, &lib_dir, false);
                build_synapse(&synapse_c, &lib_dir);
                build_thunk(&thunk_c, &lib_dir, false);
                build_scal(&scal_c, &lib_dir, false, true);
            }
            FixtureKind::BrokenScalDlopen => {
                build_thunk(&thunk_c, &lib_dir, false);
                build_broken_so(&src_dir, &lib_dir, "libscal.so");
            }
            FixtureKind::BrokenThunkDlopen => {
                build_broken_so(&src_dir, &lib_dir, "libhl-thunk.so");
            }
        }

        let trace_file = root.join("trace.log");
        Self {
            root,
            lib_dir,
            probe_so,
            trace_file,
        }
    }

    pub fn lib_dir(&self) -> &Path {
        &self.lib_dir
    }

    pub fn probe_so(&self) -> &Path {
        &self.probe_so
    }

    pub fn trace_file(&self) -> &Path {
        &self.trace_file
    }

    pub fn write_file(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.root.join(name);
        fs::write(&path, bytes).expect("write fixture file");
        path
    }
}

impl Drop for FixtureDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn compiler() -> String {
    std::env::var("CC").unwrap_or_else(|_| "cc".to_owned())
}

fn compile_so(src: &Path, out: &Path, extra_args: &[&str]) {
    let cc = compiler();
    let output = Command::new(&cc)
        .args([
            "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
        ])
        .arg(src)
        .arg("-o")
        .arg(out)
        .args(extra_args)
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke C compiler `{cc}`: {e}"));
    assert!(
        output.status.success(),
        "C compiler `{cc}` failed for {}:\nstdout:\n{}\nstderr:\n{}",
        src.display(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn build_logger(src: &Path, lib_dir: &Path, nodelete: bool) {
    let out = lib_dir.join("libfake_hl_logger.so");
    if nodelete {
        compile_so(
            src,
            &out,
            &["-Wl,-soname,libfake_hl_logger.so", "-Wl,-z,nodelete"],
        );
    } else {
        compile_so(src, &out, &["-Wl,-soname,libfake_hl_logger.so"]);
    }
}

fn build_synapse(src: &Path, lib_dir: &Path) {
    let out = lib_dir.join("libSynapse.so");
    compile_so(src, &out, &["-Wl,-soname,libSynapse.so"]);
}

fn build_thunk(src: &Path, lib_dir: &Path, omit_time_sync: bool) {
    let out = lib_dir.join("libhl-thunk.so");
    let mut args = vec!["-Wl,-soname,libhl-thunk.so"];
    if omit_time_sync {
        args.push("-DG2CF_TEST_OMIT_TIME_SYNC_INFO=1");
    }
    compile_so(src, &out, &args);
}

fn build_scal(src: &Path, lib_dir: &Path, omit_sm_info: bool, link_synapse: bool) {
    let out = lib_dir.join("libscal.so");
    let lib_flag = format!("-L{}", lib_dir.display());
    let mut args: Vec<&str> = vec![
        "-Wl,-soname,libscal.so",
        "-Wl,-rpath,$ORIGIN",
        &lib_flag,
        "-Wl,--no-as-needed",
        "-lfake_hl_logger",
    ];
    if omit_sm_info {
        args.push("-DG2CF_TEST_OMIT_SM_INFO=1");
    }
    if link_synapse {
        args.push("-DG2CF_TEST_LINK_SYNAPSE=1");
        args.push("-lSynapse");
    }
    compile_so(src, &out, &args);
}

/// Build an ELF shared library whose DT_NEEDED references a deleted library so
/// `dlopen` fails inside our private `LD_LIBRARY_PATH` without searching `/usr/lib`.
fn build_broken_so(src_dir: &Path, lib_dir: &Path, soname: &str) {
    let dep_c = src_dir.join("missing_dep.c");
    let dep_so = lib_dir.join("libg2cf_missing_dep_86.so");
    fs::write(&dep_c, "int g2cf_missing_dep_86(void) { return 1; }\n").expect("write dep");
    compile_so(&dep_c, &dep_so, &["-Wl,-soname,libg2cf_missing_dep_86.so"]);

    let broken_c = src_dir.join(format!("broken_{soname}.c"));
    fs::write(
        &broken_c,
        "extern int g2cf_missing_dep_86(void);\nint g2cf_broken_entry(void) { return g2cf_missing_dep_86(); }\n",
    )
    .expect("write broken");
    let out = lib_dir.join(soname);
    let lib_flag = format!("-L{}", lib_dir.display());
    let soname_flag = format!("-Wl,-soname,{soname}");
    compile_so(
        &broken_c,
        &out,
        &[
            &soname_flag,
            &lib_flag,
            "-Wl,--no-as-needed",
            "-lg2cf_missing_dep_86",
        ],
    );
    fs::remove_file(&dep_so).expect("remove temporary missing dependency");
}
