// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stage a private, process-local SCAL image selection on Unix.
//! No hardware access, loader calls, parent environment edits or vendor writes.
use super::{Image, Plan, Source};
use std::{
    fs,
    io::{self, Read, Write},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, symlink},
    path::{Path, PathBuf},
    process::Command,
};

const CONFIG: &str = "SCAL_CFG_OVERRIDE_PATH";
const BIN: &str = "HABANA_SCAL_BIN_PATH";
const DEBUG: &str = "HABANA_SCAL_DEBUG_BIN_PATH";

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn private_dir(path: &Path) -> io::Result<()> {
    let stat = fs::symlink_metadata(path)?;
    if !stat.is_dir() || stat.mode() & 0o077 != 0 {
        return Err(invalid("expected a private directory, mode 0700"));
    }
    Ok(())
}

fn put(path: &Path, data: &[u8]) -> io::Result<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(data)
}

fn read(path: &Path, size: usize, private: bool) -> io::Result<Vec<u8>> {
    let stat = fs::symlink_metadata(path)?;
    if !stat.is_file()
        || stat.len() != size as u64
        || (private && (stat.mode() & 0o077 != 0 || stat.nlink() != 1))
    {
        return Err(invalid("expected a regular file of the declared size"));
    }
    let mut buf = Vec::with_capacity(size);
    fs::File::open(path)?
        .take(size as u64 + 1)
        .read_to_end(&mut buf)?;
    if buf.len() != size {
        return Err(invalid("file changed size during verification"));
    }
    Ok(buf)
}

/// A checked directory for a child process. The application owns its lifetime.
/// Keep the directory, its trusted parents and the stock installation protected
/// from other writers until SCAL has shut down. Dropping this value leaves
/// the files in place, including when a child outlives its launcher.
pub struct Deployment<'a> {
    plan: &'a Plan,
    root: PathBuf,
    stock: PathBuf,
}

impl Plan {
    fn destination(&self, root: &Path, stock: &Path) -> io::Result<Deployment<'_>> {
        // Reject loader search lists and noncanonical names. Require a
        // trusted parent so no existing destination is ever followed.
        if !root.is_absolute()
            || root.to_str().is_none_or(|s| s.contains([';', '\n', '\r']))
            || !stock.is_absolute()
        {
            return Err(invalid("expected an absolute, single deployment path"));
        }
        let parent = root
            .parent()
            .ok_or_else(|| invalid("no parent directory"))?;
        let name = root
            .file_name()
            .ok_or_else(|| invalid("no directory name"))?;
        let stock = fs::canonicalize(stock)?;
        if !stock.is_dir()
            || fs::canonicalize(parent)?.join(name).as_os_str() != root.as_os_str()
            || root.starts_with(&stock)
        {
            return Err(invalid(
                "use a canonical path outside the stock firmware tree",
            ));
        }
        Ok(Deployment {
            plan: self,
            root: root.to_owned(),
            stock,
        })
    }

    /// Create a fresh private deployment below an existing trusted parent.
    /// Pass absolute paths. Only replacements are written. Vendor images are
    /// linked to the original installation and reverified. A failure never
    /// returns a usable deployment. A partial directory may be inspected and
    /// removed by the caller. This operation never overwrites existing files.
    pub fn stage(&self, root: &Path, stock: &Path) -> io::Result<Deployment<'_>> {
        let deployed = self.destination(root, stock)?;
        for f in self.files().iter().filter(|f| f.source() == Source::Stock) {
            deployed.check_stock(f)?;
        }
        fs::DirBuilder::new().mode(0o700).create(root)?;
        let images = deployed.images();
        fs::DirBuilder::new().mode(0o700).create(&images)?;
        for f in self.files() {
            let path = images.join(f.filename());
            if let Some(bytes) = self.replacement(f.role()) {
                put(&path, bytes)?;
            } else {
                symlink(deployed.stock.join(f.filename()), path)?;
            }
        }
        put(&root.join("manifest.json"), self.manifest_json().as_bytes())?;
        // Publish the SCAL patch last. No globals or system files change.
        put(&deployed.config(), self.patch_json().as_bytes())?;
        deployed.verify()?;
        Ok(deployed)
    }

    /// Check a staged selection against an independently reconstructed plan,
    /// for example inside a fresh process before loading SCAL. Neither the
    /// manifest nor a hash supplied by the directory is a trust anchor.
    pub fn check_deployment(&self, root: &Path, stock: &Path) -> io::Result<Deployment<'_>> {
        let deployed = self.destination(root, stock)?;
        deployed.verify()?;
        Ok(deployed)
    }
}

impl<'a> Deployment<'a> {
    pub fn plan(&self) -> &'a Plan {
        self.plan
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub(crate) fn images(&self) -> PathBuf {
        self.root.join("images")
    }
    fn config(&self) -> PathBuf {
        self.root.join("config.json")
    }

    fn check_stock(&self, f: &Image) -> io::Result<()> {
        f.check(&read(&self.stock.join(f.filename()), f.size(), false)?)
            .map_err(io::Error::other)
    }

    /// Recheck every selected image, directory entry, patch and manifest.
    pub fn verify(&self) -> io::Result<()> {
        private_dir(&self.root)?;
        let images = self.images();
        private_dir(&images)?;
        if fs::canonicalize(&self.root)? != self.root
            || fs::canonicalize(&self.stock)? != self.stock
            || fs::read_dir(&self.root)?.count() != 3
            || fs::read_dir(&images)?.count() != self.plan.files().len()
        {
            return Err(invalid("unexpected deployment paths or extra files"));
        }
        for (name, expected) in [
            ("config.json", self.plan.patch_json()),
            ("manifest.json", self.plan.manifest_json()),
        ] {
            if read(&self.root.join(name), expected.len(), true)? != expected.as_bytes() {
                return Err(invalid(
                    "patch or manifest differs from the trusted selection",
                ));
            }
        }
        for f in self.plan.files() {
            let path = images.join(f.filename());
            if f.source() == Source::Stock {
                if fs::read_link(path)?.as_os_str() != self.stock.join(f.filename()).as_os_str() {
                    return Err(invalid(
                        "stock link target differs from the verified installation",
                    ));
                }
                self.check_stock(f)?;
            } else {
                f.check(&read(&path, f.size(), true)?)
                    .map_err(io::Error::other)?;
            }
        }
        Ok(())
    }

    /// Configure only a new, trusted child. Does not launch it. The caller
    /// controls the executable, loader environment, lease and ABI protocol.
    pub fn configure(&self, child: &mut Command) -> io::Result<()> {
        self.verify()?;
        child
            .env_remove(DEBUG)
            .env(CONFIG, self.config())
            .env(BIN, self.images());
        Ok(())
    }

    /// Verify the selection, run a trusted executable and wait for it.
    /// Returns true for exit status zero. The child inherits the calling
    /// environment except for the three private firmware settings. The
    /// caller is responsible for the lease, loader and ABI protocol.
    pub fn run(&self, executable: &Path, args: &[&std::ffi::OsStr]) -> io::Result<bool> {
        if !executable.is_absolute() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected an absolute path to the trusted executable",
            ));
        }
        let mut child = Command::new(executable);
        child.args(args);
        self.configure(&mut child)?;
        crate::host::run_configured(&mut child)
    }

    /// Check that this process was started with this exact selection.
    /// Call before any code has initialized SCAL.
    pub fn check_active(&self) -> io::Result<()> {
        if crate::host::library_env(DEBUG).is_some()
            || crate::host::library_env(CONFIG).as_deref() != Some(self.config().as_os_str())
            || crate::host::library_env(BIN).as_deref() != Some(self.images().as_os_str())
        {
            return Err(invalid(
                "active SCAL environment differs from the staged selection",
            ));
        }
        self.verify()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firmware::{Abi, Base, Overrides, Role, tests::wrapper};
    use g2cf_proto::crypto::sha256;
    use std::env;
    use std::os::unix::fs::PermissionsExt;

    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            let path = env::temp_dir().canonicalize().unwrap().join(format!(
                "g2cf-deploy-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::DirBuilder::new().mode(0o700).create(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    // Synthetic pins and non-executable inputs, never used by the loader.
    fn fixture(stock: &Path) -> Plan {
        let mut files = Overrides::new(Base::Stock).resolve().unwrap();
        let mut replacements = Vec::new();
        fs::create_dir(stock).unwrap();
        for image in &mut files {
            let bytes = wrapper(image.role as usize <= Role::ScaleUpSend as usize);
            image.sha256 = sha256(&bytes);
            if image.role == Role::Compute {
                image.filename = "independent.bin".into();
                image.source = Source::External(Abi {
                    magic: 0x3143_5058,
                    version: 1,
                    caps: 1,
                    control_offset: 0x3000,
                });
                replacements.push(Some(bytes.into_boxed_slice()));
            } else {
                fs::write(stock.join(image.filename()), &bytes).unwrap();
                replacements.push(None);
            }
        }
        Plan {
            files,
            replacements,
            layout: super::super::Layout::Stock,
            wide_shared: false,
            net_pools: false,
        }
    }

    #[test]
    fn private_deployment_binds_child_to_the_plan_and_detects_changes() {
        let work = Temp::new();
        let stock = work.0.join("stock");
        let dest = work.0.join("child");
        let plan = fixture(&stock);
        for bad in [work.0.join("a;b"), stock.join("bad"), work.0.join("a/../b")] {
            assert!(plan.stage(&bad, &stock).is_err());
            assert!(!bad.exists());
        }
        let dep = plan.stage(&dest, &stock).unwrap();
        assert!(plan.stage(&dest, &stock).is_err());
        let loaded = plan.check_deployment(&dest, &stock).unwrap();
        assert_eq!(loaded.root(), dep.root());
        let mut child = Command::new("unused");
        let prev = env::var_os(BIN);
        child.env(DEBUG, "wrong");
        loaded.configure(&mut child).unwrap();
        let vars: std::collections::BTreeMap<_, _> = child.get_envs().collect();
        assert_eq!(
            vars[std::ffi::OsStr::new(BIN)],
            Some(dep.images().as_os_str())
        );
        assert_eq!(
            vars[std::ffi::OsStr::new(CONFIG)],
            Some(dep.config().as_os_str())
        );
        assert_eq!(vars[std::ffi::OsStr::new(DEBUG)], None);
        assert_eq!(env::var_os(BIN), prev);
        assert!(loaded.run(Path::new("untrusted"), &[]).is_err());
        let check = r#"test "$SCAL_CFG_OVERRIDE_PATH" = "$1/config.json" &&
            test "$HABANA_SCAL_BIN_PATH" = "$1/images" &&
            test -z "${HABANA_SCAL_DEBUG_BIN_PATH+x}""#;
        let args = [
            "-c".as_ref(),
            check.as_ref(),
            "check".as_ref(),
            dest.as_os_str(),
        ];
        assert!(loaded.run(Path::new("/bin/sh"), &args).unwrap());
        assert_eq!(env::var_os(BIN), prev);
        let img = dep.images().join("independent.bin");
        let bytes = plan.replacement(Role::Compute).unwrap();
        let extra = dep.images().join("unexpected.bin");
        fs::write(&extra, bytes).unwrap();
        assert!(dep.verify().is_err());
        fs::remove_file(&extra).unwrap();
        fs::set_permissions(&img, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(dep.verify().is_err());
        fs::set_permissions(&img, fs::Permissions::from_mode(0o600)).unwrap();
        let alias = work.0.join("alias.bin");
        fs::hard_link(&img, &alias).unwrap();
        assert!(dep.verify().is_err());
        fs::remove_file(&alias).unwrap();
        let mut changed = bytes.to_owned();
        *changed.last_mut().unwrap() ^= 1;
        fs::write(&img, changed).unwrap();
        let mut rejected = Command::new("unused");
        assert!(dep.configure(&mut rejected).is_err());
        assert!(dep.run(Path::new("/bin/true"), &[]).is_err());
        assert_eq!(rejected.get_envs().count(), 0);
        fs::write(&img, bytes).unwrap();
        for name in ["manifest.json", "config.json"] {
            let path = dest.join(name);
            let text = fs::read(&path).unwrap();
            fs::write(&path, vec![0; text.len()]).unwrap();
            assert!(dep.verify().is_err());
            fs::write(&path, text).unwrap();
        }
        let vendor = plan.image(Role::ScaleOutRecv).filename();
        let link = dep.images().join(vendor);
        let original = stock.join(vendor);
        fs::remove_file(&link).unwrap();
        symlink(&img, &link).unwrap();
        assert!(dep.verify().is_err());
        fs::remove_file(&link).unwrap();
        symlink(&original, &link).unwrap();
        dep.verify().unwrap();
        fs::write(original, [1]).unwrap();
        assert!(dep.verify().is_err());
        let missing = work.0.join("missing");
        assert!(plan.stage(&missing, &stock).is_err());
        assert!(!missing.exists());
    }
}
