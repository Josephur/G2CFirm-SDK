// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{Result, fs, lease};

/// Read sysfs only. PCI topology and published P2P memory are hints.
/// Neither proves that the DMA mapping API will accept this peer.
pub fn probe_p2p() -> Result<()> {
    lease()?;
    let driver = fs::canonicalize("/sys/class/accel/accel0/device/driver")?;
    if !driver.ends_with("habanalabs") {
        return Err("unexpected accelerator driver".into());
    }
    let me = fs::canonicalize("/sys/class/accel/accel0/device")?;
    let mut count = 0;
    for entry in fs::read_dir("/sys/bus/pci/devices")? {
        let path = entry?.path();
        let class = fs::read_to_string(path.join("class"))?;
        if class.starts_with("0x03") || class.starts_with("0x12") {
            let peer = fs::canonicalize(&path)?;
            if peer == me {
                continue;
            }
            let shared = me
                .ancestors()
                .skip(1)
                .find(|a| peer.starts_with(a))
                .ok_or("missing PCI ancestor")?;
            let published = match fs::read_to_string(path.join("p2pmem/published")) {
                Ok(value) => value,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => "unknown".to_owned(),
                Err(e) => return Err(e.into()),
            };
            count += 1;
            println!(
                "candidate {} class {} common ancestor {} P2P memory published={}",
                path.display(),
                class.trim(),
                shared.display(),
                published.trim()
            );
        }
    }
    println!("PCI candidates={count}, peer routing unverified, no HL import opcode");
    Ok(())
}

/// Also allocate and export a fresh buffer. No data read or written.
pub fn probe_dmabuf() -> Result<()> {
    use std::os::fd::AsFd;
    use std::os::unix::fs::MetadataExt;
    probe_p2p()?;
    let dev = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/accel/accel0")?;
    let id = dev.metadata()?.rdev();
    let driver = fs::canonicalize(format!(
        "/sys/dev/char/{}:{}/device/driver",
        (id >> 8) & 0xfff,
        (id & 255) | ((id >> 12) & 0xfffff00)
    ))?;
    if !driver.ends_with("habanalabs") {
        return Err("unexpected open accelerator driver".into());
    }
    crate::dmabuf::probe(dev.as_fd())
        .map_err(|e| format!("HL temporary mapping/export probe failed: {e}"))?;
    println!("HL export succeeded, temporary fd closed and allocation released");
    Ok(())
}
