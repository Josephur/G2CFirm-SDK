// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline verification only. The caller selects trusted input directories.
//! Prints a manifest or the exact SCAL patch. Never creates a directory,
//! changes process configuration, opens an accelerator or submits work.

use g2cf_exec::firmware::{
    Abi, Base, Choice, External, GuardedTag, MmeImage, NicDiscovery, Overrides, Role, Source,
    digest,
};
use std::{
    collections::BTreeMap,
    error::Error,
    fs::File,
    io::{self, Read},
    path::{Path, PathBuf},
};

const USAGE: &str = "usage: custom_firmware STOCK_DIRECTORY [--compute|--local|--stock-nic|--mme-compact|--mme-reports|--mme-sram-b G2CF_DIRECTORY] \
    [--override ROLE FILE SHA256 MAGIC ABI CAPS CONTROL [--guarded-tag OFFSET MARKER] [--nic-discovery WORDS HEARTBEAT_WORD [--zero-nic-kind ARC_WORD]]]... [--wide-shared] [--patch]";

fn word(s: &str) -> Result<u32, Box<dyn Error>> {
    let (digits, radix) = s.strip_prefix("0x").map_or((s, 10), |hex| (hex, 16));
    // Match the unsigned spellings accepted by the offline image packer.
    if digits.starts_with('+') {
        return Err("expected an unsigned decimal or 0x value".into());
    }
    Ok(u32::from_str_radix(digits, radix)?)
}

fn regular(meta: std::fs::Metadata) -> io::Result<()> {
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected regular file",
        ));
    }
    Ok(())
}

fn read(path: &Path) -> io::Result<Vec<u8>> {
    regular(std::fs::metadata(path)?)?;
    let file = File::open(path)?;
    regular(file.metadata()?)?;
    // Read at most the largest permitted scheduler container plus one
    // byte. The role-specific check requires the exact wrapped length.
    let mut bytes = Vec::new();
    file.take(0x5002c + 1).read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn run(args: &[String]) -> Result<String, Box<dyn Error>> {
    let [stock, rest @ ..] = args else {
        return Err(USAGE.into());
    };
    if stock.starts_with("--") {
        return Err(USAGE.into());
    }
    let (base, g2cf, mut args) = match rest {
        [option, dir, rest @ ..]
            if matches!(
                option.as_str(),
                "--compute"
                    | "--local"
                    | "--stock-nic"
                    | "--mme-compact"
                    | "--mme-reports"
                    | "--mme-sram-b"
            ) && !dir.starts_with("--") =>
        {
            let base = match option.as_str() {
                "--compute" => Base::G2cfCompute,
                "--local" => Base::G2cfLocal,
                "--mme-compact" => Base::G2cfDag(MmeImage::Compact),
                "--mme-reports" => Base::G2cfDag(MmeImage::Reports),
                "--mme-sram-b" => Base::G2cfDag(MmeImage::SramB),
                _ => Base::G2cfStockNic,
            };
            (base, Some(Path::new(dir)), rest)
        }
        _ => (Base::Stock, None, rest),
    };
    let site = Overrides::new(base);
    let mut effective = site.layer();
    let mut custom = BTreeMap::new();
    let mut changes = Vec::new();
    let mut patch = false;
    while !args.is_empty() {
        args = match args {
            [option, rest @ ..] if option == "--patch" && !patch => {
                patch = true;
                rest
            }
            [option, rest @ ..] if option == "--wide-shared" && !effective.wide_shared() => {
                effective.set_wide_shared(true);
                rest
            }
            [
                option,
                key,
                path,
                sha,
                magic,
                version,
                caps,
                ctrl,
                rest @ ..,
            ] if option == "--override" => {
                let role = key.parse::<Role>()?;
                let file = PathBuf::from(path);
                let name = file.file_name().and_then(|n| n.to_str()).ok_or(USAGE)?;
                let abi = Abi {
                    magic: word(magic)?,
                    version: word(version)?,
                    caps: word(caps)?,
                    control_offset: word(ctrl)?,
                };
                let image = External::new(name, digest(sha)?, abi)?;
                let (image, rest) = match rest {
                    [flag, at, marker, tail @ ..] if flag == "--guarded-tag" => (
                        image.with_guarded_tag(GuardedTag {
                            offset: word(at)?,
                            marker: word(marker)?,
                        })?,
                        tail,
                    ),
                    _ => (image, rest),
                };
                let (image, rest) = match rest {
                    [flag, words, heartbeat, tail @ ..] if flag == "--nic-discovery" => (
                        image.with_nic_discovery(NicDiscovery {
                            words: word(words)?,
                            heartbeat_word: word(heartbeat)?,
                        })?,
                        tail,
                    ),
                    _ => (image, rest),
                };
                let (image, rest) = match rest {
                    [flag, index, tail @ ..] if flag == "--zero-nic-kind" => {
                        (image.with_zero_nic_kind(word(index)?)?, tail)
                    }
                    _ => (image, rest),
                };
                changes.push((role, site.image(role)?.sha256(), Choice::External(image)));
                custom.insert(role, file);
                rest
            }
            _ => return Err(USAGE.into()),
        };
    }
    effective.set_if(&changes)?;
    let mut paths = BTreeMap::new();
    for role in Role::ALL {
        let image = effective.image(role)?;
        let path = match image.source() {
            Source::Stock => Path::new(stock).join(image.filename()),
            Source::G2cf => g2cf.ok_or(USAGE)?.join(image.filename()),
            Source::External(_) => custom.remove(&role).ok_or(USAGE)?,
        };
        paths.insert(role, path);
    }
    let plan = effective.verify(|role, _| read(&paths[&role]))?;
    Ok(if patch {
        plan.patch_json()
    } else {
        plan.manifest_json()
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    print!("{}", run(&args)?);
    Ok(())
}
