// SPDX-License-Identifier: MIT OR Apache-2.0
//! Swap one scheduler under an independent name and a separate, reviewed
//! release pin. Only --round-trip opens a card. Never accept a digest
//! from the file being loaded. No network or peer commands are submitted.

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::{
        firmware::{Abi, Base, Choice, External, Overrides, Role, Source, digest},
        runtime::{custom, scheduler_program},
    };
    use g2cf_proto::{sched, sched_loop};
    use std::{env, fs::File, io::Read, path::Path, process::Command};

    const USAGE: &str =
        "usage: custom_v5 {--stage|--preflight|--round-trip} STOCK COMPUTE CALLER_BIN DESTINATION";
    // This demonstration uses a separately packaged, previously qualified
    // non-prefix V5 scheduler. It cannot load arbitrary user-supplied bytes.
    const ALT: &str = "ef111947b29a081fd1614d7cb6a4204b2e699e44892c9b2898f86570126fc189";
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    let [action, stock, compute, caller, destination] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let mode = action.to_str().ok_or(USAGE)?;
    if !matches!(
        mode,
        "--stage" | "--preflight" | "--round-trip" | "--child-preflight" | "--child-round-trip"
    ) {
        return Err(USAGE.into());
    }
    let (stock, compute, caller, root) = (
        Path::new(stock),
        Path::new(compute),
        Path::new(caller),
        Path::new(destination),
    );
    let baseline = Overrides::new(Base::G2cfCompute);
    let mut selection = baseline.layer();
    let replacement = External::new(
        "caller_v5.bin",
        digest(ALT)?,
        Abi {
            magic: sched::MAGIC,
            version: sched::ABI,
            caps: sched_loop::PROGRAM_CAPS,
            control_offset: sched::CTRL_OFFSET,
        },
    )?;
    selection.set_if(&[(
        Role::Compute,
        baseline.image(Role::Compute)?.sha256(),
        Choice::External(replacement),
    )])?;
    let plan = selection.verify(|role, name| {
        let image = selection.image(role).map_err(std::io::Error::other)?;
        let path = match image.source() {
            Source::Stock => stock.join(name),
            Source::G2cf => compute.join(name),
            Source::External(_) => caller.to_owned(),
        };
        let mut data = Vec::new();
        File::open(path)?
            .take(image.size() as u64 + 1)
            .read_to_end(&mut data)?;
        Ok(data)
    })?;

    if let Some(child_mode) = mode.strip_prefix("--child-") {
        let deployment = plan.check_deployment(root, stock)?;
        custom::preflight(&deployment)?;
        // Check that existing entry points refuse the different patch.
        if scheduler_program::preflight(true).is_ok() {
            return Err("standard profile unexpectedly accepted the external deployment".into());
        }
        println!("PASS alternate V5 configuration and standard-profile isolation");
        if child_mode == "round-trip" {
            // SAFETY: this example pins the exact audited, hardware-qualified
            // four-image combination. Its private parent, loader and registered
            // card lease must be controlled by the operator for the whole run.
            unsafe {
                custom::with_program_owner(&deployment, 16 << 20, false, |owner| {
                    let span = owner.layout().data().subspan(0, 8192)?;
                    let mut bytes = (0..8192)
                        .map(|i| ((i * 17 + (i >> 8)) & 255) as u8)
                        .collect::<Vec<_>>();
                    for _ in 0..2 {
                        owner.put_data(span, &bytes)?;
                        if owner.get_data(span)? != bytes {
                            return Err("alternate scheduler readback mismatch".into());
                        }
                        for b in &mut bytes {
                            *b = !*b;
                        }
                    }
                    println!(
                        "PASS alternate scheduler caps={:#x}, two exact 8192-byte round trips",
                        owner.scheduler_caps()
                    );
                    Ok(())
                })?;
            }
        }
        return Ok(());
    }

    let deployment = plan.stage(root, stock)?;
    println!("PASS private deployment, 1 alternate scheduler, 3 G2CF workers and 13 stock roles");
    if mode == "--stage" {
        return Ok(());
    }
    let mut child = Command::new(env::current_exe()?);
    child
        .arg(format!("--child-{}", &mode[2..]))
        .args(&args[1..]);
    deployment.configure(&mut child)?;
    if !child.status()?.success() {
        return Err("deployment child failed".into());
    }
    Ok(())
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() {
    eprintln!("the V5 SCAL adapter requires x86-64 Linux");
    std::process::exit(2)
}
