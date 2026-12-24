// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked single-MME replacement, retaining every stock NIC.
//! The parent verifies, stages and starts a child. Only --round-trip
//! uses a device. No caller-supplied executable image is admitted here.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::{
        firmware::{Base, Layout, MmeImage, Overrides, Source},
        runtime::{
            custom,
            dag::{DagConfig, MAX_COMPACT_WIDE_SHARED_BYTES, MAX_STOCK_WIDE_SHARED_BYTES},
        },
    };
    use std::{env, fs::File, io::Read, path::Path, process::Command};

    const USAGE: &str = "usage: custom_dag {--stage|--preflight|--round-trip} {stock|compact|reports|sram-b} STOCK_DIR MME_DIR DESTINATION [--wide] [--segmented] [--h6 TABLE]";
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [mode, variant, stock, mme, destination, extra @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let (extra, table) = match extra {
        [head @ .., flag, file] if flag == "--h6" => {
            let mut bytes = Vec::new();
            File::open(file)?
                .take(g2cf_exec::tpc::H6_BYTES + 1)
                .read_to_end(&mut bytes)?;
            (head, Some(bytes))
        }
        _ => (extra, None),
    };
    let h6 = table
        .as_deref()
        .map(|bytes| g2cf_exec::tpc::Coefficients::verify(g2cf_exec::tpc::H6_VERSION, bytes))
        .transpose()?;
    // Run from the part of a 224 MiB pool that the default pool lacks.
    let (wide, extra) = match extra {
        [flag, rest @ ..] if flag == "--wide" => (true, rest),
        _ => (false, extra),
    };
    let limit = match extra {
        [] => None,
        [flag] if flag == "--segmented" => Some(8 << 20),
        _ => return Err(USAGE.into()),
    };
    let mode = mode.to_str().ok_or(USAGE)?;
    if !matches!(
        mode,
        "--stage" | "--preflight" | "--round-trip" | "--child-preflight" | "--child-round-trip"
    ) {
        return Err(USAGE.into());
    }
    let variant = match variant.to_str() {
        Some("stock") => None,
        Some("compact") => Some(MmeImage::Compact),
        Some("reports") => Some(MmeImage::Reports),
        Some("sram-b") => Some(MmeImage::SramB),
        _ => return Err(USAGE.into()),
    };
    let mut policy = Overrides::new(variant.map_or(Base::Stock, Base::G2cfDag));
    policy.set_layout(Layout::FullSram);
    policy.set_wide_shared(wide);
    let (stock, mme, root) = (Path::new(stock), Path::new(mme), Path::new(destination));
    let plan = policy.verify(|role, name| {
        let image = policy.image(role).map_err(std::io::Error::other)?;
        let dir = match image.source() {
            Source::Stock => stock,
            Source::G2cf => mme,
            Source::External(_) => return Err(std::io::Error::other("unexpected external image")),
        };
        let mut data = Vec::new();
        File::open(dir.join(name))?
            .take(image.size() as u64 + 1)
            .read_to_end(&mut data)?;
        Ok(data)
    })?;
    if let Some(action) = mode.strip_prefix("--child-") {
        let deployment = plan.check_deployment(root, stock)?;
        if custom::dag_preflight(&deployment)? != variant {
            return Err("MME profile mismatch".into());
        }
        if custom::preflight(&deployment).is_ok() {
            return Err("V5 accepted a stock scheduler deployment".into());
        }
        println!("PASS DAG configuration {variant:?}, V5 rejected");
        if action == "round-trip" {
            // SAFETY: this example pins every role to either the installed
            // stock image or one qualified release MME. The operator must
            // protect the deployment and loader and hold an exclusive lease.
            let mut config = DagConfig::default();
            if wide {
                config.shared_bytes = match variant {
                    Some(_) => MAX_COMPACT_WIDE_SHARED_BYTES,
                    None => MAX_STOCK_WIDE_SHARED_BYTES,
                };
            }
            let mut session = unsafe {
                custom::open_dag(&deployment, config, limit, |_| {
                    Err("unexpected external NIC in release profile".into())
                })?
            };
            if limit.is_some() && session.hbm_segments().len() != 4 {
                return Err("expected four HBM segments".into());
            }
            if matches!(variant, Some(MmeImage::Reports | MmeImage::SramB)) {
                session.set_mme_completion_reports(true)?;
            }
            if let Some(data) = &h6 {
                session.install_h6(data)?;
                if !session.has_h6() {
                    return Err("H6 install was not retained".into());
                }
            }
            product(&mut session, variant.is_some(), wide)?;
            let segments = session.hbm_segments().len();
            session.close()?;
            println!(
                "PASS {variant:?} exact BF16 identity product, two inputs, guarded transfers, HBM segments={segments} H6={}",
                h6.is_some()
            );
        }
        return Ok(());
    }
    let deployment = plan.stage(root, stock)?;
    if mode == "--stage" {
        return Ok(());
    }
    let mut child = Command::new(env::current_exe()?);
    child
        .arg(format!("--child-{}", &mode[2..]))
        .args(&args[1..]);
    deployment.configure(&mut child)?;
    if !child.status()?.success() {
        return Err("DAG deployment child failed".into());
    }
    Ok(())
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn product(
    session: &mut g2cf_exec::runtime::dag::DagSession,
    compact: bool,
    wide: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::packets::dag::{CompactTrain, Node, Operation};
    use g2cf_mme_desc::{BLayout, Gemm, Input};
    use g2cf_proto::mme_indirect::G2cfMmeCompactSlot;

    const M: u32 = 32;
    const D: u32 = 256;
    const DATA: usize = (2 * M * D) as usize;
    const BANK: usize = (2 * D * D) as usize;
    const PAD: usize = 4096;
    const GUARD: u8 = 0xa5;
    let mut weights = vec![GUARD; BANK + 2 * PAD];
    weights[PAD..PAD + BANK].fill(0);
    for i in 0..D as usize {
        let off = PAD + 2 * i * (D as usize + 1);
        weights[off..off + 2].copy_from_slice(&0x3f80_u16.to_le_bytes());
    }
    let w = session.alloc_hbm(weights.len() as u64)?;
    let x = session.alloc_hbm((DATA + 2 * PAD) as u64)?;
    let y = session.alloc_hbm(x.bytes())?;
    session.upload(w, &weights)?;
    let (a, b, c) = (
        x.subspan(PAD as u64, DATA as u64)?,
        w.subspan(PAD as u64, BANK as u64)?,
        y.subspan(PAD as u64, DATA as u64)?,
    );
    let mut slots = [GUARD; 128];
    let route = if compact {
        slots[..4].copy_from_slice(
            &G2cfMmeCompactSlot {
                expert_id: 0,
                m_rows: M as u16,
            }
            .to_le_bytes(),
        );
        let r = session.alloc_compact_routes(128)?;
        session.upload(r, &slots)?;
        Some(r)
    } else {
        None
    };
    let free = session.free_command_pages();
    // Never run. They only move the checked program above the first 128 MiB.
    let mut below = Vec::new();
    if wide {
        const COUNT: usize = 60;
        let spare = session.alloc_hbm((COUNT * DATA) as u64)?;
        while session.total_command_pages() - session.free_command_pages() < (128 << 20) / 4096 {
            below.push(session.prepare(|_| {
                (0..COUNT)
                    .map(|i| {
                        let out = spare.subspan((i * DATA) as u64, DATA as u64)?;
                        let op = Gemm::contiguous(
                            M,
                            D,
                            D,
                            Input::Bf16,
                            a.address(),
                            b.address(),
                            out.address(),
                        )?;
                        Ok(Node {
                            op: Operation::Gemm(op),
                            after: vec![],
                        })
                    })
                    .collect()
            })?);
        }
    }
    let plan = session.prepare(|_| {
        let op = if let Some(r) = route {
            Operation::CompactMme(CompactTrain::with_layout(
                D,
                D,
                M,
                1,
                &[(1, Input::Bf16)],
                a,
                b,
                1,
                BANK as u32,
                c,
                r.subspan(0, 4)?,
                BLayout::Kn,
                [D, D, D],
            )?)
        } else {
            Operation::Gemm(Gemm::contiguous(
                M,
                D,
                D,
                Input::Bf16,
                a.address(),
                b.address(),
                c.address(),
            )?)
        };
        Ok(vec![Node { op, after: vec![] }])
    })?;
    for sign in [0u16, 0x8000] {
        let mut data = vec![GUARD; DATA + 2 * PAD];
        for (i, word) in data[PAD..PAD + DATA].chunks_exact_mut(2).enumerate() {
            word.copy_from_slice(&(sign | 0x3f80 | ((i + i / 251) & 127) as u16).to_le_bytes());
        }
        session.upload(x, &data)?;
        session.upload(y, &vec![GUARD; data.len()])?;
        session.run(&plan)?;
        session.verify_program(&plan)?;
        if session.download(y)? != data
            || session.download(x)? != data
            || session.download(w)? != weights
        {
            return Err("DAG data or guard mismatch".into());
        }
        if let Some(r) = route {
            if session.download(r)? != slots {
                return Err("DAG route mismatch".into());
            }
        }
    }
    // SCAL places the default pool at 0x5200_0000..0x5a00_0000 of the ARCs.
    let start = plan.command_span().address() as u32;
    println!("checked program at ARC address {start:#x}");
    if wide && start < 0x5a00_0000 {
        return Err("checked program is still in the default pool".into());
    }
    session.release(plan)?;
    for p in below {
        session.release(p)?;
    }
    if session.free_command_pages() != free {
        return Err("DAG command page leak".into());
    }
    Ok(())
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() {
    eprintln!("the DAG adapter requires x86-64 Linux");
    std::process::exit(2);
}
