// SPDX-License-Identifier: MIT OR Apache-2.0
//! Leased check of choosing a session size from the measured HBM pools.
//! Each run opens the device exactly once.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::runtime::dag::{
        DagCandidate, DagConfig, DagSession, HBM_APERTURE_BYTES, MAX_COMPACT_SHARED_BYTES,
        MAX_COMPACT_WIDE_SHARED_BYTES, MAX_STOCK_SHARED_BYTES, MAX_STOCK_WIDE_SHARED_BYTES,
    };
    use std::time::Instant;

    const USAGE: &str =
        "usage: hbm_choice {stock|reports} {--fallback|--none|--shared|--boundary FREE_BYTES} [--segmented]";
    const PAGE: u64 = 4096;
    const BLOCK: u64 = 1 << 20;
    // Valid offline, but larger than the memory of any HL-225.
    const TOO_LARGE: u64 = HBM_APERTURE_BYTES / 4;
    const CAP: u64 = 24 << 30;

    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    let (args, cap) = match args.as_slice() {
        [head @ .., "--segmented"] => (head, Some(CAP)),
        all => (all, None),
    };
    let (image, sizes): (_, Vec<u64>) = match args {
        [image, "--fallback"] => (*image, vec![TOO_LARGE, TOO_LARGE / 2, 32 << 30, 16 << 30]),
        [image, "--none"] => (*image, vec![TOO_LARGE, TOO_LARGE / 2]),
        // The largest arena of the wide SCAL override, then of the default one.
        [image, "--shared"] => (*image, vec![16 << 30; 2]),
        // One page apart, leaving from nothing to 8 MiB for private storage.
        [image, "--boundary", free] => {
            let free: u64 = free.parse()?;
            let top = free / PAGE * PAGE;
            (*image, (0..2048).map(|i| top - i * PAGE).collect())
        }
        _ => return Err(USAGE.into()),
    };
    let shared = match (args[1], image) {
        ("--shared", "stock") => [MAX_STOCK_WIDE_SHARED_BYTES, MAX_STOCK_SHARED_BYTES],
        ("--shared", _) => [MAX_COMPACT_WIDE_SHARED_BYTES, MAX_COMPACT_SHARED_BYTES],
        _ => [DagConfig::default().shared_bytes; 2],
    };
    let offers: Vec<_> = sizes
        .iter()
        .enumerate()
        .map(|(i, &hbm_bytes)| DagCandidate {
            config: DagConfig {
                hbm_bytes,
                shared_bytes: shared[i.min(1)],
            },
            max_segment_bytes: cap,
        })
        .collect();
    let start = Instant::now();
    let opened = match image {
        "stock" => DagSession::open_choosing(&offers),
        "reports" => DagSession::open_compact_mme_reports_choosing(&offers),
        _ => return Err(USAGE.into()),
    };
    if args[1] == "--none" {
        return match opened {
            Err(e) if e.to_string().starts_with("no DAG session candidate fits") => {
                println!("PASS {image} refused: {e}");
                Ok(())
            }
            Err(e) => Err(e),
            Ok(_) => Err("oversized candidates unexpectedly opened".into()),
        };
    }
    let (mut session, index, free) = opened?;
    let open = start.elapsed();
    let hbm_bytes = sizes[index];
    if session.hbm_capacity() != hbm_bytes || session.hbm_remaining() != hbm_bytes {
        return Err("session capacity differs from the chosen candidate".into());
    }
    let wide = free.hbm_shared >= 224 << 20;
    if session.shared_bytes() != shared[index.min(1)]
        || (args[1] == "--shared" && index != usize::from(!wide))
    {
        return Err(format!("unexpected arena of candidate {index}").into());
    }
    if args[1] == "--fallback" && index != 2 {
        return Err(format!("expected candidate 2, got {index}").into());
    }
    // Write both ends of every segment, then read everything back.
    let segments = session.hbm_segments().len();
    let mut ends = Vec::new();
    while session.hbm_max_alloc() >= 2 * BLOCK {
        ends.push(session.alloc_hbm(BLOCK)?);
        let middle = session
            .hbm_max_alloc()
            .min(cap.unwrap_or(hbm_bytes) - BLOCK)
            - BLOCK;
        if middle > 0 {
            session.alloc_hbm(middle)?;
        }
        ends.push(session.alloc_hbm(BLOCK)?);
    }
    let pattern = |seed: usize| -> Vec<u8> {
        (0..BLOCK as usize)
            .map(|i| (i.wrapping_mul(31) ^ (i >> 8) ^ seed.wrapping_mul(97)) as u8)
            .collect()
    };
    for (i, &buffer) in ends.iter().enumerate() {
        session.upload(buffer, &pattern(i))?;
    }
    for (i, &buffer) in ends.iter().enumerate() {
        if session.download(buffer)? != pattern(i) {
            return Err(format!("HBM block {i} differs").into());
        }
    }
    let session_shared = session.shared_bytes();
    session.close()?;
    println!(
        "PASS {image} {} candidate={index}/{} hbm={hbm_bytes} shared={} segments={segments} blocks={} free_global_hbm={} free_hbm_shared={} unused={} open={open:?}",
        args[1],
        sizes.len(),
        session_shared,
        ends.len(),
        free.global_hbm,
        free.hbm_shared,
        free.global_hbm - hbm_bytes
    );
    Ok(())
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("Direct-SCAL requires Linux x86_64");
    std::process::exit(1);
}
