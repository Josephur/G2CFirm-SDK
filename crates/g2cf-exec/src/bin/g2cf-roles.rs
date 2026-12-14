// SPDX-License-Identifier: MIT OR Apache-2.0
//! Enumerate SCAL assignments only on explicit request.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().skip(1).collect::<Vec<_>>() != ["--stock"] {
        return Err("usage: g2cf-roles --stock (requires an exclusive lease)".into());
    }
    let roles = g2cf_exec::runtime::topology::stock()?;
    for r in &roles {
        println!(
            "ARC {:2} {} rank={} kind={} heartbeat={} block={}",
            r.core.id(),
            r.cluster,
            r.rank,
            r.kind,
            r.heartbeat,
            r.core.mapping_bytes()
        );
    }
    println!("PASS {} enabled ARCs", roles.len());
    Ok(())
}
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("SCAL discovery requires x86-64 Linux");
    std::process::exit(2)
}
