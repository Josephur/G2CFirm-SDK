// SPDX-License-Identifier: MIT OR Apache-2.0
//! Isolated stock-scheduler Q0 evidence. The only submitted work is the
//! ordinary typed PDMA copy path. Queue mappings are used for reads only.

use super::super::{Device, Images, Port, Result, Session, control::RoleMapping, submit::Credits};
use super::queue::Retain;
use crate::pdma::capture::{
    BYTES, COMMANDS, Error, Evidence, Group, RANGES, TAIL, TAIL_FIRST, Trial, WORDS, check_stock,
    q0_offset,
};
use g2cf_proto::{
    pdma::{DCCM_QUEUE_POISON, PdmaWindow, Role},
    topology::ArcCore,
};
use std::{io::Write as _, path::Path};

const STOCK: &str = "/opt/habanalabs/engines_fw";

/// Verify the exact default firmware, override and dynamic libraries.
/// No stream is opened and no accelerator handle is requested.
pub fn preflight() -> Result<()> {
    check_stock(Path::new(STOCK))?;
    super::super::preflight()
}

/// Hold the original port, stream, CG and pinned storage across all reads.
/// A failed sample or unwind must never skip the final completion.
struct Flight<'a> {
    dev: &'a Device,
    port: &'a mut Port,
    credits: Credits,
}

impl Drop for Flight<'_> {
    fn drop(&mut self) {
        if let Err(e) = self.credits.settle(self.port, self.dev) {
            // Keep going even if the diagnostic pipe has closed.
            let _ = writeln!(std::io::stderr().lock(), "PDMA capture drain failed: {e}");
        }
    }
}

impl Flight<'_> {
    fn sample(&mut self, role: Role, map: &RoleMapping, words: &[u32]) -> Result<[[u32; TAIL]; 4]> {
        let mut samples = [[DCCM_QUEUE_POISON; TAIL]; 4];
        let offset = q0_offset(role) + (TAIL_FIRST as u32) * 4;
        let target = self
            .credits
            .published()
            .checked_add(COMMANDS as u64)
            .ok_or(Error::Group)?;
        // A failing submit may still have posted the doorbell. It is only
        // safe to hand off cleanup to Flight once Credits recorded it.
        let mut retain = Retain(Some(role));
        self.credits
            .issue(self.port, self.dev, words, COMMANDS as u32)?;
        retain.0 = None;
        for row in &mut samples {
            *row = map.read(offset);
        }
        self.credits.wait(self.port, self.dev, target)?;
        if self.port.state.current_value != target {
            return Err("PDMA capture completion drift".into());
        }
        Ok(samples)
    }
}

fn map(dev: &Device, role: Role) -> Result<RoleMapping> {
    let core = ArcCore::new(role.arc_id()).map_err(|_| "invalid PDMA role")?;
    let cluster = if role == Role::Rx {
        c"pdma_rx"
    } else {
        c"pdma_tx"
    };
    let status = super::super::topology::engine(dev, cluster, core)?;
    if status.kind != role.eng_type() {
        return Err("wrong PDMA engine type".into());
    }
    RoleMapping::open(dev, core)
}

fn plan(session: &Session, role: Role) -> Result<Trial> {
    let port = if role == Role::Tx {
        &session.tx
    } else {
        &session.rx
    };
    let state = port.state;
    // Credit admission also checks order, increment, depth, direct mode
    // and slaves. Tie the stream to this session's compute scheduler.
    Credits::new(state)?;
    if state.scheduler_handle != session.compute.state.scheduler_handle
        || state.sm >= 4
        || state.sm_base_addr != 0x1000_007f_fc10_0000 + (u64::from(state.sm) << 21)
        || state.tdr_enabled != 1
        || port.info.command_alignment != 256
        || port.info.submission_alignment != 1
        || session.staging.info.host_address.is_null()
    {
        return Err(Error::Group.into());
    }
    Ok(Trial::new(
        role,
        Group {
            index: state.index_in_scheduler,
            sm: state.sm,
            first: state.sos_base,
            depth: state.sos_num,
            current: state.current_value,
            watchdog: true,
        },
        PdmaWindow {
            base: session.staging.info.device_address,
            bytes: u32::try_from(session.staging.bytes)?,
            alignment: 4096,
        },
        PdmaWindow {
            base: session.hbm.address(),
            bytes: u32::try_from(session.hbm.bytes())?,
            alignment: 4096,
        },
    )?)
}

fn observe(
    session: &mut Session,
    role: Role,
    map: &RoleMapping,
) -> Result<std::result::Result<Evidence, Error>> {
    let trial = plan(session, role)?;
    let port = if role == Role::Tx {
        &mut session.tx
    } else {
        &mut session.rx
    };
    // Exactly one nine-word host packet precedes this three-packet burst.
    if port.info.current_pi != 36 {
        return Err("unexpected PDMA setup stream position".into());
    }
    let commands = trial.scheduler_words(port.builder()?)?;
    let before = map.read::<WORDS>(q0_offset(role));
    if before != [DCCM_QUEUE_POISON; WORDS] {
        return Err(Error::Dirty.into());
    }
    let samples = {
        let credits = Credits::new(port.state)?;
        let mut pending = Flight {
            dev: &session.dev,
            port,
            credits,
        };
        pending.sample(role, map, &commands)?
    };
    let after = map.read::<WORDS>(q0_offset(role));
    if after != [DCCM_QUEUE_POISON; WORDS] {
        return Err(Error::Dirty.into());
    }
    // A consecutive pair can precede or follow a transition. Never splice
    // words from different times or retry a submission to manufacture proof.
    let mut result = Err(Error::Invisible);
    for pair in samples.windows(2) {
        match trial.verify_tail(&before, &pair[0], &pair[1], &after) {
            Ok(evidence) => return Ok(Ok(evidence)),
            Err(Error::Invisible) => (),
            Err(_) if result == Err(Error::Transient) => (),
            Err(err) => result = Err(err),
        }
    }
    Ok(result)
}

fn staging(session: &mut Session) -> Result<&mut [u8]> {
    let ptr = session.staging.info.host_address.cast::<u8>();
    if session.staging.bytes != BYTES as u64 || ptr.is_null() {
        return Err(Error::Bounds.into());
    }
    // SAFETY: Device::allocate verified the complete pinned host mapping.
    // The exclusive borrow is taken only before submit or after a synchronous
    // drain. No slice survives the next mutable session borrow.
    Ok(unsafe { std::slice::from_raw_parts_mut(ptr, BYTES) })
}

fn pattern() -> Vec<u8> {
    let mut data = vec![0; BYTES];
    for (n, (offset, size)) in RANGES.into_iter().enumerate() {
        for (i, byte) in data[offset..offset + size].iter_mut().enumerate() {
            *byte = (i ^ (i >> 7) ^ (i >> 15) ^ (53 * n + 37)) as u8;
        }
    }
    data
}

fn exercise(session: &mut Session) -> Result<[Evidence; 2]> {
    // Recheck the installed triple after scal_init and before any role
    // mapping. The stock runtime forbids replacement image paths.
    check_stock(Path::new(STOCK))?;
    let tx = map(&session.dev, Role::Tx)?;
    let rx = map(&session.dev, Role::Rx)?;
    if session.tx.info.current_pi != 0 || session.rx.info.current_pi != 0 {
        return Err("expected unused PDMA streams".into());
    }
    let tx_plan = plan(session, Role::Tx)?;
    let rx_plan = plan(session, Role::Rx)?;
    tx_plan.scheduler_words(session.tx.builder()?)?;
    rx_plan.scheduler_words(session.rx.builder()?)?;
    let mut expected = vec![0xa7; BYTES];
    super::stock_upload(session, &expected)?;
    let source = pattern();
    staging(session)?.copy_from_slice(&source);
    let tx_seen = observe(session, Role::Tx, &tx)?;
    if staging(session)? != source {
        return Err("H2D modified the pinned source".into());
    }
    for (offset, size) in RANGES {
        expected[offset..offset + size].copy_from_slice(&source[offset..offset + size]);
    }
    if super::stock_download(session)? != expected {
        return Err("H2D payload or HBM guard mismatch".into());
    }
    staging(session)?.fill(0x5d);
    let rx_seen = observe(session, Role::Rx, &rx)?;
    let mut host = vec![0x5d; BYTES];
    for (offset, size) in RANGES {
        host[offset..offset + size].copy_from_slice(&source[offset..offset + size]);
    }
    if staging(session)? != host || super::stock_download(session)? != expected {
        return Err("D2H payload, pinned guard or HBM source mismatch".into());
    }
    // No raw command, memory address or arbitrary observed field escapes.
    match (tx_seen, rx_seen) {
        (Ok(tx), Ok(rx)) => Ok([tx, rx]),
        (tx, rx) => Err(format!(
            "guarded transfers complete, Q0 evidence inconclusive: TX {tx:?}, RX {rx:?}"
        )
        .into()),
    }
}

/// Opt-in, exclusive stock workload. Both directions must yield an exact
/// attributed sample, successful retirement, payloads, guards and clean close.
pub fn run() -> Result<[Evidence; 2]> {
    check_stock(Path::new(STOCK))?;
    let mut session = Session::acquire_sized(Images::Stock, BYTES as u64, 4096)?;
    let result = exercise(&mut session);
    session.dev.finish(result)
}

/// Stock-only capture on the distinct, force-ordered user device copy CG.
/// The final command is either two HBM copies or two identical byte fills.
pub fn run_device(fill: bool) -> Result<()> {
    use crate::pdma::device::{Operation, SIZE};
    check_stock(Path::new(STOCK))?;
    let op = if fill {
        Operation::Fill(0xaa)
    } else {
        Operation::Copy
    };
    let mut session = Session::acquire_sized(Images::Stock, SIZE.into(), 4096)?;
    let result = exercise_device(&mut session, op);
    session.dev.finish(result)?;
    println!(
        "PASS stock RX Q0 {op:?} first_word=24 transfers=2 CG=12 slot=3, exact 64 MiB payload and guards, CG/TDR, close"
    );
    Ok(())
}

fn exercise_device(session: &mut Session, op: crate::pdma::device::Operation) -> Result<()> {
    use super::queue::{device_port, verify_watchdog};
    use crate::pdma::device as d;
    check_stock(Path::new(STOCK))?;
    let map = map(&session.dev, Role::Rx)?;
    let mut port = device_port(session)?;
    let hbm = PdmaWindow {
        base: session.hbm.address(),
        bytes: u32::try_from(session.hbm.bytes())?,
        alignment: 128,
    };
    let (setup, burst) = d::probe_words(hbm, op)?;
    let (input, expected) = d::fixture(op);
    let empty = || map.read::<WORDS>(q0_offset(Role::Rx));
    if empty() != [DCCM_QUEUE_POISON; WORDS] {
        return Err(Error::Dirty.into());
    }
    super::stock_upload(session, &input)?;
    {
        let mut credits = Credits::new(port.state)?;
        let mut retain = Retain(Some(Role::Rx));
        credits.issue(&mut port, &session.dev, &setup, 1)?;
        let mut pending = Flight {
            dev: &session.dev,
            port: &mut port,
            credits,
        };
        retain.0 = None;
        pending.credits.wait(pending.port, pending.dev, 1)?;
    }
    let before = empty();
    if port.info.current_pi != 36
        || port.state.current_value != 1
        || before != [DCCM_QUEUE_POISON; WORDS]
    {
        return Err("stock PDMA setup mismatch".into());
    }
    let samples = {
        let credits = Credits::new(port.state)?;
        let mut pending = Flight {
            dev: &session.dev,
            port: &mut port,
            credits,
        };
        pending.sample(Role::Rx, &map, &burst)?
    };
    let after = empty();
    let seen = d::verify_probe(hbm, op, &before, &samples, &after);
    verify_watchdog(&session.dev, &port, Role::Rx, 4)?;
    if super::stock_download(session)? != expected {
        return Err("stock D2D or fill data, source or guard mismatch".into());
    }
    verify_watchdog(&session.dev, &session.tx, Role::Tx, 8)?;
    verify_watchdog(&session.dev, &session.rx, Role::Rx, 8)?;
    seen.map_err(|e| {
        format!("stock D2D bytes and guards correct, inconclusive Q0 evidence {e:?}").into()
    })
}
