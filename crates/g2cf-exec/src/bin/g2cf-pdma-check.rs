// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline Stage-5 PDMA firmware image, override, and placement checker.
//! Performs zero accelerator access.

use g2cf_exec::pdma::{
    COMPUTE_STREAM_ROUTING, OVERRIDE_BOTH_JSON, OVERRIDE_RX_JSON, OVERRIDE_TX_JSON,
    audit_device_queue_image, audit_packed_image, audit_stock_queue_image,
    audit_tx_reduce_receipt_image, placement,
};
use g2cf_proto::pdma::Role;
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Profile {
    Direct,
    Stock,
    Device,
    TxReduceReceipt,
}

fn binary_name(role: Role, profile: Profile) -> &'static str {
    if profile == Profile::TxReduceReceipt && role == Role::Tx {
        "eng_g2cf_pdma_tx_reduce_fp32_add_receipt"
    } else {
        placement(role).g2cf_binary
    }
}

fn audit_file(path: &PathBuf, role: Role, profile: Profile) -> Result<(), String> {
    let metadata = path.metadata().map_err(|e| e.to_string())?;
    if !metadata.is_file() || metadata.len() != 0x4802c {
        return Err("expected a regular, complete PDMA image".into());
    }
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let info = match profile {
        Profile::Stock => audit_stock_queue_image(&bytes, role)?,
        Profile::Direct => audit_packed_image(&bytes, role)?,
        Profile::Device if role == Role::Rx => audit_device_queue_image(&bytes)?,
        Profile::Device => return Err("GPQ2 is RX-only".into()),
        Profile::TxReduceReceipt if role == Role::Tx => audit_tx_reduce_receipt_image(&bytes)?,
        Profile::TxReduceReceipt => {
            return Err("TX FP32 ADD receipt-ordered reduction is TX-only".into());
        }
    };
    let p = placement(role);
    println!(
        "PASS {:?} ({} / ARC {}): {} bytes, magic={:#010x}, abi={}, caps={:#x}, ctrl={:#x}, reset={:#x}, trap={:#x}",
        role,
        binary_name(role, profile),
        p.arc_cpu_id,
        info.total_bytes,
        info.magic,
        info.abi,
        info.caps,
        info.ctrl_offset,
        info.reset_vector,
        info.trap_vector,
    );
    Ok(())
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let mut rx_path: Option<PathBuf> = None;
    let mut tx_path: Option<PathBuf> = None;
    let mut profile = Profile::Direct;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--stock" if profile == Profile::Direct => profile = Profile::Stock,
            "--device" if profile == Profile::Direct => profile = Profile::Device,
            "--tx-reduce-receipt" if profile == Profile::Direct => {
                profile = Profile::TxReduceReceipt
            }
            "--rx" | "--tx" => {
                let Some(path) = args.next().filter(|p| !p.starts_with("--")) else {
                    eprintln!("missing image path for {arg}");
                    return ExitCode::from(2);
                };
                let target = if arg == "--rx" {
                    &mut rx_path
                } else {
                    &mut tx_path
                };
                if target.replace(PathBuf::from(path)).is_some() {
                    eprintln!("duplicate {arg}");
                    return ExitCode::from(2);
                }
            }
            "-h" | "--help" => {
                println!(
                    "usage: g2cf-pdma-check [--stock] [--rx RX.bin] [--tx TX.bin]\n       g2cf-pdma-check --device --rx RX.bin\n       g2cf-pdma-check --tx-reduce-receipt --tx TX_REDUCE_RECEIPT.bin"
                );
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown argument: {other}");
                return ExitCode::from(2);
            }
        }
    }

    for role in [Role::Rx, Role::Tx] {
        let p = placement(role);
        println!(
            "Topology {:?}: engine={} cluster={} (idx={}) stock={} g2cf={} arc={} eng_type={} dccm={:#018x} queues={}",
            role,
            p.engine_name,
            p.cluster_name,
            p.cluster_index_1_24_2,
            p.stock_binary,
            binary_name(role, profile),
            p.arc_cpu_id,
            p.eng_type,
            p.dccm_addr,
            p.queues.len(),
        );
    }
    println!(
        "Stream sets: {} compute PDMA stream sets; embedded overrides: both={}B rx={}B tx={}B",
        COMPUTE_STREAM_ROUTING.len(),
        OVERRIDE_BOTH_JSON.len(),
        OVERRIDE_RX_JSON.len(),
        OVERRIDE_TX_JSON.len(),
    );

    let mut failed = false;
    if profile == Profile::Stock && rx_path.is_none() && tx_path.is_none() {
        eprintln!("--stock requires a GPQ1 image to check");
        return ExitCode::from(2);
    }
    if profile == Profile::Device && (rx_path.is_none() || tx_path.is_some()) {
        eprintln!("--device requires only --rx for GPQ2. Check its GPQ1 peer with --stock --tx");
        return ExitCode::from(2);
    }
    if profile == Profile::TxReduceReceipt && (tx_path.is_none() || rx_path.is_some()) {
        eprintln!(
            "--tx-reduce-receipt requires only --tx for the opt-in receipt-ordered TX FP32 ADD image"
        );
        return ExitCode::from(2);
    }
    for (role, path) in [(Role::Rx, rx_path), (Role::Tx, tx_path)] {
        let Some(p) = path else { continue };
        if let Err(e) = audit_file(&p, role, profile) {
            eprintln!("FAIL {role:?} {}: {e}", p.display());
            failed = true;
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
