// SPDX-License-Identifier: MIT OR Apache-2.0
//! Isolated `--repeat-sweep` case matrix, independent reference memory model,
//! watermark/guard verification, and exact generation/op/fragment accounting.

use super::{
    D2D_HALF_BYTES, DATA_BYTES, GATE_SOB, PAGE, RECEIPT_SOB, Result, Role,
    flight::{CompletedFlight, GatePlan, OwnerBackend, execute_ring},
};
use crate::pdma::RingBuilder;
use g2cf_proto::pdma::{Desc, Direction, Ring};

const FILL_BYTE: u8 = 0xa5;
const FILL_WORD: u64 = u64::from_le_bytes([FILL_BYTE; 8]);
const LEAD_GUARD: u32 = PAGE;
const D2D_DST_BASE: u32 = D2D_HALF_BYTES + LEAD_GUARD;

/// Fill `buf` with position-dependent, salt-unique 32-bit words so every
/// 4-byte word across lanes, gaps, and guards is distinct.
pub(super) fn fill_pattern(buf: &mut [u8], salt: u32) {
    for (i, word) in buf.chunks_exact_mut(4).enumerate() {
        let w = salt
            .wrapping_add((i as u32).wrapping_mul(0x9e37_79b9))
            .rotate_left(11)
            ^ 0xa5a5_5a5a;
        word.copy_from_slice(&w.to_le_bytes());
    }
}

pub(super) fn fill_inverted(dst: &mut [u8], src: &[u8]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = !s;
    }
}

/// Independent reference model of `upstream main.c:run_ring`
/// for `executed_repeats` (`0..=ring.repeat`). Modifies only the exact target
/// bytes in `host` or `hbm` so any spillover into guards, stride gaps, or
/// cancelled suffix lanes is immediately observable.
pub(super) fn apply_ring_model(
    ring: &Ring,
    executed_repeats: u32,
    host_base: u64,
    hbm_base: u64,
    host: &mut [u8],
    hbm: &mut [u8],
) -> Result<()> {
    if executed_repeats > ring.repeat
        || host.len() != DATA_BYTES as usize
        || hbm.len() != DATA_BYTES as usize
    {
        return Err("invalid ring model parameters".into());
    }
    for k in 0..executed_repeats {
        for i in 0..ring.count as usize {
            let d = ring.entry[i];
            let dir = d.direction().map_err(|_| "model direction")?;
            let src = d
                .src
                .wrapping_add(u64::from(k) * u64::from(ring.src_stride));
            let dst = d
                .dst
                .wrapping_add(u64::from(k) * u64::from(ring.dst_stride));
            let len = d.bytes as usize;
            if d.is_memset() {
                let off = usize::try_from(dst.checked_sub(hbm_base).ok_or("model fill dst")?)?;
                let fill = d.src.to_le_bytes();
                for (j, byte) in hbm[off..off + len].iter_mut().enumerate() {
                    *byte = fill[j & 7];
                }
            } else {
                match dir {
                    Direction::Host2Dev => {
                        let s =
                            usize::try_from(src.checked_sub(host_base).ok_or("model h2d src")?)?;
                        let t = usize::try_from(dst.checked_sub(hbm_base).ok_or("model h2d dst")?)?;
                        hbm[t..t + len].copy_from_slice(&host[s..s + len]);
                    }
                    Direction::Dev2Host => {
                        let s = usize::try_from(src.checked_sub(hbm_base).ok_or("model d2h src")?)?;
                        let t =
                            usize::try_from(dst.checked_sub(host_base).ok_or("model d2h dst")?)?;
                        host[t..t + len].copy_from_slice(&hbm[s..s + len]);
                    }
                    Direction::Dev2Dev => {
                        let s = usize::try_from(src.checked_sub(hbm_base).ok_or("model d2d src")?)?;
                        let t = usize::try_from(dst.checked_sub(hbm_base).ok_or("model d2d dst")?)?;
                        hbm.copy_within(s..s + len, t);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Independent generation, op, and fragment ledger for both workers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Ledger {
    pub tx_seq: u32,
    pub tx_ops: u32,
    pub tx_chunks: u32,
    pub rx_seq: u32,
    pub rx_ops: u32,
    pub rx_chunks: u32,
}

impl Ledger {
    fn record_data(&mut self, role: Role, flight: &CompletedFlight) -> Result<()> {
        let (seq, ops, chunks) = match role {
            Role::Tx => (&mut self.tx_seq, &mut self.tx_ops, &mut self.tx_chunks),
            Role::Rx => (&mut self.rx_seq, &mut self.rx_ops, &mut self.rx_chunks),
        };
        *seq = seq.checked_add(1).ok_or("seq overflow")?;
        *ops = ops.checked_add(flight.ops).ok_or("ops overflow")?;
        *chunks = chunks.checked_add(flight.chunks).ok_or("chunks overflow")?;
        if flight.ctrl.seq != *seq
            || flight.ctrl.ack != *seq
            || flight.ctrl.completed_ops != *ops
            || flight.ctrl.issued_chunks != *chunks
            || flight.ctrl.queue_cmds != 0
            || flight.ctrl.credit_returns != 0
        {
            return Err(format!(
                "PDMA {role:?} ledger mismatch: got seq={} ack={} ops={} chunks={}, expected seq={seq} ops={ops} chunks={chunks}",
                flight.ctrl.seq,
                flight.ctrl.ack,
                flight.ctrl.completed_ops,
                flight.ctrl.issued_chunks
            )
            .into());
        }
        Ok(())
    }

    fn record_gate_tickets(&mut self, driver: Role, ticket_count: u32) -> Result<()> {
        let (seq, ops, chunks) = match driver {
            Role::Tx => (&mut self.tx_seq, &mut self.tx_ops, &mut self.tx_chunks),
            Role::Rx => (&mut self.rx_seq, &mut self.rx_ops, &mut self.rx_chunks),
        };
        *seq = seq.checked_add(ticket_count).ok_or("gate seq overflow")?;
        *ops = ops.checked_add(ticket_count).ok_or("gate ops overflow")?;
        *chunks = chunks
            .checked_add(ticket_count)
            .ok_or("gate chunks overflow")?;
        Ok(())
    }

    fn verify_final<B: OwnerBackend>(&self, backend: &B) -> Result<()> {
        for (role, seq, ops, chunks) in [
            (Role::Tx, self.tx_seq, self.tx_ops, self.tx_chunks),
            (Role::Rx, self.rx_seq, self.rx_ops, self.rx_chunks),
        ] {
            let c = backend.read_ctrl(role);
            if !c.is_ready_for(role)
                || c.seq != seq
                || c.ack != seq
                || c.completed_ops != ops
                || c.issued_chunks != chunks
                || c.queue_cmds != 0
                || c.credit_returns != 0
            {
                return Err(format!(
                    "PDMA {role:?} final watermark mismatch: {c:x?}, expected seq={seq} ops={ops} chunks={chunks}"
                )
                .into());
            }
        }
        if backend.all_counters() != [0; 8] {
            return Err(format!(
                "PDMA final SM2 counters not idle: {:?}",
                backend.all_counters()
            )
            .into());
        }
        Ok(())
    }
}

fn gate_ticket_count(plan: GatePlan, repeat: u32) -> u32 {
    match plan {
        GatePlan::None => 0,
        GatePlan::PreSetSingle | GatePlan::PreSetCancel => 1,
        GatePlan::OrderedAll => repeat,
        GatePlan::OrderedCancelAfter(prefix) => prefix + 1,
    }
}

#[derive(Clone, Copy)]
struct RingParams {
    role: Role,
    repeat: u32,
    initial: u32,
    gated: bool,
    chunk_bytes: u32,
    src_stride: u32,
    dst_stride: u32,
}

fn build_data_ring<B: OwnerBackend>(
    backend: &B,
    params: RingParams,
    descs: &[Desc],
) -> Result<Ring> {
    let seq = backend
        .last_ctrl(params.role)
        .ack
        .checked_add(1)
        .ok_or("generation overflow")?;
    let mut b = RingBuilder::new(params.role, seq)
        .hbm_window(backend.hbm_dev_addr(), DATA_BYTES, 128)
        .host_window(backend.host_dev_addr(), DATA_BYTES, 128)
        .repeat(params.repeat)
        .initial_sob(params.initial)
        .chunk_bytes(params.chunk_bytes)
        .strides(params.src_stride, params.dst_stride);
    if params.gated {
        b = b.gate_sob(GATE_SOB);
    }
    for &d in descs {
        b = b.push(d).map_err(|e| format!("PDMA repeat push {e:?}"))?;
    }
    b.build()
        .map_err(|e| format!("PDMA repeat ring build {e:?}").into())
}

// A single shape is used for all three directions. The gate and
// completion rules are independent of the source/destination layout.
#[derive(Clone, Copy)]
struct Shape {
    bytes: u32,
    repeat: u32,
    src_stride: u32,
    dst_stride: u32,
    chunk: u32,
    delta: u32,
}

const CONTIGUOUS: Shape = Shape {
    bytes: PAGE,
    repeat: 4,
    src_stride: PAGE,
    dst_stride: PAGE,
    chunk: 0,
    delta: 1,
};
const FRAGMENTED: Shape = Shape {
    bytes: PAGE + 128,
    repeat: 4,
    src_stride: 2 * PAGE,
    dst_stride: 2 * PAGE,
    chunk: PAGE,
    delta: 2,
};
const BROADCAST: Shape = Shape {
    src_stride: 0,
    dst_stride: 2 * PAGE,
    ..CONTIGUOUS
};
const ONE: Shape = Shape {
    bytes: 2 * PAGE,
    repeat: 1,
    src_stride: 0,
    dst_stride: 0,
    chunk: PAGE,
    delta: 1,
};

fn transfer(dir: Direction, src: u64, dst: u64, bytes: u32, delta: u32) -> Desc {
    Desc {
        src,
        dst,
        bytes,
        flags: Desc::make_flags(dir, false, false, 0),
        sob: RECEIPT_SOB,
        delta,
    }
}

fn fill(dst: u64, bytes: u32, delta: u32, no_frag: bool) -> Desc {
    Desc {
        src: FILL_WORD,
        dst,
        bytes,
        flags: Desc::make_flags(Direction::Dev2Dev, true, no_frag, 0),
        sob: RECEIPT_SOB,
        delta,
    }
}

struct Sweep<'a, B> {
    backend: &'a mut B,
    ledger: Ledger,
    hbm: Vec<u8>,
    host: Vec<u8>,
    scratch: Vec<u8>,
}

impl<B: OwnerBackend> Sweep<'_, B> {
    // Control transfers are unfragmented, ungated and always cover the
    // entire data window, including both guards and all holes.
    fn control(&mut self, role: Role) -> Result<()> {
        let h = self.backend.host_dev_addr();
        let d = self.backend.hbm_dev_addr();
        let desc = match role {
            Role::Tx => {
                self.backend.put_host(&self.hbm)?;
                transfer(Direction::Host2Dev, h, d, DATA_BYTES, 1)
            }
            Role::Rx => {
                fill_inverted(&mut self.scratch, &self.hbm);
                self.backend.put_host(&self.scratch)?;
                transfer(Direction::Dev2Host, d, h, DATA_BYTES, 1)
            }
        };
        let ring = build_data_ring(
            self.backend,
            RingParams {
                role,
                repeat: 1,
                initial: 0,
                gated: false,
                chunk_bytes: 0,
                src_stride: 0,
                dst_stride: 0,
            },
            &[desc],
        )?;
        let completed = execute_ring(self.backend, role, &ring, GatePlan::None, true)?;
        self.ledger.record_data(role, &completed)?;
        self.backend.verify_host(&self.hbm)
    }

    fn seed(&mut self, salt: u32) -> Result<()> {
        fill_pattern(&mut self.hbm, salt);
        self.control(Role::Tx)?;
        self.control(Role::Rx)
    }

    fn run(
        &mut self,
        label: &str,
        salt: u32,
        dir: Direction,
        shape: Shape,
        plan: GatePlan,
        initial: u32,
    ) -> Result<()> {
        use Direction::{Dev2Dev, Dev2Host, Host2Dev};
        let Shape {
            bytes,
            repeat,
            src_stride,
            dst_stride,
            chunk,
            delta,
        } = shape;
        let h = self.backend.host_dev_addr();
        let d = self.backend.hbm_dev_addr();
        let start = u64::from(LEAD_GUARD);
        let second = d + u64::from(D2D_DST_BASE);
        let (role, name, seed, desc) = match dir {
            Host2Dev => (
                Role::Tx,
                "h2d",
                0x1111_0001,
                transfer(dir, h + start, d + start, bytes, delta),
            ),
            Dev2Host => (
                Role::Rx,
                "d2h",
                0x3333_0003,
                transfer(dir, d + start, h + start, bytes, delta),
            ),
            Dev2Dev => (
                Role::Rx,
                "d2d",
                0x4444_0004,
                transfer(dir, d + start, second, bytes, delta),
            ),
        };
        if initial == 0 {
            self.seed(salt ^ seed)?;
        }
        if dir == Host2Dev {
            fill_pattern(&mut self.host, salt ^ 0x2222_0002);
        } else {
            fill_inverted(&mut self.host, &self.hbm);
        }
        self.backend.put_host(&self.host)?;
        let ring = build_data_ring(
            self.backend,
            RingParams {
                role,
                repeat,
                initial,
                gated: plan != GatePlan::None,
                chunk_bytes: chunk,
                src_stride,
                dst_stride,
            },
            &[desc],
        )?;
        let before = self.backend.last_ctrl(role);
        let flight = execute_ring(self.backend, role, &ring, plan, true)?;
        self.ledger.record_data(role, &flight)?;
        self.ledger.record_gate_tickets(
            super::flight::peer_role(role),
            gate_ticket_count(plan, repeat),
        )?;
        if flight.repeats == 0
            && (flight.ctrl.last_bytes != before.last_bytes
                || flight.ctrl.last_source != before.last_source
                || flight.ctrl.last_sob != RECEIPT_SOB)
        {
            return Err(format!(
                "{name}-{label} zero-work cancellation changed the last operation"
            )
            .into());
        }
        apply_ring_model(&ring, flight.repeats, h, d, &mut self.host, &mut self.hbm)?;
        self.backend.verify_host(&self.host)?;
        self.control(Role::Rx)?;
        println!(
            "PASS PDMA repeat {name}-{label} repeat={}/{repeat} bytes={bytes} strides=({src_stride},{dst_stride}) chunk={chunk} ops={} chunks={} sob={}",
            flight.repeats,
            flight.ops,
            flight.chunks,
            flight.counters[super::RECEIPT_SLOT]
        );
        Ok(())
    }

    // Exercise both fragmented fill and the NO_FRAG override on a mixed
    // ring. The latter chains the retained physical value 9 into an upload.
    fn fills(&mut self) -> Result<()> {
        let h = self.backend.host_dev_addr();
        let d = self.backend.hbm_dev_addr();
        let dst = d + u64::from(D2D_DST_BASE);
        self.seed(0x3004 ^ 0x4444_0004)?;
        let params = RingParams {
            role: Role::Rx,
            repeat: 4,
            initial: 0,
            gated: false,
            chunk_bytes: PAGE,
            src_stride: 0,
            dst_stride: 2 * PAGE,
        };
        let ring = build_data_ring(self.backend, params, &[fill(dst, PAGE + 128, 1, false)])?;
        let flight = execute_ring(self.backend, Role::Rx, &ring, GatePlan::None, true)?;
        self.ledger.record_data(Role::Rx, &flight)?;
        self.backend.verify_host(&self.hbm)?;
        apply_ring_model(&ring, flight.repeats, h, d, &mut self.host, &mut self.hbm)?;
        self.control(Role::Rx)?;
        println!(
            "PASS PDMA repeat d2d-strided-fill-frag ops={} chunks={} sob={}",
            flight.ops,
            flight.chunks,
            flight.counters[super::RECEIPT_SLOT]
        );

        self.seed(0x5555_0009)?;
        let mixed = [
            transfer(
                Direction::Dev2Dev,
                d + u64::from(LEAD_GUARD),
                dst,
                PAGE + 128,
                1,
            ),
            fill(dst + u64::from(4 * PAGE), 2 * PAGE, 2, true),
        ];
        let ring = build_data_ring(
            self.backend,
            RingParams {
                repeat: 3,
                dst_stride: 0,
                ..params
            },
            &mixed,
        )?;
        let flight = execute_ring(self.backend, Role::Rx, &ring, GatePlan::None, false)?;
        self.ledger.record_data(Role::Rx, &flight)?;
        self.backend.verify_host(&self.hbm)?;
        if flight.ops != 6 || flight.chunks != 9 || flight.counters[super::RECEIPT_SLOT] != 9 {
            return Err("PDMA mixed ring accounting mismatch".into());
        }
        apply_ring_model(&ring, flight.repeats, h, d, &mut self.host, &mut self.hbm)?;
        // These two writes target the second half. The chained upload
        // writes only the first half. The readback checks both together.
        println!(
            "PASS PDMA repeat multi-desc-repeat count=2 repeat=3 ops=6 chunks=9 sob=9 retained"
        );
        let chained = Shape {
            bytes: PAGE,
            repeat: 2,
            chunk: 0,
            ..FRAGMENTED
        };
        self.run(
            "chained-nonzero-initial",
            0x5555_000a,
            Direction::Host2Dev,
            chained,
            GatePlan::None,
            9,
        )
    }
}

pub(super) fn run_repeat_sweep<B: OwnerBackend>(backend: &mut B) -> Result<()> {
    use Direction::{Dev2Dev, Dev2Host, Host2Dev};
    let mut ctx = Sweep {
        backend,
        ledger: Ledger::default(),
        hbm: vec![0; DATA_BYTES as usize],
        host: vec![0; DATA_BYTES as usize],
        scratch: vec![0; DATA_BYTES as usize],
    };
    for (dir, salt) in [(Host2Dev, 0x1000), (Dev2Host, 0x2000), (Dev2Dev, 0x3000)] {
        ctx.run(
            "contiguous-control",
            salt + 1,
            dir,
            CONTIGUOUS,
            GatePlan::None,
            0,
        )?;
        ctx.run("strided-frag", salt + 2, dir, FRAGMENTED, GatePlan::None, 0)?;
        if dir != Dev2Dev {
            let pack = Shape {
                src_stride: 2 * PAGE,
                ..CONTIGUOUS
            };
            let unpack = Shape {
                dst_stride: 2 * PAGE,
                ..CONTIGUOUS
            };
            ctx.run("pack", salt + 3, dir, pack, GatePlan::None, 0)?;
            ctx.run("unpack", salt + 4, dir, unpack, GatePlan::None, 0)?;
        }
        ctx.run(
            "broadcast",
            salt + if dir == Dev2Dev { 3 } else { 5 },
            dir,
            BROADCAST,
            GatePlan::None,
            0,
        )?;
    }
    ctx.fills()?;
    for (label, salt, shape, plan) in [
        ("preset-gate1", 0x4000, ONE, GatePlan::PreSetSingle),
        ("preset-cancel0", 0x5000, FRAGMENTED, GatePlan::PreSetCancel),
        (
            "ordered-gate-full",
            0x6000,
            FRAGMENTED,
            GatePlan::OrderedAll,
        ),
        (
            "ordered-cancel-prefix2",
            0x7000,
            FRAGMENTED,
            GatePlan::OrderedCancelAfter(2),
        ),
    ] {
        for (i, dir) in [Host2Dev, Dev2Host, Dev2Dev].into_iter().enumerate() {
            ctx.run(label, salt + i as u32 + 1, dir, shape, plan, 0)?;
        }
    }
    ctx.ledger.verify_final(ctx.backend)?;
    println!(
        "PASS PDMA repeat-sweep TX seq={} ops={} chunks={} RX seq={} ops={} chunks={} SM2 idle=[0;8]",
        ctx.ledger.tx_seq,
        ctx.ledger.tx_ops,
        ctx.ledger.tx_chunks,
        ctx.ledger.rx_seq,
        ctx.ledger.rx_ops,
        ctx.ledger.rx_chunks
    );
    Ok(())
}
