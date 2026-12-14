// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host proof for one GPQ1 or GPQ2 generation. All addresses are supplied by the
//! caller's lease. No caller may turn a captured command into a submission.
use super::device;
use crate::packets::{Ccb, Completion, Direction, Transfer};
use g2cf_proto::pdma::{
    self as p, Ctrl, QueueTransfer, Role, StockCompletion, StockHeader, StockLease, ValidationError,
};

/// Cumulative accounting for a single Q0 owner starting from a fresh worker.
#[derive(Clone, Copy, Debug)]
pub struct StockStream {
    role: Role,
    lease: StockLease,
    device: Option<p::DeviceLease>,
    device_commands: u32,
    cg: Completion,
    wire_bytes: u32,
    control: Ctrl,
}

/// One checked scheduler command and the worker state it must produce.
#[derive(Debug)]
pub struct Submission {
    words: Vec<u32>,
    receipt: StockCompletion,
    next: StockStream,
}

impl StockStream {
    /// Require the profile-specific idle binding ACK. The exclusive stream,
    /// bounces, CG, private receipt and watchdog must remain reserved.
    pub fn new(
        role: Role,
        lease: StockLease,
        cg: Completion,
        control: Ctrl,
    ) -> Result<Self, ValidationError> {
        Self::bind(role, lease, cg, control, None)
    }

    /// A fresh GPQ2 RX worker. These two pinned scheduler streams must be
    /// serialized for their full lifetimes. Each has its own rotating CG.
    pub fn new_device(
        lease: p::DeviceLease,
        cg: Completion,
        local: Completion,
        control: Ctrl,
    ) -> Result<Self, ValidationError> {
        lease.validate(control.seq)?;
        if cg.index != 3 || local.index != device::INDEX || local.force_order_inc != 1 || !local.tdr
        {
            return Err(ValidationError::BadCtrl);
        }
        Self::bind(Role::Rx, lease.download(), cg, control, Some(lease))
    }

    fn bind(
        role: Role,
        lease: StockLease,
        cg: Completion,
        control: Ctrl,
        device: Option<p::DeviceLease>,
    ) -> Result<Self, ValidationError> {
        lease.validate(role, control.seq)?;
        let ready = if device.is_some() {
            control.is_ready_for_device()
        } else {
            control.is_ready_for_stock(role)
        };
        if !ready
            || control.ack != control.seq
            || control.mode != p::MODE_STOCK_QUEUE
            || control.ring_addr
                | control.ring_bytes
                | control.issued_chunks
                | control.completed_ops
                | control.queue_cmds
                | control.credit_returns
                | control.last_bytes
                | control.last_sob
                | control.last_source
                != 0
            || cg.index >= p::CG_COUNT
            || cg.force_order_inc != 1
            || !cg.tdr
        {
            return Err(ValidationError::BadCtrl);
        }
        Ok(Self {
            role,
            lease,
            cg,
            device,
            device_commands: 0,
            wire_bytes: 0,
            control,
        })
    }

    pub const fn control(&self) -> Ctrl {
        self.control
    }

    pub fn prepare(
        &self,
        pi: u32,
        transfers: &[QueueTransfer],
    ) -> Result<Submission, ValidationError> {
        let (dir, direction, group) = match self.role {
            Role::Tx => (Direction::HostToDevice, 1, p::GROUP_TX_DATA),
            Role::Rx => (Direction::DeviceToHost, 0, p::GROUP_RX),
        };
        if !(1..=p::MAX_BATCH_COUNT).contains(&transfers.len()) {
            return Err(ValidationError::BadQueuePkt);
        }
        let seq = self.control.seq;
        let retired = self.control.queue_cmds - self.device_commands;
        let count = transfers.len() as u32;
        let target = self.lease.completion(self.role, seq, retired)?;
        let flags = (count << 18) | (direction << 4);
        let header = StockHeader {
            flags: flags | (1 << 17),
            pay_data: p::SOB_ADD_FLAG | 1,
            pay_addr: p::sob_id_to_lbw_lo(target.cg_sob).ok_or(ValidationError::BadAddr)?,
        };
        let receipt = self
            .lease
            .admit(self.role, seq, retired, header, transfers)?;
        let records: Vec<_> = transfers
            .iter()
            .map(|t| Transfer {
                src: t.src(),
                dst: t.dst(),
                bytes: t.transfer_size,
            })
            .collect();
        let mut ccb = Ccb::new(pi, 256, 1).map_err(|_| ValidationError::BadCtrl)?;
        ccb.pdma(dir, self.cg, &records)
            .map_err(|_| ValidationError::BadQueuePkt)?;
        let words = ccb.finish().map_err(|_| ValidationError::BadQueuePkt)?;
        // Validate every optional NOP and all host packet fields independently
        // before publication. Only the shorter Q0 words consume engine credit.
        let len = 4 + 5 * transfers.len();
        let available = 64 - (pi as usize / 4 % 64);
        let pad = if len > available { available } else { 0 };
        if words.len() != pad + len
            || (pad != 0
                && (words[0] != 5 | (((pad - 1) as u32) << 5)
                    || words[1..pad].iter().any(|&x| x != 0)))
            || words[pad..pad + 4] != [8 | (group << 5) | 0x600, flags, 0, self.cg.index]
            || !words[pad + 4..]
                .iter()
                .copied()
                .eq(transfers.iter().flat_map(|t| t.words()))
        {
            return Err(ValidationError::BadQueuePkt);
        }
        self.submission(words, header, receipt, transfers, false)
    }

    /// GPQ2 only. Copy and byte fill share a CG independent from D2H.
    pub fn prepare_device(
        &self,
        pi: u32,
        op: device::Operation,
        regions: &[device::Region],
    ) -> Result<Submission, ValidationError> {
        let lease = self.device.ok_or(ValidationError::BadCtrl)?;
        let seq = self.control.seq;
        let retired = [
            self.control.queue_cmds - self.device_commands,
            self.device_commands,
        ];
        let target = lease.device_completion(seq, retired[1])?;
        let transfers =
            device::records(lease.hbm, op, regions).map_err(|_| ValidationError::BadAddr)?;
        let header = StockHeader {
            flags: ((transfers.len() as u32) << 18)
                | (1 << 17)
                | (p::DIR_DEV2DEV << 4)
                | (u32::from(op != device::Operation::Copy) << 21),
            pay_data: p::SOB_ADD_FLAG | 1,
            pay_addr: p::sob_id_to_lbw_lo(target.cg_sob).ok_or(ValidationError::BadAddr)?,
        };
        let receipt = lease.admit(seq, retired, header, &transfers)?;
        let words = device::scheduler(pi, lease.hbm, op, regions)
            .map_err(|_| ValidationError::BadQueuePkt)?;
        self.submission(words, header, receipt, &transfers, true)
    }

    fn submission(
        &self,
        words: Vec<u32>,
        header: StockHeader,
        receipt: StockCompletion,
        transfers: &[QueueTransfer],
        device: bool,
    ) -> Result<Submission, ValidationError> {
        let mut control = self.control;
        let chunk = if control.default_chunk == 0 {
            p::DEFAULT_CHUNK_BYTES
        } else {
            control.default_chunk
        };
        for t in transfers {
            control.issued_chunks = control
                .issued_chunks
                .checked_add(t.transfer_size.div_ceil(chunk))
                .ok_or(ValidationError::BadQueuePkt)?;
            control.last_bytes = t.transfer_size;
        }
        // Two independently bounded 15-bit budgets, at most four transfers
        // and 92 Q0 bytes per command. The chunk count alone needs checked_add.
        let count = transfers.len() as u32;
        let wire_bytes = self.wire_bytes + 4 * (p::STOCK_HEADER_WORDS + count * 5);
        control.completed_ops += count;
        control.queue_cmds += 1;
        control.credit_returns = wire_bytes / p::DCCM_QUEUE_HALF;
        control.last_sob = header.pay_addr;
        let direction = header.flags >> 4 & 3;
        let kind = if header.flags & (1 << 21) == 0 { 1 } else { 2 };
        control.last_source = (direction << 8) | kind;
        Ok(Submission {
            words,
            receipt,
            next: Self {
                control,
                wire_bytes,
                device_commands: self.device_commands + u32::from(device),
                ..*self
            },
        })
    }
}

impl Submission {
    pub fn words(&self) -> &[u32] {
        &self.words
    }
    pub const fn receipt(&self) -> StockCompletion {
        self.receipt
    }

    /// Commit only after independent retirement on the *same* SCAL CG.
    /// The two controls must bracket this physical private-receipt read.
    /// This is a single-owner operation. No other writer shares that SOB.
    pub fn confirm(&self, a: Ctrl, raw: u32, b: Ctrl) -> Option<StockStream> {
        let matches = |observed: Ctrl| {
            Ctrl {
                heartbeat: self.next.control.heartbeat,
                ..observed
            } == self.next.control
        };
        (matches(a) && matches(b) && raw == self.receipt.receipt_value).then_some(self.next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(role: Role) -> StockStream {
        let window = |base| p::PdmaWindow {
            base: base + 0xffff_f000,
            bytes: 4 << 20,
            alignment: 128,
        };
        StockStream::new(
            role,
            StockLease {
                magic: p::STOCK_LEASE_MAGIC,
                seq: 7,
                role: role as u32,
                queue_mask: 1,
                hbm: window(p::HBM_USER_BASE),
                host: window(p::HOST_VA_BASE),
                sob_first: 3 * 8192 + 6032,
                sob_count: 4,
                receipt_first: 2 * 8192 + 600,
                first_slot: 3,
                initial: 17,
                commands: 128,
                ..StockLease::default()
            },
            Completion {
                index: if role == Role::Tx { 6 } else { 3 },
                force_order_inc: 1,
                tdr: true,
            },
            Ctrl {
                magic: p::MAGIC,
                abi: p::ABI,
                caps: role.stock_caps(),
                role: role as u32,
                arc: role.arc_id(),
                state: p::STATE_READY,
                queue_count: role.max_queues(),
                seq: 7,
                ack: 7,
                ..Ctrl::default()
            },
        )
        .unwrap()
    }

    fn batch(s: &StockStream) -> [QueueTransfer; 4] {
        std::array::from_fn(|i| {
            let h = s.lease.host.base + 128 + ((3 - i) << 19) as u64;
            let d = s.lease.hbm.base + 256 + (i << 19) as u64;
            let n = [128, 262144, 262272, 393216][i];
            match s.role {
                Role::Tx => QueueTransfer::new(h, d, n),
                Role::Rx => QueueTransfer::new(d, h, n),
            }
        })
    }

    #[test]
    fn device_streams_wrap_independently_and_one_queue_returns_all_credits() {
        let older = fixture(Role::Rx);
        let host = older.lease;
        let grant = p::DeviceLease {
            magic: p::DEVICE_LEASE_MAGIC,
            seq: host.seq,
            queue_mask: 1,
            hbm: host.hbm,
            host: host.host,
            sob_first: host.sob_first,
            sob_count: host.sob_count,
            receipt_first: host.receipt_first,
            first_slot: host.first_slot,
            initial: host.initial,
            commands: 32,
            device_first: 3 * 8192 + 6196,
            device_count: 4,
            device_slot: 2,
            device_initial: 31,
            device_commands: 64,
            ..p::DeviceLease::default()
        };
        let ctrl = Ctrl {
            caps: p::DEVICE_RX_CAPS,
            ..older.control()
        };
        let local = Completion {
            index: 12,
            ..older.cg
        };
        assert!(ctrl.is_ready_for_device());
        assert!(!ctrl.is_ready_for_stock(Role::Rx));
        assert!(StockStream::new(Role::Rx, host, older.cg, ctrl).is_err());
        assert!(StockStream::new_device(grant, older.cg, local, older.control()).is_err());
        assert!(StockStream::new_device(grant, local, older.cg, ctrl).is_err());
        for bad in [
            Completion { index: 3, ..local },
            Completion {
                force_order_inc: 0,
                ..local
            },
            Completion {
                tdr: false,
                ..local
            },
        ] {
            assert!(StockStream::new_device(grant, older.cg, bad, ctrl).is_err());
        }
        let mut owner = StockStream::new_device(grant, older.cg, local, ctrl).unwrap();
        let host = batch(&owner);
        let lanes: [device::Region; 4] = std::array::from_fn(|i| device::Region {
            src: 128 + (i as u32) * 524288,
            dst: (2 << 20) + 256 + (3 - i as u32) * 524288,
            bytes: [128, 262144, 262272, 393216][i],
        });
        let fill = lanes.map(|r| device::Region { src: 0, ..r });
        assert!(
            older
                .prepare_device(0, device::Operation::Copy, &lanes)
                .is_err()
        );
        let mut wire = 0;
        let mut chunks = 0;
        let mut ops = 0;
        let mut retired = [0_u32; 2];
        let mut pi = [0_u32; 2];
        for j in 0..96_u32 {
            let d = usize::from(j % 3 != 1);
            let n = 1 + (j % 4) as usize;
            let (plan, source) = match j % 3 {
                0 => (
                    owner
                        .prepare_device(pi[1], device::Operation::Copy, &lanes[..n])
                        .unwrap(),
                    0x201,
                ),
                1 => (owner.prepare(pi[0], &host[..n]).unwrap(), 1),
                _ => (
                    owner
                        .prepare_device(pi[1], device::Operation::Fill(0xaa), &fill[..n])
                        .unwrap(),
                    0x202,
                ),
            };
            pi[d] = pi[d].wrapping_add(4 * plan.words().len() as u32);
            let done = plan.receipt();
            let base = [grant.sob_first, grant.device_first][d];
            assert_eq!(done.cg_sob, base + (retired[d] + [3, 2][d]) % 4);
            assert_eq!(done.receipt_sob, grant.receipt_first + d as u32);
            assert_eq!(done.receipt_value, retired[d] + [18, 32][d]);
            retired[d] += 1;
            wire += 12 + 20 * n as u32;
            chunks += [1, 2, 4, 6][n - 1];
            ops += n as u32;
            let expected = Ctrl {
                queue_cmds: j + 1,
                credit_returns: wire / 1024,
                completed_ops: ops,
                issued_chunks: chunks,
                last_sob: p::sob_id_to_lbw_lo(done.cg_sob).unwrap(),
                last_bytes: lanes[n - 1].bytes,
                last_source: source,
                ..ctrl
            };
            let stale = owner.control();
            assert!(plan.confirm(stale, done.receipt_value, expected).is_none());
            assert!(plan.confirm(expected, done.receipt_value, stale).is_none());
            assert!(
                plan.confirm(expected, done.receipt_value + 1, expected)
                    .is_none()
            );
            owner = plan
                .confirm(expected, done.receipt_value, expected)
                .unwrap();
        }
        assert_eq!(retired, [32, 64]);
        assert!(owner.prepare(0, &host).is_err());
        assert!(
            owner
                .prepare_device(0, device::Operation::Copy, &lanes)
                .is_err()
        );
        assert!(
            owner
                .prepare_device(0, device::Operation::Fill(0xaa), &fill)
                .is_err()
        );
    }

    #[test]
    fn host_fetch_padding_never_counts_toward_engine_credit() {
        for role in [Role::Tx, Role::Rx] {
            let s = fixture(role);
            let batch = batch(&s);
            for n in 1..=4 {
                for pi in (0..256u32).step_by(4) {
                    let command = s.prepare(pi, &batch[..n]).unwrap();
                    let bytes = 16 + 20 * n;
                    let room = 256 - pi as usize;
                    let padding = if room < bytes { room } else { 0 };
                    let host = command.words();
                    assert_eq!(host.len() * 4, bytes + padding);
                    if padding > 0 {
                        assert_eq!(host[0] & 31, 5);
                        assert_eq!(host[0] >> 5, padding as u32 / 4 - 1);
                    }
                    let p = &host[padding / 4..];
                    assert_eq!(p[0], if role == Role::Tx { 0x6a8 } else { 0x6c8 });
                    assert_eq!(p[1], (n as u32) << 18 | u32::from(role == Role::Tx) << 4);
                    assert_eq!(p[2..4], [0, s.cg.index]);
                    assert_eq!(command.next.wire_bytes, 12 + 20 * n as u32);
                    assert_eq!(command.next.control().credit_returns, 0);
                }
            }
            assert!(s.prepare(2, &batch).is_err());
            assert!(s.prepare(0, &[]).is_err());
            assert!(s.prepare(0, &[batch[0]; 5]).is_err());
            assert!(s.prepare(0, &[batch[0]; 2]).is_err());
            let outside = QueueTransfer::new(batch[0].src(), batch[0].dst() + (4 << 20), 128);
            assert!(s.prepare(0, &[outside]).is_err());
        }
    }

    #[test]
    fn continuous_cg_and_credit_wrap_preserve_receipt_order_and_budget() {
        for role in [Role::Tx, Role::Rx] {
            let mut s = fixture(role);
            let x = batch(&s);
            let mut expected = s.control();
            let mut wire = 0;
            let mut pi = 0u32;
            for i in 0..128u32 {
                let n = 1 + (i % 4) as usize;
                let plan = s.prepare(pi, &x[..n]).unwrap();
                pi += 4 * plan.words().len() as u32;
                wire += 12 + 20 * n as u32;
                let slot = (i + 3) & 3;
                assert_eq!(plan.receipt().cg_sob, s.lease.sob_first + slot);
                assert_eq!(plan.receipt().receipt_sob, s.lease.receipt_first);
                assert_eq!(plan.receipt().receipt_value, 18 + i);
                expected.issued_chunks += [1, 2, 4, 6][n - 1];
                expected.completed_ops += n as u32;
                expected.credit_returns = wire / 1024;
                expected.queue_cmds += 1;
                expected.last_sob = 0xfc70_0000 + (6032 + slot) * 4;
                expected.last_bytes = x[n - 1].transfer_size;
                expected.last_source = if role == Role::Tx { 257 } else { 1 };
                let stale = s.control();
                assert!(plan.confirm(stale, 18 + i, expected).is_none());
                assert!(plan.confirm(expected, 17 + i, expected).is_none());
                assert!(plan.confirm(expected, 19 + i, expected).is_none());
                s = plan.confirm(expected, 18 + i, expected).unwrap();
            }
            assert_eq!(s.control().credit_returns, 7);
            assert!(s.prepare(pi, &x).is_err());
        }
    }

    #[test]
    fn both_terminal_reads_require_every_field_except_heartbeat() {
        for role in [Role::Tx, Role::Rx] {
            let s = fixture(role);
            let plan = s.prepare(0, &batch(&s)).unwrap();
            let c = plan.next.control();
            for i in 0..1024 {
                let mut words = c.to_words();
                words[i / 32] ^= 1 << (i % 32);
                let other = Ctrl::from_words(words);
                assert_eq!(plan.confirm(c, 18, other).is_some(), i / 32 == 7);
                assert_eq!(plan.confirm(other, 18, c).is_some(), i / 32 == 7);
            }
            for i in 0..32 {
                assert!(plan.confirm(c, 18 ^ (1 << i), c).is_none());
            }
            for (w, bad) in [
                (2, role.caps()),
                (9, 6),
                (13, 4095),
                (20, 0),
                (21, 1),
                (31, 1),
            ] {
                let mut words = s.control().to_words();
                words[w] = bad;
                assert!(StockStream::new(role, s.lease, s.cg, Ctrl::from_words(words)).is_err());
            }
            for cg in [
                Completion { index: 16, ..s.cg },
                Completion { tdr: false, ..s.cg },
                Completion {
                    force_order_inc: 0,
                    ..s.cg
                },
            ] {
                assert!(StockStream::new(role, s.lease, cg, s.control()).is_err());
            }
        }
    }
}
