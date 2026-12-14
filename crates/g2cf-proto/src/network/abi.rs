//! G2N1 owner and result layouts. All fields are little-endian dwords.
//! The owner provides authority. A packet, a control block read from the
//! device or a prepared record alone cannot establish that authority.

use super::{
    CAP_COPY, COMMUNICATORS, EDMA_PM, EDMA_SLAVE, NIC_OUT, NIC_UP, is_sob, partition_valid,
};
use crate::{ProtoError, arc_engine::EngineType, topology::ArcCore};

pub const MAGIC: u32 = 0x314e_3247;
pub const ABI: u32 = 1;
pub const CTRL: u32 = 0x3000;
pub const OWNER: u32 = 0x3100;
pub const PACKET: u32 = 0x3200;
pub const RESULT: u32 = 0x3300;
pub const QUEUE: u32 = 0x0800;
pub const QUEUE_BYTES: u32 = 2048;
pub const CAP_QUEUES: u32 = 1;
pub const CAP_MAILBOX: u32 = 2;
pub const CAP_NIC_PLAN: u32 = 4;
pub const CAP_LIN_DMA: u32 = 8;
pub const STOCK: u32 = 0;
pub const MAILBOX: u32 = 1;
pub const BOOT: u32 = 0;
pub const UNBOUND: u32 = 1;
pub const READY: u32 = 2;
pub const FAULT: u32 = 3;
pub const STAGED: u32 = 4;
pub const CONTEXT: u32 = 1;
pub const CREDIT: u32 = 2;
pub const SEND: u32 = 3;
pub const RECEIVE: u32 = 4;
pub const IDLE_PORT: u32 = 5;
pub const COPY: u32 = 6;
pub const FILL: u32 = 7;
/// Unlanded queue word. Reserved for stock Q_PUSH, permitted in a mailbox.
pub const POISON: u32 = 0x8f8f_8f8f;

pub const fn caps(role: u32) -> u32 {
    match role {
        NIC_UP | NIC_OUT => CAP_QUEUES | CAP_MAILBOX | CAP_NIC_PLAN,
        EDMA_PM..=EDMA_SLAVE => CAP_QUEUES | CAP_MAILBOX | CAP_LIN_DMA,
        _ => 0,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct Ctrl {
    pub magic: u32,
    pub abi: u32,
    pub caps: u32,
    pub state: u32,
    pub fault: u32,
    pub heartbeat: u32,
    pub seq: u32,
    pub ack: u32,
    pub mode: u32,
    pub bind: u32,
    pub cookie: u32,
    pub staged: u32,
    pub release: u32,
    pub queue: u32,
    pub words: u32,
    pub arc: u32,
    pub ecr: u32,
    pub eret: u32,
    pub efa: u32,
    pub erstatus: u32,
    pub role: u32,
    pub rank: u32,
    pub engines: u32,
    pub bad_queue: u32,
    pub bad_header: u32,
    pub reserved: [u32; 7],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct Owner {
    pub cookie: u32,
    pub role: u32,
    pub arc: u32,
    pub rank: u32,
    pub engines: u32,
    pub queue_mask: u32,
    pub up_ports: u32,
    pub out_ports: u32,
    pub slot: u32,
    pub qpn: u32,
    pub comm: u32,
    pub peer: u32,
    pub pool_lo: u32,
    pub pool_hi: u32,
    pub pool_bytes: u32,
    pub sob_lbw: u32,
    pub sob_count: u32,
    pub reserved: [u32; 15],
}

/// One proposed operation. For copy and fill, `program` holds LIN_DMA
/// without a completion write. The separate SOB field is a requirement
/// for a transport, never a claim that the object has been signaled.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct Record {
    pub cookie: u32,
    pub seq: u32,
    pub kind: u32,
    pub queue: u32,
    pub words: u32,
    pub credits: u32,
    pub sob_lbw: u32,
    pub context: u32,
    pub qpn: u32,
    pub peer: u32,
    pub sub_nic: u32,
    /// Bit 0 notify, bit 1 wait, bit 2 advance the cached SOB address.
    pub flags: u32,
    pub addr_lo: u32,
    pub addr_hi: u32,
    pub bytes: u32,
    pub offset: u32,
    pub total: u32,
    pub program_words: u32,
    pub program: [u32; 6],
    pub reserved: [u32; 8],
}

impl Owner {
    pub fn pool(&self) -> u64 {
        u64::from(self.pool_lo) | (u64::from(self.pool_hi) << 32)
    }

    pub fn validate(&self) -> Result<(), ProtoError> {
        let core = ArcCore::new(self.arc)?;
        let engine = core.engine(self.up_ports, self.out_ports);
        let end = self
            .pool()
            .checked_add(u64::from(self.pool_bytes))
            .and_then(|x| x.checked_sub(1))
            .ok_or(ProtoError::OutOfRange)?;
        if self.cookie == 0
            || self.rank >= self.engines
            || self.queue_mask == 0
            || self.pool_bytes == 0
            || (self.pool_lo | self.pool_bytes) & 15 != 0
            || self.pool_hi >> 8 != 0x100160
            || end >> 40 != 0x100160
            || !is_sob(self.sob_lbw)
            || self.sob_count == 0
            || self.sob_count > 8192 - (self.sob_lbw >> 2 & 8191)
            || self.reserved != [0; 15]
        {
            return Err(ProtoError::OutOfRange);
        }
        let valid = match (self.role, engine) {
            (NIC_UP, Some(EngineType::NicScaleUp)) | (NIC_OUT, Some(EngineType::NicScaleOut)) => {
                let port = self.arc - 45;
                let mask = if self.role == NIC_UP {
                    self.up_ports
                } else {
                    self.out_ports
                };
                let route = if self.role == NIC_UP {
                    self.slot == port && self.comm < COMMUNICATORS && self.peer < 8
                } else {
                    self.comm == 0
                        && self.peer <= 65535
                        && self.engines <= 3
                        && self.slot >= self.rank
                        && self.slot <= 3 - self.engines + self.rank
                };
                route
                    && partition_valid(self.up_ports, self.out_ports)
                    && mask.count_ones() == self.engines
                    && (mask & ((1 << port) - 1)).count_ones() == self.rank
                    && self.queue_mask & !3 == 0
                    && (1..=65535).contains(&self.qpn)
            }
            (EDMA_PM..=EDMA_SLAVE, Some(EngineType::EdmaNic)) => {
                self.arc == 35 + self.role
                    && (self.queue_mask & !30 == 0
                        || (self.engines == 3 && self.queue_mask & !7 == 0))
                    && self.up_ports | self.out_ports | self.qpn | self.comm | self.slot | self.peer
                        == 0
                    && match self.engines {
                        1 => self.role == EDMA_SLAVE,
                        2 | 3 => self.rank == self.role - EDMA_PM,
                        _ => false,
                    }
            }
            _ => false,
        };
        valid.then_some(()).ok_or(ProtoError::OutOfRange)
    }

    pub(super) fn contains_sob(&self, sob: u32) -> bool {
        sob >= self.sob_lbw && sob & 3 == 0 && (sob - self.sob_lbw) / 4 < self.sob_count
    }

    /// Verify the observed SCAL engine boot profile. The three-queue
    /// unified configuration uses Q0..2, public four-queue profiles Q1..4.
    pub fn accepts_queue_count(&self, count: u32) -> bool {
        self.validate().is_ok()
            && match (self.role, count) {
                (NIC_UP | NIC_OUT, 2) => true,
                (EDMA_PM..=EDMA_SLAVE, 3) => self.engines == 3 && self.queue_mask & !7 == 0,
                (EDMA_PM..=EDMA_SLAVE, 4) => self.queue_mask & !30 == 0,
                _ => false,
            }
    }

    pub(super) fn offset(&self, addr: u64, bytes: u32) -> Option<u32> {
        let off = u32::try_from(addr.checked_sub(self.pool())?).ok()?;
        (bytes != 0 && off.checked_add(bytes)? <= self.pool_bytes).then_some(off)
    }
}

impl Ctrl {
    fn bound(&self, owner: &Owner, mode: u32, extra: u32) -> bool {
        owner.validate().is_ok()
            && self.magic == MAGIC
            && self.abi == ABI
            && self.caps == caps(owner.role) | extra
            && self.role == owner.role
            && self.mode == mode
            && mode <= MAILBOX
            && self.arc == owner.arc
            && self.rank == owner.rank
            && self.engines == owner.engines
            && self.bind == owner.cookie
            && self.cookie == owner.cookie
            && self.fault | self.ecr | self.eret | self.efa | self.erstatus == 0
            && self.reserved == [0; 7]
            && self.bad_header | self.bad_queue == 0
            && (mode == MAILBOX || self.seq | self.queue | self.words == 0)
    }

    pub fn ready(&self, owner: &Owner, mode: u32, last: u32) -> bool {
        self.bound(owner, mode, 0) && self.is_ready(mode, last)
    }

    /// Only the opt-in eDMA image. Verify its lease and proof separately.
    pub fn copy_ready(&self, owner: &Owner, mode: u32, last: u32) -> bool {
        owner.role >= EDMA_PM && self.bound(owner, mode, CAP_COPY) && self.is_ready(mode, last)
    }

    /// Exact NCP2 admission. No fallback to the NCP1 receipt protocol.
    pub fn local_ready(&self, owner: &Owner, mode: u32, last: u32) -> bool {
        owner.role >= EDMA_PM
            && self.bound(owner, mode, CAP_COPY | super::CAP_LOCAL_ACK)
            && self.is_ready(mode, last)
    }

    fn is_ready(&self, mode: u32, last: u32) -> bool {
        self.state == READY
            && self.ack == last
            && self.staged == last
            && self.release == last
            && (mode == STOCK || self.seq == last)
    }

    /// Use a stable control read and compare the entire device record
    /// and packet with the independently prepared expected values.
    pub fn prepared(&self, owner: &Owner, mode: u32, expected: &Record) -> bool {
        self.bound(owner, mode, 0) && self.is_prepared(mode, expected)
    }

    /// Only the opt-in eDMA image. STAGED spans both sides of the arm
    /// transition, so check the independent CopyCtrl before acting.
    pub fn copy_prepared(&self, owner: &Owner, mode: u32, expected: &Record) -> bool {
        owner.role >= EDMA_PM
            && self.bound(owner, mode, CAP_COPY)
            && self.is_prepared(mode, expected)
    }

    pub fn local_prepared(&self, owner: &Owner, mode: u32, expected: &Record) -> bool {
        owner.role >= EDMA_PM
            && self.bound(owner, mode, CAP_COPY | super::CAP_LOCAL_ACK)
            && self.is_prepared(mode, expected)
    }

    fn is_prepared(&self, mode: u32, expected: &Record) -> bool {
        self.state == STAGED
            && self.staged != 0
            && self.staged == expected.seq
            && self.cookie == expected.cookie
            && self.ack == self.staged - 1
            && self.release == self.ack
            && (mode == STOCK
                || (self.seq == self.staged
                    && self.queue == expected.queue
                    && self.words == expected.words))
    }
}

impl Record {
    pub fn address(&self) -> u64 {
        u64::from(self.addr_lo) | u64::from(self.addr_hi) << 32
    }
}

const _: () = {
    use core::mem::{offset_of, size_of};
    assert!(size_of::<Ctrl>() == 128 && size_of::<Owner>() == 128 && size_of::<Record>() == 128);
    assert!(offset_of!(Ctrl, state) == 12 && offset_of!(Ctrl, fault) == 16);
    assert!(offset_of!(Ctrl, seq) == 24 && offset_of!(Ctrl, bind) == 36);
    assert!(offset_of!(Ctrl, staged) == 44 && offset_of!(Ctrl, ecr) == 64);
    assert!(offset_of!(Ctrl, erstatus) == 76);
    assert!(offset_of!(Owner, pool_lo) == 48 && offset_of!(Owner, sob_lbw) == 60);
    assert!(offset_of!(Record, program) == 72);
};
