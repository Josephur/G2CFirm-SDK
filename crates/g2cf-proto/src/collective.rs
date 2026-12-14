// SPDX-License-Identifier: MIT OR Apache-2.0
//! One checked SCAL command at a time on the four collective schedulers
//! and the network garbage-collection/reduction scheduler. Tier B wire
//! layout from gaudi2_arc_{sched,host}_packets.h and Gaudi 2 HCL.
//!
//! The exclusive owner leases the submitted rings, short SOBs, selected
//! ports and engine queues for the full session. A command receipt proves
//! consumption at the scheduler. Releasing any buffer additionally needs
//! evidence of actual completion from its engine and transport.
use crate::{ProtoError, network, topology::ArcCore};
mod frame;
pub use frame::{Frame, Operation};

pub const MAGIC: u32 = 0x3143_3247;
pub const ABI: u32 = 1;
pub const CTRL: u32 = 0x3000;
pub const OWNER: u32 = 0x3100;
pub const PACKET: u32 = 0x3200;
pub const STREAMS: u32 = 0x3400;
pub const MAX_STREAMS: usize = 32;
pub const MAX_WORDS: usize = 64;
pub const CAP_CCB: u32 = 1;
pub const CAP_MAIL: u32 = 2;
pub const CAP_FENCE: u32 = 4;
pub const CAP_BARRIER: u32 = 8;
pub const CAP_NIC: u32 = 16;
pub const CAP_SCATTER: u32 = 32;
pub const CAP_EDMA: u32 = 64;
pub const STOCK: u32 = 0;
pub const MAIL: u32 = 1;
pub const UNBOUND: u32 = 1;
pub const READY: u32 = 2;
pub const FAULT: u32 = 3;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Role {
    UpRecv = 1,
    UpSend,
    OutRecv,
    OutSend,
    GarbageReduction,
}

impl Role {
    pub const fn arc(self) -> u32 {
        match self {
            Self::UpRecv => 3,
            Self::UpSend => 5,
            Self::OutRecv => 1,
            Self::OutSend => 2,
            Self::GarbageReduction => 4,
        }
    }
    pub const fn caps(self) -> u32 {
        CAP_CCB
            | CAP_MAIL
            | CAP_FENCE
            | CAP_BARRIER
            | match self {
                Self::UpRecv => CAP_NIC | CAP_SCATTER,
                Self::UpSend => CAP_NIC | CAP_SCATTER | CAP_EDMA,
                Self::OutRecv => CAP_NIC | CAP_EDMA,
                Self::OutSend => CAP_NIC,
                Self::GarbageReduction => CAP_EDMA,
            }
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
    pub words: u32,
    pub role: u32,
    pub arc: u32,
    pub config_bytes: u32,
    pub retired: u32,
    pub ecr: u32,
    pub eret: u32,
    pub efa: u32,
    pub erstatus: u32,
    pub consumed: u32,
    pub allocated: u32,
    pub pushed: u32,
    pub blocked: u32,
    pub stream: u32,
    pub header: u32,
    pub ci: u32,
    pub reserved: [u32; 5],
}

impl Ctrl {
    pub fn healthy(&self, role: Role) -> bool {
        self.magic == MAGIC
            && self.abi == ABI
            && self.caps == role.caps()
            && self.role == role as u32
            && self.arc == role.arc()
            && self.fault | self.ecr | self.eret | self.efa | self.erstatus == 0
            && self.reserved == [0; 5]
            && matches!(self.state, UNBOUND | READY)
    }

    /// Require a stable terminal read plus an independently owned binding.
    pub fn accepted(&self, owner: &Owner, generation: u32) -> bool {
        generation != 0
            && owner.mode == MAIL
            && owner.validate().is_ok_and(|r| self.healthy(r))
            && self.mode == MAIL
            && self.state == READY
            && self.cookie == owner.cookie
            && self.bind == self.cookie
            && self.seq == generation
            && self.ack == generation
            && self.consumed == generation
            && self.retired <= self.allocated
            && self.allocated - self.retired <= owner.cg_limit
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct Owner {
    pub cookie: u32,
    pub role: u32,
    pub mode: u32,
    pub streams: u32,
    pub up_ports: u32,
    pub out_ports: u32,
    /// 0 disabled, 1 unified on queues 0..2 (pinned SCAL), 2 split on
    /// queues 1..4, 3 unified on queues 1..4 (public example).
    pub edma_groups: u32,
    pub sob_base: u32,
    pub sob_count: u32,
    pub cg_index: u32,
    pub cg_limit: u32,
    pub reserved: [u32; 21],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct Stream {
    pub addr: u32,
    pub bytes: u32,
    pub context: u32,
}

impl Owner {
    pub fn validate(&self) -> Result<Role, ProtoError> {
        let role = match self.role {
            1 => Role::UpRecv,
            2 => Role::UpSend,
            3 => Role::OutRecv,
            4 => Role::OutSend,
            5 => Role::GarbageReduction,
            n => return Err(ProtoError::UnknownVariant(n)),
        };
        let sobs_valid = match self.sob_count {
            0 => self.sob_base == 0,
            n => network::is_sob(self.sob_base) && n <= 8192 - ((self.sob_base >> 2) & 8191),
        };
        if self.cookie == 0
            || self.mode > MAIL
            || (self.mode == STOCK) != (self.streams != 0)
            || role != Role::GarbageReduction && self.streams >> 12 != 0
            || !network::partition_valid(self.up_ports, self.out_ports)
            || role == Role::GarbageReduction && self.up_ports | self.out_ports != 0
            || self.edma_groups > 3
            || role == Role::OutRecv && self.edma_groups > 1
            || self.edma_groups != 0 && role.caps() & CAP_EDMA == 0
            || !sobs_valid
            || self.cg_index >= 16
            || self.cg_limit > 8192
            || self.reserved != [0; 21]
        {
            return Err(ProtoError::OutOfRange);
        }
        Ok(role)
    }

    pub fn validate_streams(&self, streams: &[Stream; MAX_STREAMS]) -> Result<(), ProtoError> {
        self.validate()?;
        for (i, s) in streams.iter().enumerate() {
            if self.streams & (1 << i) == 0 {
                if *s != Stream::default() {
                    return Err(ProtoError::OutOfRange);
                }
                continue;
            }
            if s.addr & 0xf000_007f != 0x9000_0000
                || !s.bytes.is_power_of_two()
                || s.bytes < 256
                || s.bytes > 0xa000_0000 - s.addr
                || s.context & 3 != 0
                || s.context > 0x7ff4
                || streams[..i]
                    .iter()
                    .any(|t| t.addr < s.addr + s.bytes && s.addr < t.addr + t.bytes)
            {
                return Err(ProtoError::OutOfRange);
            }
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<[u32; 32], ProtoError> {
        self.validate()?;
        let mut w = [0; 32];
        w[..11].copy_from_slice(&[
            self.cookie,
            self.role,
            self.mode,
            self.streams,
            self.up_ports,
            self.out_ports,
            self.edma_groups,
            self.sob_base,
            self.sob_count,
            self.cg_index,
            self.cg_limit,
        ]);
        Ok(w)
    }
    pub fn core(&self) -> Result<ArcCore, ProtoError> {
        ArcCore::new(self.validate()?.arc())
    }
}

const _: () = {
    use core::mem::{offset_of, size_of};
    assert!(size_of::<Ctrl>() == 128 && size_of::<Owner>() == 128 && size_of::<Stream>() == 12);
    assert!(offset_of!(Ctrl, state) == 12 && offset_of!(Ctrl, fault) == 16);
    assert!(offset_of!(Ctrl, seq) == 24 && offset_of!(Ctrl, bind) == 36);
    assert!(offset_of!(Ctrl, retired) == 60 && offset_of!(Ctrl, ecr) == 64);
    assert!(offset_of!(Ctrl, erstatus) == 76 && offset_of!(Ctrl, consumed) == 80);
    assert!(offset_of!(Owner, sob_base) == 28);
};

#[cfg(test)]
mod tests;
