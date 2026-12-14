// SPDX-License-Identifier: Apache-2.0 OR MIT
use super::{MAX_WORDS, Owner, Role};
use crate::{
    ProtoError,
    network::{self, Kind, Packet},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Operation {
    Nop,
    Wait,
    Increment,
    Write,
    Barrier,
    Nic,
    Passthrough,
    Edma,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Frame<'a> {
    operation: Operation,
    words: &'a [u32],
    queue: u32,
    mask: u32,
    engine: u32,
}

fn require(ok: bool) -> Result<(), ProtoError> {
    if ok {
        Ok(())
    } else {
        Err(ProtoError::OutOfRange)
    }
}

fn check_writes(owner: &Owner, w: &[u32]) -> Result<(), ProtoError> {
    for pair in w.chunks_exact(2) {
        let a = pair[0] | 0x0800_0000;
        require(
            network::is_sob(a)
                && a >= owner.sob_base
                && (a - owner.sob_base) / 4 < owner.sob_count
                && pair[1] & 0x7fff_8000 == 0,
        )?;
    }
    Ok(())
}

fn check_barrier(owner: &Owner, h: u32, body: &[u32]) -> Result<(), ProtoError> {
    let ids = (h >> 9 & 15) as usize;
    let n = ids.div_ceil(4);
    let writes = (h >> 26 & 31) as usize;
    require(
        h >> 31 == 0
            && (h >> 5 & 15) == owner.cg_index
            && (h >> 13 & 127) <= owner.cg_limit
            && ids <= 7
            && (h >> 20 & 63) as usize == body.len() + 1
            && body.len() == n + writes * 2,
    )?;
    for (i, id) in body[..n].iter().flat_map(|x| x.to_le_bytes()).enumerate() {
        require(if i < ids { id < 64 } else { id == 0 })?;
    }
    check_writes(owner, &body[n..])
}

fn gather(
    w: &[u32],
    rank: u32,
    ranks: u32,
    out: &mut [u32; network::MAX_WORDS],
) -> Result<usize, ProtoError> {
    let mut count = 0;
    let mut input = w;
    while let Some((&tag, tail)) = input.split_first() {
        let bits = tag & 0x1f_ffff;
        let n = 1 + ((tag >> 21) & 1) as usize;
        require(
            tag >> 24 == 0
                && bits != 0
                && bits >> ranks == 0
                && tail.len() >= n
                && (tag & (1 << 22) != 0) == (tail.len() == n)
                && (tag & (1 << 23) == 0 || n == 1 && tail[0] >> 27 == 2),
        )?;
        if bits & (1 << rank) != 0 {
            out[count..count + n].copy_from_slice(&tail[..n]);
            count += n;
        }
        input = &tail[n..];
    }
    Ok(count)
}

impl<'a> Frame<'a> {
    pub fn operation(self) -> Operation {
        self.operation
    }
    pub fn words(self) -> &'a [u32] {
        self.words
    }
    /// Physical port mask for NIC. For network eDMA, bit 0 means ARC 38.
    pub fn engines(self) -> u32 {
        self.mask
    }
    pub fn queue(self) -> Option<u32> {
        (self.mask != 0).then_some(self.queue)
    }

    /// Copy a validated payload to send to a single selected endpoint.
    /// The physical index can include holes. DUP ranks count active ports.
    pub fn endpoint<'b>(
        self,
        index: u32,
        buf: &'b mut [u32; network::MAX_WORDS],
    ) -> Result<Packet<'b>, ProtoError> {
        require(index < 24 && self.mask & (1 << index) != 0)?;
        let role = if self.operation == Operation::Edma {
            self.engine + index
        } else {
            self.engine
        };
        let n = if self.operation == Operation::Passthrough {
            let rank = (self.mask & ((1 << index) - 1)).count_ones();
            gather(&self.words[1..], rank, self.mask.count_ones(), buf)?
        } else {
            let n = self.words.len() - 1;
            buf[..n].copy_from_slice(&self.words[1..]);
            n
        };
        require(network::packet_supported(role, self.queue, &buf[..n]))?;
        Packet::parse(role, self.queue, &buf[..n])
    }

    /// Validate one whole command. Reject a valid prefix followed by extra words.
    pub fn decode(owner: &Owner, words: &'a [u32]) -> Result<Self, ProtoError> {
        use Operation::*;
        let role = owner.validate()?;
        let (&h, body) = words.split_first().ok_or(ProtoError::OutOfRange)?;
        let n = words.len() as u32;
        require(words.len() <= MAX_WORDS)?;
        let op = h & 31;
        let up = matches!(role, Role::UpRecv | Role::UpSend);
        let group = (h >> 5) & 15;
        let mut frame = Self {
            operation: Nop,
            words,
            queue: 0,
            mask: 0,
            engine: 0,
        };
        frame.operation = match op {
            0 => {
                require(n == 1 && h >> 18 == 0 && h & 0x800 == 0 && h >> 12 != 0)?;
                Wait
            }
            1 => {
                require(n == 3 && h >> 18 == 0 && if h & 32 != 0 { h >> 12 != 0 } else { h == 1 })?;
                check_writes(owner, body)?;
                Write
            }
            2 => {
                require(h & 0x7fff_fc00 == 0 && n > 1 && n == 1 + 2 * ((h >> 5) & 31))?;
                check_writes(owner, body)?;
                Write
            }
            3 => {
                require(n == 1 && h & !(63 << 16) == 3)?;
                Increment
            }
            4 => {
                require(h >> 5 == n - 1)?;
                Nop
            }
            x if x == if up { 8 } else { 5 } => {
                check_barrier(owner, h, body)?;
                Barrier
            }
            10 if role == Role::UpSend => {
                frame.edma(owner, group, u32::from(owner.edma_groups != 1))?
            }
            6 if role == Role::GarbageReduction => {
                frame.edma(owner, group, 1 + u32::from(owner.edma_groups != 1))?
            }
            10 if role == Role::OutRecv => frame.edma(owner, group, 2)?,
            _ if role == Role::GarbageReduction => return Err(ProtoError::UnknownVariant(op)),
            _ => {
                frame.queue = u32::from(matches!(role, Role::UpRecv | Role::OutRecv));
                frame.engine = if up {
                    network::NIC_UP
                } else {
                    network::NIC_OUT
                };
                frame.mask = if up { owner.up_ports } else { owner.out_ports };
                require(group == 0 && frame.mask != 0)?;
                if op == 9 && up {
                    frame.operation = Passthrough;
                    let credits = (h >> 22) & 63;
                    require(
                        h & 0xf000_ffe0 == 0
                            && (h >> 16) & 63 == n
                            && n >= 3
                            && credits != 0
                            && credits % 4 == 0,
                    )?;
                    let mut buf = [0; network::MAX_WORDS];
                    for i in 0..24 {
                        if frame.mask & (1 << i) != 0 {
                            let p = frame.endpoint(i, &mut buf)?;
                            require(
                                p.credit_bytes() == credits
                                    && matches!(p.kind(), Kind::SendReceive | Kind::CreditNop),
                            )?;
                        }
                    }
                    Passthrough
                } else {
                    require(network::packet_supported(frame.engine, frame.queue, body))?;
                    let p = Packet::parse(frame.engine, frame.queue, body)?;
                    let legal = match (up, op, p.kind()) {
                        (true, 5, Kind::Global | Kind::GlobalV2) | (false, 8, Kind::Global) => {
                            h >> 16 == n * 4 && h & 0xffe0 == 0
                        }
                        (true, 6, Kind::CollectiveContext) => h == 6,
                        (
                            true,
                            7,
                            Kind::Short | Kind::Long | Kind::ReceiveInOrder | Kind::SendReceive,
                        )
                        | (false, 6, Kind::ScaleOut) => h >> 5 == n << 6,
                        _ => false,
                    };
                    require(legal)?;
                    Nic
                }
            }
        };
        require(frame.mask == 0 || !body.contains(&0x8f8f_8f8f))?;
        Ok(frame)
    }

    fn edma(&mut self, owner: &Owner, group: u32, queue: u32) -> Result<Operation, ProtoError> {
        let h = self.words[0];
        require(
            owner.edma_groups != 0
                && (group == 2 || group == 3 && owner.edma_groups == 2)
                && h & 0xfe00 == 0
                && h >> 16 == self.words.len() as u32 * 4,
        )?;
        self.engine = network::EDMA_PM;
        self.queue = queue;
        self.mask = match (owner.edma_groups, group) {
            (1 | 3, 2) => 7,
            (2, 2) => 3,
            _ => 4,
        };
        require(network::packet_supported(
            self.engine,
            queue,
            &self.words[1..],
        ))?;
        Ok(Operation::Edma)
    }

    /// Stage a standalone command, clearing the unused mailbox tail.
    pub fn mailbox(self) -> [u32; MAX_WORDS] {
        let mut buf = [0; MAX_WORDS];
        buf[..self.words.len()].copy_from_slice(self.words);
        buf
    }
}
