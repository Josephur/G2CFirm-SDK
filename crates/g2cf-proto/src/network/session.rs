//! Independent host preflight for one G2N1 domain. This tracks what the
//! ARC should prepare. It does not submit anything or poll a device.

use super::{
    CONTEXT, CONTEXTS, COPY, EDMA_PM, EDMA_WORDS, FILL, Kind, MAILBOX, MAX_WORDS, Owner, POISON,
    Packet, Record, STOCK,
};

mod nic;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Fault {
    Arc = 1,
    Config,
    Owner,
    Sequence,
    Packet,
    Context,
    Sob,
    Span,
    Queue,
    Unsupported,
    Route,
    Qman,
    Timeout,
}

#[derive(Clone, Copy, Debug, Default)]
struct Context {
    dw: [u32; 7],
    valid: u32,
}

enum Update {
    None,
    Global(u32),
    Nic(Context),
    Dma([Option<u32>; EDMA_WORDS]),
}

/// Non-clonable owner-side sequence and context state. A rejected
/// preflight is side-effect free. A failed physical submission still
/// requires resolving the outstanding operation or abandoning the owner.
#[derive(Debug)]
pub struct Session {
    owner: Owner,
    mode: u32,
    ack: u32,
    pending: Option<Record>,
    packet: [u32; MAX_WORDS],
    global: u32,
    ctx: [Context; CONTEXTS],
    edma: [Option<u32>; EDMA_WORDS],
}

impl Session {
    pub fn new(owner: Owner, mode: u32) -> Result<Self, Fault> {
        owner.validate().map_err(|_| Fault::Owner)?;
        if mode > MAILBOX {
            return Err(Fault::Owner);
        }
        Ok(Self {
            owner,
            mode,
            ack: 0,
            pending: None,
            packet: [0; MAX_WORDS],
            global: 0,
            ctx: [Context::default(); CONTEXTS],
            edma: [None; EDMA_WORDS],
        })
    }

    pub fn owner(&self) -> &Owner {
        &self.owner
    }
    pub fn mode(&self) -> u32 {
        self.mode
    }
    pub fn ack(&self) -> u32 {
        self.ack
    }

    pub fn pending(&self) -> Option<(&Record, &[u32])> {
        let record = self.pending.as_ref()?;
        Some((record, &self.packet[..record.words as usize]))
    }

    pub(super) fn ports(&self) -> u32 {
        self.global >> 12
    }

    /// Check exactly what `stage` would produce, leaving the sequence,
    /// contexts and pending slot untouched. Before Q_PUSH, preflight all
    /// recipients and exclude concurrent publishers on every queue.
    pub fn preview(&self, seq: u32, queue: u32, words: &[u32]) -> Result<Record, Fault> {
        Ok(self.prepare(seq, queue, words)?.0)
    }

    /// Reserve one slot after the entire fanout has passed preflight.
    pub fn stage(&mut self, seq: u32, queue: u32, words: &[u32]) -> Result<Record, Fault> {
        let (r, update) = self.prepare(seq, queue, words)?;
        match update {
            Update::None => {}
            Update::Global(g) => self.global = g,
            Update::Nic(ctx) => self.ctx[r.context as usize] = ctx,
            Update::Dma(ctx) => self.edma = ctx,
        }
        self.packet[..words.len()].copy_from_slice(words);
        self.pending = Some(r);
        Ok(r)
    }

    fn prepare(&self, seq: u32, queue: u32, words: &[u32]) -> Result<(Record, Update), Fault> {
        if self.pending.is_some() || self.ack.checked_add(1) != Some(seq) {
            return Err(Fault::Sequence);
        }
        if queue > 4 || self.owner.queue_mask & (1 << queue) == 0 {
            return Err(Fault::Queue);
        }
        if self.mode == STOCK && words.contains(&POISON) {
            return Err(Fault::Packet);
        }
        let p = Packet::parse(self.owner.role, queue, words).map_err(|_| Fault::Packet)?;
        let mut r = Record {
            cookie: self.owner.cookie,
            seq,
            queue,
            words: words.len() as u32,
            credits: p.credit_bytes(),
            ..Record::default()
        };
        let update = if self.owner.role >= EDMA_PM {
            self.dma(p, &mut r)?
        } else {
            self.nic(p, &mut r)?
        };
        Ok((r, update))
    }

    /// Compare both entire snapshots, then reclaim just the staging slot.
    /// A successful comparison says nothing about remote delivery.
    pub fn release(&mut self, observed: &Record, words: &[u32]) -> Result<(), Fault> {
        if self.pending() != Some((observed, words)) {
            return Err(Fault::Sequence);
        }
        self.ack = observed.seq;
        self.pending = None;
        Ok(())
    }

    fn dma(&self, p: Packet<'_>, r: &mut Record) -> Result<Update, Fault> {
        let o = &self.owner;
        let w = p.words();
        let h = w[0];
        let (dst, src, fill) = match p.kind() {
            Kind::EdmaContext => {
                if w[1] != 0 {
                    r.sob_lbw = w[1] | 0xf800_0000;
                    if !o.contains_sob(r.sob_lbw) {
                        return Err(Fault::Sob);
                    }
                }
                let mut next = self.edma;
                let mut values = w[2..].iter().copied();
                for (i, entry) in next.iter_mut().enumerate() {
                    if h & (1 << (i + 4)) == 0 {
                        continue;
                    }
                    let v = values.next().ok_or(Fault::Packet)?;
                    if i >= 9 && v != 0 && !o.contains_sob(v) {
                        return Err(Fault::Sob);
                    }
                    if matches!(i, 1 | 3 | 7) && v != 0 && v >> 8 != 0x100160 {
                        return Err(Fault::Span);
                    }
                    *entry = Some(v);
                }
                r.kind = CONTEXT;
                return Ok(Update::Dma(next));
            }
            Kind::Linear => {
                if w[1] & 3 != (w[1] >> 2) & 3 || w[6] & 0x0300_0000 != 0 {
                    return Err(Fault::Unsupported);
                }
                r.kind = COPY;
                r.total = w[2];
                r.context = w[1] >> 6;
                r.sob_lbw = 0xf800_0000 | (h >> 4);
                let dst = join(w[3], w[4]);
                let src = join(w[5], (w[4] & 0xff00_0000) | (w[6] & 0xff_ffff));
                (dst, src, false)
            }
            Kind::LinearMemset => {
                let base = self.edma[9 + ((h >> 4) & 7) as usize]
                    .filter(|&b| b != 0)
                    .ok_or(Fault::Context)?;
                r.kind = FILL;
                r.total = w[1];
                r.context = h >> 17;
                r.sob_lbw = base.checked_add(((h >> 7) & 1023) * 4).ok_or(Fault::Sob)?;
                (join(w[2], w[3]), join(w[4], w[4]), true)
            }
            _ => return Err(Fault::Unsupported),
        };
        if o.offset(dst, r.total).is_none()
            || (dst | u64::from(r.total)) & 127 != 0
            || (!fill
                && (src & 127 != 0
                    || o.offset(src, r.total).is_none()
                    || src.abs_diff(dst) < u64::from(r.total)))
        {
            return Err(Fault::Span);
        }
        if !o.contains_sob(r.sob_lbw) {
            return Err(Fault::Sob);
        }
        let blocks = r.total / 128;
        if blocks < o.engines {
            return Err(Fault::Span);
        }
        let per = blocks / o.engines;
        let extra = blocks % o.engines;
        r.offset = (o.rank * per + o.rank.min(extra)) * 128;
        r.bytes = (per + u32::from(o.rank < extra)) * 128;
        r.at(dst + u64::from(r.offset));
        let source = if fill { src } else { src + u64::from(r.offset) };
        r.program_words = 6;
        r.program = [
            r.bytes,
            // The V3 context stays in the record. Gaudi 2 LIN_DMA bits
            // 8..23 are controls and reserved fields, never a V3 tag.
            0x8900_0000 | u32::from(fill) << 4,
            source as u32,
            (source >> 32) as u32,
            r.addr_lo,
            r.addr_hi,
        ];
        Ok(Update::None)
    }
}

fn join(low: u32, high: u32) -> u64 {
    u64::from(low) | (u64::from(high) << 32)
}

impl Record {
    fn at(&mut self, address: u64) {
        self.addr_lo = address as u32;
        self.addr_hi = (address >> 32) as u32;
    }
}
