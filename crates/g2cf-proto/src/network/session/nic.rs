//! HCL point-to-point and single-cell collective slicing.
use super::{Context, Fault, Session, Update, join};
use crate::network::{
    CONTEXT, CREDIT, IDLE_PORT, Kind, NIC_OUT, Owner, Packet, RECEIVE, Record, SEND,
};

impl Context {
    fn update(
        &mut self,
        owner: &Owner,
        queue: u32,
        mask: u32,
        values: &[u32],
    ) -> Result<(), Fault> {
        let mut values = values.iter().copied();
        for (i, slot) in self.dw.iter_mut().enumerate() {
            if mask & (1 << i) == 0 {
                continue;
            }
            let v = values.next().ok_or(Fault::Packet)?;
            match i {
                0 if Self::element_bytes(v).is_err() => return Err(Fault::Unsupported),
                4 if v != 0 => return Err(Fault::Unsupported),
                1 | 2 if v >> 27 != 9 + 4 * queue || !owner.contains_sob(v | 0xf800_0000) => {
                    return Err(Fault::Sob);
                }
                3 if v >> 8 != 0x100160 => return Err(Fault::Span),
                5 if v != owner.qpn => return Err(Fault::Route),
                _ => *slot = v,
            }
        }
        self.valid |= mask;
        Ok(())
    }

    fn width(&self) -> Result<u32, Fault> {
        Self::element_bytes(self.dw[0])
    }

    fn element_bytes(code: u32) -> Result<u32, Fault> {
        match code {
            0 | 6 => Ok(1),
            2 | 8 | 12 | 16 | 24 | 26 => Ok(2),
            4 | 10 | 14 => Ok(4),
            _ => Err(Fault::Unsupported),
        }
    }
}

#[derive(Default)]
struct Transfer {
    lo: u32,
    hi: u32,
    lines: u32,
    tail: u32,
    pad: u32,
    width: u32,
    elements: u32,
}

impl Transfer {
    fn slice(&self, o: &Owner, ports: u32, r: &mut Record) -> Result<(), Fault> {
        if self.tail >= ports || self.lines == 0 {
            return Err(Fault::Span);
        }
        let cells = self.lines * ports - self.tail;
        let count = cells.checked_mul(64).ok_or(Fault::Span)? - self.pad;
        if self.elements != 0 && self.elements != count || !self.lo.is_multiple_of(self.width) {
            return Err(Fault::Span);
        }
        r.total = count.checked_mul(self.width).ok_or(Fault::Span)?;
        let addr = join(self.lo, self.hi);
        o.offset(addr, r.total).ok_or(Fault::Span)?;
        if self.lines <= 3 {
            if r.sub_nic == 0 {
                r.bytes = r.total;
            } else {
                r.kind = IDLE_PORT;
            }
        } else {
            let stride = u64::from(self.lines) * 64 * u64::from(self.width);
            r.offset = u32::try_from(stride * u64::from(r.sub_nic)).map_err(|_| Fault::Span)?;
            r.bytes = if r.sub_nic + 1 == ports {
                r.total - r.offset
            } else {
                stride as u32
            };
        }
        r.at(addr + u64::from(r.offset));
        Ok(())
    }
}

impl Session {
    fn global(&self, w: &[u32], r: &mut Record) -> Result<Update, Fault> {
        let o = &self.owner;
        if !o.contains_sob(w[1]) {
            return Err(Fault::Sob);
        }
        let first = if o.role == NIC_OUT {
            (w[0] >> 22) & 7
        } else {
            (w[0] >> 14) & 31
        };
        let pos = o.slot.checked_sub(first).ok_or(Fault::Route)?;
        let g = *w[2..].get(pos as usize).ok_or(Fault::Route)?;
        let ports = g >> 12;
        let sub = (g >> 9) & 7;
        if g & 32 == 0
            || !(1..=3).contains(&ports)
            || sub >= ports
            || g & 31 != o.engines
            || (if o.role == NIC_OUT {
                ports != o.engines || sub != o.rank
            } else {
                (g >> 6) & 7 != o.peer
            })
        {
            return Err(Fault::Route);
        }
        r.kind = CONTEXT;
        r.sob_lbw = w[1];
        Ok(Update::Global(g))
    }

    pub(super) fn nic(&self, packet: Packet<'_>, r: &mut Record) -> Result<Update, Fault> {
        let kind = packet.kind();
        let w = packet.words();
        let h = w[0];
        let o = &self.owner;
        let shift = match kind {
            Kind::Global => return self.global(w, r),
            Kind::GlobalV2 if !o.contains_sob(w[1]) => return Err(Fault::Sob),
            Kind::CollectiveContext | Kind::CreditNop => 23,
            Kind::ScaleOut => 22,
            Kind::Long => 21,
            Kind::Short => 27,
            Kind::SendReceive => 26,
            _ => return Err(Fault::Unsupported),
        };
        r.context = (h >> shift) & 15;
        let index = r.context as usize;
        let mut c = self.ctx[index];
        if kind == Kind::CollectiveContext {
            if (h >> 11) & 15 != o.comm {
                return Err(Fault::Route);
            }
            c.update(o, r.queue, h & 127, &w[1..])?;
            r.kind = CONTEXT;
            return Ok(Update::Nic(c));
        }
        let mut advance = true;
        let mut sob = 1;
        if kind == Kind::CreditNop {
            if h & (1 << 22) != 0 {
                return Err(Fault::Unsupported);
            }
            let comm = (h >> 11) & 15;
            if comm != 0 && comm != o.comm {
                return Err(Fault::Route);
            }
            r.kind = CREDIT;
            if h & (1 << 21) == 0 {
                return Ok(Update::None);
            }
        } else {
            if self.global == 0 {
                return Err(Fault::Context);
            }
            r.kind = if r.queue == 0 { SEND } else { RECEIVE };
            r.sub_nic = (self.global >> 9) & 7;
            r.peer = o.peer;
            r.qpn = o.qpn;
            let mut t = Transfer::default();
            if kind == Kind::ScaleOut {
                if (h >> 14) & 31 != 1 || h & 256 != 0 {
                    return Err(Fault::Unsupported);
                }
                let first = 3 + ((h >> 27) & 1) as usize;
                c.update(o, r.queue, h & 31, &w[first..])?;
                let qp = &w[first + ((h >> 5) & 7) as usize..];
                let j = r.sub_nic as usize + 1;
                if qp[0] & 65535 != o.peer || (qp[j / 2] >> ((j % 2) * 16)) & 65535 != o.qpn {
                    return Err(Fault::Route);
                }
                sob += ((h >> 26) & 1) as usize;
                let required = 9 | (1 << sob);
                if c.valid & required != required {
                    return Err(Fault::Context);
                }
                if first == 4 {
                    if w[3] == 0 {
                        return Err(Fault::Span);
                    }
                    t.elements = w[3];
                }
                t.width = c.width()?;
                t.lines = w[1] >> 6;
                t.tail = (h >> 19) & 7;
                t.pad = w[1] & 63;
                t.lo = w[2];
                t.hi = c.dw[3];
                r.flags = (h >> 12) & 3;
            } else {
                let required = if kind == Kind::SendReceive {
                    0x2a
                } else {
                    0x6b
                };
                if c.valid & required != required {
                    return Err(Fault::Context);
                }
                t.lo = w[1];
                if kind == Kind::SendReceive {
                    if h & (1 << 25) != 0 {
                        return Err(Fault::Unsupported);
                    }
                    if (h >> 18) & 15 != o.comm {
                        return Err(Fault::Route);
                    }
                    t.width = 1 << ((h >> 22) & 3);
                    t.hi = (c.dw[3] & !0x3_ffff) | (h & 0x3_ffff);
                    t.lines = (w[2] >> 2) & 0x1f_ffff;
                    t.tail = (w[2] >> 23) & 7;
                    t.pad = w[2] >> 26;
                    advance = h & (1 << 24) != 0;
                    r.flags = w[2] & 3;
                } else {
                    if c.dw[4] != 0 || c.dw[6] != 8 << (4 * o.peer) {
                        return Err(Fault::Unsupported);
                    }
                    t.width = c.width()?;
                    if kind == Kind::Long {
                        if h & 0x0410_0000 != 0 || w[2] & 1 != 0 {
                            return Err(Fault::Unsupported);
                        }
                        if (h >> 13) & 15 != o.comm {
                            return Err(Fault::Route);
                        }
                        t.hi = c.dw[3] & !8191 | h & 8191;
                        t.lines = w[2] >> 9;
                        t.tail = (h >> 17) & 7;
                        t.pad = (w[2] >> 1) & 63;
                        r.flags = (w[2] >> 7) & 3;
                        if h & (1 << 25) != 0 {
                            if w[3] == 0 {
                                return Err(Fault::Span);
                            }
                            t.elements = w[3];
                        }
                    } else {
                        if h & 0xc0_0000 != 0 {
                            return Err(Fault::Unsupported);
                        }
                        if w[1] & 15 != o.comm {
                            return Err(Fault::Route);
                        }
                        t.lo &= !15;
                        t.hi = c.dw[3];
                        t.lines = h & 8191;
                        t.tail = (h >> 13) & 7;
                        t.pad = (h >> 16) & 63;
                        r.flags = (h >> 25) & 3;
                        if h & (1 << 24) != 0 {
                            if w[2] == 0 {
                                return Err(Fault::Span);
                            }
                            t.elements = w[2];
                        }
                    }
                }
            }
            if kind == Kind::ScaleOut && c.dw[4] != 0 {
                return Err(Fault::Unsupported);
            }
            t.slice(o, self.global >> 12, r)?;
        }
        if c.valid & (1 << sob) == 0 {
            return Err(Fault::Context);
        }
        r.sob_lbw = c.dw[sob] | 0xf800_0000;
        if !o.contains_sob(r.sob_lbw) {
            return Err(Fault::Sob);
        }
        if advance {
            r.flags |= 4;
            c.dw[sob] += 4;
            if !o.contains_sob(r.sob_lbw + 4) {
                c.valid &= !(1 << sob);
            }
        }
        Ok(Update::Nic(c))
    }
}
