//! Offline byte movement for validated pending sessions. All recipient
//! spans and the full fanout are checked before the first store. Slices
//! start at their owners' pool bases. These functions neither release
//! sessions nor signal SOBs, post WQEs or emulate a transport protocol.

use super::{
    COPY, EDMA_PM, FILL, Fault, IDLE_PORT, NIC_OUT, NIC_UP, Owner, RECEIVE, Record, SEND, Session,
};

fn head(sessions: &[Session]) -> Result<(&Owner, &Record, &[u32]), Fault> {
    let first = sessions.first().ok_or(Fault::Owner)?;
    let (r, w) = first.pending().ok_or(Fault::Sequence)?;
    Ok((first.owner(), r, w))
}

fn span(o: &Owner, pool: &[u8], addr: u64, bytes: u32) -> Result<usize, Fault> {
    if pool.len() < o.pool_bytes as usize {
        return Err(Fault::Span);
    }
    Ok(o.offset(addr, bytes).ok_or(Fault::Span)? as usize)
}

/// Execute a dense group of the one-, two- or three-engine network eDMA
/// profile in a local byte array. A bad last rank leaves all bytes intact.
pub fn edma(group: &[Session], pool: &mut [u8]) -> Result<u32, Fault> {
    let (o, first, packet) = head(group)?;
    if !matches!(first.kind, COPY | FILL) {
        return Err(Fault::Unsupported);
    }
    if o.role < EDMA_PM || group.len() != o.engines as usize {
        return Err(Fault::Route);
    }
    let dst = span(o, pool, first.address(), first.total)?;
    let source = u64::from(first.program[2]) | u64::from(first.program[3]) << 32;
    let src = if first.kind == COPY {
        span(o, pool, source, first.total)?
    } else {
        if first.program[2] != first.program[3] {
            return Err(Fault::Packet);
        }
        0
    };
    let mut used = 0;
    let mut lengths = [0; 3];
    for (i, s) in group.iter().enumerate() {
        let owner = s.owner();
        let (r, words) = s.pending().ok_or(Fault::Sequence)?;
        if owner.cookie != o.cookie
            || owner.rank != i as u32
            || owner.engines != o.engines
            || owner.pool() != o.pool()
            || owner.pool_bytes != o.pool_bytes
            || s.mode() != group[0].mode()
        {
            return Err(Fault::Owner);
        }
        if words != packet
            || r.queue != first.queue
            || r.kind != first.kind
            || r.seq != first.seq
            || r.sob_lbw != first.sob_lbw
            || r.total != first.total
        {
            return Err(Fault::Sequence);
        }
        let part = u64::from(r.program[2]) | u64::from(r.program[3]) << 32;
        if r.offset != used
            || r.address() != first.address() + u64::from(used)
            || part != source + if r.kind == COPY { u64::from(used) } else { 0 }
        {
            return Err(Fault::Span);
        }
        used = used.checked_add(r.bytes).ok_or(Fault::Span)?;
        lengths[i] = r.bytes as usize;
    }
    if used != first.total {
        return Err(Fault::Span);
    }
    let mut offset = 0;
    for &bytes in &lengths[..group.len()] {
        if first.kind == COPY {
            pool.copy_within(src + offset..src + offset + bytes, dst + offset);
        } else {
            for word in pool[dst + offset..dst + offset + bytes].chunks_exact_mut(4) {
                word.copy_from_slice(&first.program[2].to_le_bytes());
            }
        }
        offset += bytes;
    }
    Ok(used)
}

/// Independent endpoint assignment for a simulated link. QPNs alone
/// are local to a port and cannot establish a remote peer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Endpoint {
    pub cookie: u32,
    pub arc: u32,
    pub qpn: u32,
    pub seq: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Link {
    pub send: Endpoint,
    pub receive: Endpoint,
}

struct Slices {
    base: usize,
    lengths: [usize; 3],
    total: u32,
    role: u32,
}

fn describe(links: &[Link], group: &[Session], pool: &[u8], kind: u32) -> Result<Slices, Fault> {
    let (o, first, _) = head(group)?;
    if !matches!(o.role, NIC_UP | NIC_OUT) || group.len() != links.len() {
        return Err(Fault::Route);
    }
    let base = span(o, pool, first.address(), first.total)?;
    let mut used = 0;
    let mut ports = 0u32;
    let mut slots = 0u32;
    let mut lengths = [0; 3];
    for (i, (s, link)) in group.iter().zip(links).enumerate() {
        let owner = s.owner();
        let (r, _) = s.pending().ok_or(Fault::Sequence)?;
        let endpoint = if kind == SEND {
            link.send
        } else {
            link.receive
        };
        if owner.cookie != o.cookie
            || owner.role != o.role
            || owner.up_ports != o.up_ports
            || owner.out_ports != o.out_ports
            || owner.comm != o.comm
            || owner.peer != o.peer
            || owner.pool() != o.pool()
            || owner.pool_bytes != o.pool_bytes
            || s.mode() != group[0].mode()
        {
            return Err(Fault::Owner);
        }
        let bit = 1 << (owner.arc - 45);
        let slot = 1 << owner.slot;
        if endpoint.cookie != o.cookie
            || endpoint.arc != owner.arc
            || endpoint.qpn != r.qpn
            || r.seq != endpoint.seq
            || ports & bit != 0
            || slots & slot != 0
            || r.sub_nic != i as u32
            || s.ports() as usize != links.len()
            || r.queue != u32::from(kind == RECEIVE)
            || r.context != first.context
            || r.total != first.total
            || r.flags != first.flags
        {
            return Err(Fault::Route);
        }
        ports |= bit;
        slots |= slot;
        // Notify and wait require a real rendezvous protocol.
        if r.flags & 3 != 0 {
            return Err(Fault::Unsupported);
        }
        if r.kind == IDLE_PORT
            && i != 0
            && used == first.total
            && r.bytes == 0
            && r.offset == 0
            && r.address() == first.address()
        {
            continue;
        }
        if r.kind != kind
            || r.bytes == 0
            || r.offset != used
            || r.address() != first.address() + u64::from(used)
        {
            return Err(Fault::Span);
        }
        used = used.checked_add(r.bytes).ok_or(Fault::Span)?;
        lengths[i] = r.bytes as usize;
    }
    if used != first.total {
        return Err(Fault::Span);
    }
    Ok(Slices {
        base,
        lengths,
        total: used,
        role: o.role,
    })
}

/// Pair a complete peer's one to three sub-NICs in sub-NIC order.
/// Tiny cells may leave ports idle. The destination is untouched unless
/// the sender and receiver agree on the full byte partition.
pub fn exchange(
    links: &[Link],
    send: &[Session],
    receive: &[Session],
    src: &[u8],
    dst: &mut [u8],
) -> Result<u32, Fault> {
    if !(1..=3).contains(&links.len()) {
        return Err(Fault::Route);
    }
    let a = describe(links, send, src, SEND)?;
    let b = describe(links, receive, dst, RECEIVE)?;
    if a.role != b.role || a.lengths != b.lengths || a.total != b.total {
        return Err(Fault::Route);
    }
    let mut offset = 0;
    for bytes in a.lengths {
        dst[b.base + offset..b.base + offset + bytes]
            .copy_from_slice(&src[a.base + offset..a.base + offset + bytes]);
        offset += bytes;
    }
    Ok(a.total)
}
