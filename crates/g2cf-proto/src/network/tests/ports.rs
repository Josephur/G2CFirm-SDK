use super::*;
use crate::network::{
    command::{Cell, Command, Port, context_sob, credit_nop},
    model::{Endpoint, Link, exchange},
};

const SOP: u32 = 0xfc50_0800;
const BASE: u64 = 0x1001_6000_0001_0000;
const LEN: usize = 4096;

fn owner(role: u32, n: u32, rank: u32, rx: bool) -> Owner {
    let scaleout = role == NIC_OUT;
    Owner {
        cookie: if rx { 2 } else { 1 },
        role,
        rank,
        engines: n,
        arc: rank + if scaleout { 53 } else { 45 },
        queue_mask: 3,
        up_ports: if scaleout { 0 } else { (1 << n) - 1 },
        out_ports: if scaleout { ((1 << n) - 1) << 8 } else { 0 },
        peer: if scaleout { 400 } else { 1 },
        qpn: rank + if rx { 200 } else { 100 },
        slot: rank,
        pool_lo: BASE as u32,
        pool_hi: (BASE >> 32) as u32,
        pool_bytes: LEN as u32,
        sob_lbw: SOP,
        sob_count: 64,
        ..Owner::default()
    }
}

fn accept(s: &mut Session, q: u32, words: &[u32]) -> Record {
    let seq = s.ack() + 1;
    let role = s.owner().role;
    assert!(packet_supported(role, q, words), "{words:x?}");
    let mut bytes = [0u8; MAX_WORDS * 4];
    let n = Packet::parse(role, q, words)
        .unwrap()
        .write_le(&mut bytes)
        .unwrap();
    assert_eq!(
        Command::read_le(role, q, &bytes[..n]).unwrap().words(),
        words
    );
    assert!(Command::read_le(role, q, &bytes[..n - 1]).is_err());
    let expected = s.preview(seq, q, words).unwrap();
    assert_eq!(s.stage(seq, q, words).unwrap(), expected);
    expected
}

fn configure(o: Owner, context: u8) -> Session {
    let mut s = Session::new(o, STOCK).unwrap();
    let port = Port {
        engines: o.engines as u8,
        peer: 1,
        sub_nic: o.rank as u8,
        ports_per_rank: o.engines as u8,
    };
    let global = Command::global(o.role, o.slot as u8, SOP, &[port]).unwrap();
    let r = accept(&mut s, 1, global.words());
    s.release(&r, global.words()).unwrap();
    if o.role == NIC_UP {
        let c = Command::context(
            context,
            0,
            [
                Some(2),
                Some(context_sob(context, SOP + 4).unwrap()),
                None,
                Some(o.pool_hi),
                Some(0),
                Some(o.qpn),
                Some(8 << 4),
            ],
        )
        .unwrap();
        let r = accept(&mut s, u32::from(context < 8), c.words());
        s.release(&r, c.words()).unwrap();
    }
    s
}

fn linked<const N: usize>(kind: Kind, elements: u32, rx: bool) -> [Session; N] {
    let role = if kind == Kind::ScaleOut {
        NIC_OUT
    } else {
        NIC_UP
    };
    let q = u32::from(rx);
    let cell = Cell {
        elements,
        ports: N as u8,
        address: BASE + if rx { 256 } else { 128 },
        context: if rx { 0 } else { 8 },
        notify: false,
        wait: false,
    };
    let qpns: [u16; 3] = core::array::from_fn(|i| {
        if i < N {
            owner(role, N as u32, i as u32, rx).qpn as u16
        } else {
            0
        }
    });
    core::array::from_fn(|i| {
        let o = owner(role, N as u32, i as u32, rx);
        let mut s = configure(o, cell.context);
        let r = match kind {
            Kind::Long => accept(&mut s, q, &cell.long(0).unwrap()),
            Kind::Short => accept(&mut s, q, &cell.short(0, o.pool_hi).unwrap()),
            Kind::SendReceive => accept(&mut s, q, &cell.point(0, 2, true).unwrap()),
            Kind::ScaleOut => accept(&mut s, q, &cell.scale_out(400, qpns, 1, SOP + 4).unwrap()),
            _ => unreachable!(),
        };
        assert_eq!(
            (r.total, r.sub_nic, r.sob_lbw),
            (2 * elements, i as u32, SOP + 4)
        );
        s
    })
}

fn endpoint(s: &Session) -> Endpoint {
    let o = s.owner();
    Endpoint {
        cookie: o.cookie,
        arc: o.arc,
        qpn: o.qpn,
        seq: s.ack() + 1,
    }
}

fn transfers<const N: usize>() {
    let src: [u8; LEN] = core::array::from_fn(|i| ((i * 37) ^ (i >> 5)) as u8);
    for kind in [Kind::SendReceive, Kind::Short, Kind::Long, Kind::ScaleOut] {
        for n in [
            1,
            63,
            64,
            65,
            192 * N as u32,
            192 * N as u32 + 1,
            577,
            1025,
            1919,
        ] {
            let send = linked::<N>(kind, n, false);
            let recv = linked::<N>(kind, n, true);
            let mut links: [Link; N] = core::array::from_fn(|i| Link {
                send: endpoint(&send[i]),
                receive: endpoint(&recv[i]),
            });
            let mut dst = [0x5a; LEN];
            let mut expected = dst;
            links[N - 1].receive.seq += 1;
            assert!(exchange(&links, &send, &recv, &src, &mut dst).is_err());
            links[N - 1].receive.seq -= 1;
            links[N - 1].send.qpn ^= 1;
            assert!(exchange(&links, &send, &recv, &src, &mut dst).is_err());
            links[N - 1].send.qpn ^= 1;
            assert!(exchange(&links[..N - 1], &send, &recv, &src, &mut dst).is_err());
            assert!(exchange(&links, &send, &recv, &src, &mut dst[..LEN - 1]).is_err());
            assert_eq!(dst, expected);
            let bytes = 2 * n as usize;
            expected[256..256 + bytes].copy_from_slice(&src[128..128 + bytes]);
            assert_eq!(exchange(&links, &send, &recv, &src, &mut dst), Ok(2 * n));
            assert_eq!(dst, expected);
        }
    }
}

#[test]
fn all_single_peer_forms_idle_stripes_tails_and_last_rank_refusal() {
    transfers::<1>();
    transfers::<2>();
    transfers::<3>();
}

#[test]
fn nop_credit_and_last_owned_sob_do_not_wrap() {
    let o = Owner {
        sob_count: 2,
        ..owner(NIC_UP, 1, 0, false)
    };
    let mut s = configure(o, 8);
    let credit = credit_nop(8, 60, true).unwrap();
    let r = accept(&mut s, 0, &credit);
    assert_eq!((r.credits, r.sob_lbw, r.flags), (60, SOP + 4, 4));
    s.release(&r, &credit).unwrap();
    assert_eq!(s.preview(4, 0, &credit), Err(Fault::Context));
    let zero = credit_nop(8, 4, false).unwrap();
    assert_eq!(s.preview(4, 0, &zero).unwrap().sob_lbw, 0);
    assert!(credit_nop(8, 64, false).is_err());
    assert!(credit_nop(8, 3, false).is_err());
}

#[test]
fn notify_and_wait_require_transport_and_cannot_simulate_completion() {
    let mut send = configure(owner(NIC_UP, 1, 0, false), 8);
    let cell = Cell {
        address: BASE + 128,
        elements: 128,
        ports: 1,
        context: 8,
        notify: true,
        wait: false,
    };
    accept(&mut send, 0, &cell.point(0, 2, true).unwrap());
    let recv = linked::<1>(Kind::SendReceive, 128, true);
    let links = [Link {
        send: endpoint(&send),
        receive: endpoint(&recv[0]),
    }];
    let mut dst = [0; LEN];
    assert_eq!(
        exchange(&links, &[send], &recv, &[1; LEN], &mut dst),
        Err(Fault::Unsupported)
    );
    assert_eq!(dst, [0; LEN]);
}

#[test]
fn scaleout_holes_use_global_slot_and_dense_active_subnic() {
    let c = Command::scale_out_global(SOP, &[false, true, true]).unwrap();
    assert_eq!(c.words(), &[0x1600_0000, SOP, 0x2422, 0x2022, 0x2222]);
    assert!(Command::scale_out_global(SOP, &[false, false]).is_err());
    for i in 0..2 {
        let mut o = owner(NIC_OUT, 2, i, false);
        o.arc = 67 + i;
        o.out_ports = (1 << 22) | (1 << 23);
        let wrong = Session::new(o, STOCK).unwrap();
        assert_eq!(wrong.preview(1, 1, c.words()), Err(Fault::Route));
        o.slot = i + 1;
        let mut s = Session::new(o, STOCK).unwrap();
        let r = accept(&mut s, 1, c.words());
        s.release(&r, c.words()).unwrap();
        let cell = Cell {
            address: BASE,
            elements: 640,
            ports: 2,
            context: 8,
            notify: false,
            wait: false,
        };
        let words = cell.scale_out(400, [100, 101, 0], 1, SOP).unwrap();
        let r = accept(&mut s, 0, &words);
        assert_eq!((r.sub_nic, r.offset, r.bytes), (i, i * 640, 640));
    }
}

#[test]
fn unsupported_reduction_and_wrong_comm_do_not_consume_the_last_sob() {
    let o = owner(NIC_UP, 1, 0, false);
    let mut s = configure(o, 8);
    let mut credit = credit_nop(8, 12, true).unwrap();
    credit[0] |= 1 << 11;
    assert_eq!(s.stage(3, 0, &credit), Err(Fault::Route));
    for (i, v) in [(0, 3), (4, 256)] {
        let mut updates = [None; 7];
        updates[i] = Some(v);
        let bad = Command::context(8, 0, updates).unwrap();
        assert!(!packet_supported(NIC_UP, 0, bad.words()));
        assert_eq!(s.stage(3, 0, bad.words()), Err(Fault::Unsupported));
    }
    let cell = Cell {
        address: BASE,
        elements: 128,
        ports: 1,
        context: 8,
        notify: false,
        wait: false,
    };
    assert!(cell.short(0, o.pool_hi + 1).is_err());
    let good = cell.short(0, o.pool_hi).unwrap();
    assert_eq!(
        s.preview(3, 0, &[good[0] | 1 << 24, good[1], 0]),
        Err(Fault::Span)
    );
    assert_eq!(accept(&mut s, 0, &good).sob_lbw, SOP + 4);
}
