use super::wqe::{Completion, Cqe, Doorbell, Rx, Tx, Wtd, WtdImage};
use super::*;
use crate::network::topology::*;
use crate::network::wtd::*;

#[test]
fn independent_linear_descriptor_words_and_db_limits() {
    let tx = Tx {
        index: 0x5a,
        bytes: 384,
        local: 0x1001_6000_abcd_ef00,
        remote: 0x1001_6001_7654_3200,
        tag: 0x11223344,
        completion: Completion::Sob {
            lbw: 0xfc50_0040,
            data: 2,
            increment: true,
        },
        solicited: true,
        request_ack: true,
    };
    let rx = Rx {
        index: 0x7e,
        bytes: 512,
        tag: 0x99aabbcc,
        completion: Completion::Sob {
            lbw: 0xfc50_0048,
            data: 7,
            increment: true,
        },
    };
    let w = Wtd {
        tx,
        rx,
        pt: 2,
        qpn: 0x123456,
        local_offset: 0x100000020,
        remote_offset: 0x200000080,
    };
    // Hand-packed against PRM static RX[3], TX[7] and dynamic sizes, offsets.
    let expected = WtdImage {
        static_words: [
            0xa0007e02, 0x7c500048, 0x99aabbcc, 0xa0005a02, 0xabcdef00, 0x10016000, 0x76543200,
            0x10016001, 0x11223344, 0x74500040,
        ],
        dynamic_words: [512, 384, 32, 1, 128, 2],
        qpn: 0x123456,
    };
    assert_eq!(w.encode(), Ok(expected));
    assert_eq!(Wtd::decode(expected), Ok(w));
    assert_eq!(expected.static_words[0].to_le_bytes(), [2, 0x7e, 0, 0xa0]);
    let mut reserved = expected;
    reserved.static_words[0] |= 1 << 30;
    assert!(Wtd::decode(reserved).is_err());
    assert!(Wtd { pt: 4, ..w }.encode().is_err());
    assert!(Wtd { qpn: 1 << 24, ..w }.encode().is_err());
    assert!(
        Wtd {
            local_offset: u64::MAX,
            ..w
        }
        .encode()
        .is_err()
    );
    assert!(
        Wtd {
            remote_offset: u64::MAX,
            ..w
        }
        .encode()
        .is_err()
    );
    let bell = Doorbell {
        pi: 0x3f0011,
        port: 23,
        qpn: 0x123456,
    };
    assert_eq!(bell.encode(), Ok([0x003f0011, 0x17123456]));
    assert_eq!(Doorbell::decode([0x003f0011, 0x17123456]), Ok(bell));
    assert!(Doorbell::decode([0x400000, 0x17123456]).is_err());
    assert!(Doorbell::decode([0, 0x18123456]).is_err());
    assert!(
        Doorbell {
            qpn: 1 << 24,
            ..bell
        }
        .encode()
        .is_err()
    );
    assert!(
        Cqe {
            requester: true,
            qpn: 1,
            index: 0,
            tag: 0,
            bytes: 1
        }
        .encode()
        .is_err()
    );
}

const SOB: u32 = 0xfc50_0000;
const LOCAL_ACK_SOB: u32 = SOB + 0x100;
const REMOTE_SOB: u32 = SOB + 0x200;
const POOL_HI: u32 = 0x1001_6000;
const LOCAL_POOL_LO: u32 = HBM_SAFE_MIN_LO;
const REMOTE_POOL_LO: u32 = 0x1000_0000;
const POOL_BYTES: u32 = 65536;
const LOCAL_SRAM_LO: u32 = SRAM_BASE_LO;
const REMOTE_SRAM_LO: u32 = SRAM_BASE_LO + 0x20_0000;
const SRAM_BYTES: u32 = 65536;

fn wtd_owner() -> Owner {
    Owner {
        cookie: 71,
        role: NIC_UP,
        arc: 45,
        rank: 0,
        engines: 1,
        queue_mask: 3,
        up_ports: 1,
        out_ports: 256,
        slot: 0,
        qpn: 55,
        comm: 0,
        peer: 2,
        pool_lo: LOCAL_POOL_LO,
        pool_hi: POOL_HI,
        pool_bytes: POOL_BYTES,
        sob_lbw: SOB,
        sob_count: 64,
        reserved: [0; 15],
    }
}

fn wtd_lease(sram: bool) -> WtdLease {
    WtdLease {
        magic: WTD_MAGIC,
        abi: ABI,
        cookie: 71,
        local_ack_sob: LOCAL_ACK_SOB,
        remote_pool_lo: REMOTE_POOL_LO,
        remote_pool_hi: POOL_HI,
        remote_pool_bytes: POOL_BYTES,
        remote_sob_lbw: REMOTE_SOB,
        remote_sob_count: 64,
        peer_module: 2,
        peer_port: 16,
        wq_size: 256,
        timeout_polls: 1000,
        local_sram_lo: if sram { LOCAL_SRAM_LO } else { 0 },
        local_sram_bytes: if sram { SRAM_BYTES } else { 0 },
        remote_sram_lo: if sram { REMOTE_SRAM_LO } else { 0 },
        remote_sram_bytes: if sram { SRAM_BYTES } else { 0 },
        reserved: [0; 15],
    }
}

#[test]
fn wtd_lease_validation_and_probe_program() {
    let owner = wtd_owner();
    let lease = wtd_lease(false);
    lease.validate(&owner).unwrap();
    assert_eq!(
        lease.probe_program(&owner).unwrap(),
        [
            crate::network::sm2::SOB_ADD_ONE,
            0xa300_0000,
            LOCAL_ACK_SOB,
            0x1000_007f,
            WTD_PROBE,
            0xa300_0000,
            0xfca0_0000 + WTD_LOCAL_SLOT,
            0x1000_007f,
        ]
    );
    assert_eq!(Fault::Timeout as u32, 13);

    // First-128 MiB HBM refusal for both local and remote pools; hi > 0x10016000 is safe at lo=0.
    for bad_lo in [0, 0x1000, HBM_SAFE_MIN_LO - 16] {
        let mut bad_owner = owner;
        bad_owner.pool_lo = bad_lo;
        assert!(lease.validate(&bad_owner).is_err());
        let mut bad_remote = lease;
        bad_remote.remote_pool_lo = bad_lo;
        assert!(bad_remote.validate(&owner).is_err());
    }
    let hi_owner = Owner {
        pool_lo: 0,
        pool_hi: POOL_HI + 1,
        ..owner
    };
    let hi_lease = WtdLease {
        remote_pool_lo: 0,
        remote_pool_hi: POOL_HI + 1,
        ..lease
    };
    hi_lease.validate(&hi_owner).unwrap();
    assert!(!safe_hbm_pool(HBM_SAFE_MIN_LO, POOL_HI, 0));
    assert!(!safe_hbm_pool(HBM_SAFE_MIN_LO + 8, POOL_HI, 64));
    assert!(!safe_hbm_pool(HBM_SAFE_MIN_LO, POOL_HI + 256, 64));

    // SRAM aperture: valid, misaligned, below base, past end, half-zero.
    wtd_lease(true).validate(&owner).unwrap();
    assert!(safe_sram_pool(0, 0));
    assert!(safe_sram_pool(SRAM_BASE_LO, SRAM_END_LO - SRAM_BASE_LO));
    for (lo, bytes) in [
        (SRAM_BASE_LO, 0),
        (0, 64),
        (SRAM_BASE_LO + 4, 64),
        (SRAM_BASE_LO, 12),
        (SRAM_BASE_LO - 16, 64),
        (SRAM_END_LO, 16),
        (SRAM_END_LO - 16, 32),
    ] {
        assert!(!safe_sram_pool(lo, bytes), "sram {lo:#x} len {bytes}");
        let bad_local = WtdLease {
            local_sram_lo: lo,
            local_sram_bytes: bytes,
            ..lease
        };
        assert!(bad_local.validate(&owner).is_err());
        let bad_remote = WtdLease {
            remote_sram_lo: lo,
            remote_sram_bytes: bytes,
            ..lease
        };
        assert!(bad_remote.validate(&owner).is_err());
    }

    // local_ack_sob colliding with owner SOB range [SOB, SOB + 64*4).
    for bad_sob in [0, SOB, SOB + 4, SOB + 252, LOCAL_ACK_SOB + 1, SOB + 0x8000] {
        let bad = WtdLease {
            local_ack_sob: bad_sob,
            ..lease
        };
        assert!(bad.validate(&owner).is_err());
    }

    // wq_size power-of-two bounds [16, 32768].
    for ok_wq in [16, 32, 256, 32768] {
        let ok = WtdLease {
            wq_size: ok_wq,
            ..lease
        };
        ok.validate(&owner).unwrap();
    }
    for bad_wq in [0, 1, 8, 24, 100, 65536] {
        let bad = WtdLease {
            wq_size: bad_wq,
            ..lease
        };
        assert!(bad.validate(&owner).is_err());
    }

    // timeout_polls bounds [1, WTD_MAX_TIMEOUT].
    WtdLease {
        timeout_polls: 1,
        ..lease
    }
    .validate(&owner)
    .unwrap();
    WtdLease {
        timeout_polls: WTD_MAX_TIMEOUT,
        ..lease
    }
    .validate(&owner)
    .unwrap();
    for bad_t in [0, WTD_MAX_TIMEOUT + 1, u32::MAX] {
        let bad = WtdLease {
            timeout_polls: bad_t,
            ..lease
        };
        assert!(bad.validate(&owner).is_err());
    }

    // Nonzero reserved fields, header mismatches, peer/port/SOB bounds, non-NIC_UP owner.
    for i in 0..15 {
        let mut bad = lease;
        bad.reserved[i] = 1;
        assert!(bad.validate(&owner).is_err());
    }
    for bad in [
        WtdLease {
            magic: WTD_MAGIC ^ 1,
            ..lease
        },
        WtdLease { abi: 2, ..lease },
        WtdLease { cookie: 72, ..lease },
        WtdLease {
            peer_module: 3,
            ..lease
        },
        WtdLease {
            peer_port: MAX_PORTS as u32,
            ..lease
        },
        WtdLease {
            remote_sob_count: 0,
            ..lease
        },
        WtdLease {
            remote_sob_lbw: SOB + 0x7ffc,
            remote_sob_count: 2,
            ..lease
        },
    ] {
        assert!(bad.validate(&owner).is_err());
        assert!(bad.probe_program(&owner).is_err());
    }
    let out_owner = Owner {
        role: NIC_OUT,
        arc: 53,
        up_ports: 1,
        out_ports: 256,
        slot: 0,
        ..owner
    };
    assert!(lease.validate(&out_owner).is_err());
}

#[test]
fn wtd_cmd_validate_write_programs_sram_reduction_and_rebind() {
    let owner = wtd_owner();
    let lease = wtd_lease(true);
    let local_hbm = (u64::from(POOL_HI) << 32) | u64::from(LOCAL_POOL_LO + 0x100);
    let remote_hbm = (u64::from(POOL_HI) << 32) | u64::from(REMOTE_POOL_LO + 0x200);

    // 1. Plain WRITE (26 words) with ACKREQ | LOCAL_SOB | REMOTE_SOB.
    let cmd = WtdCmd::write_linear(
        1,
        55,
        local_hbm,
        remote_hbm,
        512,
        WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB | WTD_FLAG_REMOTE_SOB,
        REMOTE_SOB + 8,
        crate::network::sm2::SOB_ADD_ONE,
        0,
    );
    cmd.validate(&owner, &lease, 55, 1).unwrap();
    let (prog, n) = cmd.write_program(&owner, &lease, 55, 7, 3).unwrap();
    assert_eq!(n, WTD_WRITE_WORDS);
    assert_eq!(
        &prog[..n],
        &[
            5,
            0x82fa_0000,
            2 | (7 << 8) | 0x3000_0000 | 0x8000_0000,
            0x4800_0000 | (LOCAL_ACK_SOB & 0x07ff_ffff),
            0,
            2 | (7 << 8) | 0x8000_0000,
            LOCAL_POOL_LO + 0x100,
            POOL_HI,
            REMOTE_POOL_LO + 0x200,
            POOL_HI,
            crate::network::sm2::SOB_ADD_ONE,
            0x4000_0000 | ((REMOTE_SOB + 8) & 0x07ff_ffff),
            4,
            0x82fa_4000,
            512,
            512,
            0,
            0,
            0,
            0,
            55,
            0,
            3,
            0xa300_0000,
            0xfca0_0000 + WTD_LOCAL_SLOT,
            0x1000_007f,
        ]
    );
    assert_eq!(prog[26..], [0, 0]);

    // 2. WRITE + WAIT_FENCE (28 words) prefixes CP_FENCE3 packet.
    let fenced = WtdCmd {
        flags: cmd.flags | WTD_FLAG_WAIT_FENCE,
        ..cmd
    };
    let (fprog, fn_) = fenced.write_program(&owner, &lease, 55, 7, 3).unwrap();
    assert_eq!(fn_, WTD_FENCED_WORDS);
    assert_eq!(&fprog[..2], &[0xc001_0001, 0x8800_0000]);
    assert_eq!(&fprog[2..28], &prog[..26]);

    // 3. Plain WRITE without SOBs propagates CQE tag to STATIC_2 and STATIC_8.
    let mut untagged = WtdCmd::write_linear(2, 55, local_hbm, remote_hbm, 64, 0, 0, 0, 0);
    untagged.tag = 0x1234_5678;
    let (tprog, tn) = untagged.write_program(&owner, &lease, 55, 0, 1).unwrap();
    assert_eq!(tn, WTD_WRITE_WORDS);
    assert_eq!(tprog[2], 0x3000_0002);
    assert_eq!(tprog[3], 0);
    assert_eq!(tprog[4], 0x1234_5678);
    assert_eq!(tprog[5], 2);
    assert_eq!(tprog[10], 0x1234_5678);
    assert_eq!(tprog[11], 0);

    // 4. SRAM local/remote addresses + BF16 / FP32 / INT8 reduction + alignment refusals.
    let local_sram = (u64::from(SRAM_HI) << 32) | u64::from(LOCAL_SRAM_LO + 0x100);
    let remote_sram = (u64::from(SRAM_HI) << 32) | u64::from(REMOTE_SRAM_LO + 0x200);
    let bf16 = WtdCmd::write_linear(
        3,
        55,
        local_sram,
        remote_sram,
        256,
        WTD_FLAG_ACKREQ | WTD_FLAG_LOCAL_SOB | WTD_FLAG_REMOTE_SOB,
        REMOTE_SOB,
        crate::network::sm2::SOB_ADD_ONE,
        RED_BF16_ADD,
    );
    let (bprog, bn) = bf16.write_program(&owner, &lease, 55, 2, 4).unwrap();
    assert_eq!(bn, WTD_WRITE_WORDS);
    assert_eq!(bprog[5], 2 | (2 << 8) | (RED_BF16_ADD << 16) | 0x8000_0000);
    assert_eq!(&bprog[6..10], &[LOCAL_SRAM_LO + 0x100, SRAM_HI, REMOTE_SRAM_LO + 0x200, SRAM_HI]);

    let fp32 = WtdCmd {
        reduction: RED_FP32_ADD,
        ..bf16
    };
    let (p32, p32n) = fp32.write_program(&owner, &lease, 55, 3, 5).unwrap();
    assert_eq!(p32n, WTD_WRITE_WORDS);
    assert_eq!(p32[5], 2 | (3 << 8) | (RED_FP32_ADD << 16) | 0x8000_0000);

    // INT8 ADD allows 1-byte alignment; BF16 refuses odd; FP32 refuses 2-byte aligned.
    let int8_odd = WtdCmd::write_linear(
        4,
        55,
        local_sram + 1,
        remote_sram + 1,
        17,
        0,
        0,
        0,
        RED_ENABLE,
    );
    int8_odd.validate(&owner, &lease, 55, 4).unwrap();
    assert!(WtdCmd { reduction: RED_BF16_ADD, ..int8_odd }.validate(&owner, &lease, 55, 4).is_err());
    let bf16_2b = WtdCmd::write_linear(
        4,
        55,
        local_sram + 2,
        remote_sram + 2,
        6,
        0,
        0,
        0,
        RED_BF16_ADD,
    );
    bf16_2b.validate(&owner, &lease, 55, 4).unwrap();
    assert!(WtdCmd { reduction: RED_FP32_ADD, ..bf16_2b }.validate(&owner, &lease, 55, 4).is_err());
    assert!(!reduction_ok(0x002, 0, 0, 64)); // enable bit 0 missing
    assert!(!reduction_ok(RED_ENABLE | (9 << 1), 0, 0, 64)); // unsupported datatype
    assert!(!reduction_ok(RED_BF16_ADD | (1 << 9), 0, 0, 64)); // reserved high bit
    // SRAM addresses refused when lease leaves SRAM disabled.
    assert!(bf16.validate(&owner, &wtd_lease(false), 55, 3).is_err());

    // 5. LOCAL_SOB without ACKREQ refusal and other invalid command fields.
    assert!(
        WtdCmd {
            flags: WTD_FLAG_LOCAL_SOB,
            remote_sob_lbw: 0,
            remote_sob_data: 0,
            ..cmd
        }
        .validate(&owner, &lease, 55, 1)
        .is_err()
    );
    for bad in [
        WtdCmd { op: 0, ..cmd },
        WtdCmd { op: 3, ..cmd },
        WtdCmd { flags: 0x10, ..cmd },
        WtdCmd { qpn: 56, ..cmd },
        WtdCmd { bytes: 0, ..cmd },
        WtdCmd { local_lo: 0, ..cmd },
        WtdCmd { remote_lo: REMOTE_POOL_LO + POOL_BYTES, ..cmd },
        WtdCmd { remote_sob_lbw: REMOTE_SOB + 64 * 4, ..cmd },
        WtdCmd { remote_sob_data: 0, ..cmd },
        WtdCmd { remote_sob_data: 0x0001_0001, ..cmd },
        WtdCmd { tag: 1, ..cmd },
        WtdCmd {
            flags: WTD_FLAG_ACKREQ,
            remote_sob_lbw: REMOTE_SOB,
            remote_sob_data: 0,
            ..cmd
        },
        WtdCmd {
            reserved: [0, 0, 1],
            ..cmd
        },
    ] {
        assert!(bad.validate(&owner, &lease, 55, 1).is_err());
        assert!(bad.write_program(&owner, &lease, 55, 0, 1).is_err());
    }
    assert!(cmd.write_program(&owner, &lease, 55, 256, 1).is_err());
    assert!(cmd.write_program(&owner, &lease, 55, 0, 0).is_err());
    assert!(cmd.write_program(&owner, &lease, 55, 0, MAX_PULSES + 1).is_err());
    assert!(cmd.write_program(&owner, &lease, 55, 255, MAX_PULSES).is_ok());

    // 6. REBIND_QPN valid/invalid.
    let rebind = WtdCmd::rebind_qpn(5, 99);
    rebind.validate(&owner, &lease, 55, 5).unwrap();
    assert!(rebind.write_program(&owner, &lease, 55, 0, 1).is_err());
    for bad in [
        WtdCmd::rebind_qpn(5, 0),
        WtdCmd::rebind_qpn(5, 65536),
        WtdCmd { flags: 1, ..rebind },
        WtdCmd { bytes: 4, ..rebind },
        WtdCmd { local_lo: 4, ..rebind },
        WtdCmd { local_hi: POOL_HI, ..rebind },
        WtdCmd { remote_lo: 4, ..rebind },
        WtdCmd { remote_hi: POOL_HI, ..rebind },
        WtdCmd { remote_sob_lbw: REMOTE_SOB, ..rebind },
        WtdCmd { remote_sob_data: 1, ..rebind },
        WtdCmd { tag: 1, ..rebind },
        WtdCmd { reduction: RED_BF16_ADD, ..rebind },
        WtdCmd { reserved: [1, 0, 0], ..rebind },
    ] {
        assert!(bad.validate(&owner, &lease, 55, 5).is_err());
    }

    // 7. Ctrl::wtd_ready.
    let ready = Ctrl {
        magic: MAGIC,
        abi: ABI,
        caps: caps(NIC_UP) | CAP_WTD,
        state: READY,
        mode: STOCK,
        bind: owner.cookie,
        cookie: owner.cookie,
        arc: owner.arc,
        role: owner.role,
        rank: owner.rank,
        engines: owner.engines,
        ..Ctrl::default()
    };
    assert!(ready.wtd_ready(&owner, STOCK, 0));
    assert!(!ready.ready(&owner, STOCK, 0));
    assert!(!ready.wtd_ready(&owner, MAILBOX, 0));
    let mbx = Ctrl {
        mode: MAILBOX,
        seq: 2,
        ack: 2,
        staged: 2,
        release: 2,
        ..ready
    };
    assert!(mbx.wtd_ready(&owner, MAILBOX, 2));
    for bad in [
        Ctrl { caps: caps(NIC_UP), ..ready },
        Ctrl { state: STAGED, ..ready },
        Ctrl { fault: Fault::Timeout as u32, ..ready },
        Ctrl { ack: 1, ..ready },
    ] {
        assert!(!bad.wtd_ready(&owner, STOCK, 0));
    }
}

#[test]
fn hls2_topology_symmetry_port_masks_and_addresses() {
    // All 8x8 HLS2 module pairs: exact 3 links, reciprocal symmetry, zero external ports.
    for a in 0..HLS2_MODULES as u8 {
        assert!(hls2_peer_links(a, a).is_err());
        assert!(hls2_peer_links(a, HLS2_MODULES as u8).is_err());
        assert!(hls2_peer_links(HLS2_MODULES as u8, a).is_err());
        let mut union_mask = 0u32;
        let mut all_peers = [0u8; HLS2_MODULES - 1];
        let mut idx = 0usize;
        for b in 0..HLS2_MODULES as u8 {
            if a == b {
                continue;
            }
            all_peers[idx] = b;
            idx += 1;
            let ab = hls2_peer_links(a, b).unwrap();
            let ba = hls2_peer_links(b, a).unwrap();
            let pair_mask = hls2_hw_ports_mask(a, &[b]).unwrap();
            assert_eq!(pair_mask.count_ones(), 3);
            assert_eq!(pair_mask & HLS2_EXTERNAL_MASK, 0);
            for sub in 0..3 {
                assert_eq!(ab[sub].sub_nic, sub as u8);
                assert_eq!(ba[sub].sub_nic, sub as u8);
                assert_eq!(ab[sub].local_port, ba[sub].remote_port);
                assert_eq!(ab[sub].remote_port, ba[sub].local_port);
                assert!(!HLS2_EXTERNAL_PORTS.contains(&ab[sub].local_port));
                assert!(!HLS2_EXTERNAL_PORTS.contains(&ab[sub].remote_port));
                assert_ne!(pair_mask & (1u32 << ab[sub].local_port), 0);
            }
            assert_eq!(union_mask & pair_mask, 0);
            union_mask |= pair_mask;
        }
        assert_eq!(union_mask, HLS2_INTERNAL_MASK);
        assert_eq!(hls2_hw_ports_mask(a, &all_peers).unwrap(), HLS2_INTERNAL_MASK);
    }

    // Explicit asymmetric port crossings: M0<->M2 and M4<->M6.
    assert_eq!(
        hls2_peer_links(0, 2).unwrap(),
        [
            ScaleUpLink { local_port: 10, remote_port: 16, sub_nic: 0 },
            ScaleUpLink { local_port: 11, remote_port: 17, sub_nic: 1 },
            ScaleUpLink { local_port: 12, remote_port: 18, sub_nic: 2 },
        ]
    );
    assert_eq!(
        hls2_peer_links(2, 0).unwrap(),
        [
            ScaleUpLink { local_port: 16, remote_port: 10, sub_nic: 0 },
            ScaleUpLink { local_port: 17, remote_port: 11, sub_nic: 1 },
            ScaleUpLink { local_port: 18, remote_port: 12, sub_nic: 2 },
        ]
    );
    assert_eq!(
        hls2_peer_links(4, 6).unwrap(),
        [
            ScaleUpLink { local_port: 16, remote_port: 10, sub_nic: 0 },
            ScaleUpLink { local_port: 17, remote_port: 11, sub_nic: 1 },
            ScaleUpLink { local_port: 18, remote_port: 12, sub_nic: 2 },
        ]
    );
    assert_eq!(
        hls2_peer_links(6, 4).unwrap(),
        [
            ScaleUpLink { local_port: 10, remote_port: 16, sub_nic: 0 },
            ScaleUpLink { local_port: 11, remote_port: 17, sub_nic: 1 },
            ScaleUpLink { local_port: 12, remote_port: 18, sub_nic: 2 },
        ]
    );

    // hls2_hw_ports_mask error cases.
    assert!(hls2_hw_ports_mask(0, &[]).is_err());
    assert!(hls2_hw_ports_mask(0, &[0]).is_err());
    assert!(hls2_hw_ports_mask(0, &[1, 1]).is_err());
    assert!(hls2_hw_ports_mask(0, &[8]).is_err());
    assert!(hls2_hw_ports_mask(8, &[1]).is_err());

    // Dense 1-based IB port mapping.
    let all_24 = 0x00ff_ffffu32;
    for p in 0..MAX_PORTS as u8 {
        assert_eq!(hw_port_to_ib_port(p, all_24).unwrap(), p + 1);
    }
    assert!(hw_port_to_ib_port(24, all_24).is_err());
    assert!(hw_port_to_ib_port(0, 1 << 24).is_err());
    // With external ports {8, 22, 23} absent, internal ports pack densely into 1..=21.
    for ext in HLS2_EXTERNAL_PORTS {
        assert!(hw_port_to_ib_port(ext, HLS2_INTERNAL_MASK).is_err());
    }
    assert_eq!(hw_port_to_ib_port(7, HLS2_INTERNAL_MASK).unwrap(), 8);
    assert_eq!(hw_port_to_ib_port(9, HLS2_INTERNAL_MASK).unwrap(), 9);
    assert_eq!(hw_port_to_ib_port(21, HLS2_INTERNAL_MASK).unwrap(), 21);
    let sparse = (1u32 << 2) | (1u32 << 10) | (1u32 << 17);
    assert_eq!(hw_port_to_ib_port(2, sparse).unwrap(), 1);
    assert_eq!(hw_port_to_ib_port(10, sparse).unwrap(), 2);
    assert_eq!(hw_port_to_ib_port(17, sparse).unwrap(), 3);
    assert!(hw_port_to_ib_port(3, sparse).is_err());

    // hw_mask_to_ib_mask: strict refusal of 0, external ports, disabled ports, out-of-range bits.
    let m0_to_m2 = hls2_hw_ports_mask(0, &[2]).unwrap(); // HW ports 10, 11, 12
    let ib_all24 = hw_mask_to_ib_mask(m0_to_m2, all_24).unwrap();
    assert_eq!(ib_all24, (1u64 << 11) | (1u64 << 12) | (1u64 << 13));
    let ib_int21 = hw_mask_to_ib_mask(m0_to_m2, HLS2_INTERNAL_MASK).unwrap();
    assert_eq!(ib_int21, (1u64 << 10) | (1u64 << 11) | (1u64 << 12));
    assert!(hw_mask_to_ib_mask(0, all_24).is_err());
    assert!(hw_mask_to_ib_mask(0, HLS2_INTERNAL_MASK).is_err());
    for ext in HLS2_EXTERNAL_PORTS {
        assert!(hw_mask_to_ib_mask(m0_to_m2 | (1u32 << ext), all_24).is_err());
    }
    assert!(hw_mask_to_ib_mask(m0_to_m2, all_24 & !(1 << 11)).is_err());
    assert!(hw_mask_to_ib_mask(1 << 24, all_24).is_err());
    assert!(hw_mask_to_ib_mask(m0_to_m2, all_24 | (1 << 24)).is_err());

    // verify_opened_ucontext_masks matching real hbl_ib_alloc_ucontext semantics:
    // - resp_ib_ports_mask: 1-based IB mask opened for THIS context
    // - resp_hw_ports_mask: 0-based HW mask of ALL enabled ports on THIS device
    // - resp_ext_ports_mask: 1-based IB mask of ALL external ports on THIS device
    let dev_ext_ib_all24: u64 = (1 << 9) | (1 << 23) | (1 << 24);
    verify_opened_ucontext_masks(m0_to_m2, ib_all24, ib_all24, u64::from(all_24), dev_ext_ib_all24)
        .unwrap();
    verify_opened_ucontext_masks(
        m0_to_m2,
        ib_int21,
        ib_int21,
        u64::from(HLS2_INTERNAL_MASK),
        0,
    )
    .unwrap();
    // Refusals: zero masks, bit 0 set, external in request, mismatch, extra port,
    // device HW mask mismatch / missing port / out-of-range, external overlap.
    assert!(verify_opened_ucontext_masks(0, ib_all24, ib_all24, u64::from(all_24), dev_ext_ib_all24).is_err());
    assert!(verify_opened_ucontext_masks(m0_to_m2, 0, 0, u64::from(all_24), dev_ext_ib_all24).is_err());
    assert!(verify_opened_ucontext_masks(m0_to_m2, ib_all24 | 1, ib_all24 | 1, u64::from(all_24), dev_ext_ib_all24).is_err());
    assert!(verify_opened_ucontext_masks(m0_to_m2 | (1 << 8), ib_all24 | (1 << 9), ib_all24 | (1 << 9), u64::from(all_24), dev_ext_ib_all24).is_err());
    // Extra port opened by kernel in resp_ib_ports_mask:
    assert!(verify_opened_ucontext_masks(m0_to_m2, ib_all24, ib_all24 | (1 << 1), u64::from(all_24), dev_ext_ib_all24).is_err());
    // Missing port in resp_ib_ports_mask:
    assert!(verify_opened_ucontext_masks(m0_to_m2, ib_all24, ib_all24 & !(1 << 11), u64::from(all_24), dev_ext_ib_all24).is_err());
    // External port overlap in resp_ext_ports_mask:
    assert!(verify_opened_ucontext_masks(m0_to_m2, ib_all24, ib_all24, u64::from(all_24), dev_ext_ib_all24 | (1 << 11)).is_err());
    // Device HW mask disagrees with expected IB mapping (all24 vs internal21), zero, or >24 bits:
    assert!(verify_opened_ucontext_masks(m0_to_m2, ib_all24, ib_all24, u64::from(HLS2_INTERNAL_MASK), 0).is_err());
    assert!(verify_opened_ucontext_masks(m0_to_m2, ib_all24, ib_all24, 0, 0).is_err());
    assert!(verify_opened_ucontext_masks(m0_to_m2, ib_all24, ib_all24, u64::from(all_24) | (1 << 24), dev_ext_ib_all24).is_err());
    assert!(verify_opened_ucontext_masks(m0_to_m2, ib_all24, ib_all24, u64::from(all_24 & !(1 << 10)), dev_ext_ib_all24).is_err());

    // QMAN CP_FENCE3_RDATA_4 and UMR DB FIFO LBW addresses.
    assert_eq!(nic_qman_fence3_addr(0).unwrap(), 0x1000_007f_fd41_a2dc);
    assert_eq!(nic_qman_fence3_addr(1).unwrap(), 0x1000_007f_fd43_a2dc);
    assert_eq!(nic_qman_fence3_addr(2).unwrap(), 0x1000_007f_fd49_a2dc);
    assert_eq!(nic_qman_fence3_addr(23).unwrap(), 0x1000_007f_fd9b_a2dc);
    assert!(nic_qman_fence3_addr(24).is_err());
    assert!(nic_qman_fence3_addr(u8::MAX).is_err());

    assert_eq!(nic_umr_db_addr(0, 1).unwrap(), 0x1000_007f_fd40_0000);
    assert_eq!(nic_umr_db_addr(0, 2).unwrap(), 0x1000_007f_fd40_0080);
    assert_eq!(nic_umr_db_addr(0, 3).unwrap(), 0x1000_007f_fd40_1000);
    assert_eq!(nic_umr_db_addr(0, 30).unwrap(), 0x1000_007f_fd40_e080);
    assert_eq!(nic_umr_db_addr(1, 1).unwrap(), 0x1000_007f_fd42_0000);
    assert_eq!(nic_umr_db_addr(2, 1).unwrap(), 0x1000_007f_fd48_0000);
    assert_eq!(nic_umr_db_addr(23, 30).unwrap(), 0x1000_007f_fd9a_e080);
    assert!(nic_umr_db_addr(0, 0).is_err());
    assert!(nic_umr_db_addr(0, 31).is_err());
    assert!(nic_umr_db_addr(24, 1).is_err());
}

#[test]
fn wqe_index_mask_and_host_tx_reduction_codec() {
    // Hardware WQE.wqe_index wraps modulo min(wq_size, 256).
    assert_eq!(wqe_index_mask(16), 15);
    assert_eq!(wqe_index_mask(32), 31);
    assert_eq!(wqe_index_mask(64), 63);
    assert_eq!(wqe_index_mask(128), 127);
    assert_eq!(wqe_index_mask(256), 255);
    assert_eq!(wqe_index_mask(512), 255);
    assert_eq!(wqe_index_mask(32768), 255);

    let tx = Tx {
        index: 19,
        bytes: 4096,
        local: 0x1001_6001_0000_1000,
        remote: 0x1001_6001_0080_0000,
        tag: crate::network::sm2::SOB_ADD_ONE,
        completion: Completion::Sob {
            lbw: 0xfc50_0804,
            data: 0,
            increment: false,
        },
        solicited: false,
        request_ack: true,
    };
    let plain = tx.encode().unwrap();
    assert_eq!(tx.encode_with_reduction(0).unwrap(), plain);
    assert_eq!(Tx::decode_with_reduction(plain).unwrap(), (tx, 0));

    let fp32 = tx.encode_with_reduction(RED_FP32_ADD).unwrap();
    assert_eq!(fp32[0], plain[0] | (RED_FP32_ADD << 16));
    assert_eq!(&fp32[1..], &plain[1..]);
    assert_eq!(Tx::decode_with_reduction(fp32).unwrap(), (tx, RED_FP32_ADD));
    assert!(Tx::decode(fp32).is_err());

    let bf16 = tx.encode_with_reduction(RED_BF16_ADD).unwrap();
    assert_eq!(bf16[0], plain[0] | (RED_BF16_ADD << 16));
    assert_eq!(Tx::decode_with_reduction(bf16).unwrap(), (tx, RED_BF16_ADD));

    // Misaligned FP32 / BF16 or invalid opcode must be rejected.
    let bad_align_tx = Tx { bytes: 6, ..tx };
    assert!(bad_align_tx.encode_with_reduction(RED_FP32_ADD).is_err());
    assert!(bad_align_tx.encode_with_reduction(RED_BF16_ADD).is_ok());
    assert!(tx.encode_with_reduction(0x0002).is_err());
    assert!(tx.encode_with_reduction(1 << 9).is_err());
}
