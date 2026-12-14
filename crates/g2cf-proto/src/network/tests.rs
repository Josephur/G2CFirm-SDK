use super::*;

#[test]
fn complete_packets_and_all_proper_prefixes() {
    let mut v2 = [0u32; 40];
    v2[0] = (38 << 19) | (1 << 13);
    v2[1] = 0xfc50_0000;
    let cases: &[(u32, u32, Kind, &[u32])] = &[
        (NIC_UP, 1, Kind::Global, &[0x0008_0000, 0xfc50_0000, 0x3021]),
        (NIC_UP, 1, Kind::GlobalV2, &v2),
        (
            NIC_UP,
            0,
            Kind::CollectiveContext,
            &[0x0c01_0060, 55, 0x800],
        ),
        (NIC_UP, 0, Kind::CreditNop, &[0x1406_0000]),
        (NIC_UP, 0, Kind::Long, &[0x1f00_0000, 0, 512, 128, 32]),
        (NIC_UP, 1, Kind::ReceiveInOrder, &[0x2800_0001, 3]),
        (NIC_UP, 0, Kind::SendReceive, &[0x6001_6000, 0, 16]),
        (NIC_UP, 0, Kind::Short, &[0xc000_0001, 0]),
        (
            NIC_OUT,
            1,
            Kind::Global,
            &[0x1200_0000, 0xfc50_0000, 0x3021],
        ),
        (NIC_OUT, 0, Kind::ScaleOut, &[0x0200_4000, 256, 0, 65536, 0]),
        (
            NIC_OUT,
            1,
            Kind::ScaleOut,
            &[0x0000_4121, 256, 0, 1, 2, 3, 4, 5],
        ),
        (
            EDMA_PM,
            1,
            Kind::Sibo,
            &[0, 0, 256, 0x1000, 0x1001_6000, 0, 0x16000],
        ),
        (EDMA_SM, 2, Kind::SiboMemset, &[0x4500_0002, 0, 256, 0]),
        (
            EDMA_SLAVE,
            3,
            Kind::LinearMemset,
            &[6, 256, 0, 0x1001_6000, 0],
        ),
        (EDMA_PM, 4, Kind::EdmaContext, &[0x0800_0018, 0, 0]),
        (
            EDMA_SM,
            1,
            Kind::Linear,
            &[0x4500_0001, 10, 256, 0x1000, 0x1001_6000, 0, 0x16000],
        ),
    ];
    for &(role, q, kind, words) in cases {
        let packet = Packet::parse(role, q, words).unwrap();
        assert_eq!(packet.kind(), kind);
        for len in 0..words.len() {
            assert!(!packet_valid(role, q, &words[..len]));
        }
        let mut longer = [0u32; MAX_WORDS];
        longer[..words.len()].copy_from_slice(words);
        assert!(!packet_valid(role, q, &longer[..words.len() + 1]));
        assert!(!packet_valid(
            role,
            if role <= NIC_OUT { q ^ 1 } else { 5 },
            words
        ));
        assert!(!packet_valid(0, q, words));
        assert!(!packet_valid(6, q, words));
        let mut bytes = [0x5a; MAX_WORDS * 4];
        assert!(packet.write_le(&mut bytes[..3]).is_err());
        assert_eq!(bytes, [0x5a; MAX_WORDS * 4]);
        let n = packet.write_le(&mut bytes).unwrap();
        assert_eq!(n, words.len() * 4);
        assert_eq!(&bytes[..4], &words[0].to_le_bytes());
        assert_eq!(
            packet.credit_bytes(),
            if kind == Kind::CreditNop {
                12
            } else {
                n as u32
            }
        );
    }
}

#[test]
fn reject_bad_directions_lengths_reserved_bits_and_cross_window_sobs() {
    assert!(!packet_valid(NIC_UP, 0, &[0x1400_0000]));
    assert!(!packet_valid(NIC_UP, 0, &[0x1406_0001]));
    assert!(!packet_valid(NIC_UP, 0, &[0x1401_0000]));
    assert!(!packet_valid(NIC_UP, 0, &[0x0c01_0061, 55, 0x800]));
    assert!(!packet_valid(NIC_UP, 0, &[0x60c1_6000, 0, 16]));
    assert!(!packet_valid(
        NIC_OUT,
        1,
        &[0x0000_4121, 256, 0, 1, 2, 3, 4, 0x10000]
    ));
    assert!(!packet_valid(
        EDMA_PM,
        1,
        &[0x4500_0001, 10, 256, 0, 0, 0, 1 << 28]
    ));
    assert!(!packet_valid(EDMA_SM, 1, &[0x0800_0038, 0, 0]));
    for addr in [0xfc10_0000u32, 0xfc30_0000, 0xfc50_0000, 0xfc70_0000] {
        for offset in [0, 4, 0x7ffc] {
            assert!(is_sob(addr + offset));
        }
        for bad in [addr - 4, addr + 1, addr + 0x8000, addr + 0x800000] {
            assert!(!is_sob(bad));
            assert!(!packet_valid(NIC_UP, 1, &[1 << 19, bad, 0x3021]));
        }
    }
}

#[test]
fn linear_wqe_bit_numbers_and_completion_types() {
    use wqe::{Completion, Cqe, Rx, Tx};
    let tx = Tx {
        index: 255,
        bytes: 128,
        local: 0x1001_6000_ffff_ffc0,
        remote: 0x1001_6001_0000_0000,
        tag: 7,
        completion: Completion::Sob {
            lbw: 0xfc50_0040,
            data: 3,
            increment: true,
        },
        solicited: true,
        request_ack: true,
    };
    let encoded = [
        0xa000_ff02,
        128,
        0xffff_ffc0,
        0x1001_6000,
        0,
        0x1001_6001,
        7,
        0x7c50_0040,
    ];
    assert_eq!(tx.encode().unwrap(), encoded);
    assert_eq!(Tx::decode(encoded).unwrap(), tx);
    for bit in [0, 2, 5, 6, 7, 16, 28, 30] {
        let mut bad = encoded;
        bad[0] ^= 1 << bit;
        assert!(Tx::decode(bad).is_err());
    }
    assert!(
        Tx {
            remote: u64::MAX,
            ..tx
        }
        .encode()
        .is_err()
    );
    let rx = Rx {
        index: 0,
        bytes: 128,
        tag: 7,
        completion: Completion::Sob {
            lbw: 0xfc50_0040,
            data: 7,
            increment: true,
        },
    };
    assert_eq!(rx.encode().unwrap(), [0x8000_0002, 0x7c50_0040, 128, 7]);
    assert_eq!(Rx::decode(rx.encode().unwrap()).unwrap(), rx);
    assert!(
        Tx {
            completion: rx.completion,
            ..tx
        }
        .encode()
        .is_err()
    );
    for completion in [Completion::None, Completion::Queue] {
        let tx = Tx { completion, ..tx };
        assert_eq!(Tx::decode(tx.encode().unwrap()).unwrap(), tx);
        let rx = Rx { completion, ..rx };
        assert_eq!(Rx::decode(rx.encode().unwrap()).unwrap(), rx);
    }
    assert!(Rx::decode([0x8000_0002, 0x8000_0000, 128, 7]).is_err());
    assert!(Rx::decode([2, 0xc000_0000, 128, 7]).is_err());
    assert!(Cqe::decode([0x8101_2345, 255, 7, 128]).is_err());
    let cqe = Cqe::decode([0x8101_2345, 255, 7, 0]).unwrap();
    assert!(cqe.requester);
    assert_eq!(cqe.qpn, 0x12345);
    assert_eq!(cqe.index, 255);
    assert_eq!(cqe.encode().unwrap(), [0x8101_2345, 255, 7, 0]);
    let response = Cqe::decode([0x8001_2345, 255, 7, 128]).unwrap();
    assert!(!response.requester && response.bytes == 128);
    for bad in [0x0101_2345, 0x8301_2345] {
        assert!(Cqe::decode([bad, 255, 7, 128]).is_err());
    }
}

mod copies;
mod ports;
mod wtd;
