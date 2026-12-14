use super::wqe::{Completion, Cqe, Doorbell, Rx, Tx, Wtd, WtdImage};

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
