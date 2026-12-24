// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use crate::runtime::pinned::tests::Pool;

const BASE: u64 = 0x1001_6000_0000_0000;
const CARD: usize = 1 << 16;
const LARGE: usize = 3 << 20;
const DEPTH: usize = 3;

struct Moving {
    target: u64,
    transfer: Transfer,
    /// The buffer when the transfer started.
    sent: Vec<u8>,
}

/// Reads each buffer only when its transfer completes, the latest moment
/// that the card could, and requires that nothing has changed until then.
struct Model {
    card: Vec<u8>,
    moving: VecDeque<Moving>,
    reached: u64,
    target: u64,
    /// Transfers that each poll finds complete.
    per_poll: usize,
    fail_start: Option<u64>,
    fail_wait: bool,
    waits: usize,
}

fn memory(transfer: &Transfer) -> Vec<u8> {
    // SAFETY: the test pool uses host addresses of live buffers, and no
    // other thread runs.
    unsafe { std::slice::from_raw_parts(transfer.src as *const u8, transfer.bytes as usize) }
        .to_vec()
}

impl Model {
    fn new(per_poll: usize) -> Self {
        Self {
            card: vec![0xee; CARD],
            moving: VecDeque::new(),
            reached: 40,
            target: 40,
            per_poll,
            fail_start: None,
            fail_wait: false,
            waits: 0,
        }
    }

    fn large() -> Self {
        Self {
            card: vec![0xee; LARGE],
            ..Self::new(0)
        }
    }

    fn land(&mut self) {
        let done = self.moving.pop_front().expect("nothing in flight");
        let now = memory(&done.transfer);
        assert!(now == done.sent, "buffer changed during its transfer");
        let at = (done.transfer.dst - BASE) as usize;
        self.card[at..at + now.len()].copy_from_slice(&now);
        self.reached = done.target;
    }
}

impl Queue for Model {
    fn start(&mut self, transfer: Transfer) -> Result<u64> {
        if self.fail_start == Some(self.target) {
            return Err("start failed".into());
        }
        if self.moving.len() == DEPTH {
            self.land();
        }
        let range = |t: &Transfer| t.dst..t.dst + u64::from(t.bytes);
        let new = range(&transfer);
        assert!(
            self.moving
                .iter()
                .map(|m| range(&m.transfer))
                .all(|old| { old.end <= new.start || new.end <= old.start }),
            "two transfers in flight to the same bytes"
        );
        self.target += 1;
        self.moving.push_back(Moving {
            target: self.target,
            sent: memory(&transfer),
            transfer,
        });
        Ok(self.target)
    }

    fn wait(&mut self, target: u64) -> Result<()> {
        self.waits += 1;
        if self.fail_wait {
            return Err("late completion".into());
        }
        assert!(target <= self.target);
        while self.reached < target {
            self.land();
        }
        Ok(())
    }

    fn poll(&mut self) -> Result<()> {
        for _ in 0..self.per_poll.min(self.moving.len()) {
            self.land();
        }
        Ok(())
    }

    fn reached(&self) -> u64 {
        self.reached
    }
}

fn span(offset: u64, bytes: u64) -> Span {
    let all = Arena::hbm(BASE, LARGE as u64).unwrap().backing();
    all.subspan(offset, bytes).unwrap()
}

fn byte(at: usize, round: usize) -> u8 {
    (at.wrapping_mul(0x9e37) >> 7) as u8 ^ round as u8
}

/// Buffers go round while a range fills. Each is overwritten at once when it
/// comes back, so an early return changes bytes on the card.
#[test]
fn recycled_buffers_never_change_bytes_in_flight() {
    for count in [1, 2, 3, 4, 7] {
        for per_poll in [0, 1, 3] {
            for piece in [1, 127, 128, 1000, 4096] {
                let (pool, mut free, close) = Pool::new(count, 4096);
                let (mut list, mut card) = (List::default(), Model::new(per_poll));
                let end = (40 * piece + 77).min(CARD - 5);
                let mut sent = VecDeque::new();
                for at in (5..end).step_by(piece) {
                    while free.is_empty() {
                        let mut back = list.next(&mut card).unwrap().unwrap();
                        assert_eq!(sent.pop_front(), Some(back.device_address()));
                        back.fill(0x5a);
                        free.push(back);
                    }
                    let mut buffer = free.pop().unwrap();
                    let len = piece.min(end - at);
                    for (i, b) in buffer[..len].iter_mut().enumerate() {
                        *b = byte(at + i, 0);
                    }
                    sent.push_back(buffer.device_address());
                    list.send(&mut card, span(at as u64, len as u64), buffer)
                        .unwrap();
                    card.poll().unwrap();
                    list.collect(card.reached());
                }
                while let Some(mut back) = list.next(&mut card).unwrap() {
                    assert_eq!(sent.pop_front(), Some(back.device_address()));
                    back.fill(0x5a);
                    free.push(back);
                }
                assert!(sent.is_empty() && card.moving.is_empty());
                assert_eq!(free.len(), count);
                for (at, &b) in card.card.iter().enumerate() {
                    let want = if (5..end).contains(&at) {
                        byte(at, 0)
                    } else {
                        0xee
                    };
                    assert_eq!(b, want, "byte {at}");
                }
                drop(free);
                close().unwrap();
                assert_eq!(pool.live(), 0);
            }
        }
    }
}

#[test]
fn later_uploads_to_the_same_bytes_win() {
    let (_pool, buffers, _close) = Pool::new(3, 256);
    let (mut list, mut card) = (List::default(), Model::new(0));
    for (round, mut buffer) in buffers.into_iter().enumerate() {
        buffer.fill(round as u8 + 1);
        // The last byte of one round is the first of the next one.
        list.send(&mut card, span(255 * round as u64, 256), buffer)
            .unwrap();
    }
    assert_eq!(card.waits, 2);
    assert_eq!((list.pending.len(), list.done.len()), (1, 2));
    list.wait(&mut card, 43).unwrap();
    assert_eq!([card.card[254], card.card[255]], [1, 2]);
    assert_eq!([card.card[510], card.card[765]], [3, 3]);
}

#[test]
fn a_reader_waits_only_for_uploads_that_it_can_see() {
    let (_pool, buffers, _close) = Pool::new(3, 256);
    let (mut list, mut card) = (List::default(), Model::new(0));
    for (i, buffer) in buffers.into_iter().enumerate() {
        list.send(&mut card, span(1024 * i as u64, 256), buffer)
            .unwrap();
    }
    for (offset, bytes, waits, left) in [(256, 768, 0, 3), (1279, 1, 1, 1), (0, 1024, 1, 1)] {
        list.finish_to(&mut card, span(offset, bytes)).unwrap();
        assert_eq!((card.waits, list.pending.len()), (waits, left));
    }
    list.finish_to(&mut card, span(0, CARD as u64)).unwrap();
    assert_eq!((list.pending.len(), list.done.len()), (0, 3));
}

#[test]
fn failed_transfers_keep_every_buffer_in_the_session() {
    let (pool, buffers, close) = Pool::new(3, 256);
    let mut buffers = buffers.into_iter();
    let (mut list, mut card) = (List::default(), Model::new(0));
    list.send(&mut card, span(0, 256), buffers.next().unwrap())
        .unwrap();
    card.fail_start = Some(card.target);
    let error = list
        .send(&mut card, span(256, 256), buffers.next().unwrap())
        .unwrap_err();
    assert_eq!(error.to_string(), "start failed");
    card.fail_wait = true;
    assert!(list.next(&mut card).is_err());
    // The new transfer must first wait for the older one.
    assert!(
        list.send(&mut card, span(0, 1), buffers.next().unwrap())
            .is_err()
    );
    assert_eq!(
        (list.pending.len(), list.done.len(), list.kept.len()),
        (1, 0, 2)
    );
    assert_eq!(pool.live(), 3);
    assert!(card.moving.len() == 1 && card.target == 41);
    // As in a close: the last transfer ends before its buffer is dropped.
    card.land();
    drop(list);
    close().unwrap();
}

#[test]
fn completed_buffers_come_back_once_and_in_order() {
    let (_pool, buffers, _close) = Pool::new(3, 64);
    let order: Vec<_> = buffers.iter().map(UploadBuffer::device_address).collect();
    let (mut list, mut card) = (List::default(), Model::new(2));
    assert!(list.next(&mut card).unwrap().is_none());
    for (i, buffer) in buffers.into_iter().enumerate() {
        list.send(&mut card, span(64 * i as u64, 64), buffer)
            .unwrap();
    }
    card.poll().unwrap();
    list.collect(card.reached());
    let mut back = Vec::new();
    while let Some(buffer) = list.next(&mut card).unwrap() {
        back.push(buffer.device_address());
        assert_eq!(card.waits, usize::from(back.len() == 3));
    }
    assert_eq!(back, order);
}

#[test]
fn upload_errors_return_the_buffer_only_when_nothing_started() {
    let (_pool, mut buffers, _close) = Pool::new(1, 64);
    let refused = UploadError::refused(buffers.remove(0), "foreign".into());
    assert_eq!(refused.to_string(), "foreign");
    assert_eq!(refused.into_buffer().unwrap().len(), 64);
    let boxed: Box<dyn std::error::Error> = UploadError::failed("late".into()).into();
    let failed = boxed.downcast::<UploadError>().unwrap();
    assert!(failed.into_buffer().is_none());
}

/// The model fails if a half changes before its transfer has completed.
#[test]
fn two_halves_send_every_byte_once() {
    let piece = PIECE as usize;
    let sizes = [
        1,
        piece - 1,
        piece,
        piece + 1,
        2 * piece,
        2 * piece + 77,
        5 * piece + 3,
    ];
    for (round, len) in sizes.into_iter().enumerate() {
        for at in [0, 77] {
            let mut card = Model::large();
            let mut staging = vec![0xd3; 2 * piece];
            let src: Vec<u8> = (0..len).map(|i| byte(i, round)).collect();
            let (host, dst) = (staging.as_mut_ptr(), span(at as u64, len as u64));
            // SAFETY: `staging` holds two pieces and outlives the model.
            unsafe { send_pieces(&mut card, host, host as u64, dst, &src) }.unwrap();
            assert!(card.moving.is_empty(), "returned with a transfer in flight");
            assert_eq!(card.target - 40, len.div_ceil(piece) as u64);
            assert!(card.card[at..at + len] == src);
            let rest = card.card[..at].iter().chain(&card.card[at + len..]);
            assert!(rest.copied().all(|b| b == 0xee));
        }
    }
}

#[test]
fn a_failed_piece_stops_the_upload() {
    let src = vec![7; 4 * PIECE as usize];
    let run = |card: &mut Model| {
        let mut staging = vec![0; 2 * PIECE as usize];
        let host = staging.as_mut_ptr();
        // SAFETY: `staging` holds two pieces. The model does not read it
        // after this call.
        unsafe { send_pieces(card, host, host as u64, span(0, src.len() as u64), &src) }
    };
    for started in 0..4 {
        let mut card = Model::large();
        card.fail_start = Some(40 + started);
        assert!(run(&mut card).is_err());
        assert_eq!(card.target, 40 + started);
    }
    let mut card = Model::large();
    card.fail_wait = true;
    assert!(run(&mut card).is_err());
}
