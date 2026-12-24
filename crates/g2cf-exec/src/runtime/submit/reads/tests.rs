// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use std::cell::Cell;

const BASE: u64 = 0x1001_6000_0000_0000;

/// What the model does with one transfer.
#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    /// Complete without writing anything.
    Missing(u64),
    /// Complete after writing this many bytes less than requested.
    Short(u64, usize),
    Start(u64),
    Finish(u64),
}

/// Device bytes are a function of the address. A transfer writes at finish,
/// so any use of a half in flight is caught.
struct Model {
    halves: [Vec<u8>; 2],
    /// Bytes poisoned since the last transfer into each half.
    clean: [usize; 2],
    flight: Option<(usize, Span)>,
    /// Source offset and length of each started transfer.
    sent: Vec<(u64, u64)>,
    /// A half that the CPU touched while another transfer ran.
    overlapped: usize,
    fault: Fault,
}

fn byte(address: u64) -> u8 {
    let x = (address - BASE).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    // Never the poison value, so leftover poison always differs.
    match (x >> 56) as u8 {
        0xd3 => 0x3d,
        other => other,
    }
}

impl Model {
    fn new(fault: Fault) -> Self {
        Self {
            // Stale contents of an earlier upload.
            halves: std::array::from_fn(|_| vec![0x77; PIECE as usize]),
            clean: [0; 2],
            flight: None,
            sent: Vec::new(),
            overlapped: 0,
            fault,
        }
    }

    fn idle(&self, half: usize) {
        assert!(self.flight.is_none_or(|(busy, _)| busy != half));
    }
}

impl Halves for Model {
    fn poison(&mut self, half: usize, len: usize) {
        self.idle(half);
        self.overlapped += usize::from(self.flight.is_some());
        self.halves[half][..len].fill(0xd3);
        self.clean[half] = len;
    }

    fn start(&mut self, half: usize, source: Span) -> Result<()> {
        assert!(self.flight.is_none(), "two transfers in flight");
        assert_eq!(self.clean[half] as u64, source.bytes(), "not poisoned");
        if self.fault == Fault::Start(self.sent.len() as u64) {
            return Err("start failed".into());
        }
        self.sent.push((source.address() - BASE, source.bytes()));
        self.flight = Some((half, source));
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        let (half, source) = self.flight.take().expect("nothing to wait for");
        self.clean[half] = 0;
        let index = self.sent.len() as u64 - 1;
        let len = match self.fault {
            Fault::Missing(i) if i == index => 0,
            Fault::Short(i, less) if i == index => source.bytes() as usize - less,
            Fault::Finish(i) if i == index => return Err("late completion".into()),
            _ => source.bytes() as usize,
        };
        for (at, out) in self.halves[half][..len].iter_mut().enumerate() {
            *out = byte(source.address() + at as u64);
        }
        Ok(())
    }

    fn bytes(&self, half: usize, len: usize) -> &[u8] {
        self.idle(half);
        &self.halves[half][..len]
    }
}

fn span(offset: u64, bytes: u64) -> Span {
    Arena::hbm(BASE, 64 << 20)
        .unwrap()
        .backing()
        .subspan(offset, bytes)
        .unwrap()
}

fn expected(offset: u64, bytes: u64) -> Vec<u8> {
    (offset..offset + bytes).map(|i| byte(BASE + i)).collect()
}

fn collect(model: &mut Model, src: Span) -> std::result::Result<(Vec<u8>, Vec<usize>), Stop> {
    let (mut all, mut sizes) = (Vec::new(), Vec::new());
    read(model, src, |part| {
        all.extend_from_slice(part);
        sizes.push(part.len());
        Ok(())
    })?;
    Ok((all, sizes))
}

/// Settle and report whether the session would be tainted.
fn settle(stop: Stop) -> (String, bool) {
    let tainted = Cell::new(false);
    let error = stop.settle(|| tainted.set(true)).to_string();
    (error, tainted.get())
}

#[test]
fn ascending_pieces_cover_unaligned_ranges_exactly() {
    for (offset, bytes) in [
        (0, 1),
        (1, 1),
        (127, 130),
        (4095, 2),
        (0, PIECE - 1),
        (3, PIECE),
        (PIECE - 1, 2),
        (0, PIECE + 1),
        (5, 2 * PIECE),
        (129, 2 * PIECE + 1),
        (0, 3 * PIECE - 1),
        (0, STAGING),
        (77, STAGING + 13),
    ] {
        let mut model = Model::new(Fault::None);
        let Ok((all, sizes)) = collect(&mut model, span(offset, bytes)) else {
            panic!("read {offset}+{bytes} failed");
        };
        assert!(all == expected(offset, bytes), "bytes of {offset}+{bytes}");
        let count = bytes.div_ceil(PIECE) as usize;
        assert_eq!(sizes.len(), count);
        assert!(sizes[..count - 1].iter().all(|&n| n as u64 == PIECE));
        let sent: Vec<_> = (0..count as u64)
            .map(|i| (offset + i * PIECE, PIECE.min(bytes - i * PIECE)))
            .collect();
        assert_eq!(model.sent, sent);
        assert!(model.flight.is_none());
        // Every fill but the first runs beside a transfer.
        assert_eq!(model.overlapped, count - 1);
    }
}

#[test]
fn missing_and_short_transfers_expose_poison_not_stale_bytes() {
    let bytes = 4 * PIECE + 100;
    let want = expected(9, bytes);
    for i in 0..5 {
        for less in [1, 100, usize::MAX] {
            let fault = match less {
                usize::MAX => Fault::Missing(i),
                _ => Fault::Short(i, less),
            };
            let Ok((all, _)) = collect(&mut Model::new(fault), span(9, bytes)) else {
                panic!("the model reports completion");
            };
            let end = ((i + 1) * PIECE).min(bytes) as usize;
            let start = (i * PIECE) as usize;
            let bad = end - less.min(end - start)..end;
            assert!(all[bad.clone()].iter().all(|&b| b == 0xd3));
            assert!(all[..bad.start] == want[..bad.start]);
            assert!(all[bad.end..] == want[bad.end..]);
        }
    }
}

#[test]
fn reader_errors_and_panics_drain_and_leave_the_session_usable() {
    let bytes = 4 * PIECE + 100;
    for i in 0..5 {
        for panics in [false, true] {
            let mut model = Model::new(Fault::None);
            let mut calls = 0;
            let Err(stop) = read(&mut model, span(0, bytes), |_| {
                calls += 1;
                if calls == i + 1 {
                    if panics {
                        // Skip the hook, so that the test output stays clean.
                        resume_unwind(Box::new("reader panic"));
                    }
                    return Err("reader error".into());
                }
                Ok(())
            }) else {
                panic!("the reader stopped");
            };
            assert_eq!(calls, i + 1);
            assert!(model.flight.is_none(), "transfer left behind");
            assert_eq!(model.sent.len() as u64, (i + 2).min(5));
            if panics {
                let tainted = Cell::new(false);
                let settle = || stop.settle(|| tainted.set(true));
                let payload = catch_unwind(AssertUnwindSafe(settle)).unwrap_err();
                assert_eq!(*payload.downcast::<&str>().unwrap(), "reader panic");
                assert!(!tainted.get());
            } else {
                assert_eq!(settle(stop), ("reader error".into(), false));
            }
            // The same halves serve the next read.
            model.sent.clear();
            let Ok((all, _)) = collect(&mut model, span(1, bytes)) else {
                panic!("next read failed");
            };
            assert!(all == expected(1, bytes));
        }
    }
}

#[test]
fn failed_transfers_taint_and_stop_before_their_piece() {
    let src = span(0, 3 * PIECE);
    for i in 0..3 {
        for (fault, message) in [
            (Fault::Start(i), "start failed"),
            (Fault::Finish(i), "late completion"),
        ] {
            let mut model = Model::new(fault);
            let mut calls = 0;
            let Err(stop) = read(&mut model, src, |_| {
                calls += 1;
                Ok(())
            }) else {
                panic!("transfer failure ignored");
            };
            assert_eq!(settle(stop), (message.into(), true));
            // Piece i - 1 waits for the start of piece i.
            let late = matches!(fault, Fault::Start(_)) && i > 0;
            assert_eq!(calls, i - u64::from(late));
            assert!(model.flight.is_none());
        }
    }
}

#[test]
fn failed_drain_after_a_stopped_reader_taints() {
    let src = span(0, 3 * PIECE);
    let mut model = Model::new(Fault::Finish(1));
    let Err(stop) = read(&mut model, src, |_| Err("disk full".into())) else {
        panic!("reader error ignored");
    };
    let (message, tainted) = settle(stop);
    assert!(tainted && message.contains("late completion") && message.contains("disk full"));

    let mut model = Model::new(Fault::Finish(1));
    let Err(stop) = read(&mut model, src, |_| resume_unwind(Box::new(7))) else {
        panic!("reader panic ignored");
    };
    let tainted = Cell::new(false);
    let settle = || stop.settle(|| tainted.set(true));
    let payload = catch_unwind(AssertUnwindSafe(settle)).unwrap_err();
    assert!(tainted.get() && *payload.downcast::<i32>().unwrap() == 7);
}
