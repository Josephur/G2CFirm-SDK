// SPDX-License-Identifier: MIT OR Apache-2.0
use g2cf_exec::packets::dag::{Node, Operation};
use g2cf_exec::runtime::dag::{
    DagConfig, DagSession, FlightBank, PreparedDag, PreparedFlight, ResidentBuffer,
};
use g2cf_mme_desc::{Gemm, Input};
use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const PIECE: u64 = DagSession::READ_PIECE_BYTES;
const MIB: u64 = 1 << 20;

/// The word at byte `8 * i` of the test pattern.
fn word(i: u64) -> [u8; 8] {
    let x = (i ^ 0x5851_f42d_4c95_7f2d).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (x ^ (x >> 29)).to_le_bytes()
}

/// Bytes `offset..offset + len` of the pattern, in a reused buffer.
fn pattern(offset: u64, len: usize, scratch: &mut Vec<u8>) -> &[u8] {
    let first = offset / 8;
    let skip = (offset % 8) as usize;
    scratch.clear();
    scratch.extend((first..first + (skip + len).div_ceil(8) as u64).flat_map(word));
    &scratch[skip..skip + len]
}

/// Checks piece order, sizes and bytes while a range arrives.
struct Checker {
    start: u64,
    at: u64,
    end: u64,
    scratch: Vec<u8>,
}

impl Checker {
    fn new(offset: u64, bytes: u64) -> Self {
        Self {
            start: offset,
            at: offset,
            end: offset + bytes,
            scratch: Vec::new(),
        }
    }

    fn piece(&mut self, part: &[u8]) -> Result<()> {
        if part.len() as u64 != PIECE.min(self.end - self.at) {
            return Err(format!("piece of {} bytes at {}", part.len(), self.at).into());
        }
        if part != pattern(self.at, part.len(), &mut self.scratch) {
            return Err(format!("wrong bytes at {}", self.at).into());
        }
        self.at += part.len() as u64;
        Ok(())
    }

    fn done(self) -> Result<u64> {
        if self.at != self.end {
            return Err(format!("read stopped at {} of {}", self.at, self.end).into());
        }
        Ok((self.end - self.start).div_ceil(PIECE))
    }
}

const RANGES: [(u64, u64); 14] = [
    (0, 1),
    (1, 1),
    (127, 130),
    (4095, 2),
    (64, 4096),
    (3, 65_537),
    (PIECE - 1, 2),
    (0, PIECE),
    (1, PIECE),
    (0, PIECE + 1),
    (0, 8 * MIB),
    (5, 8 * MIB),
    (8 * MIB - 1, 8 * MIB + 3),
    (12_345, 100 * MIB + 77),
];

pub fn offline() -> Result<()> {
    for (offset, bytes) in RANGES {
        let mut all = Vec::new();
        let whole = pattern(offset, bytes as usize, &mut all);
        let mut check = Checker::new(offset, bytes);
        for part in whole.chunks(PIECE as usize) {
            check.piece(part)?;
        }
        check.done()?;
        let mut check = Checker::new(offset, bytes);
        let mut wrong = whole[..whole.len().min(PIECE as usize)].to_vec();
        *wrong.last_mut().ok_or("empty range")? ^= 1;
        if check.piece(&wrong).is_ok() {
            return Err("accepted a wrong byte".into());
        }
    }
    println!("PASS offline {} ranges", RANGES.len());
    Ok(())
}

const M: u32 = 256;
const D: u32 = 512;
const DATA: usize = (2 * M * D) as usize;

/// BF16 products with an identity matrix, so each output equals its input.
struct Product {
    x: ResidentBuffer,
    y: ResidentBuffer,
    plan: PreparedDag,
    flight: PreparedFlight,
    runs: u16,
}

impl Product {
    fn new(s: &mut DagSession) -> Result<Self> {
        let mut identity = vec![0; (2 * D * D) as usize];
        for i in 0..D as usize {
            let at = 2 * i * (D as usize + 1);
            identity[at..at + 2].copy_from_slice(&0x3f80_u16.to_le_bytes());
        }
        let w = s.alloc_hbm(identity.len() as u64)?;
        let x = s.alloc_hbm(DATA as u64)?;
        let y = s.alloc_hbm(DATA as u64)?;
        s.upload(w, &identity)?;
        let nodes = || -> Result<Vec<Node>> {
            let (a, b, c) = (x.address(), w.address(), y.address());
            let op = Gemm::contiguous(M, D, D, Input::Bf16, a, b, c)?;
            Ok(vec![Node {
                op: Operation::Gemm(op),
                after: vec![],
            }])
        };
        Ok(Self {
            x,
            y,
            plan: s.prepare(|_| nodes())?,
            flight: s.prepare_flight(FlightBank::A, |_| nodes())?,
            runs: 0,
        })
    }

    fn input(&mut self) -> Vec<u8> {
        self.runs += 1;
        let run = self.runs;
        (0..DATA as u32 / 2)
            .flat_map(|i| (0x3f80 | (i as u16).wrapping_add(run) & 127).to_le_bytes())
            .collect()
    }

    fn run(&mut self, s: &mut DagSession) -> Result<()> {
        let data = self.input();
        s.upload(self.x, &data)?;
        s.upload(self.y, &vec![0xa5; DATA])?;
        s.run(&self.plan)?;
        if s.download(self.y)? != data {
            return Err("product differs after a read".into());
        }
        Ok(())
    }
}

fn open(bytes: u64) -> Result<(DagSession, ResidentBuffer)> {
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: bytes + 64 * MIB,
        ..DagConfig::default()
    })?;
    let big = s.alloc_hbm(bytes)?;
    let mut scratch = Vec::new();
    for at in (0..bytes).step_by(64 << 20) {
        let len = (bytes - at).min(64 * MIB) as usize;
        s.upload_range(big, at, pattern(at, len, &mut scratch))?;
    }
    Ok((s, big))
}

/// Read a range both ways and count its RX completions.
fn exact(s: &mut DagSession, buf: ResidentBuffer, offset: u64, bytes: u64) -> Result<()> {
    let before = s.completions();
    let mut check = Checker::new(offset, bytes);
    s.consume_range(buf, offset, bytes, |part| check.piece(part))?;
    let pieces = check.done()?;
    let got = s.download_range(buf, offset, bytes)?;
    if got.len() as u64 != bytes {
        return Err("download length".into());
    }
    let mut check = Checker::new(offset, bytes);
    got.chunks(PIECE as usize)
        .try_for_each(|part| check.piece(part))?;
    check.done()?;
    if s.completions() != [before[0], before[1], before[2] + 2 * pieces] {
        return Err("unexpected completion count of a read".into());
    }
    Ok(())
}

pub fn check(gib: u64) -> Result<()> {
    // The 2 GiB read below starts at offset 11.
    if !(3..=16).contains(&gib) {
        return Err("choose 3 to 16 GiB".into());
    }
    let bytes = gib << 30;
    let (mut s, big) = open(bytes)?;
    let mut product = Product::new(&mut s)?;
    product.run(&mut s)?;
    for (offset, bytes) in RANGES {
        exact(&mut s, big, offset, bytes)?;
        product.run(&mut s)?;
    }
    println!("PASS {} ranges between programs", RANGES.len());

    // Unaligned at both ends, across every 4 GiB boundary of the buffer.
    let mut check = Checker::new(7, bytes - 14);
    s.consume_range(big, 7, bytes - 14, |part| check.piece(part))?;
    println!("PASS large read pieces={}", check.done()?);
    exact(&mut s, big, 11, 2 << 30)?;
    product.run(&mut s)?;
    println!("PASS 2 GiB both ways");

    let mut called = false;
    for (offset, len) in [(0, 0), (bytes, 1), (bytes - 1, 2), (u64::MAX, 2)] {
        let refused = s.consume_range(big, offset, len, |_| {
            called = true;
            Ok(())
        });
        if refused.is_ok() || called || s.download_range(big, offset, len).is_ok() {
            return Err("accepted an empty or foreign range".into());
        }
    }
    // Stop in the first, a middle and the last piece, twice each way. The
    // release profile aborts on a panic, so that half needs an unwinding build.
    for (stop, panics) in [0, 3, 8]
        .into_iter()
        .flat_map(|i| [(i, false), (i, true), (i, false), (i, true)])
        .filter(|&(_, panics)| !panics || cfg!(panic = "unwind"))
    {
        let mut calls = 0;
        let result = catch_unwind(AssertUnwindSafe(|| {
            s.consume_range(big, 1, 8 * PIECE + 9, |_| {
                calls += 1;
                match (calls == stop + 1, panics) {
                    (true, true) => std::panic::resume_unwind(Box::new(stop)),
                    (true, false) => Err("reader stopped".into()),
                    _ => Ok(()),
                }
            })
        }));
        let expected = match result {
            Ok(Err(e)) => !panics && e.to_string() == "reader stopped",
            Err(p) => panics && p.downcast_ref() == Some(&stop),
            Ok(Ok(())) => false,
        };
        if !expected || calls != stop + 1 {
            return Err("unexpected end of a stopped read".into());
        }
        exact(&mut s, big, 3, 2 * PIECE + 5)?;
        product.run(&mut s)?;
    }
    println!(
        "PASS refused ranges and stopped readers leave the session usable, panics={}",
        cfg!(panic = "unwind")
    );

    // Reads beside an unfinished flight.
    for round in 0..20 {
        let data = product.input();
        s.upload(product.x, &data)?;
        s.upload(product.y, &vec![0xa5; DATA])?;
        s.with_flights(|q| {
            let ticket = q.submit_inflight(&product.flight)?;
            if q.consume_range(product.y, 0, 1, |_| Ok(())).is_ok() {
                return Err("read a range in flight".into());
            }
            let stopped = q.consume_range(big, 0, 3 * PIECE, |_| Err("reader stopped".into()));
            if !stopped.is_err_and(|e| e.to_string() == "reader stopped") {
                return Err("flight reader error lost".into());
            }
            let (offset, len) = (round * PIECE + round, 5 * PIECE + 1);
            let mut check = Checker::new(offset, len);
            q.consume_range(big, offset, len, |part| check.piece(part))?;
            check.done()?;
            q.wait_flight(ticket)?;
            let mut at = 0;
            q.consume_range(product.y, 0, DATA as u64, |part| {
                if data[at..at + part.len()] != *part {
                    return Err("flight output differs".into());
                }
                at += part.len();
                Ok(())
            })
        })?;
    }
    product.run(&mut s)?;
    let counts = s.completions();
    s.close()?;
    println!("PASS reads beside 20 flights, completions={counts:?}");
    println!("PASS check {gib} GiB");
    Ok(())
}

type Arm<'a> = (
    &'a str,
    fn(&mut DagSession, ResidentBuffer, &mut [u8]) -> Result<()>,
);

fn sum(part: &[u8]) -> u64 {
    let words = part.chunks_exact(8);
    let rest = words.remainder().iter().map(|&b| u64::from(b));
    let word = |w: &[u8]| w.try_into().map_or(0, u64::from_le_bytes);
    words.map(word).chain(rest).fold(0, u64::wrapping_add)
}

fn consume_copy(s: &mut DagSession, buf: ResidentBuffer, kept: &mut [u8]) -> Result<()> {
    let mut at = 0;
    s.consume_range(buf, 0, kept.len() as u64, |part| {
        kept[at..at + part.len()].copy_from_slice(part);
        at += part.len();
        Ok(())
    })
}

const ARMS: &[Arm<'_>] = &[
    // A new vector, dropped inside the timed interval.
    ("download", |s, buf, kept| {
        black_box(s.download_range(buf, 0, kept.len() as u64)?);
        Ok(())
    }),
    // Into memory that the caller already owns.
    ("download_copy", |s, buf, kept| {
        kept.copy_from_slice(&s.download_range(buf, 0, kept.len() as u64)?);
        Ok(())
    }),
    ("consume_copy", consume_copy),
    // The CPU only reads the bytes.
    ("consume_sum", |s, buf, kept| {
        let mut total = 0u64;
        s.consume_range(buf, 0, kept.len() as u64, |part| {
            total = total.wrapping_add(sum(part));
            Ok(())
        })?;
        black_box(total);
        Ok(())
    }),
    // Host to card, as a control.
    ("upload", |s, buf, kept| s.upload_range(buf, 0, kept)),
];

/// Each round runs all arms at one size, in opposite order in odd rounds.
pub fn time(rounds: usize) -> Result<()> {
    const SIZES: [(u64, usize); 6] = [
        (4 << 10, 20),
        (64 << 10, 20),
        (MIB, 20),
        (8 * MIB, 8),
        (64 * MIB, 2),
        (1 << 30, 1),
    ];
    let (mut s, big) = open(1 << 30)?;
    let mut kept = vec![1; 1 << 30];
    consume_copy(&mut s, big, &mut kept)?;
    for (size, repeats) in SIZES {
        let kept = &mut kept[..size as usize];
        for round in 0..rounds * repeats {
            for place in 0..ARMS.len() {
                let arm = if round % 2 == 0 {
                    place
                } else {
                    ARMS.len() - 1 - place
                };
                let (name, run) = ARMS[arm];
                let start = Instant::now();
                run(&mut s, big, kept)?;
                let us = start.elapsed().as_secs_f64() * 1e6;
                println!("SAMPLE,{size},{name},{round},{place},{us:.2}");
            }
        }
    }
    let mut check = Checker::new(0, 1 << 30);
    s.consume_range(big, 0, 1 << 30, |part| check.piece(part))?;
    check.done()?;
    s.close()?;
    println!("PASS time rounds={rounds}");
    Ok(())
}
