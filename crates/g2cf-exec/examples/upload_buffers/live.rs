// SPDX-License-Identifier: MIT OR Apache-2.0
use g2cf_exec::packets::dag::{Node, Operation};
use g2cf_exec::runtime::dag::{
    DagConfig, DagSession, FlightBank, PreparedDag, PreparedFlight, ResidentBuffer, UploadBuffer,
};
use g2cf_mme_desc::{Gemm, Input};
use std::ops::DerefMut;
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const MIB: u64 = 1 << 20;
const SIZE: u64 = 2 * MIB;

/// The word at byte `8 * i` of the pattern `key`.
fn word(i: u64, key: u64) -> [u8; 8] {
    let x = i.wrapping_add(key << 40);
    (x ^ (x << 23) ^ (x >> 7)).to_le_bytes()
}

/// Write the bytes of a pattern that start at `at`.
fn fill(at: u64, key: u64, out: &mut [u8]) {
    let head = (at.wrapping_neg() % 8).min(out.len() as u64) as usize;
    let whole = (out.len() - head) & !7;
    let (first, rest) = out.split_at_mut(head);
    let (words, last) = rest.split_at_mut(whole);
    let start = at + head as u64;
    for (from, ends) in [(at, first), (start + whole as u64, last)] {
        for (at, b) in (from..).zip(ends) {
            *b = word(at / 8, key)[(at % 8) as usize];
        }
    }
    for (i, w) in (start / 8..).zip(words.chunks_exact_mut(8)) {
        w.copy_from_slice(&word(i, key));
    }
}

fn verify(s: &mut DagSession, buf: ResidentBuffer, at: u64, bytes: u64, key: u64) -> Result<()> {
    let mut want = vec![0; DagSession::READ_PIECE_BYTES as usize];
    let mut next = at;
    s.consume_range(buf, at, bytes, |part| {
        let want = &mut want[..part.len()];
        fill(next, key, want);
        if part != want {
            let i = part.iter().zip(want).position(|(a, b)| a != b);
            return Err(format!("wrong byte at {} + {i:?}, key {key}", next).into());
        }
        next += part.len() as u64;
        Ok(())
    })?;
    if next != at + bytes {
        return Err("short read".into());
    }
    Ok(())
}

/// Offset and length of pieces of whole rows, each at most [SIZE] bytes.
fn pieces(start: u64, end: u64, row: u64) -> Vec<(u64, u64)> {
    let step = SIZE / row * row;
    (start..end)
        .step_by(step as usize)
        .map(|at| (at, step.min(end - at)))
        .collect()
}

const RANGES: [(u64, u64); 16] = [
    (4096, 1),
    (4097, 1),
    (4223, 130),
    (8191, 2),
    (4160, 4096),
    (4099, 65_537),
    (5000, 127),
    (5001, 128),
    (6016, 129),
    (SIZE - 1, 2),
    (SIZE, SIZE),
    (SIZE + 1, SIZE),
    (SIZE + 13, SIZE - 77),
    (4096, 4 * MIB + 3),
    (4096, 8 * MIB),
    (4101, 8 * MIB),
];

pub fn offline() -> Result<()> {
    let mut whole = vec![0; 4096];
    fill(3, 9, &mut whole);
    for at in 0..40 {
        for len in 0..40 {
            let mut part = vec![0; len];
            fill(3 + at as u64, 9, &mut part);
            if part != whole[at..at + len] {
                return Err("pattern depends on its pieces".into());
            }
        }
    }
    for row in [1, 77, 499_998, SIZE] {
        let all = pieces(7, 5 * SIZE + 3, row);
        let mut at = 7;
        for &(start, len) in &all {
            if start != at || len == 0 || len > SIZE {
                return Err("bad piece".into());
            }
            at += len;
        }
        if at != 5 * SIZE + 3 {
            return Err("missing piece".into());
        }
    }
    println!("PASS offline");
    Ok(())
}

/// Fill buffers on `threads` threads and upload them from this one. `send`
/// starts an upload and returns finished buffers. `wait` returns the oldest
/// one. Returns all buffers and the time spent inside `send` and `wait`.
fn pump<B: DerefMut<Target = [u8]> + Send>(
    s: &mut DagSession,
    buffers: Vec<B>,
    work: &[(u64, u64)],
    threads: usize,
    key: u64,
    send: impl Fn(&mut DagSession, B, u64, u64) -> Result<Vec<B>>,
    wait: impl Fn(&mut DagSession) -> Result<Option<B>>,
) -> Result<(Vec<B>, Duration)> {
    let count = buffers.len();
    let (free, empty) = mpsc::channel();
    for b in buffers {
        free.send(b).map_err(|_| "no receiver")?;
    }
    let (full, filled) = mpsc::sync_channel(count);
    let jobs = Mutex::new((empty, work.iter()));
    let busy = std::thread::scope(|scope| -> Result<Duration> {
        for _ in 0..threads {
            let (full, jobs) = (full.clone(), &jobs);
            scope.spawn(move || {
                loop {
                    let (mut b, at, len) = {
                        let mut jobs = jobs.lock().unwrap();
                        let Some(&(at, len)) = jobs.1.next() else {
                            break;
                        };
                        let Ok(b) = jobs.0.recv() else { break };
                        (b, at, len)
                    };
                    fill(at, key, &mut b[..len as usize]);
                    if full.send((b, at, len)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(full);
        let free = free;
        let mut busy = Duration::ZERO;
        loop {
            let next = match filled.try_recv() {
                Ok(next) => next,
                Err(_) => {
                    let start = Instant::now();
                    let done = wait(s)?;
                    busy += start.elapsed();
                    if let Some(b) = done {
                        let _ = free.send(b);
                        continue;
                    }
                    match filled.recv() {
                        Ok(next) => next,
                        Err(_) => return Ok(busy),
                    }
                }
            };
            let (b, at, len) = next;
            let start = Instant::now();
            let done = send(s, b, at, len)?;
            busy += start.elapsed();
            for b in done {
                let _ = free.send(b);
            }
        }
    })?;
    let (empty, _) = jobs.into_inner().map_err(|_| "a worker panicked")?;
    let back: Vec<_> = empty.try_iter().collect();
    if back.len() != count {
        return Err(format!("{} of {count} buffers came back", back.len()).into());
    }
    Ok((back, busy))
}

type Pumped<B> = Result<(Vec<B>, Duration)>;

fn pump_pinned(
    s: &mut DagSession,
    dst: ResidentBuffer,
    buffers: Vec<UploadBuffer>,
    work: &[(u64, u64)],
    threads: usize,
    key: u64,
) -> Pumped<UploadBuffer> {
    let send = |s: &mut DagSession, b, at, len| {
        s.upload_from(dst, at, b, len)?;
        s.uploaded()
    };
    pump(
        s,
        buffers,
        work,
        threads,
        key,
        send,
        DagSession::wait_uploaded,
    )
}

fn pump_heap(
    s: &mut DagSession,
    dst: ResidentBuffer,
    buffers: Vec<Vec<u8>>,
    work: &[(u64, u64)],
    threads: usize,
    key: u64,
) -> Pumped<Vec<u8>> {
    let send = |s: &mut DagSession, b: Vec<u8>, at, len| {
        s.upload_range(dst, at, &b[..len as usize])?;
        Ok(vec![b])
    };
    pump(s, buffers, work, threads, key, send, |_| Ok(None))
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

    /// Start uploads of a poisoned output and a new input, and run at once.
    fn run(&mut self, s: &mut DagSession, buffers: &mut Vec<UploadBuffer>) -> Result<()> {
        self.runs += 1;
        let run = self.runs;
        let (mut old, mut new) = (
            buffers.pop().ok_or("no buffer")?,
            buffers.pop().ok_or("no buffer")?,
        );
        old[..DATA].fill(0xa5);
        for (i, b) in (0u16..).zip(new[..DATA].chunks_exact_mut(2)) {
            b.copy_from_slice(&(0x3f80 | (i.wrapping_add(run) & 127)).to_le_bytes());
        }
        let data = new[..DATA].to_vec();
        s.upload_from(self.y, 0, old, DATA as u64)?;
        s.upload_from(self.x, 0, new, DATA as u64)?;
        if run.is_multiple_of(2) {
            s.run(&self.plan)?;
        } else {
            s.with_flights(|q| {
                let ticket = q.submit_inflight(&self.flight)?;
                q.wait_flight(ticket)
            })?;
        }
        if s.download(self.y)? != data {
            return Err("program did not see its upload".into());
        }
        buffers.extend(s.finish_uploads()?);
        Ok(())
    }
}

fn open(bytes: u64) -> Result<(DagSession, ResidentBuffer)> {
    let mut s = DagSession::open(DagConfig {
        hbm_bytes: bytes + 64 * MIB,
        ..DagConfig::default()
    })?;
    let big = s.alloc_hbm(bytes)?;
    Ok((s, big))
}

/// Fill the pool, then check that a refused request changes nothing.
fn check_pool(s: &mut DagSession) -> Result<()> {
    let space = s.upload_space()?;
    let count = (space / SIZE) as usize;
    let mut all = s.upload_buffers(count, SIZE)?;
    if all
        .iter()
        .any(|b| b.len() as u64 != SIZE || b.iter().any(|&b| b != 0))
    {
        return Err("a new buffer is not zero".into());
    }
    let left = s.upload_space()?;
    let refused = s.upload_buffers(1, SIZE).err().ok_or("overfull pool")?;
    if !refused.to_string().contains(&format!(" {left} of ")) || s.upload_space()? != left {
        return Err(format!("unexpected refusal: {refused}").into());
    }
    all.iter_mut().for_each(|b| b.fill(0xff));
    drop(all);
    if s.upload_space()? != space {
        return Err("dropped buffers did not come back".into());
    }
    let again = s.upload_buffers(count, SIZE)?;
    if again.iter().any(|b| b.iter().any(|&b| b != 0)) {
        return Err("a reused buffer shows old bytes".into());
    }
    println!("PASS pool free={space} buffers={count} of {SIZE}, refused={refused}");
    Ok(())
}

fn check_ranges(s: &mut DagSession, big: ResidentBuffer) -> Result<()> {
    let end = 16 * MIB;
    let mut around = vec![0; end as usize];
    let max = DagSession::MAX_UPLOAD_BUFFER_BYTES;
    let mut buffer = s.upload_buffers(1, max)?.pop().ok_or("no buffer")?;
    for (key, &(at, len)) in (100..).zip(&RANGES) {
        fill(0, 99, &mut around);
        s.upload_range(big, 0, &around)?;
        fill(at, key, &mut buffer[..len as usize]);
        s.upload_from(big, at, buffer, len)?;
        verify(s, big, 0, at, 99)?;
        verify(s, big, at, len, key)?;
        verify(s, big, at + len, end - at - len, 99)?;
        buffer = s.wait_uploaded()?.ok_or("upload lost")?;
    }
    println!("PASS {} ranges with unchanged neighbors", RANGES.len());

    fill(0, 99, &mut around);
    s.upload_range(big, 0, &around)?;
    let bytes = big.bytes();
    for (at, len) in [
        (0, 0),
        (0, max + 1),
        (bytes, 1),
        (bytes - 1, 2),
        (u64::MAX, 2),
    ] {
        buffer[..8].fill(7);
        let refused = s.upload_from(big, at, buffer, len).err();
        buffer = refused.and_then(|e| e.into_buffer()).ok_or("not refused")?;
        if buffer[..8] != [7; 8] || s.wait_uploaded()?.is_some() {
            return Err("a refused upload had an effect".into());
        }
    }
    verify(s, big, 0, end, 99)?;
    println!("PASS refused ranges");
    Ok(())
}

/// Reads and further uploads right behind uploads in flight.
fn check_order(s: &mut DagSession, big: ResidentBuffer, rounds: u64) -> Result<()> {
    let mut buffers = s.upload_buffers(4, SIZE)?;
    let mut old = vec![0; 100_000];
    for round in 0..rounds {
        let key = 1000 + 4 * round;
        let at = 4096 + round * 131;
        // Two adjacent ranges and two that share bytes with the first.
        let sends = [
            (at, SIZE, key),
            (at + SIZE, SIZE - 5, key),
            (at + 1000, 300_001, key + 1),
            (at + 200_000, 50_003, key + 2),
        ];
        for (mut b, (at, len, key)) in std::mem::take(&mut buffers).into_iter().zip(sends) {
            fill(at, key, &mut b[..len as usize]);
            s.upload_from(big, at, b, len)?;
        }
        if round.is_multiple_of(2) {
            fill(at + 210_000, key + 3, &mut old);
            s.upload_range(big, at + 210_000, &old)?;
            verify(s, big, at + 210_000, 100_000, key + 3)?;
        } else {
            verify(s, big, at + 200_000, 50_003, key + 2)?;
        }
        verify(s, big, at + 1000, 199_000, key + 1)?;
        verify(s, big, at, 1000, key)?;
        let rest = at + 310_000;
        verify(s, big, rest, at + 2 * SIZE - 5 - rest, key)?;
        buffers = s.finish_uploads()?;
        if buffers.len() != 4 {
            return Err("a buffer is missing".into());
        }
    }
    println!("PASS order rounds={rounds}");
    Ok(())
}

pub fn check(gib: u64) -> Result<()> {
    if !(1..=32).contains(&gib) {
        return Err("choose 1 to 32 GiB".into());
    }
    let bytes = gib << 30;
    let (mut s, big) = open(bytes)?;
    check_pool(&mut s)?;
    check_ranges(&mut s, big)?;
    check_order(&mut s, big, 200)?;

    let mut buffers = s.upload_buffers(4, SIZE)?;
    let mut product = Product::new(&mut s)?;
    for _ in 0..200 {
        product.run(&mut s, &mut buffers)?;
    }
    drop(buffers);
    println!("PASS 200 programs right behind their uploads");

    // Rows that end anywhere, so neighbors in flight share a line. Each
    // buffer is filled again as soon as it comes back.
    let end = bytes - 9;
    for (key, (row, count)) in (1..).zip([(499_998, 36), (77_777, 8), (130, 3), (SIZE - 1, 1)]) {
        let before = s.completions()[1];
        let mut buffers = s.upload_buffers(count, SIZE)?;
        let work = pieces(7, end, row);
        buffers = pump_pinned(&mut s, big, buffers, &work, 8, key)?.0;
        drop(buffers);
        verify(&mut s, big, 7, end - 7, key)?;
        if s.completions()[1] - before != work.len() as u64 {
            return Err("unexpected completion count".into());
        }
        println!("PASS {gib} GiB in rows of {row} with {count} buffers");
    }

    // The release profile aborts on a panic, so this needs an unwinding build.
    if cfg!(panic = "unwind") {
        let space = s.upload_space()?;
        let mut lost = s.upload_buffers(1, SIZE)?;
        let panicked = std::thread::spawn(move || {
            lost[0][0] = 1;
            std::panic::resume_unwind(Box::new(()));
        })
        .join();
        if panicked.is_ok() || s.upload_space()? != space {
            return Err("a panicking thread lost its buffer".into());
        }
        println!("PASS panicking worker");
    }

    // A buffer that outlives its session keeps the mapping.
    let mut kept = s.upload_buffers(2, SIZE)?;
    let sent = kept.pop().ok_or("no buffer")?;
    s.upload_from(big, 0, sent, SIZE)?;
    let error = s.close().err().ok_or("closed under a buffer")?;
    if !error
        .to_string()
        .starts_with("1 upload buffers are still in use")
    {
        return Err(error);
    }
    std::thread::spawn(move || kept.iter_mut().for_each(|b| b.fill(3)))
        .join()
        .map_err(|_| "late write failed")?;
    println!("PASS buffer outlived its session");

    // Drop a session with three transfers in flight.
    let (mut s, big) = open(1 << 30)?;
    for (i, b) in (0..).zip(s.upload_buffers(3, DagSession::MAX_UPLOAD_BUFFER_BYTES)?) {
        s.upload_from(big, i * 8 * MIB, b, 8 * MIB)?;
    }
    drop(s);
    let (mut s, big) = open(1 << 30)?;
    check_pool(&mut s)?;
    check_order(&mut s, big, 5)?;
    let counts = s.completions();
    s.close()?;
    println!("PASS dropped in flight and opened again, completions={counts:?}");
    println!("PASS check {gib} GiB");
    Ok(())
}

/// Each round runs all arms, in opposite order in odd rounds. The same
/// threads fill either the pinned buffers or ordinary ones.
pub fn time(rounds: usize, gib: u64, threads: usize) -> Result<()> {
    const ARMS: [(&str, usize); 6] = [
        ("range", 1),
        ("pinned", 1),
        ("range", 8),
        ("pinned", 8),
        ("range", 36),
        ("pinned", 36),
    ];
    let bytes = gib << 30;
    let (mut s, big) = open(bytes)?;
    let work = pieces(0, bytes, SIZE);
    let mut pinned = s.upload_buffers(36, SIZE)?;
    let mut heap = vec![vec![1; SIZE as usize]; 36];
    let mut key = 0;
    for round in 0..=rounds {
        for place in 0..ARMS.len() {
            let arm = if round % 2 == 0 {
                place
            } else {
                ARMS.len() - 1 - place
            };
            let (name, count) = ARMS[arm];
            key += 1;
            let start = Instant::now();
            let busy = if name == "pinned" {
                let part = pinned.split_off(36 - count);
                let (back, busy) = pump_pinned(&mut s, big, part, &work, threads, key)?;
                pinned.extend(back);
                busy
            } else {
                let part = heap.split_off(36 - count);
                let (back, busy) = pump_heap(&mut s, big, part, &work, threads, key)?;
                heap.extend(back);
                busy
            };
            let wall = start.elapsed();
            verify(&mut s, big, 0, bytes, key)?;
            // The first round only warms up.
            if round > 0 {
                println!(
                    "SAMPLE,{gib},{threads},{name},{count},{round},{place},{:.3},{:.3}",
                    wall.as_secs_f64() * 1e3,
                    busy.as_secs_f64() * 1e3
                );
            }
        }
    }
    drop(pinned);
    s.close()?;
    println!("PASS time rounds={rounds} GiB={gib} threads={threads}");
    Ok(())
}
