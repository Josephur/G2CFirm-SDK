// SPDX-License-Identifier: MIT OR Apache-2.0
//! Inverse ISA check. Decode by field, with no encoder tables or fallback
//! for unfamiliar opcodes. Track each live vector independently of lowering.
use super::*;

fn bits(word: u128, pos: u32, width: u32) -> u8 {
    ((word >> pos) & ((1 << width) - 1)) as u8
}

fn arithmetic(b: &mut Bundle, x: u128) -> Result<()> {
    // No predicates, vector switches or extra sources.
    if (x >> 79) != 0 || bits(x, 33, 5) != 0 {
        return Err(Error::Job);
    }
    let (op, a, s, d, t, m) = (
        bits(x, 2, 6),
        bits(x, 8, 7),
        bits(x, 15, 7),
        bits(x, 22, 7),
        bits(x, 29, 4),
        bits(x, 38, 7),
    );
    b.scalar = match (op, a, s, d, t, m) {
        (63, 0, 0, 0, 0, 0) => None,
        (32, 0, 0, 0, 0, 0) => Some(Scalar::Halt),
        (15, 0..=2, 127, _, 2, 0) if d == a => Some(Scalar::Compatibility(d)),
        (2, 65, 64, 67, 2, 124) => Some(Scalar::End),
        (38, 64, 0, 0..=2, 0, 1) => Some(Scalar::ReadStart(d)),
        (38, 67, 0, 1..=3, 0, 1) => Some(Scalar::ReadEnd(d)),
        (2, 113..=119, 66, 67..=73, 2, 8) if a == d + 46 => Some(Scalar::Coordinate(Row(d - 66))),
        _ => return Err(Error::Job),
    };
    let (op, v, r, d, t) = (
        bits(x, 45, 6),
        bits(x, 51, 8),
        bits(x, 59, 8),
        bits(x, 67, 8),
        bits(x, 75, 4),
    );
    b.vector = match (op, v, r, d, t) {
        (63, 0, 0, 0, 0) => None,
        (32, 0, 0, 0, 0) => Some(Vector::Halt),
        (8, 64..=65, 0, 0, 7) => Some(Vector::Splat(v - 64)),
        (2, 0..=1, 1..=9, _, 1) if r == d => Some(Vector::Apply(Alu::AddBf16(Vrf(v)), Vrf(d))),
        (1, 0, 2..=9, _, 1) if r == d => Some(Vector::Apply(Alu::MulBf16, Vrf(d))),
        (17, 0..=7, 64, _, 2) if v == d => Some(Vector::Apply(Alu::Xor32, Vrf(d))),
        (2, 0..=7, 65, _, 2) if v == d => Some(Vector::Apply(Alu::Add32, Vrf(d))),
        _ => return Err(Error::Job),
    };
    Ok(())
}

fn memory(b: &mut Bundle, x: u128) -> Result<()> {
    if x >> 81 != 0 {
        return Err(Error::Job);
    }
    let a = bits(x, 2, 8);
    let d = bits(x, 10, 8);
    b.load = match (bits(x, 18, 5), a, d, (x >> 23) & 511, (x >> 32) & 8191) {
        (31, 0, 0, 0, 0) => None,
        (24, 127, 0, 0, 64) => Some(Load::Event),
        (11, 127, 64..=66, 1, 0) => Some(Load::Config(d - 64)),
        (5, 64, 1, 112, 0) => Some(Load::Bias),
        (4, 96, 130, 8, 0) => Some(Load::Counter),
        (4, 112, 130..=137, 124, 0) => Some(Load::Clear(Row(d - 130))),
        (17, 130..=137, 0..=9, 0, 0) => Some(Load::Tensor(Row(a - 130), Vrf(d))),
        _ => return Err(Error::Job),
    };
    let row = bits(x, 45, 8);
    let v = bits(x, 66, 8);
    b.store = match (bits(x, 61, 5), row, bits(x, 53, 8), v, bits(x, 74, 7)) {
        (31, 0, 0, 0, 0) => None,
        (21, 0, 0, 0, 4) => Some(Store::Invalidate),
        (5, 127, 1, 64..=66, 0) => Some(Store::Config(v - 64)),
        (11, 130..=137, 1, 0..=9, 0) => Some(Store::Tensor(Row(row - 130), Vrf(v))),
        _ => return Err(Error::Job),
    };
    Ok(())
}

// Either one full word or a single packed issue. Never allow the
// configuration sequence or a profiler event in the loop body.
pub(super) fn issue(spu: Option<u128>, mem: Option<u128>, imm: u32) -> Result<Bundle> {
    let mut b = Bundle::default();
    if let Some(x) = spu {
        arithmetic(&mut b, x)?;
    }
    if let Some(x) = mem {
        memory(&mut b, x)?;
    }
    let required = match (b.load, b.scalar, b.store) {
        (Some(Load::Event), None, None) => 255,
        (Some(Load::Config(_)), None, None) | (None, None, Some(Store::Config(_))) => 1336,
        (None, Some(Scalar::Compatibility(_)), None) => 1 << 24,
        _ => 0,
    };
    if imm != required {
        return Err(Error::Job);
    }
    Ok(b)
}

pub(super) fn loop_offset(lo: u128, hi: u128, step: u8, start: u8) -> Result<usize> {
    if bits(lo, 8, 7) != start
        || bits(lo, 15, 7) != start + 1
        || bits(lo, 22, 6) != step
        || (lo >> 28) & 0x3ff_ffff_ffff != 4
        || lo >> 86 != 0
        || hi as u32 != u32::from(step)
        || hi >> 32 != 2
    {
        return Err(Error::Job);
    }
    let delta = (lo >> 70) as i16;
    if delta <= 0 || delta % 32 != 0 {
        return Err(Error::Job);
    }
    Ok(delta as usize / 32)
}

// Check setup dataflow independently of register allocation in lower().
// I3 holds the exclusive bound before it can be reused for row one.
// A loop cannot read its two SRFs until both values are ready.
fn arguments(plan: Plan, args: &[Bundle], start: u8) -> Result<()> {
    let mut clear = [false; 8];
    let mut bound = None;
    let mut first = false;
    let mut last = false;
    let mut bias = false;
    let mut splat = match plan.kernel {
        Pointwise::Bf16Add => Some(0),
        Pointwise::Bf16AddMul => Some(1),
        _ => None,
    };
    for (t, b) in args.iter().enumerate() {
        if b.store.is_some() {
            return Err(Error::Job);
        }
        if let Some(v) = b.vector {
            let Vector::Splat(s) = v else {
                return Err(Error::Job);
            };
            if splat.take() != Some(s) {
                return Err(Error::Job);
            }
        }
        if let Some(op) = b.load {
            match op {
                Load::Bias if plan.kernel == Pointwise::Bf16AddMul && !bias => bias = true,
                Load::Clear(Row(i)) if i < plan.unroll && (i != 1 || last) => {
                    if std::mem::replace(&mut clear[i as usize], true) {
                        return Err(Error::Job);
                    }
                }
                _ => return Err(Error::Job),
            }
        }
        if let Some(s) = b.scalar {
            match s {
                Scalar::End if bound.is_none() => bound = Some(t),
                Scalar::ReadStart(s) if !first && s == start && t + 4 <= args.len() => first = true,
                Scalar::ReadEnd(s)
                    if !last
                        && s == start + 1
                        && t + 4 <= args.len()
                        && bound.is_some_and(|at| at + 2 <= t) =>
                {
                    last = true
                }
                _ => return Err(Error::Job),
            }
        }
    }
    if !first
        || !last
        || !clear[..plan.unroll as usize].iter().all(|&x| x)
        || splat.is_some()
        || bias != (plan.kernel == Pointwise::Bf16AddMul)
    {
        return Err(Error::Job);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Live {
    row: Row,
    ops: usize,
    compute: usize,
    store: usize,
}

fn check_body(plan: Plan, body: &[Bundle]) -> Result<u8> {
    if body.len() < 6 {
        return Err(Error::Job);
    }
    let mut address = [None; 8];
    let mut loaded = [false; 8];
    let mut registers: [Option<Live>; 10] = [None; 10];
    let mut count = 0;
    let ops = plan.kernel.ops();
    for (t, issue) in body.iter().enumerate() {
        if let Some(op) = issue.scalar {
            let Scalar::Coordinate(r) = op else {
                return Err(Error::Job);
            };
            if r.0 >= plan.unroll || !loaded[0] || address[r.0 as usize].replace(t).is_some() {
                return Err(Error::Job);
            }
        }
        if issue.load == Some(Load::Counter) && t == 0 {
            address[0] = Some(t);
        } else if let Some(load) = issue.load {
            let Load::Tensor(row, v) = load else {
                return Err(Error::Job);
            };
            let i = row.0 as usize;
            if v.0 < plan.kernel.constants()
                || address[i].is_none_or(|at| at >= t)
                || loaded[i]
                || registers[v.0 as usize].is_some()
            {
                return Err(Error::Job);
            }
            loaded[i] = true;
            count = count.max(v.0 + 1);
            registers[v.0 as usize] = Some(Live {
                row,
                ops: 0,
                compute: t + 4,
                store: t + 1,
            });
        }
        if let Some(op) = issue.vector {
            let Vector::Apply(f, v) = op else {
                return Err(Error::Job);
            };
            let value = registers[v.0 as usize].as_mut().ok_or(Error::Job)?;
            if t < value.compute || ops.get(value.ops) != Some(&f) {
                return Err(Error::Job);
            }
            value.ops += 1;
            value.compute = t + 4;
            value.store = t + 1;
        }
        if let Some(store) = issue.store {
            let Store::Tensor(r, v) = store else {
                return Err(Error::Job);
            };
            let value = registers[v.0 as usize].take().ok_or(Error::Job)?;
            if value.row != r || value.ops != ops.len() || value.store > t {
                return Err(Error::Job);
            }
        }
    }
    if loaded[..plan.unroll as usize].contains(&false) || registers.iter().any(Option::is_some) {
        return Err(Error::Job);
    }
    Ok(count)
}

pub(super) fn check(plan: Plan, text: &[u8]) -> Result<(Code, Report)> {
    if text.is_empty()
        || !text.len().is_multiple_of(32)
        // The longest expanded offline fixture has 65 issues.
        || text.len() > 65 * 32
        || !matches!(plan.unroll, 1 | 2 | 4 | 8)
    {
        return Err(Error::Length);
    }
    let start = plan.kernel.ops().len() as u8;
    let mut issues = Vec::new();
    let mut solo = None;
    let mut paired = 0;
    // Map physical words to logical issue indices. A LOOP has no ordinary
    // slots. Its target must be a full-width final body instruction.
    let mut words = Vec::new();
    for (pc, w) in text.chunks_exact(32).enumerate() {
        let lo = u128::from_le_bytes(w[..16].try_into().unwrap());
        let hi = u128::from_le_bytes(w[16..].try_into().unwrap());
        match lo & 3 {
            0 if bits(lo, 2, 6) == 34 => {
                if solo
                    .replace((pc, pc + loop_offset(lo, hi, plan.unroll, start)?))
                    .is_some()
                {
                    return Err(Error::Job);
                }
                words.push(None);
            }
            0 if hi & 3 == 0 => {
                words.push(Some(issues.len()));
                issues.push(issue(
                    Some(lo & ((1 << 96) - 1)),
                    Some(hi),
                    (lo >> 96) as u32,
                )?);
            }
            1 | 3 => {
                paired += 1;
                words.push(None);
                for half in [lo, hi] {
                    let x = half & ((1 << 96) - 1);
                    let imm = (half >> 96) as u32;
                    issues.push(match half & 3 {
                        1 => issue(Some(x), None, imm)?,
                        3 => issue(None, Some(x), imm)?,
                        _ => return Err(Error::Job),
                    });
                }
            }
            _ => return Err(Error::Job),
        }
    }
    let (pc, last) = solo.ok_or(Error::Job)?;
    let full = |i: usize| words.get(i).copied().flatten().ok_or(Error::Job);
    let delay = full(pc + 1)?;
    let end = full(last)?;
    // The qualified physical form starts with nine packed entry words
    // and a packed counter + first load after the full LOOP delay slot.
    // Do not infer hardware readiness from logical slot equality.
    if paired > 0
        && (words.iter().take(9).any(Option::is_some)
            || words.get(pc + 2) != Some(&None)
            || issues.get(delay + 1).map(|b| b.load) != Some(Some(Load::Counter))
            || !matches!(
                issues.get(delay + 2).map(|b| b.load),
                Some(Some(Load::Tensor(Row(0), _)))
            ))
    {
        return Err(Error::Job);
    }
    if pc == 0
        || delay < 24
        || last < pc + 5
        || issues[delay] != Bundle::default()
        || (1..4).any(|n| words[last - n] != Some(end - n))
    {
        return Err(Error::Job);
    }
    // Require isolated event/invalidation and the exact IRF32 read, OR,
    // write sequence with no other effects. Enforce this even before the
    // canonical comparison and the independent image digest check.
    for (i, b) in issues[..18].iter().enumerate() {
        let mut fixed = Bundle::default();
        match i {
            0 => fixed.load = Some(Load::Event),
            1 => fixed.store = Some(Store::Invalidate),
            2 => fixed.load = Some(Load::Config(start)),
            6 => fixed.scalar = Some(Scalar::Compatibility(start)),
            13 => fixed.store = Some(Store::Config(start)),
            _ => {}
        }
        if *b != fixed {
            return Err(Error::Job);
        }
    }
    arguments(plan, &issues[18..delay], start)?;
    let mut tail = [Bundle::default(); 9];
    tail[2] = HALT;
    if issues[end + 1..] != tail {
        return Err(Error::Job);
    }
    let code = Code {
        setup: issues[..delay].to_vec(),
        start,
        step: plan.unroll,
        body: issues[delay + 1..=end].to_vec(),
    };
    let report = Report {
        text_bytes: text.len(),
        paired_words: paired,
        loop_bundles: code.body.len(),
        loop_nops: code
            .body
            .iter()
            .filter(|&&b| b == Bundle::default())
            .count(),
        vector_registers: check_body(plan, &code.body)?,
    };
    Ok((code, report))
}
