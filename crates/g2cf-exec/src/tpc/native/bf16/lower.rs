// SPDX-License-Identifier: MIT OR Apache-2.0
//! Static register assignments for one complete group of rows. Constants
//! are hoisted. No input, accumulator or result lives across the back edge.
use super::{
    super::{self as native, Packing, encode},
    Image, Operation, Plan, Result,
    isa::{
        Bundle,
        Inst::{self, *},
        Math::*,
        Table,
    },
    schedule::Schedule,
};

pub(super) struct Code {
    pub range: Vec<native::Bundle>,
    pub constants: Vec<Bundle>,
    pub body: Vec<Bundle>,
}

impl Code {
    pub fn encode(&self, plan: Plan) -> Result<Vec<u8>> {
        let mut text = Vec::new();
        let mut body = Vec::new();
        let setup: Vec<encode::Issue> = self
            .range
            .iter()
            .copied()
            .map(Into::into)
            .chain(self.constants.iter().copied().map(Into::into))
            .collect();
        encode::block(&mut text, &setup, Packing::Paired, 0);
        encode::block(&mut body, &self.body, Packing::Paired, 4);
        encode::finish(text, body, plan.args(), plan.unroll, Packing::Paired)
    }
}

pub(super) fn build(image: Image) -> Result<Code> {
    let plan = image.plan();
    plan.check()?;
    let start = plan.args();
    let mut range = native::schedule::entry(start, plan.needs_h6());
    let coords = plan.unroll.max(if plan.kernel == Operation::RmsNorm {
        2
    } else {
        1
    });
    let mut args = vec![native::Bundle::default(); usize::from(coords + 2).max(6)];
    args[0].scalar = Some(native::Scalar::End);
    args[1].scalar = Some(native::Scalar::ReadStart(start));
    args[2].scalar = Some(native::Scalar::ReadEnd(start + 1));
    // I3 is free only after extracting the end. Clear all unused axes.
    for i in 0..coords {
        let at = if i == 0 { 0 } else { 2 + usize::from(i) };
        args[at].load = Some(native::Load::Clear(native::Row(i)));
    }
    range.extend(args);

    let mut setup = Schedule::new();
    let mut body = Schedule::new();
    if matches!(plan.kernel, Operation::Silu | Operation::SiluMul) {
        setup.alu(32, PosInf);
        setup.alu(33, NegInf);
        setup.alu(34, Zero);
        setup.alu(39, Half);
        activation(&mut body, image);
    } else {
        masks(&mut setup, masks_base(plan));
        if plan.kernel == Operation::RmsNorm {
            setup.push(Epsilon(11));
        } else if plan.kernel == Operation::Sum {
            setup.alu(masks_base(plan) + 3, Zero);
            setup.alu(masks_base(plan) + 3, AddOne(masks_base(plan) + 3));
        }
        reduction(&mut body, plan);
    }
    // The LOOP and its delay issue contribute two more cycles of separation.
    setup.slots.extend([[None; 4]; 2]);
    Ok(Code {
        range,
        constants: setup.slots,
        body: body.slots,
    })
}

fn masks_base(plan: Plan) -> u8 {
    if plan.unroll == 8 { 16 } else { 8 }
}

// Three masks select lane XOR 1, 2, 4 in each 8-lane FP32 group. Account
// for the two groups per dual group and set the shuffle write enable.
fn masks(s: &mut Schedule, base: u8) {
    s.alu(0, LaneId);
    s.alu(1, And32(0, 8));
    s.alu(0, And32(0, 7));
    s.alu(1, Shl32(1, 2));
    s.alu(1, HighBit(1));
    for i in 0..3 {
        s.alu(base + i, Xor32(0, 1 << i));
        s.alu(base + i, Or32(base + i, 1));
    }
}

fn reduction(s: &mut Schedule, plan: Plan) {
    let norm = plan.kernel == Operation::RmsNorm;
    let n = plan.unroll;
    let cols = plan.lanes / 128;
    let base = masks_base(plan);
    let single_vector_batch = n == 8 && cols == 1;
    // D0..D14 accumulate two 64-lane halves per row. Alternate six
    // conversion pairs above the masks. RMSNorm retains each packed X in V24+.
    s.begin(if norm { 24 } else { base + 4 });
    if norm {
        s.push(Counter(1)); // independent store coordinate
    }
    for r in 0..n {
        if r != 0 {
            s.push(Offset(r));
        }
        if !single_vector_batch {
            s.alu(2 * r, Zero);
            s.push(Clear(2 * r + 1));
        }
    }
    for col in 0..cols {
        for r in 0..n {
            let i = col as u8 * n + r;
            let tmp = base + 4 + 2 * (if single_vector_batch { r } else { i % 6 });
            let x = if norm { 24 + i } else { tmp };
            if col != 0 {
                s.push(Column(r, 128 * col));
            }
            if i != 0 {
                s.push(Load(r, 0, x));
            }
            let acc = 2 * r;
            if single_vector_batch {
                // Start each tensor read before clearing its accumulator.
                // Clear the final three pairs entirely through the load
                // slot so the vector unit can already widen earlier rows.
                if r < 5 {
                    s.alu(acc, Zero);
                } else {
                    s.push(Clear(acc));
                }
                s.push(Clear(acc + 1));
            }
            s.alu(tmp, Widen(x));
            // Multiplication by one is exact. A paired FP32 MAC
            // advances both sum chains without reassociating either.
            if plan.kernel == Operation::Sum {
                s.alu(acc, SumAcc(tmp, base + 3));
            } else {
                s.alu(acc, SquareAcc(tmp));
            }
        }
    }
    // Process all rows at each level of the butterfly. This leaves
    // up to seven other vector operations between a move and its add.
    for r in 0..n {
        let acc = 2 * r;
        s.alu(acc, Add(acc + 1, acc));
    }
    for bit in [4, 5, 3, 0, 1, 2] {
        for r in 0..n {
            let acc = 2 * r;
            let move_peer = match bit {
                4 => DualGroup(acc, 0xb1),
                5 => DualGroup(acc, 0x4e),
                3 => Group(acc),
                // Every lane is enabled. Read acc directly, without a copy.
                _ => Shuffle(acc, base + bit),
            };
            s.alu(acc + 1, move_peer);
        }
        for r in 0..n {
            let acc = 2 * r;
            s.alu(acc, Add(acc, acc + 1));
        }
    }
    for r in 0..n {
        let acc = 2 * r;
        if !norm {
            if cols > 1 {
                s.push(Column(r, 0));
            }
            s.push(Store(r, 1, acc));
        }
    }
    if norm {
        normalize(s, cols);
    }
}

fn normalize(s: &mut Schedule, cols: u32) {
    // Compute mean square + epsilon with one fused rounding. Reduce the
    // exponent to the rsqrt interval, evaluate C0 + dx * (C1 + dx * C2)
    // with two FP32 FMAs, restore the exponent and handle special inputs.
    s.alu(2, Copy(11));
    s.alu(2, MeanAcc(0, (1.0 / (cols * 128) as f32).to_bits()));
    s.alu(3, Class(2));
    s.alu(4, Normalize(2));
    s.alu(6, Interval(4));
    s.alu(7, Sub(4, 7));
    s.push(Lookup(Table::Rsqrt12, 6, 4));
    s.push(Lookup(Table::Rsqrt0, 6, 0));
    s.alu(4, Mac(5, 7));
    s.alu(0, Mac(4, 7));
    s.alu(0, Restore(2, 0));
    s.alu(0, Rsqrt(3));

    // Four independent weight/result pairs can overlap the reduction
    // and the lookup chain. The final two reuse dead rsqrt temporaries.
    for col in 0..cols {
        let w = 12 + 2 * (col % 4) as u8;
        let y = [20, 22, 4, 6][col as usize % 4];
        s.push(Column(0, col * 128));
        s.push(Load(0, 1, w));
        s.alu(w, Widen(w));
        s.alu(w, AddOne(w));
        s.alu(w + 1, AddOne(w + 1));
        s.alu(y, Widen(24 + col as u8));
        for half in 0..2 {
            s.alu(y + half, Mul(0, y + half));
            s.alu(y + half, Mul(w + half, y + half));
        }
        s.alu(y, Narrow(y));
        if col != 0 {
            s.push(Column(1, col * 128));
        }
        s.push(Store(1, 2, y));
    }
    // The first load in the next iteration addresses column zero.
    s.push(Column(0, 0));
    s.push(Column(1, 0));
}

// Both schedules use the same operations, register assignments and scoreboard.
struct Activation {
    reduce: [Inst; 7],
    exponential: [Inst; 6],
    scale: Inst,
    clamp: [Inst; 2],
    classify: Inst,
    denominator: [Inst; 5],
    product: [Inst; 3],
}

fn across<const N: usize>(
    s: &mut Schedule,
    rows: &[Activation],
    steps: fn(&Activation) -> &[Inst; N],
) {
    for i in 0..N {
        for row in rows {
            s.push(steps(row)[i]);
        }
    }
}

fn activation(s: &mut Schedule, image: Image) {
    let plan = image.plan();
    let interleaved = image == Image::InterleavedSiluMul4;
    s.begin(0);
    // Each row owns a disjoint scratch set until the loop back edge.
    // Never overlap a second wave with a previous wave's stores.
    let count = plan.unroll;
    let mut lanes = Vec::new();
    for r in 0..count {
        let x = 8 * r;
        if r != 0 {
            s.push(Offset(r));
            s.push(Load(r, 0, x));
        }
        if plan.kernel == Operation::SiluMul && !interleaved {
            s.push(Load(r, 1, 35 + r));
        }
        let z = x + 1;
        let n = x + 2;
        let class = x + 3;
        let rem = x + 4;
        let idx = x + 5;
        let lut = x + 6;
        let y = x + 7;
        lanes.push(Activation {
            // z = -x and n = floor(0.5 + z * log2(e)). Split ln(2)
            // into two BF16 parts and round separately after each FMA.
            reduce: [
                Move(n, 39),
                Alu(z, Neg(x)),
                Alu(n, Mac16(z, 0x3fb9)),
                Move(rem, z),
                Alu(n, Floor(n)),
                Alu(rem, Mac16(n, 0xbf30)),
                Alu(rem, Mac16(n, 0xbbb9)),
            ],
            exponential: [
                Alu(idx, Shifted(rem)),
                Alu(idx, Index(idx)),
                Clear(lut),
                Lookup(Table::Exp, idx, lut),
                Alu(y, Int16(n)),
                Alu(y, Exponent(y)),
            ],
            scale: Alu(y, Scale(y, lut)),
            clamp: [
                Alu(class, LowClamp(z, 33)),
                Alu(class, HighClamp(class, 32)),
            ],
            classify: Alu(class, Class16(class)),
            // Reuse the index and coefficient registers for reciprocal.
            denominator: [
                Alu(y, Exp(class)),
                Alu(y, AddOne16(y)),
                Alu(idx, Mantissa(y)),
                Clear(lut),
                Lookup(Table::Recip, idx, lut),
            ],
            // The denominator is at least one, +infinity or NaN.
            // Clamp the overflow range (including infinity) to zero.
            // Only a NaN input can produce a NaN denominator, in which
            // case the final multiply handles it directly.
            product: [
                Alu(rem, Reciprocal(y, lut)),
                Alu(rem, Underflow(y, 34)),
                Alu(y, Mul16(x, rem)),
            ],
        });
    }
    if interleaved {
        // Give X priority over gates. G0 fills the gap before X1 and
        // the other gates still finish in the initial eight reads.
        for r in 0..count {
            s.push(Load(r, 1, 35 + r));
        }
    }
    across(s, &lanes, |r| &r.reduce);
    if interleaved {
        // Reserve the early rows' table indices and independent clamps
        // before placing the later rows. Scale only needs the lookup and
        // exponent, so the clamps can fill its dependency gaps.
        for row in &lanes {
            for op in row.exponential.into_iter().chain(row.clamp) {
                s.push(op);
            }
        }
    } else {
        across(s, &lanes, |r| &r.exponential);
    }
    for row in &lanes {
        s.push(row.scale);
    }
    if !interleaved {
        across(s, &lanes, |r| &r.clamp);
    }
    for row in &lanes {
        s.push(row.classify);
    }
    // Prioritize the first two reciprocals before the last two mantissas
    // claim the shared immediate. The first gate can then issue before
    // the last SiLU multiply, with the full six-issue RAW distance.
    for rows in lanes.chunks(if interleaved { 2 } else { lanes.len() }) {
        across(s, rows, |r| &r.denominator);
    }
    across(s, &lanes, |r| &r.product);
    for r in 0..count {
        let y = r * 8 + 7;
        let out = if plan.kernel == Operation::SiluMul {
            s.alu(y, Mul16(y, 35 + r));
            2
        } else {
            1
        };
        s.push(Store(r, out, y));
    }
}
