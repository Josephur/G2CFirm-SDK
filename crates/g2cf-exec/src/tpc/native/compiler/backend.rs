// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{Expr, Image, Op, Program, Report, Type};
use crate::tpc::native::{
    self,
    bf16::{
        isa::{Inst, Math},
        lower::{self, Code},
        schedule::Schedule,
        verify,
    },
};
use g2cf_proto::crypto::sha384;

const MASKS: u8 = 37;

// Linear scan in SSA order. Rotate the starting point so independent
// rows don't immediately inherit false write dependencies.
struct Registers {
    busy: u64,
    next: u8,
}
impl Registers {
    fn take(&mut self) -> Result<u8, String> {
        for _ in 0..40 {
            let d = self.next;
            self.next = (d + 1) % 40;
            if self.busy & (1 << d) == 0 {
                self.busy |= 1 << d;
                return Ok(d);
            }
        }
        Err("vector register pressure exceeds 40 registers".into())
    }
    fn pair(&mut self) -> Result<u8, String> {
        for d in (0..40).step_by(2) {
            if self.busy & (3 << d) == 0 {
                self.busy |= 3 << d;
                return Ok(d);
            }
        }
        Err("no aligned register pair for widening".into())
    }
    fn release(&mut self, d: u8) {
        self.busy &= !(1 << d);
    }
}

fn sum(s: &mut Schedule, d: u8, a: u8, tmp: u8) {
    // Same butterfly order as lower::butterfly, starting from one FP32
    // vector. The first dual-group move initializes the shuffle income.
    use Math::*;
    if d != a {
        s.alu(d, Copy(a));
    }
    for peer in [
        DualGroup(d, 0xb1),
        DualGroup(d, 0x4e),
        Group(d),
        Shuffle(d, MASKS),
        Shuffle(d, MASKS + 1),
        Shuffle(d, MASKS + 2),
    ] {
        s.alu(tmp, peer);
        s.alu(d, Add(d, tmp));
    }
}

impl Program {
    // Walk edges backwards from stores. Input declarations are part of the
    // memory contract even when their arithmetic consumers are dead.
    fn last_uses(&self) -> Vec<Option<usize>> {
        let mut last = vec![None; self.nodes.len()];
        for &id in &self.roots {
            last[id] = Some(self.nodes.len());
        }
        for (id, n) in self.nodes.iter().enumerate().rev() {
            if last[id].is_some() {
                for a in n.expr.operands() {
                    last[a].get_or_insert(id);
                }
            } else if matches!(n.expr, Expr::Input(_)) {
                last[id] = Some(id);
            }
        }
        last
    }

    fn lower(&self, width: u8) -> Result<(Code, u64), String> {
        if !matches!(width, 1 | 2 | 4 | 8) {
            return Err("unroll must be 1, 2, 4 or 8".into());
        }
        let last = self.last_uses();
        let mut setup = Schedule::new();
        let mut regs = Registers { busy: 0, next: 0 };
        if self
            .nodes
            .iter()
            .zip(&last)
            .any(|(n, end)| end.is_some() && matches!(n.expr, Expr::Unary(Op::Sum, _)))
        {
            lower::masks(&mut setup, MASKS);
            regs.busy = 7 << MASKS;
        }
        let mut values = vec![0; self.nodes.len()];
        for (id, n) in self.nodes.iter().enumerate() {
            if let (Expr::Literal(bits), Some(_)) = (n.expr, last[id]) {
                values[id] = regs.take()?;
                setup.alu(values[id], Math::Literal(bits));
            }
        }
        let fixed = regs.busy;
        setup.slots.extend([[None; 4]; 2]);
        let mut s = Schedule::new();
        for row in 0..width {
            if row > 0 {
                s.push(Inst::Offset(row));
            }
            for (id, n) in self.nodes.iter().enumerate() {
                if last[id].is_none() || matches!(n.expr, Expr::Literal(_)) {
                    continue;
                }
                let d = regs.take()?;
                values[id] = d;
                match n.expr {
                    Expr::Input(0) if row == 0 => s.begin(d),
                    Expr::Input(t) => s.push(Inst::Load(row, t, d)),
                    Expr::Fma(a, b, c) => {
                        s.alu(d, Math::Copy(values[c]));
                        s.alu(d, Math::Mac(values[a], values[b]));
                    }
                    Expr::Unary(Op::Bitcast, a) => s.alu(d, Math::Copy(values[a])),
                    Expr::Unary(Op::Neg, a) => s.alu(d, Math::Neg(values[a])),
                    Expr::Unary(Op::Sum, a) if self.nodes[a].ty == Type::Bf16 => {
                        let pair = regs.pair()?;
                        s.alu(pair, Math::Widen(values[a]));
                        s.alu(d, Math::Add(pair + 1, pair));
                        sum(&mut s, d, d, pair);
                        regs.release(pair);
                        regs.release(pair + 1);
                    }
                    Expr::Unary(Op::Sum, a) => {
                        let tmp = regs.take()?;
                        sum(&mut s, d, values[a], tmp);
                        regs.release(tmp);
                    }
                    Expr::Binary(op, x, y) => {
                        let (a, b) = (values[x], values[y]);
                        s.alu(
                            d,
                            match (op, n.ty) {
                                (Op::Add, Type::F32) => Math::Add(a, b),
                                (Op::Add, Type::Bf16) => Math::Add16(a, b),
                                (Op::Add, Type::U32) => Math::AddWord(a, b),
                                (Op::Mul, Type::F32) => Math::Mul(a, b),
                                (Op::Mul, Type::Bf16) => Math::Mul16(a, b),
                                (Op::Sub, _) => Math::Sub(a, b),
                                (Op::And, _) => Math::BitsAnd(a, b),
                                (Op::Or, _) => Math::Or32(a, b),
                                (Op::Xor, _) => Math::BitsXor(a, b),
                                _ => unreachable!(),
                            },
                        );
                    }
                    _ => unreachable!(),
                }
                if last[id] == Some(id) {
                    regs.release(d);
                }
                for a in n.expr.operands() {
                    if last[a] == Some(id) && fixed & (1 << values[a]) == 0 {
                        regs.release(values[a]);
                    }
                }
                if s.slots.len() > 2048 {
                    return Err("loop exceeds packed instruction limit".into());
                }
            }
            for (i, &id) in self.roots.iter().enumerate() {
                s.push(Inst::Store(row, (self.inputs.len() + i) as u8, values[id]));
            }
            regs.busy = fixed;
        }
        // Drain all producers before the next iteration reuses registers.
        s.slots.extend([[None; 4]; 5]);
        Ok((
            Code {
                range: lower::range(0, false, width),
                constants: setup.slots,
                body: s.slots,
            },
            fixed,
        ))
    }

    fn check(&self, width: u8, code: &Code, fixed: u64, text: &[u8]) -> Result<Report, String> {
        use native::Error;
        let report = verify::check_loop(code, text, 0, width, fixed, |_, body| {
            let mut coords = 0u16;
            let mut seen = [0u16; 8];
            for &op in body.iter().flatten().flatten() {
                match op {
                    Inst::Counter(0) if coords == 0 => coords = 1,
                    Inst::Offset(r) if r < width && coords & 1 != 0 && coords & (1 << r) == 0 => {
                        coords |= 1 << r
                    }
                    Inst::Load(r, t, _) | Inst::Store(r, t, _) => {
                        if r >= width
                            || coords & (1 << r) == 0
                            || seen[r as usize] & (1 << t) != 0
                            || (matches!(op, Inst::Load(..))
                                != (usize::from(t) < self.inputs.len()))
                        {
                            return Err(Error::Job);
                        }
                        seen[r as usize] |= 1 << t;
                    }
                    Inst::Alu(..) => (),
                    _ => return Err(Error::Job),
                }
            }
            let all = ((1u32 << (self.inputs.len() + self.outputs.len())) - 1) as u16;
            if seen[..width as usize].iter().any(|&bits| bits != all) {
                return Err(Error::Job);
            }
            Ok(())
        })
        .map_err(|e| format!("instruction or dependency check failed: {e}"))?;
        if native::excluded(text, &sha384(text)) || crate::tpc::scan::needs_h6(text) != Ok(false) {
            return Err("excluded image or unexpected lookup dependency".into());
        }
        crate::tpc::hazard::none(text).map_err(|e| e.to_string())?;
        Ok(report)
    }

    /// Compile, decode and check the packed image without authorizing execution.
    pub fn compile(&self, width: u8) -> Result<Image, String> {
        let (code, fixed) = self.lower(width)?;
        let text = code
            .encode_loop(0, width)
            .map_err(|e| format!("cannot encode loop: {e}"))?;
        let report = self.check(width, &code, fixed, &text)?;
        Ok(Image {
            text,
            report,
            unroll: width,
        })
    }

    /// Require byte-for-byte equality with checked deterministic output.
    pub fn verify(&self, width: u8, text: &[u8]) -> Result<Report, String> {
        let image = self.compile(width)?;
        if image.text != text {
            return Err("binary differs from compiled source".into());
        }
        Ok(image.report)
    }
}
