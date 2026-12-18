// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline compiler for typed, single-assignment Gaudi 2 row programs.
//! See `tpc/README.md` in this crate for the language and its limits.
//!
//! ```
//! use g2cf_exec::tpc::native::compiler::Program;
//! let program = Program::parse("input x f32\ny = mul x x\noutput y").unwrap();
//! let image = program.compile(4).unwrap();
//! program.verify(4, &image.text).unwrap();
//! ```
mod backend;
#[cfg(test)]
mod tests;

use super::Report;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Type {
    F32,
    Bf16,
    U32,
}

/// One 256-byte vector per row. Slot order follows declaration order,
/// inputs first, then outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub ty: Type,
}

#[derive(Debug)]
pub struct Image {
    pub text: Vec<u8>,
    pub report: Report,
    pub unroll: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Op {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Bitcast,
    Neg,
    Sum,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Expr {
    Input(u8),
    Literal(u32),
    Unary(Op, usize),
    Binary(Op, usize, usize),
    Fma(usize, usize, usize),
}

impl Expr {
    fn operands(self) -> impl Iterator<Item = usize> {
        match self {
            Self::Unary(_, a) => [Some(a), None, None],
            Self::Binary(_, a, b) => [Some(a), Some(b), None],
            Self::Fma(a, b, c) => [Some(a), Some(b), Some(c)],
            _ => [None, None, None],
        }
        .into_iter()
        .flatten()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Node {
    ty: Type,
    expr: Expr,
}

/// Validated SSA graph. Tensor names survive common subexpression elimination.
#[derive(Debug)]
pub struct Program {
    inputs: Vec<Tensor>,
    outputs: Vec<Tensor>,
    roots: Vec<usize>,
    nodes: Vec<Node>,
}

fn ty(token: &str) -> Result<Type, String> {
    match token {
        "bf16" => Ok(Type::Bf16),
        "f32" => Ok(Type::F32),
        "u32" => Ok(Type::U32),
        _ => Err(format!("unknown type '{token}'")),
    }
}

fn literal(t: Type, s: &str) -> Result<u32, String> {
    if t == Type::U32 {
        return s.parse().map_err(|_| format!("invalid u32 '{s}'"));
    }
    let x = s
        .parse::<f32>()
        .ok()
        .filter(|x| x.is_finite())
        .ok_or_else(|| format!("invalid finite f32 '{s}'"))?;
    let bits = x.to_bits();
    if t == Type::F32 {
        return Ok(bits);
    }
    // Round to nearest even, replicate the halfword across each MOV lane.
    let half = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
    if half & 0x7fff == 0x7f80 {
        return Err("bf16 constant overflow".into());
    }
    Ok(half | half << 16)
}

impl Program {
    pub fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }
    pub fn outputs(&self) -> &[Tensor] {
        &self.outputs
    }

    pub fn parse(source: &str) -> Result<Self, String> {
        if source.len() > 65536 {
            return Err("source exceeds 64 KiB".into());
        }
        let mut program = Self {
            inputs: vec![],
            outputs: vec![],
            roots: vec![],
            nodes: vec![],
        };
        let mut names = HashMap::new();
        let mut expressions = HashMap::new();
        for (i, line) in source.lines().enumerate() {
            let fields: Vec<_> = line.split('#').next().unwrap().split_whitespace().collect();
            if fields.is_empty() {
                continue;
            }
            program
                .statement(&fields, &mut names, &mut expressions)
                .map_err(|e| format!("line {}: {e}", i + 1))?;
        }
        if program.inputs.is_empty() || program.outputs.is_empty() {
            return Err("need inputs and outputs".into());
        }
        Ok(program)
    }

    fn statement<'a>(
        &mut self,
        words: &[&'a str],
        names: &mut HashMap<&'a str, usize>,
        expressions: &mut HashMap<Node, usize>,
    ) -> Result<(), String> {
        let get = |name: &str| {
            names
                .get(name)
                .copied()
                .ok_or_else(|| format!("undefined value '{name}'"))
        };
        if self.inputs.len() + self.outputs.len() >= 16 {
            return Err("at most 16 tensor slots".into());
        }
        if let ["output", name] = words {
            let id = get(name)?;
            self.roots.push(id);
            self.outputs.push(Tensor {
                name: name.to_string(),
                ty: self.nodes[id].ty,
            });
            return Ok(());
        }
        if !self.outputs.is_empty() {
            return Err("outputs must come last".into());
        }
        let (name, ty, expr) = match *words {
            ["input", name, t] => {
                if self.nodes.len() != self.inputs.len() {
                    return Err("inputs must come first".into());
                }
                let t = ty(t)?;
                let slot = self.inputs.len() as u8;
                self.inputs.push(Tensor {
                    name: name.into(),
                    ty: t,
                });
                (name, t, Expr::Input(slot))
            }
            [name, "=", "const", t, value] => {
                let t = ty(t)?;
                (name, t, Expr::Literal(literal(t, value)?))
            }
            [name, "=", "fma", x, y, z] => {
                let (a, b, c) = (get(x)?, get(y)?, get(z)?);
                if [a, b, c].iter().any(|&id| self.nodes[id].ty != Type::F32) {
                    return Err("fma requires three f32 operands".into());
                }
                (name, Type::F32, Expr::Fma(a, b, c))
            }
            [name, "=", "bitcast", t, x] => (name, ty(t)?, Expr::Unary(Op::Bitcast, get(x)?)),
            [name, "=", op, x] => {
                let a = get(x)?;
                let t = self.nodes[a].ty;
                let op = match (op, t) {
                    ("sum", Type::F32 | Type::Bf16) => Op::Sum,
                    ("neg", Type::Bf16) => Op::Neg,
                    _ => return Err(format!("unsupported unary operation '{op}' for {t:?}")),
                };
                (
                    name,
                    if op == Op::Sum { Type::F32 } else { t },
                    Expr::Unary(op, a),
                )
            }
            [name, "=", op, x, y] => {
                let (a, b) = (get(x)?, get(y)?);
                let t = self.nodes[a].ty;
                if self.nodes[b].ty != t {
                    return Err("operand type mismatch".into());
                }
                let op = match (op, t) {
                    ("add", _) => Op::Add,
                    ("sub", Type::F32) => Op::Sub,
                    ("mul", Type::F32 | Type::Bf16) => Op::Mul,
                    ("and", Type::U32) => Op::And,
                    ("or", Type::U32) => Op::Or,
                    ("xor", Type::U32) => Op::Xor,
                    _ => return Err(format!("unsupported binary operation '{op}' for {t:?}")),
                };
                (name, t, Expr::Binary(op, a, b))
            }
            _ => return Err("expected input, assignment or output".into()),
        };
        if !name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
            || name.as_bytes()[0].is_ascii_digit()
            || names.contains_key(name)
        {
            return Err(format!("invalid or duplicate identifier '{name}'"));
        }
        let node = Node { ty, expr };
        let id = *expressions.entry(node).or_insert_with(|| {
            self.nodes.push(node);
            self.nodes.len() - 1
        });
        names.insert(name, id);
        Ok(())
    }
}
