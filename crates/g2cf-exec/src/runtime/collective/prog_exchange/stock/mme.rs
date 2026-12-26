// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exact BF16 identity products. Each matrix is at most 64 rows by
//! 64 columns. The output of every peer and step has its own poison.
use super::*;
use g2cf_mme_desc::{Bf16Matrix, Gemm};

pub(super) const TILE: u64 = 64*64*2;

pub(super) fn identity() -> Vec<u8> {
    let mut b = vec![0;TILE as usize];
    for i in 0..64 {
        let p = i*(64+1)*2;
        b[p..p+2].copy_from_slice(&0x3f80u16.to_le_bytes());
    }
    b
}

// Finite normal BF16, positive, unique at each coordinate across all
// senders, 12 steps and idle/loaded passes. Identity never rounds.
pub(super) fn pattern(src: usize, k: usize, bytes: usize, loaded: bool) -> Vec<u8> {
    let tag = src+4*k+usize::from(loaded)*48;
    (0..bytes/2).flat_map(|i| {
        let index = (i*37+tag)%28672;
        (0x0800u16+index as u16).to_le_bytes()
    }).collect()
}

// Split at complete rows. A single predecessor set covers every slice.
// A consumer must wait for the whole set, not just its final logical tile.
pub(super) fn products(nodes: &mut Vec<Node>, src: Span, identity: Span, dst: Span, after: &[usize])
    -> Result<Vec<usize>> {
    if src.bytes() != dst.bytes() || !src.bytes().is_multiple_of(128) || identity.bytes()!=TILE {
        return Err("invalid MME identity shapes".into());
    }
    let first = nodes.len();
    let matrix = |s:Span| Bf16Matrix::new(s.address(),s.bytes(),64);
    for offset in (0..src.bytes()).step_by(TILE as usize) {
        let bytes = TILE.min(src.bytes()-offset);
        let product = Gemm::bf16((bytes/128) as u32,64,64,matrix(src.subspan(offset,bytes)?),
            matrix(identity),matrix(dst.subspan(offset,bytes)?))
            .map_err(|e| format!("BF16 identity geometry {e:?}"))?;
        nodes.push(Node {op:Operation::Gemm(product),after:after.to_vec()});
    }
    Ok((first..nodes.len()).collect())
}
