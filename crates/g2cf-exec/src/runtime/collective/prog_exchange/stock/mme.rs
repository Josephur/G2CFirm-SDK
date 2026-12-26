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
// senders, 512 steps and idle/loaded passes. Identity never rounds.
pub(super) fn pattern(src: usize, k: usize, bytes: usize, loaded: bool) -> Vec<u8> {
    let tag = src%4+4*k+usize::from(loaded)*2048+(src/4)*4096;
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

// The inactive bank is zero. Correct outputs therefore require the dynamic
// bank selection, including the first WD after every static signal or wait.
pub(super) fn banks(compact: bool) -> Vec<u8> {
    let mut b = if compact { vec![0;TILE as usize] } else { vec![] };
    b.extend(identity());
    b
}

/// Each row of the schedule consumes one route word per actual MME WD.
/// Static pages and TPCs consume none. Leave an explicit zero word for a
/// stock product between the producer train and the receiving train.
pub(super) struct Routes {
    span: Option<Span>,
    long: bool,
    pub words: Vec<u8>,
}

impl Routes {
    pub fn new(span: Option<Span>,long: bool) -> Self { Self {span,long,words:vec![]} }

    pub fn stock_load(&mut self) {
        if self.span.is_some() { self.words.extend([0;4]); }
    }

    pub fn append(&mut self, nodes: &mut Vec<Node>, src: Span, b: Span, dst: Span, after: &[usize])
        -> Result<Vec<usize>> {
        use crate::packets::dag::CompactTrain;
        use g2cf_mme_desc::Input;
        use g2cf_proto::mme_indirect::G2cfMmeCompactSlot;
        let Some(routes) = self.span else { return products(nodes,src,b,dst,after); };
        if src.bytes()!=dst.bytes() || !src.bytes().is_multiple_of(128) || b.bytes()!=2*TILE {
            return Err("invalid Compact identity shapes".into());
        }
        let first = nodes.len();
        let mut offset = 0;
        while offset<src.bytes() {
            let left = src.bytes()-offset;
            // Equal-height slots avoid a separate partial train and run
            // table entry without increasing the number of physical WDs.
            let count = left.div_ceil(TILE);
            let (rows,slots) = if self.long && (left/128).is_multiple_of(count) {
                (u32::try_from(left/128/count)?,u32::try_from(count)?)
            } else {
                ((left.min(TILE)/128) as u32,u32::try_from((left/TILE).max(1))?)
            };
            let bytes = u64::from(rows)*u64::from(slots)*128;
            let span = routes.subspan(self.words.len() as u64,u64::from(slots)*4)?;
            let train = CompactTrain::packed(64,64,rows,slots,&[(slots,Input::Bf16)],
                src.subspan(offset,bytes)?,b,2,dst.subspan(offset,bytes)?,span)?;
            nodes.push(Node {op:Operation::CompactMme(train),after:after.to_vec()});
            let word = G2cfMmeCompactSlot {expert_id:1,m_rows:rows as u16}.to_le_bytes();
            self.words.extend(word.repeat(slots as usize));
            offset += bytes;
        }
        Ok((first..nodes.len()).collect())
    }
}
