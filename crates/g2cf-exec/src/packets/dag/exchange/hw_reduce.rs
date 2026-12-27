// SPDX-License-Identifier: MIT OR Apache-2.0
//! A local trigger alone cannot order a peer's incoming write. Send readiness
//! *after* the seed copy, and consume peer readiness before triggering ADD.
use super::{ExchangeError, ExchangeStepSpec, PlannedExchange, Span, split_stripes};
use crate::packets::dag::{Element, Node, Operation};
use g2cf_proto::network::wtd::{RED_BF16_ADD, RED_FP32_ADD, SRAM_HI, reduction_ok};

/// Explicit two-card sum on arrival. Unqualified on silicon with nic-up-prog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum HwReduction {
    Fp32Add = RED_FP32_ADD,
    Bf16Add = RED_BF16_ADD,
}

impl ExchangeStepSpec {
    /// Return two consecutive wire steps, readiness then ADD. Append both to
    /// the plan. On each card make the readiness signal depend on a typed
    /// linear eDMA copy from its send span to its separate output span.
    /// List the exact output in the graph's reuse spans. Chain both signal/wait
    /// pairs in order and make readers depend on the second wait.
    ///
    /// Only HBM is supported. Every byte stripe must contain whole elements.
    /// Use gather plus fixed-order compute for more than two cards.
    pub fn all_reduce_hw_add_2card(
        send: [Span; 2],
        output: [Span; 2],
        op: HwReduction,
    ) -> [Self; 2] {
        let ready = Self::all_gather_uneven(vec![None; 2], vec![vec![None; 2]; 2]);
        let mut add = Self::all_gather(
            send.to_vec(),
            vec![vec![None, Some(output[0])], vec![Some(output[1]), None]],
        );
        add.reduction = op as u32;
        [ready, add]
    }

    pub(super) fn check_add(&self, lanes: u32) -> Result<(), ExchangeError> {
        // Matrix, sparse and asymmetric transfers are not all-reduces.
        let [Some(a), Some(b)] = self.send_spans.as_slice() else {
            return Err(ExchangeError::UnexpectedReduction);
        };
        if self.send_matrix.is_some() || a.bytes() != b.bytes() {
            return Err(ExchangeError::UnexpectedReduction);
        }
        let stripes = split_stripes(a.bytes() as u32, lanes)?;
        for (src, tx) in [a, b].into_iter().enumerate() {
            let rx = self.recv_spans[1 - src][src].ok_or(ExchangeError::BadBufferSpan)?;
            // nic-up-prog rejects SRAM even when reduction_ok accepts alignment.
            if [tx.address(), rx.address()]
                .iter()
                .any(|addr| (addr >> 32) as u32 == SRAM_HI)
                || stripes.iter().any(|&(off, len)| {
                    !reduction_ok(
                        self.reduction,
                        tx.address().wrapping_add(u64::from(off)) as u32,
                        rx.address().wrapping_add(u64::from(off)) as u32,
                        len,
                    )
                })
            {
                return Err(ExchangeError::BadReductionStripe);
            }
        }
        Ok(())
    }
}

impl PlannedExchange {
    pub(super) fn check_seed(&self, card: usize, nodes: &[Node]) -> Result<(), ExchangeError> {
        let k = self.exchange_id;
        let error = ExchangeError::MissingReductionSeed { exchange_id: k };
        let tx = self.send_spans[card].ok_or(error)?;
        let rx = self.recv_spans[card][1 - card].ok_or(error)?;
        let kind = match self.reduction {
            RED_FP32_ADD => Element::F32,
            RED_BF16_ADD => Element::Bf16,
            _ => return Err(ExchangeError::UnexpectedReduction),
        };
        let mut seed = None;
        let mut ready = None;
        let mut peer_ready = None;
        let mut signal = None;
        let mut wait = None;
        for (i, node) in nodes.iter().enumerate() {
            match &node.op {
                Operation::Edma(t) => {
                    let [(from, ..), (to, ..)] = t.views();
                    if to.overlaps(rx) {
                        if from != tx
                            || to != rx
                            || t.bytes() != rx.bytes()
                            || t.element() != kind
                            || seed.is_some()
                        {
                            return Err(error);
                        }
                        seed = Some(i);
                    }
                }
                Operation::ExternalSignal(s) if s.exchange_id == k - 1 => ready = Some(i),
                Operation::ExternalWait(w) if w.exchange_id == k - 1 => peer_ready = Some(i),
                Operation::ExternalSignal(s) if s.exchange_id == k => signal = Some(i),
                Operation::ExternalWait(w) if w.exchange_id == k => wait = Some(i),
                _ => {}
            }
        }
        let chain = [seed, ready, peer_ready, signal, wait];
        for pair in chain.windows(2) {
            if !super::reaches(nodes, pair[1].ok_or(error)?, pair[0].ok_or(error)?) {
                return Err(error);
            }
        }
        Ok(())
    }
}
