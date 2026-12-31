// SPDX-License-Identifier: MIT OR Apache-2.0
//! Keep the qualified three-WD chain and connect additional full matrix
//! edges to its entrance and exit with ordinary checked SM2 signals.
use super::*;

/// A chain with a second input, more consumers or both. Node indices are
/// in the caller's graph. The first reader belongs to the full chain or
/// follows the matrix-to-TPC group.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Branch {
    /// The TPC between the input product and the first reader.
    pub tpc: usize,
    /// The other dense input partition, gated before the first product.
    pub other_input: Option<usize>,
    /// Other gated successors of the TPC, including control-only siblings.
    /// The first reader itself is omitted.
    pub other_consumers: Vec<usize>,
}

impl<'a> chains::Grouped<'a> {
    pub(super) fn branch_candidate(
        &self,
        first: usize,
        mid: usize,
        last: usize,
        commands: Span,
    ) -> Option<chains::Candidate<'a>> {
        let (_, owned) = self.fusion?;
        let [x, y, z] = [first, mid, last].map(|id| &self.nodes[id]);
        let (Operation::Gemm(a), Operation::Tpc(tpc), Operation::Gemm(b)) = (&x.op, &y.op, &z.op)
        else {
            return None;
        };
        if self.consumers[first] != 1 || z.after != [mid] || !y.after.contains(&first) {
            return None;
        }
        let other_input = match y.after.len() {
            1 if self.consumers[mid] > 1 => None,
            2 => Some(*y.after.iter().find(|&&id| id != first)?),
            _ => return None,
        };
        if x.after.len() + usize::from(other_input.is_some()) > MmeTpcMme::MAX_GATES {
            return None;
        }
        let other = if let Some(id) = other_input {
            let Operation::Gemm(g) = &self.nodes[id].op else {
                return None;
            };
            if self.consumers[id] != 1 {
                return None;
            }
            Some(g)
        } else {
            None
        };
        let linked = |product: &Gemm| match other {
            Some(g) => chain::validate_join(owned, commands, a, g, tpc, product),
            None => chain::validate_links(owned, commands, a, tpc, product),
        };
        linked(b).ok()?;
        let mut siblings = Vec::new();
        if self.consumers[mid] > 1 {
            for (id, node) in self.nodes.iter().enumerate() {
                if id == last || !node.after.contains(&mid) {
                    continue;
                }
                let Operation::Gemm(g) = &node.op else {
                    return None;
                };
                if node.after != [mid] {
                    return None;
                }
                if chain::reads_output(owned, tpc, g).ok()? {
                    linked(g).ok()?;
                }
                siblings.push(id);
            }
        }
        if siblings.len() + 1 != self.consumers[mid] {
            return None;
        }
        Some(chains::Candidate {
            first,
            last,
            a,
            tpc,
            b,
            branch: Some(Branch {
                tpc: mid,
                other_input,
                other_consumers: siblings,
            }),
        })
    }
}

impl Dag {
    pub(super) fn stage_forward(
        &mut self,
        op: &Operation,
        tpc: &Launch,
        gates: &[Vec<u32>; 2],
    ) -> Result<()> {
        let Operation::Gemm(g) = op else {
            return Err(PacketError::Job);
        };
        if g.tile_count() != 1 {
            return Err(PacketError::Job);
        }
        let producer = self.stage_tile(op, 0, gates)?;
        let (tpc_prog, used) = tpc.program_with_bases(self.compile_bases.as_ref())?;
        if used {
            self.dynamic_active_groups |= dynamic_bases::GROUP_BIT_TPC;
        }
        let consumer = self.stage_page(
            Group::Tpc,
            &tpc_prog,
            false,
            Some(&chain::producer_wait(tpc)),
        )?;
        self.dispatches
            .push(Dispatch::Forward([(producer, 1, 1), (consumer, 1, 1)]));
        Ok(())
    }
}
