// SPDX-License-Identifier: MIT OR Apache-2.0
//! A participant is a byte buffer in the same exclusive HBM pool. There
//! is no remote address, NIC context, peer access or transport fallback.

use g2cf_proto::network::MAX_PULSES;
use std::fmt;

/// Why a local exchange could not be planned or verified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExchangeError {
    /// No participants, no nonempty messages or an invalid length table.
    Shape,
    /// The guarded footprint or the number of transfers exceeds a limit.
    Capacity,
    /// A participant supplied the wrong number of bytes.
    Input,
    /// A source, guard, padding byte or destination changed unexpectedly.
    Readback,
}

impl fmt::Display for ExchangeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Shape => "invalid local exchange shape",
            Self::Capacity => "local exchange exceeds the queue or staging budget",
            Self::Input => "incorrect participant buffers",
            Self::Readback => "local exchange readback mismatch",
        })
    }
}

impl std::error::Error for ExchangeError {}

type Result<T> = std::result::Result<T, ExchangeError>;
use ExchangeError::{Capacity, Input, Readback, Shape};

// Every physical request uses all three NCP2 workers and a whole
// number of 128-byte blocks. Each worker must get at least one block.
const LINE: usize = 128;
const PAGE: usize = 4096;
const MIN: usize = 3 * LINE;

/// A checked, out-of-place, single-device byte exchange. An empty cell
/// consumes no DMA. Every nonempty cell has a private padded source
/// and distinct destinations. Output slices contain no padding.
/// This type can be constructed and run through [Self::model] offline.
#[derive(Clone, Debug)]
pub struct LocalExchange {
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    sources: Vec<Source>,
    steps: Vec<Step>,
    bytes: usize,
}

#[derive(Clone, Debug)]
struct Source {
    rank: usize,
    start: usize,
    base: usize,
    len: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Step {
    pub(crate) src: usize,
    pub(crate) dst: usize,
    pub(crate) bytes: usize,
    origin: usize,
    target: usize,
    len: usize,
}

impl LocalExchange {
    /// The single checked staging window also bounds the entire HBM arena.
    pub const MAX_BYTES: usize = 8 << 20;

    /// Replicate one input to `participants` outputs, forwarding each
    /// receiver's HBM copy to its successor after all three ranks retire.
    pub fn broadcast(participants: usize, bytes: usize) -> Result<Self> {
        Self::plan(1, participants, &[bytes], true)
    }

    /// Concatenate inputs in sender order into one output.
    pub fn gather(sizes: &[usize]) -> Result<Self> {
        Self::plan(sizes.len(), 1, sizes, false)
    }

    /// Split one packed input into outputs of the given lengths.
    pub fn scatter(sizes: &[usize]) -> Result<Self> {
        Self::plan(1, sizes.len(), sizes, false)
    }

    /// Gather every input into every output in sender order. Each piece
    /// starts at its sender and advances around the ring one hop at a time.
    pub fn all_gather(sizes: &[usize]) -> Result<Self> {
        Self::plan(sizes.len(), sizes.len(), sizes, true)
    }

    /// Variable all-to-all. `sizes[sender * participants + receiver]`
    /// specifies bytes. Each input packs messages in receiver order and
    /// each output concatenates messages in sender order.
    pub fn all_to_all(participants: usize, sizes: &[usize]) -> Result<Self> {
        Self::plan(participants, participants, sizes, false)
    }

    fn plan(n: usize, m: usize, sizes: &[usize], replicate: bool) -> Result<Self> {
        let cells = n.checked_mul(m).ok_or(Capacity)?;
        if cells == 0 || sizes.len() != if replicate { n } else { cells } {
            return Err(Shape);
        }
        if cells > MAX_PULSES as usize {
            return Err(Capacity);
        }
        let mut plan = Self {
            inputs: vec![0; n],
            outputs: vec![0; m],
            sources: Vec::new(),
            steps: Vec::new(),
            bytes: LINE,
        };
        for (i, &len) in sizes.iter().enumerate().filter(|&(_, len)| *len != 0) {
            let rank = if replicate { i } else { i / m };
            let bytes = len
                .max(MIN)
                .checked_next_multiple_of(LINE)
                .ok_or(Capacity)?;
            let base = plan.reserve(bytes)?;
            plan.sources.push(Source {
                rank,
                start: plan.inputs[rank],
                base,
                len,
            });
            // Packed offsets are bounded by the guarded arena.
            plan.inputs[rank] += len;
            let mut src = base;
            for hop in 0..if replicate { m } else { 1 } {
                let target = (i + hop) % m;
                let dst = plan.reserve(bytes)?;
                plan.steps.push(Step {
                    src,
                    dst,
                    bytes,
                    origin: base,
                    target,
                    len,
                });
                plan.outputs[target] += len;
                src = dst;
            }
        }
        if plan.steps.is_empty() {
            return Err(Shape);
        }
        plan.bytes = plan.bytes.next_multiple_of(PAGE);
        Ok(plan)
    }

    fn reserve(&mut self, bytes: usize) -> Result<usize> {
        let base = self.bytes;
        self.bytes = base
            .checked_add(bytes)
            .and_then(|end| end.checked_add(LINE))
            .filter(|end| *end <= Self::MAX_BYTES)
            .ok_or(Capacity)?;
        Ok(base)
    }

    /// Exact lengths of the packed input buffers, in participant order.
    pub fn input_bytes(&self) -> &[usize] {
        &self.inputs
    }

    /// Exact lengths of the packed output buffers, in participant order.
    pub fn output_bytes(&self) -> &[usize] {
        &self.outputs
    }

    /// Page-aligned capacity including guards, inputs and all destinations.
    pub fn arena_bytes(&self) -> usize {
        self.bytes
    }

    /// One generation on each of the three workers per copy.
    pub fn copies(&self) -> u32 {
        self.steps.len() as u32
    }

    pub(crate) fn steps(&self) -> &[Step] {
        &self.steps
    }

    pub(crate) fn seed(&self, capacity: usize, input: &[&[u8]]) -> Result<Vec<u8>> {
        if !(self.bytes..=Self::MAX_BYTES).contains(&capacity) || !capacity.is_multiple_of(PAGE) {
            return Err(Capacity);
        }
        if !input
            .iter()
            .map(|v| v.len())
            .eq(self.inputs.iter().copied())
        {
            return Err(Input);
        }
        // Give every aligned word a distinct value. An extra trailing
        // DMA block must not copy one guard over an identical guard.
        let mut data = vec![0; capacity];
        for (i, word) in data.chunks_exact_mut(4).enumerate() {
            let tag = (i as u32).wrapping_mul(0x9e37_79b1) ^ 0x5a5a_5a5a;
            word.copy_from_slice(&tag.to_le_bytes());
        }
        for s in &self.sources {
            data[s.base..s.base + s.len].copy_from_slice(&input[s.rank][s.start..s.start + s.len]);
        }
        for &Step {
            origin, dst, bytes, ..
        } in &self.steps
        {
            for j in 0..bytes {
                data[dst + j] = !data[origin + j];
            }
        }
        Ok(data)
    }

    // The oracle always uses the original input, even for a forwarded
    // message. Only the independently verified readback supplies outputs.
    pub(crate) fn verify(&self, mut before: Vec<u8>, actual: &[u8]) -> Result<Vec<Vec<u8>>> {
        if before.len() < self.bytes || before.len() != actual.len() {
            return Err(Readback);
        }
        for &Step {
            origin, dst, bytes, ..
        } in &self.steps
        {
            before.copy_within(origin..origin + bytes, dst);
        }
        if actual != before {
            return Err(Readback);
        }
        let mut out: Vec<_> = self
            .outputs
            .iter()
            .map(|&n| Vec::with_capacity(n))
            .collect();
        for &Step {
            target, dst, len, ..
        } in &self.steps
        {
            out[target].extend_from_slice(&actual[dst..dst + len]);
        }
        Ok(out)
    }

    /// Replay every physical hop in ordinary memory and check the
    /// complete arena independently against the original inputs.
    pub fn model(&self, input: &[&[u8]]) -> Result<Vec<Vec<u8>>> {
        let before = self.seed(self.bytes, input)?;
        let mut actual = before.clone();
        for &Step {
            src, dst, bytes, ..
        } in self.steps()
        {
            actual.copy_within(src..src + bytes, dst);
        }
        self.verify(before, &actual)
    }
}

#[cfg(test)]
mod tests;
