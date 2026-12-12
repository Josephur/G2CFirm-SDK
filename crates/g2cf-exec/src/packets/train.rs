// SPDX-License-Identifier: MIT OR Apache-2.0
//! One independent MME train per barrier. Gaudi 2 ARC engine packet headers
//! (Tier B) and the Stage 5 ECB parser in firmware/g2cf-arc-mme/main.c.
use super::engine::{ALL, CHUNK_WORDS, NOP, SWITCH, YIELD, finish_chunk};
use super::{
    Ccb, Completion, Group, Job, PacketError, Result, core_span, mme_context, mme_program,
};
use crate::arena::Span;
use g2cf_mme_desc::{CMD_COMMIT, Gemm};

pub(crate) const MAX_WDS: usize = 64;
pub(crate) struct Train {
    pub image: Vec<u8>,
    job: Job,
    dynamic_chunks: u32,
    static_chunks: u32,
}

fn seal(list: &mut Vec<u32>) -> u32 {
    if !list.len().is_multiple_of(CHUNK_WORDS) {
        finish_chunk(list);
    }
    list[0] = ((list.len() as u32 * 4) << 8) | (1 << 5);
    (list.len() / CHUNK_WORDS) as u32
}

impl Train {
    pub fn new(commands: Span, plans: &[Gemm], timestamps: Option<Span>) -> Result<Self> {
        let base = commands.address();
        if !(1..=MAX_WDS).contains(&plans.len())
            || !base.is_multiple_of(256)
            || (base as u32) >> 28 != 5
            || plans.iter().any(|p| p.tile_count() != 1)
        {
            return Err(PacketError::Job);
        }
        // All WDs consume exactly the same immutable, independent context.
        // DMA it once, wait on WD 0, alternate static and dynamic via SWTC.
        let mut dynamic = vec![0, NOP | SWITCH, 3 | YIELD | (2 << 5) | (36 << 8), 0];
        for i in 0..plans.len() {
            dynamic.push(2 | YIELD | (u32::from(i == 0) << 5));
        }
        let dynamic_chunks = seal(&mut dynamic);
        let mut programs = Vec::new();
        let mut static_chunks = 0;
        for engine in 0..2 {
            let mut list = vec![0];
            let first = plans[0]
                .descriptor(0, engine as u32, 0)
                .map_err(|_| PacketError::Job)?;
            for (i, plan) in plans.iter().enumerate() {
                if list.len() % CHUNK_WORDS == CHUNK_WORDS - 1 {
                    finish_chunk(&mut list);
                }
                let offset = programs.len() as u32 * 4;
                if let Some(dst) = timestamps.filter(|_| i == 0 || i + 1 == plans.len()) {
                    // Tier B gaudi2_packets.h packet_msg_long, op=1 (timestamp).
                    // Isolate each engine and endpoint on its own cache line.
                    let addr = dst
                        .subspan((engine * 2 + u64::from(i != 0)) * 128, 128)
                        .map_err(|_| PacketError::Address)?
                        .address();
                    programs.extend([0, 0x8310_0000, addr as u32, (addr >> 32) as u32]);
                }
                let desc = plan
                    .descriptor(0, engine as u32, 0)
                    .map_err(|_| PacketError::Job)?;
                if i == 0 {
                    programs.extend(mme_program(first.words())?);
                } else {
                    // In a homogeneous routed train only COUT0 and A change
                    // in the static program. Mode 3 replaces B, bounds and
                    // FP8 bias on every active WD. No passthrough is allowed.
                    let d = desc.words();
                    if d[..2] != first.words()[..2] || d[6..] != first.words()[6..] {
                        return Err(PacketError::Job);
                    }
                    // WREG_BULK at 0xb010, two qwords, MB and SWTC.
                    programs.extend([2, 0xc2b0_1000]);
                    programs.extend_from_slice(&d[2..6]);
                }
                let size = programs.len() as u32 * 4 - offset;
                list.extend([5 | YIELD | (ALL << 8) | (size << 16) | (1 << 29), offset]);
            }
            list.push(NOP | SWITCH);
            static_chunks = seal(&mut list);
            dynamic.extend(list);
        }
        let context = base + programs.len() as u64 * 4;
        programs.extend(mme_context(CMD_COMMIT));
        programs.resize(programs.len().next_multiple_of(CHUNK_WORDS), 0);
        let ecb = base as u32 + programs.len() as u32 * 4;
        programs.extend(dynamic);
        let len = programs.len() as u32 * 4;
        if !core_span(base as u32, len) || commands.bytes() < u64::from(len) {
            return Err(PacketError::Address);
        }
        let job = Job {
            group: Group::Mme,
            program: base,
            program_bytes: 736,
            context: Some(context),
            ecb,
            per_engine: true,
            completions: Group::Mme.expected_completions(),
        };
        job.validate()?;
        Ok(Self {
            image: programs.into_iter().flat_map(u32::to_le_bytes).collect(),
            job,
            dynamic_chunks,
            static_chunks,
        })
    }

    pub fn enqueue(
        &self,
        ccb: &mut Ccb,
        stream: u32,
        cg: Completion,
        completions: u32,
    ) -> Result<()> {
        if completions != self.job.completions || cg.force_order_inc != 1 {
            return Err(PacketError::Completion);
        }
        ccb.compute_lists_chunked(
            stream,
            cg,
            &[self.job],
            self.dynamic_chunks,
            self.static_chunks,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Arena;
    use g2cf_mme_desc::Input;

    #[test]
    fn all_train_lengths_keep_commands_inside_chunks() {
        let commands = Arena::hbm(0x1001_6000_5000_0000, 8192).unwrap().backing();
        let a = 0x1001_6000_8000_0000;
        let plans = (0..MAX_WDS as u64)
            .map(|i| {
                Gemm::new(
                    8,
                    Input::Bf16,
                    a + i * 32768,
                    a + 0x1000000,
                    a + 0x2000000 + i * 16384,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        assert!(Train::new(commands, &[], None).is_err());
        for n in 1..=MAX_WDS {
            let train = Train::new(commands, &plans[..n], None).unwrap();
            let words = train
                .image
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect::<Vec<_>>();
            let start = ((train.job.ecb - commands.address() as u32) / 4) as usize;
            let dynamic = &words[start..];
            assert_eq!(dynamic[0] >> 8, train.dynamic_chunks * 256);
            assert_eq!(dynamic[4], 2 | YIELD | 32);
            assert!(dynamic[5..4 + n].iter().all(|&wd| wd == 2 | YIELD));
            let mut list = &dynamic[train.dynamic_chunks as usize * CHUNK_WORDS..];
            let mut offset = 0;
            for _ in 0..2 {
                let len = train.static_chunks as usize * CHUNK_WORDS;
                assert_eq!(list[0] >> 8, len as u32 * 4);
                let mut pos = 1;
                for i in 0..n {
                    if pos % 64 == 63 {
                        assert_eq!(list[pos], NOP);
                        pos += 1;
                    }
                    let size = if i == 0 { 736 } else { 24 };
                    assert_eq!((list[pos] >> 16) & 0x1fff, size);
                    assert_eq!(list[pos + 1], offset);
                    offset += size;
                    pos += 2;
                }
                assert_eq!(list[pos], NOP | SWITCH);
                list = &list[len..];
            }
            assert!(list.is_empty());
            assert_eq!(
                train.job.context,
                Some(commands.address() + u64::from(offset))
            );
        }
    }
}
