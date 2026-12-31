// SPDX-License-Identifier: MIT OR Apache-2.0
//! One device-ordered MME → TPC → MME chain on stock Stage 5. Both
//! dependencies belong to one firmware-managed synchronization object set.
//! An independent pair of jobs does not provide these ordering guarantees.

use super::{
    Ccb, Completion, Group, Job, PacketError, Result, core_span, engine, mme_context, tpc_ecb,
};
use crate::{
    arena::{Arena, Span},
    tpc::{Element, Launch},
};
use g2cf_mme_desc::{BLayout, CMD_COMMIT, Gemm, Input};

const PAGE: usize = 4096;
const CONTEXT: usize = 3072;
const ECB: usize = 3328;

/// A resident two-page command image, with the dependent jobs kept together.
/// One submission uses exactly one outer completion group increment.
pub struct MmeTpcMme {
    commands: Span,
    image: Vec<u8>,
    pub(super) jobs: [Job; 2],
}

fn matrices(plan: &Gemm, owned: &[Span]) -> Result<[Span; 3]> {
    if plan.tile_count() != 1 {
        return Err(PacketError::Job);
    }
    let [a, b, c] = plan.matrix_spans().map(|(base, len)| {
        owned
            .iter()
            .find_map(|allocation| {
                let offset = base.checked_sub(allocation.address())?;
                allocation.subspan(offset, len).ok()
            })
            .ok_or(PacketError::Address)
    });
    Ok([a?, b?, c?])
}

// Also used after DAG-wide validation. The DAG already proved disjoint
// storage, command/code ownership and the full set of read/write hazards.
pub(super) fn validate_links(
    owned: &[Span],
    commands: Span,
    first: &Gemm,
    launch: &Launch,
    last: &Gemm,
) -> Result<()> {
    check_link(owned, commands, first, launch, last, None)
}

// Expand a checked link only when the complete input is the dense,
// contiguous union of two single-tile BF16 results. The normal DAG checks
// have already established both predecessors and single assignment.
pub(super) fn validate_join(
    owned: &[Span],
    commands: Span,
    first: &Gemm,
    other: &Gemm,
    launch: &Launch,
    last: &Gemm,
) -> Result<()> {
    let output = |g: &Gemm| -> Result<Span> {
        let [_, _, x] = matrices(g, owned)?;
        let [m, _, n] = g.dimensions();
        if x.bytes() != u64::from(m) * u64::from(n) * 2 {
            return Err(PacketError::Job);
        }
        Ok(x)
    };
    let mut parts = [output(first)?, output(other)?];
    parts.sort_by_key(|s| s.address());
    let [a, b] = parts;
    if a.address().checked_add(a.bytes()) != Some(b.address()) {
        return Err(PacketError::Address);
    }
    let bytes = a
        .bytes()
        .checked_add(b.bytes())
        .ok_or(PacketError::Length)?;
    let elements = u32::try_from(bytes / 2).map_err(|_| PacketError::Length)?;
    let joined = launch
        .views
        .iter()
        .find(|v| {
            !v.operand.writes()
                && v.span.address() == a.address()
                && v.span.bytes() == bytes
                && v.matches_matrix(Element::Bf16, 1, elements, elements)
        })
        .ok_or(PacketError::Address)?
        .span;
    for input in [first, other] {
        check_link(owned, commands, input, launch, last, Some(joined))?;
    }
    Ok(())
}

// Control-only successors still need a signal. Any product that reads a
// TPC output must independently pass the complete-link check.
pub(super) fn reads_output(owned: &[Span], launch: &Launch, last: &Gemm) -> Result<bool> {
    let [a, b, _] = matrices(last, owned)?;
    Ok(launch
        .views
        .iter()
        .any(|v| v.operand.writes() && (v.span.overlaps(a) || v.span.overlaps(b))))
}

fn check_link(
    owned: &[Span],
    commands: Span,
    first: &Gemm,
    launch: &Launch,
    last: &Gemm,
    joined: Option<Span>,
) -> Result<()> {
    let [a, b, x] = matrices(first, owned)?;
    let [y, weight, result] = matrices(last, owned)?;
    let reserved = |s: Span| s.overlaps(commands) || s.overlaps(launch.code);
    if [a, b, x, y, weight, result].into_iter().any(reserved)
        || [a, b, x].iter().any(|&s| s.overlaps(result))
        || [y, weight].iter().any(|&s| s.overlaps(x))
    {
        return Err(PacketError::Address);
    }
    // Require complete resident edges. Disallow partial or implicit aliases,
    // including writes into another input, the kernel or the command image.
    let [m0, _, n0] = first.dimensions();
    let [m1, k1, n1] = last.dimensions();
    let (b_rows, b_cols) = match last.b_layout() {
        BLayout::Kn => (k1, n1),
        BLayout::Nk => (n1, k1),
    };
    let [lda, ldb, _] = last.row_strides();
    let input = match last.input() {
        Input::Bf16 => Element::Bf16,
        Input::Fp8_143 { .. } => Element::Fp8_143,
    };
    let mut reads_first = false;
    let mut writes_last = false;
    for view in &launch.views {
        let s = view.span;
        if reserved(s) || !owned.iter().any(|p| p.contains(s)) || s.overlaps(result) {
            return Err(PacketError::Address);
        }
        if view.operand.writes() {
            if [a, b, x].iter().any(|&v| v.overlaps(s))
                || [y, weight].iter().any(|&v| v.overlaps(s) && v != s)
            {
                return Err(PacketError::Address);
            }
            for (matrix, rows, cols, pitch) in [(y, m1, k1, lda), (weight, b_rows, b_cols, ldb)] {
                if s == matrix {
                    if !view.matches_matrix(input, rows, cols, pitch) {
                        return Err(PacketError::Job);
                    }
                    writes_last = true;
                }
            }
        } else if s.overlaps(x) {
            if let Some(whole) = joined {
                if s != whole {
                    return Err(PacketError::Address);
                }
                reads_first = true;
                continue;
            }
            if s != x {
                return Err(PacketError::Address);
            }
            if !view.matches_matrix(Element::Bf16, m0, n0, first.row_strides()[2]) {
                return Err(PacketError::Job);
            }
            reads_first = true;
        }
    }
    if !(reads_first && writes_last) {
        return Err(PacketError::Job);
    }
    Ok(())
}

// Tier B gaudi2_arc_eng_packets.h, tpc_wd_ctxt_t. A fresh SO set
// starts at zero. Wait for both producer MME SOBs in pair 0.
pub(super) fn producer_wait(launch: &Launch) -> [u32; 22] {
    let mut context = *launch.context();
    context[15] |= 2 << 16;
    context[17] = 1 << 16;
    context
}

pub(super) fn write_words(dst: &mut [u8], words: &[u32]) -> Result<()> {
    if std::mem::size_of_val(words) > dst.len() {
        return Err(PacketError::Length);
    }
    for (chunk, word) in dst.chunks_exact_mut(4).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    Ok(())
}

impl MmeTpcMme {
    pub const COMMAND_BYTES: u64 = 2 * PAGE as u64;

    /// Both products must each fit one activation on the MME pair. The
    /// TPC must read the first C view and write a complete A or B view
    /// of the second product. Match formats and pitches. Dense views may
    /// reshape. Supply disjoint live backing allocations, including
    /// the SCAL shared HBM allocation with its verified ARC mapping.
    pub fn new(
        owned: &[Span],
        commands: Span,
        first: &Gemm,
        launch: &Launch,
        last: &Gemm,
    ) -> Result<Self> {
        if !Span::disjoint(owned)
            || launch.code.overlaps(commands)
            || [commands, launch.code]
                .iter()
                .any(|&s| !owned.iter().any(|p| p.contains(s)))
        {
            return Err(PacketError::Address);
        }
        validate_links(owned, commands, first, launch, last)?;
        Self::encode(commands, first, launch, last, &[vec![], vec![]], false)
    }

    // Only for triples with validated complete links. An incoming gate
    // runs on each MME CP before its first descriptor. No gate can move
    // between the first store and the virtual waits.
    pub(super) fn encode(
        commands: Span,
        first: &Gemm,
        launch: &Launch,
        last: &Gemm,
        gates: &[Vec<u32>; 2],
        combined: bool,
    ) -> Result<Self> {
        Self::encode_with_bases(commands, first, launch, last, gates, combined, None)
            .map(|(c, _)| c)
    }

    pub(super) fn encode_with_bases(
        commands: Span,
        first: &Gemm,
        launch: &Launch,
        last: &Gemm,
        gates: &[Vec<u32>; 2],
        combined: bool,
        bases: Option<&super::dag::DynamicBaseLayout>,
    ) -> Result<(Self, u8)> {
        let base = commands.address();
        if !base.is_multiple_of(PAGE as u64)
            || commands.bytes() != Self::COMMAND_BYTES
            || (base as u32) >> 28 != 5
            || !core_span(base as u32, Self::COMMAND_BYTES as u32)
        {
            return Err(PacketError::Address);
        }
        Arena::hbm(base, commands.bytes()).map_err(|_| PacketError::Address)?;
        if gates[0].len() != gates[1].len()
            || !gates[0].len().is_multiple_of(6)
            || gates[0].len() > Self::MAX_GATES * 6
        {
            return Err(PacketError::Length);
        }
        let mut active_groups = 0u8;
        let mut program = Vec::with_capacity(CONTEXT / 4);
        let mut sizes = [0u32; 2];
        for (engine, gate) in gates.iter().enumerate() {
            let start0 = program.len();
            program.extend_from_slice(gate);
            let desc0 = first
                .descriptor(0, engine as u32, 0)
                .map_err(|_| PacketError::Job)?;
            let (enc0, used0) = engine::mme_program_with_bases(desc0.words(), bases)?;
            if used0 {
                active_groups |= super::dag::dynamic_bases::GROUP_BIT_MME;
            }
            program.extend(enc0);
            let size0 = ((program.len() - start0) * 4) as u32;

            let start1 = program.len();
            let desc1 = last
                .descriptor(0, engine as u32, 0)
                .map_err(|_| PacketError::Job)?;
            let (enc1, used1) = engine::mme_program_with_bases(desc1.words(), bases)?;
            if used1 {
                active_groups |= super::dag::dynamic_bases::GROUP_BIT_MME;
            }
            program.extend(enc1);
            let size1 = ((program.len() - start1) * 4) as u32;

            if engine == 0 {
                sizes = [size0, size1];
            } else if sizes != [size0, size1] {
                return Err(PacketError::Length);
            }
        }
        // Tier B gaudi2_arc_eng_packets.h, virt_sob_ids_t, mme_wd_ctxt_t
        // and tpc_wd_ctxt_t. Values are deltas within this fresh SO set.
        let producer = mme_context(CMD_COMMIT);
        let mut consumer = producer;
        let tpc = producer_wait(launch);
        consumer[1] |= 1 << 24; // wait on the TPC group
        consumer[2] = 1 << 5; // TPC SOB offset 0, threshold 32
        let (tpc_prog, used_tpc) = launch.program_with_bases(bases)?;
        if used_tpc {
            active_groups |= super::dag::dynamic_bases::GROUP_BIT_TPC;
        }
        let tpc_bytes = std::mem::size_of_val(tpc_prog.as_slice()) as u32;
        let mut image = vec![0; Self::COMMAND_BYTES as usize];
        let (mme_page, tpc_page) = image.split_at_mut(PAGE);
        write_words(&mut mme_page[..CONTEXT], &program)?;
        write_words(&mut mme_page[CONTEXT..ECB], &[producer, consumer].concat())?;
        write_words(
            &mut mme_page[ECB..],
            &engine::mme_pair_ecb_sized(sizes, combined),
        )?;
        write_words(&mut tpc_page[..CONTEXT], &tpc_prog)?;
        write_words(&mut tpc_page[CONTEXT..ECB], &tpc)?;
        write_words(&mut tpc_page[ECB..], &tpc_ecb(tpc_bytes)?)?;

        let job = |group: Group, program: u64, program_bytes| Job {
            group,
            program,
            program_bytes,
            context: Some(program + CONTEXT as u64),
            ecb: (program + ECB as u64) as u32,
            per_engine: group == Group::Mme,
            completions: group.expected_completions(),
        };
        let jobs = [
            job(Group::Mme, base, sizes[0] + sizes[1]),
            job(Group::Tpc, base + PAGE as u64, tpc_bytes),
        ];
        for job in jobs {
            job.validate()?;
        }
        Ok((
            Self {
                commands,
                image,
                jobs,
            },
            active_groups,
        ))
    }

    // One MSG_LONG and one FENCE per predecessor on both MME CPs.
    pub(super) const MAX_GATES: usize = (CONTEXT - 4 * 736) / (2 * 24);

    /// Upload this image to its bound span and verify readback before use.
    pub fn image(&self) -> (Span, &[u8]) {
        (self.commands, &self.image)
    }

    /// Place both lists alone in a fresh CCB with one allocate/release barrier. Supply
    /// [MME, TPC] completion counts read from the live clusters. Keep
    /// code, commands and tensor storage reserved through the CG drain.
    /// A second use of these buffers requires the preceding drain.
    pub fn enqueue(
        &self,
        ccb: &mut Ccb,
        stream: u32,
        cg: Completion,
        completions: [u32; 2],
    ) -> Result<()> {
        if !ccb.words.is_empty() {
            return Err(PacketError::Sync);
        }
        if completions != self.jobs.map(|job| job.completions) || cg.force_order_inc != 1 {
            return Err(PacketError::Completion);
        }
        ccb.compute(stream, cg, &self.jobs)?;
        ccb.requires_drain = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        kernel::Kernel,
        tpc::{BF16_ADD, Cache, IndexSpace, Tensor},
    };
    use g2cf_mme_desc::Bf16Matrix;
    use g2cf_proto::crypto::sha384;

    const HBM: u64 = 0x1001_6000_5000_0000;
    const CG: Completion = Completion {
        index: 1,
        tdr: true,
        force_order_inc: 1,
    };

    fn fixture() -> (Span, Span, Gemm, Launch, Gemm) {
        let mut arena = Arena::hbm(HBM, 16 << 20).unwrap();
        let commands = arena.persistent(MmeTpcMme::COMMAND_BYTES, 4096).unwrap();
        let code = arena.persistent(65536, 65536).unwrap();
        let mut matrix = |m: u64, k: u64| {
            let s = arena.persistent(2 * m * k, 128).unwrap();
            (s, Bf16Matrix::new(s.address(), s.bytes(), k as u32))
        };
        let (_, a) = matrix(47, 2048);
        let (_, b) = matrix(2048, 1024);
        let (src, x) = matrix(47, 1024);
        let (dst, y) = matrix(47, 1024);
        let (_, w) = matrix(1024, 1024);
        let (_, z) = matrix(47, 1024);
        let first = Gemm::bf16(47, 2048, 1024, a, b, x).unwrap();
        let last = Gemm::bf16(47, 1024, 1024, y, w, z).unwrap();
        // Offline placeholder only. Keep the live kernel pin unchanged.
        let data = [0; 32];
        let mut spec = BF16_ADD;
        spec.text_sha384 = sha384(&data);
        let launch = spec
            .authenticate(Kernel::binary(&data).unwrap())
            .unwrap()
            .launch(
                &[arena.backing()],
                code,
                &[src, dst].map(|s| Tensor::dense(s, &[128, 376]).unwrap()),
                &[0x4000],
                IndexSpace {
                    base: [0; 5],
                    grid: [1, 376, 1, 1, 1],
                    box_size: [1, 16, 1, 1, 1],
                    first_tpc: 0,
                },
                Cache::Resident,
            )
            .unwrap();
        (arena.backing(), commands, first, launch, last)
    }

    fn digest(data: &[u8]) -> String {
        sha384(data)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    #[test]
    fn two_mme_dependencies_match_independent_sdk_contexts() {
        let (pool, commands, first, tpc, last) = fixture();
        let plan = MmeTpcMme::new(&[pool], commands, &first, &tpc, &last).unwrap();
        let (dest, image) = plan.image();
        assert_eq!(dest, commands);
        assert_eq!(image.len(), 8192);
        // Offline SynapseAI 1.24.2, two GEMMs with a single elementwise
        // node between them.
        assert_eq!(
            digest(&image[CONTEXT..CONTEXT + 72]),
            "4f52279fe98a53c6315db7f8826ede4047f63201ed544291c6bf6724d0e88f50bdea88e9b20ba4bcdfc2b72889f19511"
        );
        assert_eq!(
            digest(&image[ECB..ECB + 256]),
            "21e264aa3845e17bd020b2da1e9b649eb82b94461532d37cfbf8f5a48ca45d32fe13f7cd960668e0c07fc30a872d2c5c"
        );
        // The reference negation handles four vectors per index, add handles one.
        let mut reference = image[PAGE + CONTEXT..PAGE + CONTEXT + 88].to_vec();
        for offset in [6, 11] {
            let bytes = &mut reference[4 * offset..4 * offset + 4];
            let size = u32::from_le_bytes(bytes.try_into().unwrap());
            bytes.copy_from_slice(&(size / 4).to_le_bytes());
        }
        assert_eq!(
            digest(&reference),
            "7e4244d873e8f45b5d8c693af0a13728bdac8fa79de779a9d308edd62a33645f50e70da1edbb643320d8a3378da38f7d"
        );
        assert_eq!(tpc.context()[15], 1 << 8); // independent launch unchanged
        for engine in 0..2usize {
            let at = ECB + 256 * (engine + 1);
            let words: Vec<_> = image[at..at + 24]
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            assert_eq!(
                words,
                [
                    0x10020,
                    0x22e0_fe15,
                    engine as u32 * 1472,
                    0x22e0_fe15,
                    engine as u32 * 1472 + 736,
                    0x101
                ]
            );
            for (i, gemm) in [first, last].iter().enumerate() {
                let at = (2 * engine + i) * 736 + 8;
                assert_eq!(
                    image[at..at + 728],
                    gemm.descriptor(0, engine as u32, 0).unwrap().to_le_bytes()
                );
            }
        }
        let mut ccb = Ccb::new(0, 256, 4).unwrap();
        plan.enqueue(&mut ccb, 1, CG, [4, 24]).unwrap();
        let words = ccb.finish().unwrap();
        assert_eq!(words.len(), 27);
        assert_eq!(words[16], 6 | (1 << 5) | (29 << 9) | (3 << 23) | (2 << 28));
        assert_eq!(words[17], 1 << 8);
        assert_eq!(&words[25..], &[0x02000023, 1 << 8]);
    }

    #[test]
    fn one_chain_consumes_one_submission_and_one_so_set() {
        let (pool, commands, first, tpc, last) = fixture();
        let chain = MmeTpcMme::new(&[pool], commands, &first, &tpc, &last).unwrap();
        let mut ccb = Ccb::new(252, 256, 4).unwrap();
        let submit = |ccb: &mut Ccb| chain.enqueue(ccb, 1, CG, [4, 24]);
        submit(&mut ccb).unwrap();
        assert_eq!(submit(&mut ccb), Err(PacketError::Sync));
        assert_eq!(ccb.compute(1, CG, &chain.jobs), Err(PacketError::Sync));
        assert_eq!(
            ccb.pdma(crate::packets::Direction::DeviceToDevice, CG, &[]),
            Err(PacketError::Sync)
        );
        let words = ccb.finish().unwrap();
        assert_eq!(words[0], 5); // four-byte NOP at the fetch boundary
        assert_eq!(words.len(), 28);
        let mut occupied = Ccb::new(0, 256, 4).unwrap();
        occupied.compute(1, CG, &chain.jobs).unwrap();
        assert_eq!(submit(&mut occupied), Err(PacketError::Sync));
    }

    #[test]
    fn transposed_dense_weight_link_uses_physical_row_pitch() {
        let (pool, commands, first, mut tpc, _) = fixture();
        let mut extra = Arena::hbm(HBM + (32 << 20), 32 << 20).unwrap();
        let (k, n) = (4096, 2048);
        let a = extra.persistent(2 * k, 128).unwrap();
        let b = extra.persistent(2 * n * k, 128).unwrap();
        let c = extra.persistent(2 * n, 128).unwrap();
        let view = |s: Span, cols: u64| Bf16Matrix::new(s.address(), s.bytes(), cols as u32);
        let last = Gemm::bf16_long_nk(1, k as u32, n as u32, view(a, k), view(b, k), view(c, n))
            .unwrap()
            .with_repeated_nk(n as u32)
            .unwrap();
        let link =
            |t: &Launch| validate_links(&[pool, extra.backing()], commands, &first, t, &last);
        let output = &mut tpc.views[1];
        output.span = b;
        output.tensor = Tensor::dense(b, &[k as u32, n as u32]).unwrap();
        output.descriptor = output.tensor;
        link(&tpc).unwrap();
        // Shorter rows with a larger pitch have the same bounding span.
        // The gaps leave part of the dense weight uninitialized.
        let gap = Tensor {
            buffer: b,
            size: [(k - n + 1) as u32, n as u32, 1, 1, 1],
            stride: [1, (k + 1) as u32, 0, 0, 0],
        };
        tpc.views[1].tensor = gap;
        tpc.views[1].descriptor = gap;
        assert_eq!(link(&tpc), Err(PacketError::Job));
        tpc.views[1].span = b.subspan(0, b.bytes() - 128).unwrap();
        assert_eq!(link(&tpc), Err(PacketError::Address));
    }

    #[test]
    fn equal_byte_spans_do_not_authenticate_different_elements_or_row_gaps() {
        use crate::tpc::Operand;
        let (pool, commands, first, mut tpc, last) = fixture();
        let build =
            |first: &Gemm, tpc: &Launch| MmeTpcMme::new(&[pool], commands, first, tpc, &last);
        let [(a, na), (b, nb), (x, nx)] = first.matrix_spans();
        // 46 * 1025 + 978 == 47 * 1024, but the first 46 rows have gaps.
        let pitched = Gemm::bf16(
            47,
            2048,
            978,
            Bf16Matrix::new(a, na, 2048),
            Bf16Matrix::new(b, nb, 1024),
            Bf16Matrix::new(x, nx, 1025),
        )
        .unwrap();
        assert_eq!(pitched.matrix_spans()[2], (x, nx));
        assert!(matches!(build(&pitched, &tpc), Err(PacketError::Job)));
        tpc.views[0].operand = Operand::Input(Element::F16);
        assert!(matches!(build(&first, &tpc), Err(PacketError::Job)));
        tpc.views[0].operand = Operand::Input(Element::Bf16);
        tpc.views[1].operand = Operand::Output(Element::F16);
        assert!(matches!(build(&first, &tpc), Err(PacketError::Job)));
    }

    #[test]
    fn reject_unowned_aliases_missing_edges_and_stale_targets() {
        let (pool, commands, first, tpc, last) = fixture();
        let build = |p, c, a, b| MmeTpcMme::new(&[p], c, &a, &tpc, &b);
        let mut ccb = Ccb::new(0, 256, 4).unwrap();
        let good = build(pool, commands, first, last).unwrap();
        for (cg, counts) in [
            (CG, [4, 23]),
            (CG, [2, 24]),
            (Completion { index: 16, ..CG }, [4, 24]),
            (
                Completion {
                    force_order_inc: 0,
                    ..CG
                },
                [4, 24],
            ),
        ] {
            assert!(good.enqueue(&mut ccb, 1, cg, counts).is_err());
        }
        assert_eq!(ccb.finish(), Err(PacketError::Empty));
        assert!(build(commands, commands, first, last).is_err());
        assert!(MmeTpcMme::new(&[pool, commands], commands, &first, &tpc, &last).is_err());
        assert!(build(pool, tpc.code.subspan(0, 8192).unwrap(), first, last).is_err());
        assert!(build(pool, pool.subspan(128, 8192).unwrap(), first, last).is_err());
        assert!(build(pool, commands, last, first).is_err());
        let [(a, _), (b, _), (x, _)] = first.matrix_spans();
        let gap = Gemm::new(47, Input::Bf16, a, b, HBM + (14 << 20)).unwrap();
        assert!(build(pool, commands, gap, last).is_err());
        let alias = Gemm::new(47, Input::Bf16, HBM, b, x).unwrap();
        assert!(build(pool, commands, alias, last).is_err());
        let wrong = Gemm::new(513, Input::Bf16, HBM + (8 << 20), b, HBM + (12 << 20)).unwrap();
        assert!(build(pool, commands, wrong, last).is_err());
    }
}
