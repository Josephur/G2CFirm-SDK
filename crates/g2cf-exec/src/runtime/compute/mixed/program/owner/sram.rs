// SPDX-License-Identifier: MIT OR Apache-2.0
//! Synchronous host-paced SRAM upload and download for the opt-in V5 SRAM
//! profile. Transfers use only the pinned compute eDMA STREAM worker via
//! ungated plain H2S/S2H rings staged through `layout.sram_stage` (256 KiB
//! private HBM window) with no PDMA and no firmware changes.
use super::*;
use g2cf_proto::edma::{Descriptor, H2S, Ring, S2H};

const SRAM_EDMA_SOB: u32 = ProgramLayout::sync_pool().edma_comp;
const SRAM_CLEAR_EXPECTED: [u32; 7] = [0, 0, 0, 1, 0, 0, 0];
const SRAM_DONE_COUNTERS: [u32; 8] = [0, 0, 0, 1, 0, 0, 0, 0];

const _: () = {
    assert!(SRAM_EDMA_SOB == ID + 3);
    assert!(SRAM_EDMA_SOB - ProgramLayout::sync_pool().sob_first == 3);
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SramDirection {
    Put,
    Get,
}

impl SramDirection {
    const fn wire_flags(self) -> u32 {
        match self {
            Self::Put => H2S,
            Self::Get => S2H,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SramChunk {
    data_offset: usize,
    stage: Span,
    sram: Span,
    bytes: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SramTransferPlan {
    pages: std::ops::Range<usize>,
    span_bytes: u64,
    chunks: Vec<SramChunk>,
}

fn plan_sram_transfer(
    layout: ProgramLayout,
    sram_initialized: &[bool],
    span: Span,
    dir: SramDirection,
    data_len: Option<usize>,
) -> Result<SramTransferPlan> {
    let (Some(sram), Some(sram_stage)) = (layout.sram, layout.sram_stage) else {
        return Err("ProgramOwner was opened without the V5 SRAM profile".into());
    };
    if sram.bytes() == 0
        || !sram.address().is_multiple_of(PAGE)
        || !sram.bytes().is_multiple_of(PAGE)
        || sram_initialized.len() != usize::try_from(sram.bytes() / PAGE)?
    {
        return Err("invalid V5 SRAM aperture or page map".into());
    }
    if sram_stage.bytes() == 0
        || !sram_stage.address().is_multiple_of(PAGE)
        || !sram_stage.bytes().is_multiple_of(PAGE)
        || u32::try_from(sram_stage.bytes()).is_err()
        || !layout.shared.contains(sram_stage)
    {
        return Err("invalid V5 SRAM HBM staging window".into());
    }
    let mut reserved = Vec::with_capacity(10 + MAX_TPC_KERNELS);
    reserved.extend_from_slice(&[
        layout.flag,
        layout.prog_page,
        layout.ring,
        layout.tpc_patch,
        layout.tpc_trigger,
        layout.compact_table,
        layout.mme_pages,
        layout.data,
        sram_stage,
    ]);
    if let Some(h6) = layout.h6 {
        reserved.push(h6);
    }
    reserved.extend_from_slice(&layout.code);
    if !Span::disjoint(&reserved) {
        return Err("V5 SRAM staging window overlaps another layout reservation".into());
    }
    if span.bytes() == 0
        || !span.address().is_multiple_of(PAGE)
        || !span.bytes().is_multiple_of(PAGE)
    {
        return Err("V5 SRAM transfers require exact 4 KiB page-aligned spans".into());
    }
    let pages = covered_pages(sram, span)?;
    if pages.end > sram_initialized.len() || (pages.len() as u64) * PAGE != span.bytes() {
        return Err("V5 SRAM page range mismatch".into());
    }
    match dir {
        SramDirection::Put => {
            if data_len.map(|n| n as u64) != Some(span.bytes()) {
                return Err("put_sram requires data matching the exact SRAM span length".into());
            }
        }
        SramDirection::Get => {
            if !sram_initialized[pages.clone()].iter().all(|&v| v) {
                return Err("cannot read uninitialized V5 SRAM pages with get_sram".into());
            }
        }
    }

    let step = sram_stage.bytes();
    let chunk_cap = usize::try_from(span.bytes().div_ceil(step))?;
    let mut chunks = Vec::with_capacity(chunk_cap);
    let mut offset = 0u64;
    while offset < span.bytes() {
        let len = (span.bytes() - offset).min(step);
        chunks.push(SramChunk {
            data_offset: usize::try_from(offset)?,
            stage: sram_stage.subspan(0, len)?,
            sram: span.subspan(offset, len)?,
            bytes: u32::try_from(len)?,
        });
        offset += len;
    }
    Ok(SramTransferPlan {
        pages,
        span_bytes: span.bytes(),
        chunks,
    })
}

fn encode_sram_ring_words(
    chunk: SramChunk,
    dir: SramDirection,
    generation: u32,
) -> Result<[u32; 148]> {
    let (src, dst) = match dir {
        SramDirection::Put => (chunk.stage.address(), chunk.sram.address()),
        SramDirection::Get => (chunk.sram.address(), chunk.stage.address()),
    };
    let ring = Ring {
        repeat: 1,
        initial: 0,
        gate: None,
        hbm: Window {
            base: chunk.stage.address(),
            bytes: chunk.bytes,
            alignment: PAGE as u32,
        },
        sram: Window {
            base: chunk.sram.address(),
            bytes: chunk.bytes,
            alignment: PAGE as u32,
        },
        host: Window::default(),
        entries: &[Descriptor {
            src,
            dst,
            bytes: chunk.bytes,
            flags: dir.wire_flags(),
            sob: SRAM_EDMA_SOB,
            delta: 1,
        }],
    };
    ring.encode(generation).map_err(|e| e.to_string().into())
}

fn encode_sram_ring(chunk: SramChunk, dir: SramDirection, generation: u32) -> Result<Vec<u8>> {
    let words = encode_sram_ring_words(chunk, dir, generation)?;
    let mut image = bytes(&words);
    image.resize(PAGE as usize, 0);
    Ok(image)
}

fn preflight_sram_transfer(
    plan: &SramTransferPlan,
    dir: SramDirection,
    edma_gen: u32,
    worker_issued: u32,
    next_sched_seq: u32,
    sync_configured: bool,
) -> Result<()> {
    let chunks = u32::try_from(plan.chunks.len()).map_err(|_| "V5 SRAM chunk count overflow")?;
    if chunks == 0 {
        return Err("empty V5 SRAM transfer plan".into());
    }
    edma_gen.checked_add(chunks).ok_or("eDMA generation wrap")?;
    // Each chunk will publish exactly one ungated transfer. Reject the
    // entire plan before writing the first stage page or changing SM2.
    worker_issued
        .checked_add(chunks)
        .ok_or("eDMA worker issue counter exhausted")?;

    let pages = u32::try_from(plan.span_bytes / PAGE).map_err(|_| "V5 SRAM page count overflow")?;
    let sched_cmds = u32::from(!sync_configured)
        .checked_add(pages)
        .and_then(|n| n.checked_add(chunks.checked_mul(2)?))
        .ok_or("scheduler generation exhausted")?;
    next_sched_seq
        .checked_add(sched_cmds - 1)
        .ok_or("scheduler generation exhausted")?;

    for (i, &chunk) in plan.chunks.iter().enumerate() {
        let generation = edma_gen
            .checked_add(i as u32 + 1)
            .ok_or("eDMA generation wrap")?;
        let _ = encode_sram_ring_words(chunk, dir, generation)?;
    }
    Ok(())
}

impl ProgramOwner<'_> {
    fn ensure_sram_sync_configured(&mut self) -> Result<()> {
        if !self.sync_configured {
            self.io.set_flag_page(self.layout.flag)?;
            let cmd = wire::SyncCmd::encode_config(ProgramLayout::sync_pool(), self.io.next()?)
                .map_err(|e| e.to_string())?;
            self.io.send(cmd)?;
            self.io.check(self.layout.flag)?;
            self.sync_configured = true;
        }
        Ok(())
    }

    fn clear_sram_edma_sob(&mut self) -> Result<()> {
        let got = self.sync.all_counters();
        if got != SRAM_DONE_COUNTERS {
            return Err(format!(
                "V5 SRAM eDMA SM2 counter mismatch: got {got:?} want {SRAM_DONE_COUNTERS:?}"
            )
            .into());
        }
        // Page staging leaves `flag_page` at the last transferred page;
        // restore `layout.flag` before any scheduler SYNC command.
        self.io.set_flag_page(self.layout.flag)?;
        let cmd = wire::SyncCmd {
            sync: ProgramLayout::sync_pool(),
            expected: SRAM_CLEAR_EXPECTED,
        }
        .encode_clear(self.io.next()?)
        .map_err(|e| e.to_string())?;
        self.io.send(cmd)?;
        self.io.check(self.layout.flag)?;
        let after = self.sync.all_counters();
        if after != [0; 8] {
            return Err(
                format!("SM2 counters nonzero after V5 SRAM LOOP_SYNC_CLEAR: {after:?}").into(),
            );
        }
        Ok(())
    }

    fn run_sram_chunk(&mut self, chunk: SramChunk, dir: SramDirection) -> Result<()> {
        let counters = self.sync.all_counters();
        if counters != [0; 8] {
            return Err(format!("non-zero SM2 counters before V5 SRAM eDMA: {counters:?}").into());
        }
        let generation = self.edma_gen.checked_add(1).ok_or("eDMA generation wrap")?;
        let ring_image = encode_sram_ring(chunk, dir, generation)?;
        self.io.put(self.layout.ring, &ring_image)?;
        self.io.check(self.layout.ring)?;

        // Publish only after all fallible staging. Never return early between
        // ring publication and independent retirement proof.
        if self.workers.is_empty() {
            return Err("missing V5 eDMA worker".into());
        }
        self.edma_gen = generation;
        let worker = &self.workers[0];
        let initial = worker.publish_ring(self.layout.ring.address() as u32, generation, 1)?;
        let drained = worker.drain_ring(generation, initial + 1, SRAM_EDMA_SOB, chunk.bytes);
        if let Err(err) = drained {
            let _ = writeln!(
                std::io::stderr().lock(),
                "V5 SRAM eDMA failure {err}, counters={:?}",
                self.sync.all_counters()
            );
            return Err(err);
        }

        // Host-paced ungated eDMA rings bypass scheduler OP_EDMA, so
        // `self.total_edma` (checked against `V5Trace::total_edma`) must remain
        // untouched while `self.edma_gen` tracks the worker's own generations.
        self.clear_sram_edma_sob()
    }

    /// Synchronously upload exact 4 KiB page-aligned caller data into the
    /// exclusive V5 SRAM aperture via the pinned eDMA STREAM worker (ungated
    /// plain H2S rings staged through `layout.sram_stage`).
    ///
    /// Marks the covered SRAM pages initialized only after all chunks retire
    /// and SM2 completion counter `ID + 3` is verified and cleared to zero.
    pub fn put_sram(&mut self, span: Span, data: &[u8]) -> Result<()> {
        self.checked(|s| {
            let plan = plan_sram_transfer(
                s.layout,
                &s.sram_initialized,
                span,
                SramDirection::Put,
                Some(data.len()),
            )?;
            preflight_sram_transfer(
                &plan,
                SramDirection::Put,
                s.edma_gen,
                s.edma_issued()?,
                s.io.next()?,
                s.sync_configured,
            )?;
            let counters = s.sync.all_counters();
            if counters != [0; 8] {
                return Err(format!("non-zero SM2 counters before put_sram: {counters:?}").into());
            }
            s.ensure_sram_sync_configured()?;
            for &chunk in &plan.chunks {
                let src = &data[chunk.data_offset..chunk.data_offset + chunk.bytes as usize];
                s.io.put(chunk.stage, src)?;
                s.run_sram_chunk(chunk, SramDirection::Put)?;
            }
            s.sram_initialized[plan.pages].fill(true);
            Ok(())
        })
    }

    /// Synchronously download exact 4 KiB page-aligned caller data from
    /// initialized pages in the exclusive V5 SRAM aperture via the pinned eDMA
    /// STREAM worker (ungated plain S2H rings staged through `layout.sram_stage`).
    ///
    /// Rejects any span that covers uninitialized SRAM pages.
    pub fn get_sram(&mut self, span: Span) -> Result<Vec<u8>> {
        self.checked(|s| {
            let plan = plan_sram_transfer(
                s.layout,
                &s.sram_initialized,
                span,
                SramDirection::Get,
                None,
            )?;
            preflight_sram_transfer(
                &plan,
                SramDirection::Get,
                s.edma_gen,
                s.edma_issued()?,
                s.io.next()?,
                s.sync_configured,
            )?;
            let counters = s.sync.all_counters();
            if counters != [0; 8] {
                return Err(format!("non-zero SM2 counters before get_sram: {counters:?}").into());
            }
            s.ensure_sram_sync_configured()?;
            let mut out = Vec::with_capacity(usize::try_from(span.bytes())?);
            for &chunk in &plan.chunks {
                s.run_sram_chunk(chunk, SramDirection::Get)?;
                let bytes = s.io.get(chunk.stage)?;
                let last_page = chunk.stage.subspan(chunk.stage.bytes() - PAGE, PAGE)?;
                s.io.check(last_page)?;
                if bytes.len() != chunk.bytes as usize {
                    return Err("V5 SRAM staging readback length mismatch".into());
                }
                out.extend_from_slice(&bytes);
            }
            Ok(out)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_proto::edma::{RING_MAGIC, STREAM_EXT_MAGIC, STREAM_MAGIC};
    use g2cf_proto::mem_map::SRAM_BASE_ADDR;

    fn shared_span() -> Span {
        Arena::hbm(0x1001_6000_5000_0000, 16 << 20)
            .unwrap()
            .backing()
    }

    fn sram_layout() -> ProgramLayout {
        ProgramLayout::with_sram(shared_span(), false).unwrap()
    }

    fn init_map(layout: ProgramLayout) -> Vec<bool> {
        vec![false; (layout.sram.unwrap().bytes() / PAGE) as usize]
    }

    /// Passive bit-exact check of ungated H2S/S2H ring and window validation.
    fn assert_firmware_plain_ring(
        image: &[u8],
        generation: u32,
        stage: Span,
        sram: Span,
        dir: SramDirection,
    ) {
        assert_eq!(image.len(), PAGE as usize);
        let words: Vec<u32> = image[..148 * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        // Header: plain ungated RING_MAGIC, single entry, repeat=1, initial=0, gate=0, reserved=0.
        assert_eq!(words[0], RING_MAGIC);
        assert_ne!(words[0], STREAM_MAGIC);
        assert_ne!(words[0], STREAM_EXT_MAGIC);
        assert_eq!(
            &words[..8],
            &[RING_MAGIC, generation, 1, 1, 0, 0, 0, generation]
        );

        let len = u32::try_from(stage.bytes()).unwrap();
        assert_eq!(stage.bytes(), sram.bytes());
        assert_eq!(
            &words[8..12],
            &[
                stage.address() as u32,
                (stage.address() >> 32) as u32,
                len,
                PAGE as u32,
            ]
        );
        assert_eq!(
            &words[12..16],
            &[
                sram.address() as u32,
                (sram.address() >> 32) as u32,
                len,
                PAGE as u32,
            ]
        );
        // Host window must be strictly zeroed.
        assert_eq!(&words[16..20], &[0, 0, 0, 0]);

        let (src, dst, flags) = match dir {
            SramDirection::Put => (stage.address(), sram.address(), H2S),
            SramDirection::Get => (sram.address(), stage.address(), S2H),
        };
        assert_eq!(
            &words[20..28],
            &[
                src as u32,
                (src >> 32) as u32,
                dst as u32,
                (dst >> 32) as u32,
                len,
                flags,
                ID + 3,
                1,
            ]
        );

        // Unused descriptor slots 1..16 MUST be zeroed (checked by ring.h).
        assert!(words[28..148].iter().all(|&w| w == 0));
        // Page tail after the 592-byte ring MUST be zeroed.
        assert!(image[148 * 4..].iter().all(|&b| b == 0));
    }

    #[test]
    fn non_sram_profile_and_corrupted_layout_are_rejected() {
        let plain = ProgramLayout::new(shared_span(), false).unwrap();
        assert!(plain.sram.is_none());
        assert!(plain.sram_stage.is_none());

        let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
        let page0 = sram.subspan(0, PAGE).unwrap();
        assert!(
            plan_sram_transfer(plain, &[], page0, SramDirection::Put, Some(PAGE as usize)).is_err()
        );
        assert!(plan_sram_transfer(plain, &[], page0, SramDirection::Get, None).is_err());

        let layout = sram_layout();
        assert_eq!(layout.sram, Some(sram));
        assert_eq!(layout.sram_stage.unwrap().bytes(), 256 << 10);
        // Wrong sram_initialized length must fail closed without panicking.
        let mut short_init = init_map(layout);
        short_init.pop();
        assert!(
            plan_sram_transfer(
                layout,
                &short_init,
                page0,
                SramDirection::Put,
                Some(PAGE as usize),
            )
            .is_err()
        );
        // Missing stage window on an SRAM layout must fail closed.
        let no_stage = ProgramLayout {
            sram_stage: None,
            ..layout
        };
        let init = init_map(layout);
        assert!(
            plan_sram_transfer(
                no_stage,
                &init,
                page0,
                SramDirection::Put,
                Some(PAGE as usize)
            )
            .is_err()
        );
        // Overlapping stage window must fail closed.
        let bad_stage = ProgramLayout {
            sram_stage: Some(layout.ring),
            ..layout
        };
        assert!(
            plan_sram_transfer(
                bad_stage,
                &init,
                page0,
                SramDirection::Put,
                Some(PAGE as usize)
            )
            .is_err()
        );
    }

    #[test]
    fn exact_page_alignment_bounds_and_length_enforced() {
        let layout = sram_layout();
        let sram = layout.sram.unwrap();
        let mut init = init_map(layout);
        init.fill(true);

        // HBM span is rejected.
        let hbm_page = layout.data.subspan(0, PAGE).unwrap();
        assert!(
            plan_sram_transfer(
                layout,
                &init,
                hbm_page,
                SramDirection::Put,
                Some(PAGE as usize)
            )
            .is_err()
        );
        assert!(plan_sram_transfer(layout, &init, hbm_page, SramDirection::Get, None).is_err());

        // Misaligned offsets and non-page-multiple lengths are rejected.
        for (off, len) in [
            (128, PAGE),
            (2048, PAGE),
            (1, PAGE),
            (0, 128),
            (0, 2048),
            (0, PAGE + 128),
            (PAGE, PAGE - 128),
        ] {
            let bad = sram.subspan(off, len).unwrap();
            assert!(
                plan_sram_transfer(layout, &init, bad, SramDirection::Put, Some(len as usize))
                    .is_err(),
                "expected Put rejection for off={off} len={len}"
            );
            assert!(
                plan_sram_transfer(layout, &init, bad, SramDirection::Get, None).is_err(),
                "expected Get rejection for off={off} len={len}"
            );
        }

        // Put requires exact byte count equal to span.bytes() (no silent zero-fill or truncation).
        let two_pages = sram.subspan(PAGE, 2 * PAGE).unwrap();
        for bad_len in [
            0usize,
            PAGE as usize,
            (2 * PAGE) as usize - 1,
            (2 * PAGE) as usize + 1,
        ] {
            assert!(
                plan_sram_transfer(layout, &init, two_pages, SramDirection::Put, Some(bad_len))
                    .is_err(),
                "expected Put length rejection for len={bad_len}"
            );
        }
        let ok = plan_sram_transfer(
            layout,
            &init,
            two_pages,
            SramDirection::Put,
            Some((2 * PAGE) as usize),
        )
        .unwrap();
        assert_eq!(ok.pages, 1..3);
        assert_eq!(ok.chunks.len(), 1);
        assert_eq!(ok.chunks[0].bytes, (2 * PAGE) as u32);
    }

    #[test]
    fn get_sram_rejects_uninitialized_pages_including_partial_overlap() {
        let layout = sram_layout();
        let sram = layout.sram.unwrap();
        let mut init = init_map(layout);

        let page0 = sram.subspan(0, PAGE).unwrap();
        let mid = sram.subspan(2 * PAGE, 3 * PAGE).unwrap();
        let last = sram.subspan(sram.bytes() - PAGE, PAGE).unwrap();

        // Fresh owner rejects all reads before put_sram.
        for span in [page0, mid, last] {
            assert!(plan_sram_transfer(layout, &init, span, SramDirection::Get, None).is_err());
        }

        // After put_sram succeeds on pages 2..5, only subspans inside 2..5 are readable.
        let put_plan = plan_sram_transfer(
            layout,
            &init,
            mid,
            SramDirection::Put,
            Some((3 * PAGE) as usize),
        )
        .unwrap();
        assert_eq!(put_plan.pages, 2..5);
        init[put_plan.pages].fill(true);

        for ok_span in [
            mid,
            sram.subspan(2 * PAGE, PAGE).unwrap(),
            sram.subspan(3 * PAGE, 2 * PAGE).unwrap(),
            sram.subspan(4 * PAGE, PAGE).unwrap(),
        ] {
            let g = plan_sram_transfer(layout, &init, ok_span, SramDirection::Get, None).unwrap();
            assert_eq!(g.span_bytes, ok_span.bytes());
        }
        for bad_span in [
            sram.subspan(PAGE, 2 * PAGE).unwrap(),
            sram.subspan(4 * PAGE, 2 * PAGE).unwrap(),
            sram.subspan(PAGE, 5 * PAGE).unwrap(),
            page0,
            last,
        ] {
            assert!(plan_sram_transfer(layout, &init, bad_span, SramDirection::Get, None).is_err());
        }
    }

    #[test]
    fn chunking_and_wire_encoding_match_firmware_across_boundaries_and_full_aperture() {
        let layout = sram_layout();
        let sram = layout.sram.unwrap();
        let stage = layout.sram_stage.unwrap();
        let mut init = init_map(layout);
        init.fill(true);

        // 1. Multi-chunk non-multiple of 256 KiB (600 KiB = 256 + 256 + 88 KiB) at non-zero offset.
        let span = sram.subspan(3 * PAGE, 150 * PAGE).unwrap();
        let plan = plan_sram_transfer(
            layout,
            &init,
            span,
            SramDirection::Put,
            Some((150 * PAGE) as usize),
        )
        .unwrap();
        assert_eq!(plan.pages, 3..153);
        assert_eq!(plan.chunks.len(), 3);
        let expected_lens = [64 * PAGE, 64 * PAGE, 22 * PAGE];
        let mut cursor = 0u64;
        for (i, (&chunk, &want_len)) in plan.chunks.iter().zip(&expected_lens).enumerate() {
            assert_eq!(chunk.data_offset, cursor as usize);
            assert_eq!(chunk.bytes, want_len as u32);
            assert_eq!(chunk.stage, stage.subspan(0, want_len).unwrap());
            assert_eq!(chunk.sram, span.subspan(cursor, want_len).unwrap());
            let put_img = encode_sram_ring(chunk, SramDirection::Put, 10 + i as u32).unwrap();
            assert_firmware_plain_ring(
                &put_img,
                10 + i as u32,
                chunk.stage,
                chunk.sram,
                SramDirection::Put,
            );
            let get_img = encode_sram_ring(chunk, SramDirection::Get, 20 + i as u32).unwrap();
            assert_firmware_plain_ring(
                &get_img,
                20 + i as u32,
                chunk.stage,
                chunk.sram,
                SramDirection::Get,
            );
            cursor += want_len;
        }
        assert_eq!(cursor, 150 * PAGE);

        // 2. Top-of-SRAM boundary page (0x1000_ffff_ffff_f000 + 4096 == 0x1001_0000_0000_0000).
        let top = sram.subspan(SRAM_BYTES - PAGE, PAGE).unwrap();
        assert_eq!(top.address(), SRAM_BASE_ADDR + SRAM_BYTES - PAGE);
        let top_plan =
            plan_sram_transfer(layout, &init, top, SramDirection::Put, Some(PAGE as usize))
                .unwrap();
        assert_eq!(top_plan.pages, 12287..12288);
        assert_eq!(top_plan.chunks.len(), 1);
        for dir in [SramDirection::Put, SramDirection::Get] {
            let img = encode_sram_ring(top_plan.chunks[0], dir, 7).unwrap();
            assert_firmware_plain_ring(&img, 7, top_plan.chunks[0].stage, top, dir);
        }
        // Generation 0 must be rejected by the wire encoder.
        assert!(encode_sram_ring(top_plan.chunks[0], SramDirection::Put, 0).is_err());

        // 3. Full 48 MiB aperture: exact 192 x 256 KiB chunks, preflight succeeds cleanly.
        let full = plan_sram_transfer(layout, &init, sram, SramDirection::Get, None).unwrap();
        assert_eq!(full.pages, 0..12288);
        assert_eq!(full.chunks.len(), 192);
        assert_eq!(full.chunks.first().unwrap().sram.address(), SRAM_BASE_ADDR);
        assert_eq!(
            full.chunks.last().unwrap().sram.address() + full.chunks.last().unwrap().sram.bytes(),
            SRAM_BASE_ADDR + SRAM_BYTES
        );
        preflight_sram_transfer(&full, SramDirection::Get, 0, u32::MAX - 192, 1, false).unwrap();
        assert!(
            preflight_sram_transfer(&full, SramDirection::Get, 0, u32::MAX - 191, 1, false)
                .is_err()
        );
    }

    #[test]
    fn preflight_rejects_edma_and_scheduler_generation_overflows() {
        let layout = sram_layout();
        let sram = layout.sram.unwrap();
        let init = init_map(layout);

        // 2-chunk transfer: 65 pages + 2*2 (ring + sync_clear) = 69 cmds (+1 if !sync_configured).
        let span = sram.subspan(0, 65 * PAGE).unwrap();
        let plan = plan_sram_transfer(
            layout,
            &init,
            span,
            SramDirection::Put,
            Some((65 * PAGE) as usize),
        )
        .unwrap();
        assert_eq!(plan.chunks.len(), 2);

        // eDMA generation boundary.
        assert!(
            preflight_sram_transfer(&plan, SramDirection::Put, u32::MAX - 2, 0, 1, true).is_ok()
        );
        assert!(
            preflight_sram_transfer(&plan, SramDirection::Put, u32::MAX - 1, 0, 1, true).is_err()
        );
        assert!(preflight_sram_transfer(&plan, SramDirection::Put, u32::MAX, 0, 1, true).is_err());

        // The generation can fit while earlier gated work leaves only
        // enough issue counter space for the first of two chunks.
        for dir in [SramDirection::Put, SramDirection::Get] {
            assert!(preflight_sram_transfer(&plan, dir, 7, u32::MAX - 2, 1, true).is_ok());
            assert!(preflight_sram_transfer(&plan, dir, 7, u32::MAX - 1, 1, true).is_err());
        }

        // Scheduler generation boundary (sync_configured = true -> 69 commands).
        let exact_configured = u32::MAX - 68;
        assert!(
            preflight_sram_transfer(&plan, SramDirection::Put, 0, 0, exact_configured, true)
                .is_ok()
        );
        assert!(
            preflight_sram_transfer(&plan, SramDirection::Put, 0, 0, exact_configured + 1, true)
                .is_err()
        );

        // Scheduler generation boundary (sync_configured = false -> 70 commands).
        assert!(
            preflight_sram_transfer(&plan, SramDirection::Put, 0, 0, exact_configured, false)
                .is_err()
        );
        assert!(
            preflight_sram_transfer(&plan, SramDirection::Put, 0, 0, exact_configured - 1, false)
                .is_ok()
        );
    }

    #[test]
    fn sync_config_and_clear_commands_match_edma_comp_id_plus_3() {
        let cfg = wire::SyncCmd::encode_config(ProgramLayout::sync_pool(), 41).unwrap();
        assert_eq!(cfg[0], wire::SYNC_CONFIG);
        assert_eq!(cfg[1], 41);
        assert_eq!(cfg[10], ID + 3);
        assert_eq!(cfg[63], 41);
        assert!(cfg[14..63].iter().all(|&w| w == 0));

        let clr = wire::SyncCmd {
            sync: ProgramLayout::sync_pool(),
            expected: SRAM_CLEAR_EXPECTED,
        }
        .encode_clear(42)
        .unwrap();
        assert_eq!(clr[0], wire::SYNC_CLEAR);
        assert_eq!(clr[1], 42);
        assert_eq!(clr[10], ID + 3);
        assert_eq!(&clr[14..21], &[0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(clr[63], 42);
        assert!(clr[21..63].iter().all(|&w| w == 0));
        assert_eq!(&SRAM_DONE_COUNTERS[..7], &SRAM_CLEAR_EXPECTED);
        assert_eq!(SRAM_DONE_COUNTERS[7], 0);
    }
}
