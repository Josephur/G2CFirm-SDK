// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked offline V5 multi-operation program compiler.
//!
//! Lowers caller-supplied MME stages (stock single-tile GEMMs and Compact
//! Mode 3 multi-WD trains), Mode 5 multi-kernel/H6/partial-grid TPC stages,
//! and gated eDMA feedback into validated immutable region-5 pages, infers
//! exact cross-engine dependencies and Compact route publication fences, and
//! rejects cycles, uninitialized reads, conflicting writes, or H6/route errors.
use super::*;
use crate::kernel::Kernel;
use crate::tpc::IndexSpace;
use g2cf_mme_desc::CMD_COMMIT;
use g2cf_proto::mme_indirect::{
    COMPACT_RUN_BYTES, COMPACT_SLOT_BYTES, CTRL_FLAG_COMPACT_BUCKETS,
    CTRL_FLAG_RESET_ON_DISPATCH_ECB, CTRL_FLAG_ROUTER_SYNC_SOB, G2CF_HBM_WINDOW_MASK,
    G2cfMmeCompactRun, MODE_BUCKET_V2, validate_compact_runs_with_caps, validate_ctrl_config,
};

use crate::packets::{
    dag::{Access, Operation, accesses, share_hbm2_window},
    train::Train,
};
use g2cf_proto::tpc_indirect::{
    Access as TpcAccess, KERNEL_NEEDS_H6, KERNEL_PARTIAL_STORE, KERNEL_SMALL_VLM, ProgramDispatch,
    ProgramKernel, ProgramList, TypedTensor,
};

// Share the DAG footprint calculation, including pitched and transposed
// matrices, rather than trusting a descriptor's entire backing allocation.
fn conflicts(a: &Access, b: &Access) -> bool {
    (a.write || b.write) && a.span.overlaps(b.span)
}

fn covers(producer: &Access, reader: &Access) -> bool {
    producer.kind == reader.kind
        && ((producer.dense && reader.dense && producer.span.contains(reader.span))
            || (producer.span == reader.span && producer.axes == reader.axes))
}

fn record_stage<'a>(
    req: &ProgramRequest<'_>,
    stage: &'a [Access],
    written: &mut Vec<&'a Access>,
    direct_flag: Option<Span>,
    pending_route: Option<Span>,
) -> Result<()> {
    // Stage inputs must have been initialized by *earlier* stages.
    for a in stage {
        if a.write {
            if !req.outputs.iter().any(|s| s.contains(a.span))
                && !direct_flag.is_some_and(|s| s.contains(a.span))
            {
                return Err("program writes outside the declared outputs".into());
            }
            if pending_route.is_some_and(|r| r.overlaps(a.span)) {
                return Err("cannot overwrite an outstanding route publication".into());
            }
            if written
                .iter()
                .any(|w| w.span.overlaps(a.span) && (w.span != a.span || !covers(w, a)))
            {
                return Err("incompatible rewrites of a V5 output".into());
            }
        } else if !req.inputs.iter().any(|s| s.contains(a.span))
            && !written.iter().any(|w| covers(w, a))
        {
            return Err("uninitialized or incompatible V5 input".into());
        }
    }
    written.extend(stage.iter().filter(|a| a.write));
    Ok(())
}

// Both stock store widths use the same paired WD and four completions.
// Validate the tile count before selecting tile zero for either engine.
fn encode_single_gemm_page(
    slot_span: Span,
    tiles: u32,
    descriptor: impl Fn(u32) -> std::result::Result<g2cf_mme_desc::Descriptor, g2cf_mme_desc::Error>,
) -> Result<(wire::MmeDesc, Vec<u8>)> {
    if tiles != 1 {
        return Err("V5 stock MME needs one tile per stage".into());
    }
    let page_span = slot_span.subspan(0, PAGE)?;
    let mut program = Vec::new();
    for engine in 0..2 {
        program.extend(packets::mme_program(descriptor(engine)?.words())?);
    }
    let (_, image) = pack(
        page_span,
        Group::Mme,
        4,
        &program,
        &packets::mme_context(CMD_COMMIT),
        &packets::mme_ecb(736, true)?,
    )?;
    Ok((
        wire::MmeDesc::single_page(page_span.address() as u32),
        image,
    ))
}

/// Encode a 1-WD or multi-WD MME descriptor image at a 4 KiB-aligned region-5
/// span, ensuring `prog_lo`, `ctx_lo`, and `dyn_lo` are all 256-byte aligned
/// as required by V5 `valid_program_page`.
fn encode_mme_stage(stage: &MmeStage, slot_span: Span) -> Result<(wire::MmeDesc, Vec<u8>)> {
    let base = slot_span.address() as u32;
    match stage {
        MmeStage::Stock(g) => encode_single_gemm_page(slot_span, g.tile_count(), |engine| {
            g.descriptor(0, engine, 0)
        }),
        // One descriptor can hold a panel wider than the stock list policies
        // accept. None has run in this program format.
        MmeStage::Fp32(g) if g.is_panel() => {
            Err("V5 programs do not support FP32 panel products".into())
        }
        MmeStage::Fp32(g) => encode_single_gemm_page(slot_span, g.tile_count(), |engine| {
            g.descriptor(0, engine, 0)
        }),
        MmeStage::Compact { train, .. } => {
            if train.product().is_some() {
                return Err("V5 programs do not support FP32 product tile trains yet".into());
            }
            let plans = train.plans();
            if plans.len() == 1 {
                let g = plans[0];
                return encode_single_gemm_page(slot_span, g.tile_count(), |engine| {
                    g.descriptor(0, engine, 0)
                });
            }
            let slots = plans.len();
            // Use the same checked static programs and ECB lists as the DAG.
            // V5 base-address registers also require the context to start on
            // a separate 256-byte boundary. ECB offsets are recipe relative.
            let train = Train::new(slot_span, plans, None)?;
            let (job, dynamic_chunks, static_chunks) = train.dispatch();
            let old_ctx =
                usize::try_from(job.context.ok_or("missing MME context")? - slot_span.address())?;
            let mut image = train.image[..old_ctx].to_vec();
            image.resize(old_ctx.next_multiple_of(256), 0);
            let ctx_lo = base + image.len() as u32;
            image.extend_from_slice(&train.image[old_ctx..old_ctx + 36]);
            image.resize(image.len().next_multiple_of(256), 0);
            let dyn_lo = base + image.len() as u32;
            image.extend_from_slice(&train.image[(job.ecb - base) as usize..]);
            let padded = image.len().next_multiple_of(PAGE as usize);
            image.resize(padded, 0);
            if u64::try_from(image.len())? > slot_span.bytes() {
                return Err("MME Compact train exceeds reserved MME pool".into());
            }
            let ecb_flags = (if static_chunks == 1 { 0x4000 } else { 0 })
                | (if dynamic_chunks == 1 { 0x8000 } else { 0 });
            let desc = wire::MmeDesc {
                prog_lo: base,
                ctx_lo,
                dyn_lo,
                ecb_offsets: (static_chunks << 16) | dynamic_chunks,
                ecb_flags,
                so_set_id: 0,
                wd_count: slots as u32,
            };
            Ok((desc, image))
        }
    }
}

fn axis_boxes(grid: u32, box_size: u32) -> Result<u32> {
    if box_size == 0 || box_size > grid || grid > i32::MAX as u32 {
        return Err("invalid TPC 5D box size".into());
    }
    Ok(grid.div_ceil(box_size))
}

fn total_boxes(grid: [u32; 5], box_size: [u32; 5]) -> Result<u32> {
    let mut total = 1u32;
    for d in 0..5 {
        total = total
            .checked_mul(axis_boxes(grid[d], box_size[d])?)
            .filter(|&t| t <= 24)
            .ok_or("TPC kernel active boxes exceed 24")?;
    }
    Ok(total)
}

fn check_feedback(f: Feedback) -> Result<()> {
    let len = u32::try_from(f.first.bytes())?;
    let ok = |x: u32| x.is_multiple_of(4) && x < len;
    if len > PAGE as u32
        || !len.is_multiple_of(128)
        || !ok(f.payload)
        || f.stop.is_some_and(|s| !ok(s) || s == f.payload)
        || (f.stop.is_none() && len == PAGE as u32)
    {
        return Err("invalid V5 eDMA feedback packet".into());
    }
    Ok(())
}

impl ProgramLayout {
    /// Lower, type-check, and dependency-check a V5 multi-op autonomous program.
    /// Completely offline — requires zero hardware access.
    pub fn compile(self, req: ProgramRequest<'_>) -> Result<CompiledProgram> {
        let max_lim = if req.stream {
            wire::PROG_MAX_STREAM_LIMIT
        } else {
            abi::SLOTS
        };
        if !(1..=max_lim).contains(&req.limit)
            || req.step_ops.is_empty()
            || req.step_ops.len() > wire::V5_MAX_OPS
            || req.mme_stages.len() > wire::V5_MAX_MME_DESCS
            || req.tpc_kernels.len() > MAX_TPC_KERNELS
            || req.tpc_stages.len() > wire::V5_MAX_OPS
        {
            return Err("invalid V5 program dimensions".into());
        }
        let owned: Vec<Span> = req.inputs.iter().chain(req.outputs).copied().collect();
        let mut buffers = vec![self.data];
        buffers.extend(self.sram);
        if !Span::disjoint(&owned)
            || owned
                .iter()
                .any(|&s| !buffers.iter().any(|b| b.contains(s)))
        {
            return Err("V5 operands overlap or escape the permitted data allocations".into());
        }

        let edma_count = req
            .step_ops
            .iter()
            .filter(|&&op| op == StepStage::Edma)
            .count();
        let has_edma = edma_count > 0;
        if (has_edma && req.direct_feedback.is_some()) || (!has_edma && req.feedback.is_some()) {
            return Err("contradictory V5 feedback sources".into());
        }
        let (feedback, direct_feedback) = if has_edma {
            let f = req.feedback.ok_or("StepStage::Edma requires feedback")?;
            check_feedback(f)?;
            if !self.data.contains(f.first) {
                return Err("feedback source escapes layout data".into());
            }
            if req.limit * edma_count as u32 > g2cf_proto::edma::STREAM_MAX_REPEAT {
                return Err("gated V5 eDMA permits at most 1024 transfers per epoch".into());
            }
            (
                Some(f),
                DirectFeedback {
                    payload_off: f.payload,
                    payload_stride: 0,
                    stop_off: f.stop.unwrap_or(PAGE as u32 - 4),
                },
            )
        } else {
            let df = req.direct_feedback.unwrap_or(DirectFeedback {
                payload_off: 128,
                payload_stride: 0,
                stop_off: 0,
            });
            (None, df)
        };

        // 1. Lower MME stages into 4 KiB-aligned slices of `self.mme_pages`.
        let mut mme_descs = Vec::with_capacity(req.mme_stages.len());
        let mut mme_images = Vec::with_capacity(req.mme_stages.len());
        let mut mme_accesses = Vec::with_capacity(req.mme_stages.len());
        let mut mme_cursor = 0u64;
        for stage in req.mme_stages {
            let avail = self
                .mme_pages
                .subspan(mme_cursor, self.mme_pages.bytes() - mme_cursor)?;
            let (desc, img) = encode_mme_stage(stage, avail)?;
            let used = self.mme_pages.subspan(mme_cursor, img.len() as u64)?;
            mme_cursor += img.len() as u64;
            let acc = match stage {
                MmeStage::Stock(g) => accesses(&Operation::Gemm(*g), &buffers)?,
                MmeStage::Fp32(g) => accesses(&Operation::Fp32(*g), &buffers)?,
                MmeStage::Compact { train, .. } => {
                    // Only the B bank can leave HBM in this Compact profile.
                    if [train.a(), train.c(), train.routes()]
                        .iter()
                        .any(|&s| !self.data.contains(s))
                    {
                        return Err("Compact A, C and route storage must stay in V5 HBM".into());
                    }
                    accesses(&Operation::CompactMme(train.clone()), &buffers)?
                }
            };
            mme_descs.push(desc);
            mme_images.push((used, img));
            mme_accesses.push(acc);
        }

        // 2. Authenticate and lower TPC Mode 5 kernels + views + dispatches.
        let mut tpc_code = Vec::new();
        let mut proto_kernels = Vec::new();
        let mut proto_views = Vec::new();
        let mut proto_dispatches = Vec::new();
        let mut proto_scalars = Vec::new();
        let mut tpc_accesses: Vec<Vec<Access>> = Vec::with_capacity(req.tpc_stages.len());
        let mut needs_h6 = false;
        let mut tpc_last_boxes = 24u32;

        // Hold the authenticated bytes until all launch contracts are bound.
        let texts: Vec<_> = req
            .tpc_kernels
            .iter()
            .map(|def| match def {
                TpcKernelDef::Native { plan, .. } => plan.emit(),
                TpcKernelDef::Bf16 { image, .. } => image.emit(),
                TpcKernelDef::Rows { image, .. } => match image {
                    NativeRows::Quant(p)
                    | NativeRows::PackedWords(p)
                    | NativeRows::ScalarDot(p) => p.emit(),
                    NativeRows::ScaledSilu(p) => p.emit(),
                },
                TpcKernelDef::Authenticated { text, .. } => Ok(text.clone()),
            })
            .collect::<std::result::Result<_, _>>()?;
        struct AuthKernel<'a> {
            verified: tpc::Authenticated<'a>,
            space: IndexSpace,
            flags: u8,
            total_boxes: u32,
        }
        let mut auth_kernels = Vec::with_capacity(req.tpc_kernels.len());
        for (i, (def, text)) in req.tpc_kernels.iter().zip(&texts).enumerate() {
            let kernel = Kernel::binary(text)?;
            let (verified, base, grid, box_size, slice) = match def {
                TpcKernelDef::Native {
                    plan,
                    active_ranks,
                    rows_per_rank,
                } => {
                    let rows = active_ranks
                        .checked_mul(*rows_per_rank)
                        .ok_or("native TPC grid overflow")?;
                    (
                        plan.authenticate(kernel)?,
                        [0; 5],
                        [1, rows, 1, 1, 1],
                        [1, *rows_per_rank, 1, 1, 1],
                        false,
                    )
                }
                TpcKernelDef::Bf16 {
                    image,
                    grid,
                    box_size,
                } => (image.authenticate(kernel)?, [0; 5], *grid, *box_size, false),
                TpcKernelDef::Rows {
                    image,
                    rows,
                    box_rows,
                } => {
                    let auth = match image {
                        NativeRows::Quant(p) => p.authenticate(kernel)?,
                        NativeRows::PackedWords(p) => p.authenticate_words(kernel)?,
                        NativeRows::ScalarDot(p) => p.authenticate_scalar(kernel)?,
                        NativeRows::ScaledSilu(p) => p.authenticate(kernel)?,
                    };
                    (
                        auth,
                        [0; 5],
                        [1, *rows, 1, 1, 1],
                        [1, *box_rows, 1, 1, 1],
                        false,
                    )
                }
                TpcKernelDef::Authenticated {
                    spec,
                    base,
                    grid,
                    box_size,
                    partial_store,
                    ..
                } => {
                    let auth = match partial_store {
                        Some(slice) => spec.authenticate_u32_slice(kernel, *slice)?,
                        None => spec.authenticate(kernel)?,
                    };
                    (auth, *base, *grid, *box_size, partial_store.is_some())
                }
            };
            let mut flags = 0;
            if verified.small_vlm() {
                flags |= KERNEL_SMALL_VLM;
            }
            if verified.needs_h6() {
                if self.h6.is_none() {
                    return Err("a lookup kernel requires an H6 allocation".into());
                }
                needs_h6 = true;
                flags |= KERNEL_NEEDS_H6;
            }
            if slice {
                flags |= KERNEL_PARTIAL_STORE;
            }
            tpc_code.push((self.code[i], verified.image()));
            auth_kernels.push(AuthKernel {
                verified,
                space: IndexSpace {
                    base,
                    grid,
                    box_size,
                    first_tpc: 0,
                },
                flags,
                total_boxes: total_boxes(grid, box_size)?,
            });
        }

        // Collect the ordered TPC stages referenced in `step_ops`.
        // In Mode 5 cyclic execution, each TPC op in a step consumes the next
        // dispatch entry in `tpc_program.dispatch[0..dispatch_count]`, wrapping
        // cleanly across steps via `TPC_PROG_FLAG_CYCLIC`!
        let tpc_op_indices: Vec<usize> = req
            .step_ops
            .iter()
            .filter_map(|&op| match op {
                StepStage::Tpc(idx) => Some(idx),
                _ => None,
            })
            .collect();

        // Code and the optional direct flag page are in shared HBM. The
        // footprint check below restricts tensors to owned data allocations.
        let mut bindings = vec![self.shared];
        bindings.extend(self.sram);
        if !has_edma {
            buffers.push(self.flag);
        }
        // Build per-stage accesses first for dependency analysis.
        for stage in req.tpc_stages {
            let k = auth_kernels
                .get(stage.kernel)
                .ok_or("TPC stage kernel index out of range")?;
            if stage.bindings.iter().any(|b| b.step != 0) {
                return Err("cyclic V5 tables require fixed TPC views".into());
            }
            let tensors: Vec<_> = stage.bindings.iter().map(|b| b.tensor).collect();
            let launch = k.verified.bind(
                &bindings,
                self.code[stage.kernel],
                &tensors,
                &stage.scalars,
                k.space,
                tpc::Cache::Prefetch,
            )?;
            let acc = accesses(&Operation::Tpc(launch), &buffers)?;
            if stage.publishes_route.is_some_and(|route_span| {
                !acc.iter().any(|a| {
                    a.write && a.kind == Element::U32 && a.dense && a.span.contains(route_span)
                })
            }) {
                return Err("route publication requires a dense U32 output".into());
            }
            tpc_accesses.push(acc);
        }

        // Each distinct (kernel, bindings) used by TPC ops in `step_ops` becomes
        // a Mode 5 `ProgramKernel` slot (since `ProgramKernel` owns its view slice).
        let mut stage_to_prog_kernel = vec![None::<usize>; req.tpc_stages.len()];
        for &stage_idx in &tpc_op_indices {
            let stage = req
                .tpc_stages
                .get(stage_idx)
                .ok_or("StepStage::Tpc index out of range")?;
            let k = &auth_kernels[stage.kernel];
            let pk_idx = if let Some(existing) = stage_to_prog_kernel[stage_idx] {
                existing
            } else {
                if proto_kernels.len() >= MAX_TPC_KERNELS {
                    return Err("exceeded 8 Mode 5 TPC kernel/view bindings".into());
                }
                let first_view = proto_views.len() as u8;
                for (slot, (b, op)) in stage
                    .bindings
                    .iter()
                    .zip(&tpc_accesses[stage_idx])
                    .enumerate()
                {
                    proto_views.push(TypedTensor {
                        base: b.tensor.buffer.address(),
                        slot: slot as u32,
                        element: op.kind,
                        size: b.tensor.size,
                        stride: b.tensor.stride,
                        step: b.step,
                        access: if op.write {
                            TpcAccess::Write
                        } else {
                            TpcAccess::Read
                        },
                    });
                }
                let idx = proto_kernels.len();
                proto_kernels.push(ProgramKernel {
                    code_base: self.code[stage.kernel].address(),
                    base: k.space.base,
                    grid: k.space.grid,
                    box_size: k.space.box_size,
                    first_view,
                    view_count: stage.bindings.len() as u8,
                    scalar_count: stage.scalars.len() as u8,
                    flags: k.flags,
                });
                stage_to_prog_kernel[stage_idx] = Some(idx);
                idx
            };
            let scalar_off = if stage.scalars.is_empty() {
                0u16
            } else {
                let off = u16::try_from(proto_scalars.len())?;
                proto_scalars.extend_from_slice(&stage.scalars);
                off
            };
            proto_dispatches.push(ProgramDispatch {
                kernel_idx: pk_idx as u8,
                flags: 0,
                step_index: 0,
                scalar_off,
            });
            tpc_last_boxes = k.total_boxes;
        }

        // 3. Checked dependency inference & Compact route publication fencing!
        let mut ops = Vec::with_capacity(req.step_ops.len());
        let mut written = Vec::new();
        let mut live_mme: Option<Vec<Access>> = None;
        let mut live_tpc: Option<(Vec<Access>, Option<Span>)> = None;
        let mut live_edma: Option<Vec<Span>> = None;
        let mut pending_route: Option<Span> = None;
        let mut mme_holds_route = false;
        let mut initial_data = req.inputs.to_vec();
        // Before either side may read a staged SRAM bank, initialize the
        // entire reservation. This includes pitches, clipped rows and guards.
        initial_data.extend(
            req.outputs
                .iter()
                .copied()
                .filter(|&s| self.sram.is_some_and(|b| b.contains(s))),
        );
        let mut any_compact = false;
        let mut any_fenced = false;
        let mut step_mme_stages: Vec<usize> = Vec::new();
        let mut edma_step_idx = 0usize;

        for &stage_ref in req.step_ops {
            let mut flags = 0u32;
            match stage_ref {
                StepStage::Mme(m_idx) => {
                    let stage = req
                        .mme_stages
                        .get(m_idx)
                        .ok_or("StepStage::Mme index out of range")?;
                    let acc = &mme_accesses[m_idx];
                    record_stage(&req, acc, &mut written, None, pending_route)?;
                    let fenced_route = match stage {
                        MmeStage::Compact { train, fenced } => {
                            // Inactive slots and clipped rows retain previous
                            // contents even when a later stage reads all of C.
                            initial_data.push(train.c());
                            any_compact = true;
                            if *fenced {
                                any_fenced = true;
                                Some(train.routes())
                            } else {
                                None
                            }
                        }
                        MmeStage::Stock(_) | MmeStage::Fp32(_) => None,
                    };

                    // Must wait for any previous live MME op (engine exclusivity).
                    if live_mme.is_some() {
                        flags |= wire::OP_FLAG_WAIT_MME;
                    }
                    // Check data hazards against live TPC.
                    if let Some((ref t_acc, _)) = live_tpc {
                        let non_route_hazard = acc.iter().any(|ma| {
                            if fenced_route.is_some_and(|rs| ma.span == rs && !ma.write) {
                                // Handled via overlapped hardware ROUTE_FENCE!
                                return false;
                            }
                            t_acc.iter().any(|ta| conflicts(ma, ta))
                        });
                        if non_route_hazard {
                            flags |= wire::OP_FLAG_WAIT_TPC;
                        }
                    }
                    // Check hazard against live eDMA source.
                    if let Some(esrc) = &live_edma {
                        if acc
                            .iter()
                            .any(|ma| ma.write && esrc.iter().any(|&s| ma.span.overlaps(s)))
                        {
                            flags |= wire::OP_FLAG_WAIT_EDMA;
                        }
                    }

                    // Apply waits before checking route fence & initialization.
                    if flags & wire::OP_FLAG_WAIT_MME != 0 && mme_holds_route {
                        mme_holds_route = false;
                    }
                    if flags & wire::OP_FLAG_WAIT_TPC != 0 {
                        live_tpc = None;
                    }
                    if flags & wire::OP_FLAG_WAIT_EDMA != 0 {
                        live_edma = None;
                    }

                    if let Some(rspan) = fenced_route {
                        let pub_span = pending_route.ok_or(
                            "Compact MME stage with fenced=true has no preceding TPC route publisher",
                        )?;
                        if !pub_span.contains(rspan) {
                            return Err(
                                "Compact MME route span does not match TPC route publisher".into(),
                            );
                        }
                        flags |= wire::OP_FLAG_ROUTE_FENCE;
                        pending_route = None;
                        mme_holds_route = true;
                    }

                    live_mme = Some(acc.clone());
                    step_mme_stages.push(m_idx);
                    ops.push(wire::StepOp::mme(m_idx as u32, flags));
                }
                StepStage::Tpc(t_idx) => {
                    let stage = req
                        .tpc_stages
                        .get(t_idx)
                        .ok_or("StepStage::Tpc index out of range")?;
                    let acc = &tpc_accesses[t_idx];
                    record_stage(
                        &req,
                        acc,
                        &mut written,
                        req.direct_feedback.map(|_| self.flag),
                        pending_route,
                    )?;

                    if live_tpc.is_some() {
                        flags |= wire::OP_FLAG_WAIT_TPC;
                    }
                    if let Some(ref m_acc) = live_mme {
                        if acc
                            .iter()
                            .any(|ta| m_acc.iter().any(|ma| conflicts(ta, ma)))
                            || (stage.publishes_route.is_some() && mme_holds_route)
                        {
                            flags |= wire::OP_FLAG_WAIT_MME;
                        }
                    }
                    if let Some(esrc) = &live_edma {
                        if acc
                            .iter()
                            .any(|ta| ta.write && esrc.iter().any(|&s| ta.span.overlaps(s)))
                        {
                            flags |= wire::OP_FLAG_WAIT_EDMA;
                        }
                    }

                    if flags & wire::OP_FLAG_WAIT_MME != 0 {
                        live_mme = None;
                        if mme_holds_route {
                            mme_holds_route = false;
                        }
                    }
                    if flags & wire::OP_FLAG_WAIT_EDMA != 0 {
                        live_edma = None;
                    }

                    if let Some(rspan) = stage.publishes_route {
                        if pending_route.is_some() || mme_holds_route {
                            return Err("overlapping TPC route publishers without intervening fenced MME drain".into());
                        }
                        flags |= wire::OP_FLAG_ROUTE_PUB;
                        pending_route = Some(rspan);
                    }

                    live_tpc = Some((acc.clone(), stage.publishes_route));
                    ops.push(wire::StepOp::tpc(self.tpc_trigger.address() as u32, flags));
                }
                StepStage::Edma => {
                    let f = feedback.ok_or("missing feedback for StepStage::Edma")?;
                    let start = f
                        .first
                        .address()
                        .checked_sub(self.data.address())
                        .ok_or("feedback base")?;
                    // Include every repeat in the same conservative wait mask.
                    let mut sources = Vec::new();
                    for step in 0..req.limit as usize {
                        let ordinal = step * edma_count + edma_step_idx;
                        let off = start
                            .checked_add(u64::from(f.advance) * ordinal as u64)
                            .ok_or("feedback advance")?;
                        let src = self.data.subspan(off, f.first.bytes())?;
                        if !req.inputs.iter().any(|s| s.contains(src))
                            && !written.iter().any(|w| w.dense && w.span.contains(src))
                        {
                            return Err("eDMA feedback reads uninitialized data or padding".into());
                        }
                        sources.push(src);
                        if f.advance == 0 {
                            break;
                        }
                    }
                    edma_step_idx += 1;
                    if live_edma.is_some() {
                        flags |= wire::OP_FLAG_WAIT_EDMA;
                    }
                    if let Some(ref m_acc) = live_mme {
                        if m_acc
                            .iter()
                            .any(|ma| ma.write && sources.iter().any(|&s| ma.span.overlaps(s)))
                        {
                            flags |= wire::OP_FLAG_WAIT_MME;
                        }
                    }
                    if let Some((ref t_acc, _)) = live_tpc {
                        if t_acc
                            .iter()
                            .any(|ta| ta.write && sources.iter().any(|&s| ta.span.overlaps(s)))
                        {
                            flags |= wire::OP_FLAG_WAIT_TPC;
                        }
                    }
                    if flags & wire::OP_FLAG_WAIT_MME != 0 {
                        live_mme = None;
                        if mme_holds_route {
                            mme_holds_route = false;
                        }
                    }
                    if flags & wire::OP_FLAG_WAIT_TPC != 0 {
                        live_tpc = None;
                    }
                    live_edma = Some(sources);
                    ops.push(wire::StepOp::edma(flags));
                }
            }
        }
        if pending_route.is_some() {
            return Err("TPC route publisher has no matching fenced Compact MME consumer".into());
        }

        // 4. Build Compact Mode 3 run table & G2cfMmeCtrlV1 if any Compact stage is present.
        let mut compact_table_bytes = Vec::new();
        let mut compact_wds_per_step = 0u32;
        let mut passthrough_wds_per_step = 0u32;
        let mut passthrough_slots = Vec::new();
        let compact_cfg = if any_compact {
            let mut runs = Vec::new();
            let mut wd_cursor = 0u32;
            let mut route_base = None;
            let mut bypass = Vec::new();
            for &m_idx in &step_mme_stages {
                match &req.mme_stages[m_idx] {
                    MmeStage::Compact { train, fenced } => {
                        if any_fenced && !*fenced {
                            return Err(
                                "when ROUTER_SYNC_SOB is active, every Compact MME stage must be fenced"
                                    .into(),
                            );
                        }
                        if !share_hbm2_window(self.compact_table, train.routes()) {
                            return Err(
                                "Compact run table and route buffer must share one 256 MiB HBM2 window"
                                    .into(),
                            );
                        }
                        let offset = u64::from(wd_cursor) * COMPACT_SLOT_BYTES as u64;
                        let base = train
                            .routes()
                            .address()
                            .checked_sub(offset)
                            .ok_or("underflow before Compact route array")?;
                        if route_base.replace(base).is_some_and(|old| old != base) {
                            return Err(
                                "Compact routes must follow the complete WD sequence".into()
                            );
                        }
                        for r in train.runs() {
                            let mut shifted = *r;
                            shifted.end += wd_cursor;
                            runs.push(shifted);
                        }
                        wd_cursor += train.slots();
                        compact_wds_per_step += train.slots();
                    }
                    MmeStage::Stock(_) | MmeStage::Fp32(_) => {
                        if any_fenced {
                            return Err(
                                "cannot mix unfenced stock MME with ROUTER_SYNC_SOB fenced Compact MME in one step"
                                    .into(),
                            );
                        }
                        bypass.push(wd_cursor);
                        wd_cursor += 1;
                        passthrough_wds_per_step += 1;
                        runs.push(G2cfMmeCompactRun::passthrough(wd_cursor));
                    }
                }
            }
            let offset = route_base
                .ok_or("missing Compact route span")?
                .checked_sub(self.data.address())
                .ok_or("missing leading stock route word")?;
            let rspan = self
                .data
                .subspan(offset, u64::from(wd_cursor) * COMPACT_SLOT_BYTES as u64)?;
            if !share_hbm2_window(self.compact_table, rspan)
                || runs.len() > self.compact_table.bytes() as usize / COMPACT_RUN_BYTES
            {
                return Err("Compact table or complete route array exceeds its reservation".into());
            }
            for cursor in bypass {
                let slot = rspan.subspan(
                    u64::from(cursor) * COMPACT_SLOT_BYTES as u64,
                    COMPACT_SLOT_BYTES as u64,
                )?;
                if !req.inputs.iter().any(|s| s.contains(slot)) {
                    return Err("a stock route word must be covered by a read-only input".into());
                }
                passthrough_slots.push(slot);
            }
            let caps = if self.sram.is_some() {
                mme::pair::SRAM_B_CAPS
            } else {
                g2cf_proto::mme_indirect::CAP_ALL
            };
            validate_compact_runs_with_caps(&runs, wd_cursor, caps)
                .map_err(|e| format!("invalid Compact runs: {e}"))?;
            compact_table_bytes = Vec::with_capacity(runs.len() * COMPACT_RUN_BYTES);
            for r in &runs {
                compact_table_bytes.extend_from_slice(&r.to_le_bytes());
            }
            let mut flags = CTRL_FLAG_COMPACT_BUCKETS;
            if step_mme_stages.len() == 1 {
                flags |= CTRL_FLAG_RESET_ON_DISPATCH_ECB;
            }
            let sync_sob_lbu_addr = if any_fenced {
                flags |= CTRL_FLAG_ROUTER_SYNC_SOB;
                ProgramLayout::route_sob_lbu()
            } else {
                0
            };
            let cfg = G2cfMmeCtrlV1 {
                mode: MODE_BUCKET_V2,
                flags,
                table_hbm_addr_lo: self.compact_table.address() as u32,
                table_hbm_addr_hi: (self.compact_table.address() >> 32) as u32,
                table_entries: runs.len() as u32,
                router_hbm_off: rspan.address() as u32 & G2CF_HBM_WINDOW_MASK,
                router_entries: wd_cursor,
                sync_sob_lbu_addr,
                ..Default::default()
            };
            validate_ctrl_config(&cfg).map_err(|e| format!("invalid Compact ctrl: {e}"))?;
            Some(cfg)
        } else {
            passthrough_wds_per_step = step_mme_stages.len() as u32;
            None
        };

        // 5. Encode Mode 5 TPC program page (or zeroed placeholder if zero TPC ops).
        let tpc_list_words = if !proto_dispatches.is_empty() {
            let list = ProgramList {
                cyclic: true,
                refresh: req.refresh,
                ecb: self.tpc_trigger.address() as u32,
                completion: Some(ID + 1),
                hbm: Window {
                    base: self.shared.address(),
                    bytes: self.shared.bytes().try_into()?,
                    alignment: 128,
                },
                sram: self.sram.map_or_else(Window::default, |s| Window {
                    base: s.address(),
                    bytes: s.bytes() as u32,
                    alignment: 128,
                }),
                h6_base: if needs_h6 {
                    self.h6.map(|s| s.address())
                } else {
                    None
                },
                kernels: &proto_kernels,
                views: &proto_views,
                dispatches: &proto_dispatches,
                scalars: &proto_scalars,
            };
            list.encode(1)
                .map_err(|e| format!("TPC Mode 5 encode: {e}"))?
        } else {
            [0u32; tpc_indirect::TYPED_WORDS]
        };

        // 6. Validate V5 ProgramCmd + ProgramPage end-to-end against `g2cf-proto`!
        let mut cmd_flags = 0u32;
        if req.stream {
            cmd_flags |= wire::PROG_FLAG_STREAM;
        }
        if !has_edma {
            cmd_flags |= wire::PROG_FLAG_NO_EDMA;
        }
        let cmd = wire::ProgramCmd {
            prog_page: self.prog_page.address() as u32,
            limit: req.limit,
            quota: req.limit,
            head: 0,
            flags: cmd_flags,
            ci_policy: wire::CiPolicy::Drain,
            eos: u32::MAX,
            stop_off: direct_feedback.stop_off,
            payload_off: direct_feedback.payload_off,
            payload_stride: direct_feedback.payload_stride,
            shared_base: self.shared.address(),
            shared_bytes: self.shared.bytes().try_into()?,
            sync: ProgramLayout::sync_pool(),
            edma_initial: 0,
            edma_delta: 1,
        };
        let flag = self.flag.address() as u32;
        cmd.encode(1, flag, 0).map_err(|e| format!("V5 cmd: {e}"))?;
        let counts = wire::ProgramPage {
            mme: &mme_descs,
            ops: &ops,
            tables: &[],
        }
        .validate(cmd, flag)
        .map_err(|e| format!("V5 program page: {e}"))?;

        // The wire validator above proved every sampled offset fits in
        // the page. Cover each actual word, including a strided last word.
        if let Some(df) = req.direct_feedback {
            for i in 0..req.limit {
                let offset =
                    u64::from(df.payload_off) + u64::from(i) * u64::from(df.payload_stride);
                let sample = self.flag.subspan(offset, 4)?;
                if !written.iter().any(|w| w.dense && w.span.contains(sample)) {
                    return Err("direct V5 feedback samples unwritten bytes or padding".into());
                }
            }
        }

        let data_end = owned
            .iter()
            .filter(|&&s| self.data.contains(s))
            .map(|s| s.address() + s.bytes() - self.data.address())
            .max()
            .unwrap_or(PAGE)
            .next_multiple_of(PAGE);
        let data_span = self.data.subspan(0, data_end)?;

        let program = CompiledProgram {
            resident: std::sync::Arc::new(Resident {
                mme_images,
                compact_table_bytes,
                tpc_code,
                tpc_list_words,
                uses_tpc: counts.tpc_per_step != 0,
            }),
            layout: self,
            limit: req.limit,
            stream: req.stream,
            has_edma,
            needs_h6,
            mme_descs,
            ops,
            counts,
            compact_cfg,
            passthrough_slots,
            initial_data,
            compact_wds_per_step,
            passthrough_wds_per_step,
            tpc_last_boxes,
            feedback,
            direct_feedback,
            data_span,
        };
        // Enforce the worker's exact address/stride/alignment contract at
        // compile time, before a live owner can be opened or tainted.
        program.edma_ring(1)?;
        Ok(program)
    }
}
