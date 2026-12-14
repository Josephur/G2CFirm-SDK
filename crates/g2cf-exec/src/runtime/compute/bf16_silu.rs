// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exhaustive BF16 lookup qualification.
use super::*;
use crate::{
    kernel::Kernel,
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagConfig, DagSession},
    tpc::{
        Authenticated, Cache, Coefficients, Element::Bf16, H6_VERSION, IndexSpace, KernelSpec,
        Operand, Tensor,
    },
};
use g2cf_proto::crypto::sha256;

const LANES: u32 = 128;
const ALL: u32 = 512;
const ROWS: u32 = 32;
const PAD: usize = 256;
const BYTES: usize = 2 * (ALL * LANES) as usize;
const SLOT: usize = BYTES + 2 * PAD;

// SHA-256 over all 65,536 little-endian output words in ascending input
// bit order. Independent standalone reference reported in issue #46.
pub(super) const REFERENCE: [u8; 32] = [
    0x8a, 0xf3, 0x3a, 0x8d, 0x00, 0x10, 0xf9, 0xa2, 0x81, 0x28, 0x00, 0x29, 0xf6, 0x4f, 0x0c, 0xce,
    0xe6, 0x17, 0x7b, 0x13, 0x9d, 0x60, 0x8a, 0x15, 0x19, 0x55, 0x21, 0x06, 0xd4, 0x08, 0xab, 0xcf,
];
pub(super) const SPEC: KernelSpec<'static> = KernelSpec {
    text_sha384: [
        0x3c, 0x7b, 0x58, 0x6c, 0xe1, 0x1e, 0x47, 0x30, 0xa5, 0x43, 0x1e, 0x48, 0x25, 0xb7, 0x0c,
        0x71, 0xa7, 0x18, 0x7e, 0x5a, 0xb7, 0x7b, 0x37, 0x60, 0x1d, 0xd8, 0x83, 0x55, 0xfe, 0xf7,
        0x14, 0xdf, 0x0d, 0x6b, 0x5a, 0x7c, 0x90, 0x12, 0xa4, 0x87, 0x65, 0xee, 0xfe, 0x46, 0xaa,
        0x09, 0x00, 0xd8,
    ],
    operands: &[Operand::Input(Bf16), Operand::Output(Bf16)],
    scalar_words: 0,
    validate: |tensors, _, space| {
        let rows = space.grid[1];
        if !matches!(rows, ALL | ROWS) || *space != grid(rows) {
            return Err(packets::PacketError::Job);
        }
        for t in tensors {
            if *t != Tensor::dense(t.buffer, &[LANES, rows])? {
                return Err(packets::PacketError::Job);
            }
        }
        Ok(())
    },
};

fn grid(rows: u32) -> IndexSpace {
    IndexSpace {
        base: [0; 5],
        grid: [1, rows, 1, 1, 1],
        box_size: [1, rows.div_ceil(24), 1, 1, 1],
        first_tpc: 0,
    }
}

fn view(slot: Span, rows: u32) -> Result<Tensor> {
    Ok(Tensor::dense(
        slot.subspan(PAD as u64, u64::from(rows * LANES) * 2)?,
        &[LANES, rows],
    )?)
}

fn guarded(words: impl Iterator<Item = u16>) -> Vec<u8> {
    let mut bytes = vec![POISON; PAD];
    bytes.extend(words.flat_map(u16::to_le_bytes));
    bytes.extend([POISON; PAD]);
    bytes
}

fn check_digest(output: &[u8], reverse: bool) -> Result<Vec<u8>> {
    if output.len() != SLOT
        || output[..PAD]
            .iter()
            .chain(&output[PAD + BYTES..])
            .any(|&v| v != POISON)
    {
        return Err("BF16 output guard mismatch".into());
    }
    let mut bytes = output[PAD..PAD + BYTES].to_vec();
    if reverse {
        bytes.reverse();
        for word in bytes.chunks_exact_mut(2) {
            word.swap(0, 1);
        }
    }
    let digest = sha256(&bytes);
    if digest != REFERENCE {
        return Err(format!("BF16 output SHA-256 mismatch {digest:02x?}").into());
    }
    Ok(bytes)
}

fn standalone(kernel: &Authenticated<'_>, h6: &Coefficients<'_>) -> Result<Vec<u8>> {
    let mut ctx = TpcContext::open()?;
    let whole = ctx.data().subspan(0, 2 * SLOT as u64)?;
    let tensors = [
        view(whole, ALL)?,
        view(whole.subspan(SLOT as u64, SLOT as u64)?, ALL)?,
    ];
    let before = ctx.completions();
    if ctx.prepare(kernel, &tensors, &[], grid(ALL)).is_ok() || ctx.completions() != before {
        return Err("fresh TPC context admitted uninstalled H6".into());
    }
    ctx.install(h6)?;
    let mut job = ctx.prepare(kernel, &tensors, &[], grid(ALL))?;
    let mut reference = Vec::new();
    for reverse in [false, true] {
        let mut bytes = guarded((0..=u16::MAX).map(|x| if reverse { !x } else { x }));
        bytes.resize(2 * SLOT, POISON);
        job.upload(whole, &bytes)?;
        job.run()?;
        let actual = job.download(whole)?;
        if actual[..SLOT] != bytes[..SLOT] {
            return Err("BF16 input or guard changed".into());
        }
        reference = check_digest(&actual[SLOT..], reverse)?;
    }
    ctx.close()?;
    println!(
        "PASS BF16 standalone prefetch + resident, 65536 encodings each, fresh rejection, guards and SHA-256"
    );
    Ok(reference)
}

fn mixed(kernel: &Authenticated<'_>, h6: &Coefficients<'_>, reference: &[u8]) -> Result<()> {
    let mut session = DagSession::open(DagConfig::default())?;
    let staged = session.stage_kernel(kernel)?;
    // Identity GEMM uses only normal, finite operands. Preserve every
    // encoding (including NaN payloads) on a separate TPC path in the DAG.
    let len = u64::from(ROWS * LANES) * 2;
    let a = session.alloc_hbm(len)?;
    let b = session.alloc_hbm(u64::from(LANES * LANES) * 2)?;
    let mid = session.alloc_sram(len + 2 * PAD as u64)?;
    let out = session.alloc_hbm(mid.bytes())?;
    let full_in = session.alloc_hbm(SLOT as u64)?;
    let full_out = session.alloc_hbm(SLOT as u64)?;
    let activation = view(mid.span(), ROWS)?;
    let bind = |binder: &DagBinder<'_>| -> Result<Vec<Node>> {
        let first = binder.tpc_launch(
            staged,
            kernel,
            &[activation, view(out.span(), ROWS)?],
            &[],
            grid(ROWS),
            Cache::Prefetch,
        )?;
        let second = binder.tpc_launch(
            staged,
            kernel,
            &[view(full_in.span(), ALL)?, view(full_out.span(), ALL)?],
            &[],
            grid(ALL),
            Cache::Resident,
        )?;
        if !first.small_vlm() || !second.small_vlm() {
            return Err("missing small VLM".into());
        }
        Ok(vec![
            Node {
                op: Operation::Gemm(Gemm::contiguous(
                    ROWS,
                    LANES,
                    LANES,
                    Input::Bf16,
                    a.address(),
                    b.address(),
                    activation.buffer.address(),
                )?),
                after: vec![],
            },
            Node {
                op: Operation::Tpc(first),
                after: vec![0],
            },
            Node {
                op: Operation::Tpc(second),
                after: vec![1],
            },
        ])
    };
    let before = session.completions();
    if session.prepare(bind).is_ok() || session.completions() != before {
        return Err("fresh DAG session admitted uninstalled H6".into());
    }
    session.install_h6(h6)?;
    let program = session.prepare(bind)?;
    let identity: Vec<u8> = (0..LANES * LANES)
        .flat_map(|i| if i % (LANES + 1) == 0 { 0x3f80u16 } else { 0 }.to_le_bytes())
        .collect();
    let all = guarded(0..=u16::MAX);
    session.upload(b, &identity)?;
    session.upload(full_in, &all)?;
    for sign in [0u16, 0x8000] {
        let x = (0..(ROWS * LANES) as u16).map(|i| (0x3800 + i) ^ sign);
        let expected_mid = guarded(x.clone());
        let expected_out = guarded(x.map(|v| {
            let offset = usize::from(v) * 2;
            u16::from_le_bytes([reference[offset], reference[offset + 1]])
        }));
        let input = &expected_mid[PAD..PAD + len as usize];
        session.upload(a, input)?;
        for buf in [mid, out, full_out] {
            session.upload(buf, &vec![POISON; buf.bytes() as usize])?;
        }
        let before = session.completions();
        let report = session.run(&program)?;
        if report.mme_passthrough != 1
            || session.completions()
                != [
                    before[0] + u64::from(program.increments()),
                    before[1],
                    before[2],
                ]
            || session.download(a)? != input
            || session.download(b)? != identity
            || session.download(full_in)? != all
            || session.download(mid)? != expected_mid
            || session.download(out)? != expected_out
        {
            return Err("mixed BF16 graph credits, inputs, SRAM, output or guards changed".into());
        }
        check_digest(&session.download(full_out)?, false)?;
    }
    session.verify_program(&program)?;
    session.release(program)?;
    session.close()?;
    println!(
        "PASS BF16 mixed MME -> SRAM -> TPC + exhaustive resident TPC twice, fresh rejection, guards and SHA-256"
    );
    Ok(())
}

/// Authenticate the reviewed fixture and authorized H6 before opening any device.
pub fn bf16_silu_test(text: &Path, table: &Path, live: bool) -> Result<()> {
    let bytes = fs::read(text)?;
    let raw = fs::read(table)?;
    let kernel = SPEC.authenticate(Kernel::binary(&bytes)?)?;
    let h6 = Coefficients::verify(H6_VERSION, &raw)?;
    if !kernel.needs_h6() || !kernel.small_vlm() {
        return Err("expected BF16 H6 and small VLM".into());
    }
    if live {
        let reference = standalone(&kernel, &h6)?;
        mixed(&kernel, &h6, &reference)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixture_requires_matching_dense_vectors_and_bounded_distribution() {
        let pool = Arena::hbm(0x1001_6000_0000_0000, 2 * SLOT as u64)
            .unwrap()
            .backing();
        for rows in [ROWS, ALL] {
            let views = [
                view(pool, rows).unwrap(),
                view(pool.subspan(SLOT as u64, SLOT as u64).unwrap(), rows).unwrap(),
            ];
            let mut space = grid(rows);
            (SPEC.validate)(&views, &[], &space).unwrap();
            assert!((SPEC.validate)(&views, &[], &grid(rows - 1)).is_err());
            space.box_size[1] = 1;
            assert!((SPEC.validate)(&views, &[], &space).is_err());
            let mut wrong = views;
            wrong[1].stride[1] += 1;
            assert!((SPEC.validate)(&wrong, &[], &grid(rows)).is_err());
        }
    }
}
