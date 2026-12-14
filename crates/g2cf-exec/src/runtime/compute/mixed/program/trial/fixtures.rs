// SPDX-License-Identifier: MIT OR Apache-2.0
//! Independent TPC-C fixture pins and results used by the direct SCAL tests.
use super::*;
use crate::runtime::{compute::bf16_silu, dag::compact::route_slice};
use g2cf_proto::crypto::sha256;

fn binding(tensor: Tensor) -> TypedBinding {
    TypedBinding { tensor, step: 0 }
}

/// Sweep every partial-store offset. Switch between a one-rank U32
/// publisher and the pinned, uneven-grid H6 SiLU in both directions, with
/// repeated cyclic dispatches and an independently recorded exhaustive hash.
pub fn qualify_tpc_fixtures(silu: &[u8], slice: &[u8], table: &[u8]) -> Result<()> {
    use crate::kernel::Kernel;
    bf16_silu::SPEC.authenticate(Kernel::binary(silu)?)?;
    route_slice::SPEC.authenticate_u32_slice(Kernel::binary(slice)?, route_slice::SLICE)?;
    tpc::Coefficients::verify(tpc::H6_VERSION, table)?;
    with_program_owner(SHARED_BYTES, true, |owner| {
        owner.install_h6(table)?;
        for offset in 0..32 {
            run(owner, silu, slice, offset)?;
        }
        println!(
            "PASS V5 TPC-C 32 partial stores, all 65536 BF16 SiLU inputs in both orders, exact digest and guards"
        );
        Ok(())
    })
}

fn run(owner: &mut ProgramOwner<'_>, silu: &[u8], slice: &[u8], offset: u32) -> Result<()> {
    let layout = owner.layout();
    let data = layout.data();
    let source = data.subspan(128, 256)?;
    let payload_off = 128 + 4 * offset;
    let target = layout.flag().subspan(u64::from(payload_off), 64)?;
    let (output, start) = route_slice::SLICE.descriptor(layout.flag(), target)?;
    if start != offset {
        return Err("unexpected partial-store descriptor base".into());
    }
    let mut kernels = vec![TpcKernelDef::Authenticated {
        spec: &route_slice::SPEC,
        text: slice.to_vec(),
        base: [0; 5],
        grid: [1; 5],
        box_size: [1; 5],
        partial_store: Some(route_slice::SLICE),
    }];
    let mut stages = vec![TpcStage {
        kernel: 0,
        bindings: vec![binding(Tensor::dense(source, &[64])?), binding(output)],
        scalars: vec![start, 3, 15],
        publishes_route: None,
    }];
    let mut ops = vec![StepStage::Tpc(0)];
    let mut inputs = vec![source];
    let mut outputs = Vec::new();
    // The last 24-rank box has six rows. Vary the final active rank
    // count and confirm the small-VLM setting is reset on a kernel switch.
    let lookup = matches!(offset, 0 | 1 | 30 | 31);
    const BYTES: usize = 65536 * 2;
    const X: usize = 4096 + 256;
    const Y: usize = X + BYTES + 512;
    if lookup {
        let x = data.subspan(X as u64, BYTES as u64)?;
        let y = data.subspan(Y as u64, BYTES as u64)?;
        kernels.push(TpcKernelDef::Authenticated {
            spec: &bf16_silu::SPEC,
            text: silu.to_vec(),
            base: [0; 5],
            grid: [1, 512, 1, 1, 1],
            box_size: [1, 22, 1, 1, 1],
            partial_store: None,
        });
        stages.push(TpcStage {
            kernel: 1,
            bindings: vec![
                binding(Tensor::dense(x, &[128, 512])?),
                binding(Tensor::dense(y, &[128, 512])?),
            ],
            scalars: vec![],
            publishes_route: None,
        });
        ops.insert((offset & 1) as usize, StepStage::Tpc(1));
        inputs.push(x);
        outputs.push(y);
    }
    let request = ProgramRequest {
        inputs: &inputs,
        outputs: &outputs,
        mme_stages: &[],
        tpc_kernels: &kernels,
        tpc_stages: &stages,
        step_ops: &ops,
        feedback: None,
        direct_feedback: Some(DirectFeedback {
            payload_off,
            payload_stride: 0,
            stop_off: 0,
        }),
        limit: 3,
        stream: true,
        refresh: if offset < 16 {
            Refresh::Full
        } else {
            Refresh::Resident
        },
    };
    let prog = layout.compile(request.clone())?;
    for (off, stride) in [(payload_off - 4, 0), (payload_off, 32)] {
        if layout
            .compile(ProgramRequest {
                direct_feedback: Some(DirectFeedback {
                    payload_off: off,
                    payload_stride: stride,
                    stop_off: 0,
                }),
                ..request.clone()
            })
            .is_ok()
        {
            return Err("partial store accepted an unwritten feedback word".into());
        }
    }
    let mut expected = vec![0xa5; prog.data().bytes() as usize];
    let mut flag = vec![0; PAGE as usize];
    let pos = payload_off as usize;
    for i in 0..64usize {
        let rows = if i == 3 {
            0
        } else {
            ((i as u32 % 4) + 1) << 16
        };
        let id = (i as u32 + offset) & 15;
        expected[128 + i * 4..132 + i * 4].copy_from_slice(&(rows | id).to_le_bytes());
        if i < 16 && rows != 0 {
            let v = rows | ((id + 3) & 15);
            flag[pos + i * 4..pos + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    if lookup {
        for (i, w) in expected[X..X + BYTES].chunks_exact_mut(2).enumerate() {
            w.copy_from_slice(&(i as u16).to_le_bytes());
        }
    }
    owner.put_data(prog.data(), &expected)?;
    let r = owner.run_streaming(&prog, ProgramOptions::default(), |_, _| {
        StreamAction::Continue
    })?;
    let first = u32::from_le_bytes(flag[pos..pos + 4].try_into()?);
    if r.tokens != [first; 3] || r.trace.tpc_ops != 3 * ops.len() as u32 {
        return Err(format!("bad partial-store token or dispatch count at offset {offset}").into());
    }
    compare(&owner.read_feedback()?, &flag)?;
    let actual = owner.get_data(prog.data())?;
    if lookup {
        let bytes = &actual[Y..Y + BYTES];
        if sha256(bytes) != bf16_silu::REFERENCE {
            return Err(format!("SiLU exhaustive digest differs at offset {offset}").into());
        }
        expected[Y..Y + BYTES].copy_from_slice(bytes);
    }
    compare(&actual, &expected)
}
