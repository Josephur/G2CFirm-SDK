# Direct TPC copy fixture

Use the [native Rust generator](../src/tpc/native.rs) to make a
checked copy image without a compiler installation, headers or another
checkout. The one-row loop supports both the dynamic copy fixture and
the fixed overlap benchmark. The latter also accepts 2, 4 and 8.

```sh
cargo build --locked --release -p g2cf-exec --bin g2cf-tpc
target/release/g2cf-tpc emit copy 1 target/copy-1.bin
target/release/g2cf-tpc check copy 1 target/copy-1.bin
```

## Programmable compiler

Write a short text program of vector operations and compile it into packed
Gaudi 2 instructions with Cargo alone. It needs no accelerator or vendor
toolchain. [This example](examples/squared-distance.tpc) repeats the squared
distance between two FP32 rows in every lane and also stores each component.

```text
input x f32
input y f32
delta = sub x y
squares = mul delta delta
distance = sum squares
output distance
output squares
```

```sh
cargo build --locked -p g2cf-exec --bin g2cf-tpc
src=crates/g2cf-exec/tpc/examples/squared-distance.tpc
target/debug/g2cf-tpc compile "$src" 4 target/distance.bin
target/debug/g2cf-tpc verify "$src" 4 target/distance.bin
```

Both commands print the tensor contract, schedule statistics and SHA-384.
The number is the unroll width (1, 2, 4 or 8). `compile` creates a new file.
`verify` recompiles the source and requires every byte to match. A digest
identifies an image but does not authorize a launch. In Rust use
`g2cf_exec::tpc::native::compiler::Program` with `parse`, `compile` and
`verify`.

Each line holds one statement and a hash starts a comment. Define inputs
first, then expressions, then outputs. Each name has one definition, before
its first use.

| Statement | Result |
|---|---|
| `input x T` | Read one full vector per row from the next input tensor |
| `v = const T literal` | A finite decimal value or unsigned word in every lane. BF16 rounds from FP32 to nearest even |
| `v = add x y` | FP32, BF16 or wrapping U32 addition |
| `v = mul x y` | FP32 or BF16 multiplication |
| `v = sub x y` | FP32 subtraction |
| `v = fma x y z` | FP32 x times y plus z with one rounding |
| `v = neg x` | Flip each BF16 sign bit |
| `v = and x y`, `or`, `xor` | U32 bitwise operations |
| `v = bitcast T x` | The same 256 bytes with another lane type |
| `v = sum x` | FP32 sum of one FP32 or BF16 row in all 64 lanes |
| `output v` | Store to the next output tensor |

Types are `f32`, `bf16` and `u32`. Tensor slots follow the order of the
declarations, inputs first. Use up to 15 inputs and 16 tensors in total, with
outputs disjoint from each other and from the inputs. Every row is 256 bytes
per tensor. Each partition needs a whole multiple of the unroll width in
rows. A program that runs out of registers or exceeds 32 KiB is refused.
Sums can differ from a serial sum.

`g2cf-direct --compiler-check` rebuilds the six [example programs](examples)
at all four widths and compares them with 24 pinned SHA-384 digests, without
a device. Those 24 images also matched the Rust references on one HL-225 for
the tested inputs. Other programs are untested on a device.

## Historical compiler control

For comparison the overlap benchmark retains its original 1,120-byte
control. The optional script accepts a caller-supplied copy source at
SHA-256 `24b639bbd353767d19ca7606c8bd67319dba42004b31519d8b2f328f33132e40`
from revision `db5bf3b05a7d4de00d29a887fdc163f7ec552446`. It needs the
Gaudi 2 compiler, GNU objcopy and sha256sum. Run from the repository root.

```sh
mkdir -p target
crates/g2cf-exec/tpc/build-copy.sh "$COPY_SOURCE" target/g2cf-copy.bin
```

The script checks the source and compiled text hashes. The runtime also
checks the 1,120-byte text against a SHA-384 pin. Copy the entire zero-padded
64 KiB image to its own aligned allocation in shared HBM. The instruction
prefetch touches that full range. Keep this allocation immutable and both
12 MiB tensors disjoint throughout the benchmark.

## Derivation and checks

The offline reference came from one copy node on SynapseAI
1.24.2 with two persistent BF16 tensors of shape `[128, 49152]` and
`DEFAULT_PIPELINE_DEPTH=1`. The default pipeline depth in the first probe
produced three activations. With depth one, one 88-byte work distribution
context describes 24 equal boxes. Each TPC processes 2,048 rows, with one
128-lane vector per row. The grid covers each row exactly once under the
[TPC programming model](https://docs.habana.ai/en/latest/TPC/TPC_User_Guide/TPC_Programming_Model.html).

The reference static ECB selected four QMAN bodies in the following order.
Lengths and offsets are in bytes within the indicated section.

| Section | Offset | Length | Purpose |
| --- | ---: | ---: | --- |
| Patching | 0 | 128 | Topology setup and 64 KiB instruction prefetch |
| Patching | 128 | 32 | Kernel, source, destination address table |
| Execution | 0 | 16 | Self-signal and consume CP4 fence 2 |
| Execution | 16 | 240 | Tensor and kernel descriptor, ending in SWTC |

The low and high halves of the kernel address replace dwords 26 and 28
of the setup. The three 64-bit addresses replace dword pairs starting at
2, 4 and 6 of the table. The tests in [tpc.rs](../src/tpc.rs) compare
independent SHA-384 fingerprints after those five relocations. The original
execution section's SHA-256 was
`af489e562f01cdca69df164b865d2e0a2634b479b7caf3b6d705253fa5565c11`.
The context's SHA-256 was
`e7a295a98da06da91fc92de4884241e575cdd019a4afc66409bd8103f83affa4`.

Direct execution concatenates all four bodies into one 416-byte broadcast
program for warm-up. After that launch completes, the 272-byte steady-state
program keeps the address table and execution descriptor. Both use the same
dynamic ECB and firmware-managed SO set. The firmware fills each engine's
thread ID range and completion address. Test each path against fresh output
sentinels before timing. The offline fingerprints cover the QMAN payload and
work distribution context. Hardware completion and overlap need separate
measurements.

## Gaudi Grimoire field sources

- [Gaudi 2 ARC engine header](https://github.com/HabanaAI/HCL/blob/11f9114b88038174d8b2c9ac09e2295b75455078/dependencies/qman_fw/engines-arc/include/gaudi2_arc_eng_packets.h#L877-L977)
  defines `index_space_tensor_t`, `tpc_wd_ctxt_t` and the ECB packet layouts.
- Gaudi 2 `specs/gaudi2/gaudi2_packets.h` defines `packet_wreg32`,
  `packet_wreg_bulk`, `packet_wreg64_short` and `packet_fence`.
- The Gaudi 2 `asic_reg/dcore0_tpc0_cfg_qm*_regs.h` and matching masks define
  the queued tensor registers at `0xb5dc` and `0xb62c`, sync message at
  `0xbadc`, kernel address at `0xbae4` and configuration at `0xbb14`.
  `dcore0_tpc0_cfg_regs.h` and `dcore0_tpc0_cfg_masks.h` cover the prefetch
  controls. `dcore0_tpc0_qm_regs.h` and
  `dcore0_tpc0_qm_qman_wr64_base_addr0_regs.h` cover CP4 fence 2 and WR64.
