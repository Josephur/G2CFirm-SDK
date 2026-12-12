# Direct TPC copy fixture

The optional overlap benchmark requires a separately supplied BF16 copy
kernel. The build script pins both its source and the compiled text. Use
the Gaudi 2 SDK, GNU objcopy and sha256sum from the SDK workspace root.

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

The offline reference came from a single BF16 copy node on SynapseAI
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
