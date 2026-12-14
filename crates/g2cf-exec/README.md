# Direct SCAL on Gaudi 2

The offline modules construct checked memory plans, MME and TPC programs,
and scheduler buffers. The opt-in Linux x86-64 runtime uses libhl-thunk and libscal.
The baseline loads the stock Stage 5 images. It verifies the deployed library hashes,
the configuration patch and an exclusive lease before opening a context.
The fixed SDK contract and one-context design are deliberate. Never run
the tests in a process with another accelerator runtime or reuse a pool
while a submission is outstanding.

### Shutdown and disconnected clients

The SCAL logger can replace SIGINT, SIGTERM and SIGPIPE handlers during a
preflight or a successful, failed or repeated open. Services can register
their existing setup routine with `runtime::install_signal_restore_hook`
before the first load. The runtime reapplies it before owner callbacks
and during cleanup. Check `runtime::signal_restore_status()` after drop.
The [signal guide](../../FIRMWARE.md#preserve-shutdown-and-broken-pipe-handling)
describes what can still happen inside a vendor call.

## Bring your own firmware

The [deployment guide](../../FIRMWARE.md) covers all 17 Stage 5 slots.
Inherit a baseline, choose the roles you own and pin each replacement
by digest and ABI. The [offline planner](examples/custom_firmware.rs)
generates a complete inventory and a guarded patch. The standard runtime
paths continue to enforce their original image checks.

* The [stock scheduler example](examples/custom_dag.rs) uses stock,
  Compact, Reports or SRAM-B MME. An engine that supplies NIC firmware
  can also declare its discovery fields and validate every active rank
  in `runtime::custom::open_dag`. It owns the external protocol and
  must ensure the NICs are quiescent before teardown.
* The [V5 example](examples/custom_v5.rs) accepts compatible compute
  replacements while keeping the other 13 images stock. Both examples
  stage a fresh deployment and use a child process. Running custom
  firmware requires a separate code and ABI review.
* For a new ABI, use a matching host implementation with the verified
  deployment. A matching identity alone cannot establish compatibility.

## Choosing a compute path

Start with the [offline FP8 example](examples/fp8_pipeline.rs). From the
workspace root on Linux x86-64, run

```sh
cargo run --locked --offline -p g2cf-exec --example fp8_pipeline
cargo run --locked --offline -p g2cf-exec --bin g2cf-matrix -- --offline
cargo run --locked --offline -p g2cf-exec --bin g2cf-quant -- audit
cargo run --locked --offline -p g2cf-exec --bin g2cf-activation -- audit
cargo run --locked --offline -p g2cf-exec --bin g2cf-silu8 -- audit
cargo run --locked --offline -p g2cf-exec --bin g2cf-sched-program -- --offline
```

These commands need no device or firmware. The example builds FP8-143
products in both physical B orders, checks BF16 and FP32 store sizes and
tests the rounding order of a native TPC postprocessing kernel. It verifies
the decoded 128 KiB transfer and rejects a missing dependency. It uses
synthetic addresses and times. Only the host reference row runs numerically.

* **Fresh weights.** Start with direct HBM. For optional SRAM scratch, use
  `WeightPlacement::fastest` with measured fill and reuse costs for the
  same graph and wait policy. Ties keep the direct path. Use
  `DagSession::prepare_weight_placement` to prepare the selected path.
* **Required copies.** Add `Operation::Edma` and an explicit edge to
  the consumer. Use `prepare_edma_pipeline` for eligible graphs or
  `prepare_edma_pipeline_host_clear` for the host-clear control. Always
  drain and check counters, even when the expected final count is zero.
* **Repeated work.** Use `run_sequence_streamed` for a prepared sequence
  or `with_flights` for two independent banks with ordered retirement.
  Queue intervals and decoded issue lists describe commands. They cannot
  establish physical engine activity or idle time.
* **Autonomous execution.** `runtime::scheduler_program` runs mixed
  MME, TPC and gated eDMA programs with bounded feedback. Use a separate
  exclusive owner. A stop request can race with an in-progress step.
  Consume the actual completed count and drain before reusing memory.

### V5 image preflight

Use the pinned 1.24.2 libraries and a private directory for each image
set. Supply four regular files. Keep checksum manifests outside the image
directory. The only permitted extra entries are same-name symlinks to
unchanged stock files in `/opt/habanalabs/engines_fw`. The preferred set
uses the following SHA-256 digests.

| File | SHA-256 |
|---|---|
| `sched_g2cf_cmpt.bin` | `fcef117486231ae9ab2d7f0b22c55dd1baaaffbff8752b056d02ac94aec9f4e1` |
| `eng_g2cf_tpc.bin` | `ab4938bff1d93c2d864c06bdac0d1f61f60385ab872a1e068bf506c2b94dadb6` |
| `eng_g2cf_edma.bin` | `baca538208fbd58b563652deb181caec3a73a8667ed7dc0d7a58bf2547ba442a` |
| `eng_g2cf_mme.bin` for Compact | `f84ceac2e650360ee2fbf0182e28094df96d77142d39ab4eec4113089f76bcff` |
| `eng_g2cf_mme.bin` for SRAM B | `bbd277507535dece55d1e35405271544efadf85b8a5c35acad4599891294a713` |

Set `V5_COMPACT` and `V5_SRAM_B` to the two absolute directories. Each
contains one of the MME alternatives. The following checks load libraries
and verify files without opening a device.

```sh
cargo build --locked --offline --release -p g2cf-exec --bin g2cf-sched-program
(
  unset HABANA_SCAL_DEBUG_BIN_PATH
  export SCAL_CFG_OVERRIDE_PATH="$PWD/crates/g2cf-exec/combined.json"
  HABANA_SCAL_BIN_PATH="$V5_COMPACT" target/release/g2cf-sched-program --preflight
  HABANA_SCAL_BIN_PATH="$V5_SRAM_B" target/release/g2cf-sched-program --preflight-sram
)
```

Use a fresh exclusive lease for each live run. With the corresponding
environment, start with `--audit` for Compact or `--sram-probe` for SRAM B.
The stock path below uses its own override and no private image directory.

## Offline checks

```sh
cargo test --locked -p g2cf-exec -p g2cf-mme-desc
cargo build --release --locked -p g2cf-exec --bin g2cf-direct
export SCAL_CFG_OVERRIDE_PATH="$PWD/crates/g2cf-exec/full-sram.json"
target/release/g2cf-direct --preflight
```

Preflight needs the pinned 1.24.2 libraries, and does no device I/O. Use
the [native generator or compiler control](tpc/README.md) for the
legacy overlap and isolated TPC fixtures. The [add kernel](tpc/add.c)
has a separate pin. Build it with `crates/g2cf-exec/tpc/build-add.sh target/g2cf-add.bin`.
The other modes below each require a fresh exclusive lease. Set
`GAUDI_CARDLOCK_DIR` to the directory containing the queue's holder
record. The queue must export `GAUDI_CARD_OWNER` for its child.
Run one mode at a time. For example, on the leased SDK host use

```sh
gaudi-card run --owner dev/g2cf-direct --note 'Stock SCAL probe' --lease 10 --wait 240 -- \
  target/release/g2cf-direct --probe
```

| Mode | What must pass |
|---|---|
| `--probe` | Pools, stream ownership, SCAL mapping and completion group discovery |
| `--copy` | 4 KiB HBM and 48 MiB SRAM byte comparisons after independent uploads and downloads |
| `--canary` | BF16 M=16 HBM, exact BF16 output, complete destination guard check |
| `--gemm` | 208 checked HBM and SRAM products, including prefill tails and three hardware FP8 bias pairs |
| `--geometry` | Variable BF16 GEMMs with independent pitches, tails, four placements and both engine assignments |
| `--fp32` | BF16 inputs, direct FP32 output, both B layouts, independent batches and guarded tails |
| `--chain target/g2cf-add.bin` | Authenticated scalar BF16 add and a resident MME → TPC → MME chain, with independent and host-fenced controls |
| `--signals` | Static QMAN notifications and two private monitor writes into a third short SOB |
| `--fence` | 24 TPC notifications release both MME CP4 fence 3 waits. Run after `--signals` passes. |
| `--overlap target/g2cf-copy.bin` | Independent and paired GEMM and TPC copies with persistent jobs, readback and matched host timings |

Use `runtime::fp32_batch` with `Fp32Request` and `Fp32Binding` for independent
products. Supply matrix pitches in elements. Choose `BLayout::Kn` for physical
K × N storage or `BLayout::Nk` for N × K storage. Outputs must be disjoint from
all other bindings. Members execute in order and both engines drain before
the command page is reused.

## Resident compute graphs

Use `runtime::dag::DagSession` for repeated stock MME and TPC submissions.
Choose HBM and command capacity with `DagConfig`. Allocate data and stage
authenticated kernels in that session. Prepare each graph with explicit
predecessors. Dense, aligned subviews may cover adjacent producer slices
of the same element type. The graph rejects gaps and conflicting writes.
Keep the session and resources alive until every submission has drained.
Use selective download for readback.

The runtime checks free capacity in the SCAL pool before reserving
HBM. It can fall back to multiple segments on fragmentation. For
a single large allocation, check `hbm_max_alloc()` before binding it.
Use `open_segmented` to set a segment limit. The H6 table has its own
allocation outside the caller's segments.

The standalone fixtures accept `--dag ADD`, `--dag-resident ADD SPECIAL H6`
or `--dag-slices PAIR`. Use a separate exclusive lease for each mode.
Build the packed pair with `crates/g2cf-exec/tpc/build-pair.sh target/pair.bin`.

## Resident Compact MME

Use `DagSession::open_compact_mme` with [the combined override](mme-sram.json)
and the pinned MME image. Keep route words inside `alloc_compact_routes`.
Pass the bound train from `DagBinder::compact_train` to `Operation::CompactMme`.
Order the words by descriptor, including zero words for stock work. A TPC
publisher needs an explicit edge to the first consumer. Each strided bank
must fit a single checked buffer and a 32-bit byte span. Keep inputs,
commands, routes and outputs live through drain. Verify programs and
call `close` to check that both cores return to passthrough.

Up to 128 Compact programs can stay prepared together. The session reserves
3 MiB for Compact tables and routes in addition to the H6 extent. Budget
shared memory separately for kernel windows and command pages.

The included `tpc/build-route.sh` builds the generic publisher. Use
`--dag-compact-preflight` before the guarded `--dag-compact` fixture.

## Compact completion reports

Select the session opener explicitly. All images use the
[Compact SRAM override](mme-sram.json). Keep the staged image private
to the process. A failed live check terminates the run.

| Image | SHA-256 | Both MME cores |
|:--|:--|:--|
| Original Compact | `ea2502fe92eb28deb6eb275d5452bf463209eed1b05de97644c40f94a73a2269` | `0x1ff` |
| Compact, GCC 16.2 | `f84ceac2e650360ee2fbf0182e28094df96d77142d39ab4eec4113089f76bcff` | `0x1ff` |
| Compact with SRAM B | `bbd277507535dece55d1e35405271544efadf85b8a5c35acad4599891294a713` | `0x1fff` |
| G2R1 unified default (ARCv2 ASM + retained profiles) | `abcfd127b63ac2b985c24cb216f023143fa94d4f27f7c113450822e39751ba05` | `0x7ff` |
| G2R1 ARCv2 ASM without profiles (opt-out) | `fdb30fb85985d78f8e42a6d8ee955c420d2b8a70a92256c6c5c5d4b9d8fa3797` | `0x3ff` |
| G2R1 prior GCC 13.1 `-O2` with retained profiles | `94fb77845f2e5a23443d950b8314be0df42c25642f3727c142c85ce34973e506` | `0x7ff` |
| G2R1 prior GCC 13.1 `-O2` without profiles | `ff0373702979000347be001e8e23f8721648cb4aeb4d15c769dac179d762419c` | `0x3ff` |
| G2R1 sequential reads | `645661f15496ea5d652f0845f41354b6336c33255eb4c684fb3a76c38275585c` | `0x3ff` |
| G2R1 paired reads | `31d2ed263eed0dcb50c8677b93abf11983bd559a4ffc27a0ddf2a50fdda25a8f` | `0x3ff` |
| G2R1 direct offset | `eb97c311e8fab444fc061b9aa6c33b319b7c62da64b9dc8256a6fd94cd434506` | `0x3ff` |
| G2R1 deferred waits | `6607b9e1911ac06528fed9d7e7a7f79ceb7ac72954a9e3ef1698615feaadcbf7` | `0x3ff` |
| G2R1 deferred waits and profiles | `a4b305f4ca1ef57a73af2c7d13889b5bb3c4496629334d494ff2a6bf68c95d0e` | `0x7ff` |

`DagSession::open_compact_mme` accepts both `0x1ff` builds.
`DagSession::open_compact_mme_sram_b` requires the `0x1fff` image.
`DagSession::open_compact_mme_reports` accepts the listed G2R1 images. Use
the unified default build (`abcfd127…`), which includes the retained
profile selector with no measured drain overhead; the no-profiles ARCv2
assembly build (`fdb30fb8…`) and the seven older G2R1 images remain
accepted. The image controls initial command
fetch order. Sessions start with serial MMIO. For parallel MMIO,
call `set_parallel_mme_readback(true)` on an idle owner with two CPUs.

A Compact session starts with `CompactSetupPolicy::default()`. It
selects retained profiles with the fast handshake where the image
offers them, shares one table between programs whose Compact records
are identical, and carries verified idle state between programs. Call
`set_compact_setup_policy(CompactSetupPolicy::NONE)` on an idle session
to turn all of this off. `PreparedDag::shares_compact_table` reports
whether two prepared programs use the same table.

`set_completion_spin_limit` is off by default. A nonzero limit polls
for the completion group on the calling thread before it blocks, which
occupies a host CPU. Measure the intended workload before enabling it.

On G2R1, `set_mme_completion_reports(true)` enables a guarded receive
of both complete records after each drained window. Disable the other
reader before switching. The first enable uses one TX and two RX
completions for setup and verification. Account for one RX per window
afterwards, including stock work. Preserve all fences, progress and
completion checks. Call `close` even on failure.

## Optional graph schedules

Use the same graph, explicit edges and buffer lifetimes for comparisons.
Each option adds to the preceding one. All retain Compact route fences.

| Method | Additional work considered | Prepared graph metric |
|:--|:--|:--|
| `prepare_fused` | Eligible MME → TPC → MME chains | `fused_chains()` |
| `prepare_tpc_trains` | Up to eight consecutive TPC operations per list | `tpc_train_lengths()` |
| `prepare_independent` | Adjacent independent single-tile MME and TPC lists | `independent_pairs()` |

Record `window_increments()` and `command_pages()` too. Compare wall
time on the intended workload. The number of eligible groups depends
on the actual graph.

## Sequence measurements

Use `DagSession::run_sequence_profiled` for host phases on unchanged resident
programs. Use `run_sequence_traced` for additional rank-zero QMAN markers.
Both execute the sequence once. Tracing requires a free 4 KiB command page
at the end of the pool per occurrence, including repeats. The reported
`wall` excludes staging and readback. Device spans and gaps are 50 MHz
ticks on the tested HL-225. They include scheduling and waits. They do
not measure per-engine utilization.

## Checked TPC special functions

`KernelSpec::authenticate` scans full and paired compressed Gaudi 2 bundles.
Recognized table-free programs can use `Authenticated::launch`. Lookup and
interval instructions require a stock `runtime::TpcContext` or resident DAG session with verified
`tpc::Coefficients`. Supported immediate lookups are BV32 IDs 0, 1, 0x80, 0x81 and 0x100
and LOOKUP_1C BV16 IDs 0x8a and 0x120. Unknown encodings and custom LUT rebasing are rejected.

Supply an authorized raw 819,200-byte H6 table from release 1.24.2-481.
This repository does not distribute table bytes. Build the control and
special-function fixtures with `crates/g2cf-exec/tpc/build-special.sh target`.
The offline check is `g2cf-direct --special-check ADD CONTROL SPECIAL H6`
with the four input file paths. Use a fresh exclusive lease for each live
mode, `--h6-setup H6`, `--special-control CONTROL` or `--special SPECIAL H6`.
Keep the owner alive until all jobs have drained.

The BF16 exponential and reciprocal fixture uses `--bf16-silu-check TEXT H6`
for offline authentication and `--bf16-silu TEXT H6` for live verification
in a standalone context and a mixed graph.

Authenticated launches enable `KERNEL_CONFIG.small_vlm` for H6 programs
in both standalone and mixed graph sessions. These kernels have 16 KiB
of vector local memory. Check the setting with `Authenticated::small_vlm()`
or `Launch::small_vlm()`. The special-function build script also produces
`vlm-rmsnorm.bin` for the `--special-vlm VLM_RMSNORM.bin H6` and
`--dag-vlm ADD.bin VLM_RMSNORM.bin H6` checks. Both use 12 KiB of static
vector local memory and a reciprocal square root lookup.

## Isolated firmware tests

Each of the following suites has its own configuration patch, image
directory and pinned digest. The preflight mode runs offline. Boot and
execution each require a new exclusive card lease. The SDK omits the custom
firmware images. Stage one matching override at a time. Do not combine these patches or
use the custom scheduler for the baseline tests.

| Engine | Offline | Boot | Execution |
|---|---|---|---|
| MME | `--mme-preflight` | — | `--mme-compact`, `--mme-v2`, `--mme-trace` |
| TPC | `--tpc-preflight` | `--tpc-boot` | `--tpc target/g2cf-copy.bin` |
| Compute eDMA | `--edma-preflight` | `--edma-boot` | `--edma` |
| Compute scheduler | `--sched-preflight` | `--sched-boot` | `--sched` |

## Ownership and timing

The RFC 6902 patch moves the TPC barrier kernel to HBM, tests the stock
configuration and reserves eight SOBs and 24 monitors in SM2. The runtime
requires all 50,331,648 SRAM bytes from SCAL. The caller owns the data
lifetimes. The direct fixture binds one 64 KiB CCB to each of three streams,
one for compute and two for staging. It reads back every command page
before dispatch. An independent MME/TPC pair shares an outer
barrier and has no inter-engine ordering. `packets::MmeTpcMme` programs
two virtual waits inside a single firmware-managed SO set. The separate
static fence diagnostic uses the extra private monitors.

`scal_stream_submit` time excludes CPU assembly and completion.
Submit-to-drain includes the V3 completion check. During an incomplete
wait the process keeps the lease and backing allocations and reports the
target. Inspect device health and the firmware console on a stall. A
successful exit requires observed completion and teardown.

## Additional hardware roles

Use these opt-in tools in separate processes. The stock compute path above
requires no additional replacement. Each row gives an offline preflight
for a pinned installation of SCAL 1.24.2 on Linux x86-64. Set
`SCAL_CFG_OVERRIDE_PATH` to the absolute path of the linked file,
`HABANA_SCAL_BIN_PATH` to a private image directory and
`HABANA_SHIM_DISABLE=1`. Unset `HABANA_SCAL_DEBUG_BIN_PATH`. Use one
regular file for each selected replacement. Include same-name absolute
symlinks to the original vendor images for stock roles. Keep digests,
patches and other files outside that directory. Do not mix variants with
the same filename.

| Profile | SCAL patch | Preflight command | Tested operation on HL-225 |
|---|---|---|---|
| ROT direct | [rot.json](rot.json) | `g2cf-rot --preflight` | Two U8 planes, 90° in either direction |
| ROT Queue 0 | [rot.json](rot.json) | `g2cf-rot --queue-preflight` | Paired U8 planes or tiled interleaved images with the stock compute scheduler |
| PDMA direct | [pdma.json](pdma.json) | `g2cf-pdma --preflight pair` | Descriptor ring transfers and fill |
| PDMA GPQ1 | [pdma.json](pdma.json) | `g2cf-pdma-capture --q0-preflight` | Stock scheduler host uploads and downloads |
| PDMA GPQ2 RX with GPQ1 TX | [pdma.json](pdma.json) | `g2cf-pdma-capture --device-preflight` | Additional HBM copies and byte fill |
| Seven local roles | [stock-network.json](stock-network.json) | `g2cf-collective --preflight --local` | V5 Compact, direct ROT and PDMA with all network roles stock |
| Eight collective roles | [collective.json](collective.json) | `g2cf-collective --preflight --copy` | Five schedulers and three network eDMA workers doing local copies |
| All 15 non-NIC roles | [stock-nic.json](stock-nic.json) | `g2cf-collective --preflight --all --copy` | Local workloads with both stock NIC images |

Each `--copy` selection uses the three NCP2 images with local
acknowledgments and independent physical completion checks. Omitting
`--copy` selects three separate staging builds. Those builds validate
commands without issuing copies. The 15-role test checked all 44 replaced
cores and 24 active vendor NIC cores. No test here establishes inter-card
traffic, distributed collectives or general media support. Keep the stock
network group for workloads requiring its scheduling protocol.

Use `g2cf-pdma-check --device --rx RX.bin` for the GPQ2 image and
`g2cf-pdma-check --stock --tx TX.bin` for its GPQ1 peer. These offline
commands check the wrapper and capabilities. Preflight also checks
the complete image hashes. The offline `g2cf-rot verify CAPTURE_DIR`
distinguishes the direct and Queue 0 digests and checks both ranks.
The Queue 0 image requires a fresh, exclusive completion group.

### PDMA descriptor rings

Use the direct pair and `pdma.json`. Run `g2cf-pdma --preflight pair`
to check the configuration, libraries and image digests without opening
the accelerator. Only inside an exclusive lease, use `--single` for
a round trip and `--sweep` for guarded copies and fills. Two further
qualification modes require the same pair.

* `--repeat-sweep` checks 28 cases including strided copies, gates
  driven by the other worker and cancellation before issuing any work
  or after two iterations. It needs eight private SM2 counters.
* `--carry-sweep` reserves 12 GiB plus 64 KiB of contiguous HBM.
  It checks 20 source, destination and fill cases across a 4 GiB
  boundary between fragments. The two adjacent address windows serve
  as guards.

When implementing a ring owner, read the full physical completion
counter between two control snapshots and call
[`RingFlight::confirm_receipt`](src/pdma.rs). Pass the global SOB ID.
A gate fault may leave a completed prefix. Inspect the returned status
and repeat count before consuming data. Keep mappings alive if the
result is `None`. Check any other worker and shared resources separately.

Refresh the [DMA images](../../FIRMWARE.md#dma-image-compatibility)
even when their filenames and capabilities are the same. In particular,
the direct ring is reachable before a GPQ binding. Only the digests
listed below are accepted by the corresponding live clients.

### Whole-image rotation

Use [`ImagePlan`](src/rot/image.rs) to specify width, height, bytes per
pixel, input stride in bytes and rotation. Run `g2cf-rot image-sweep`
without a device to check 21 images across 537 paired jobs. For live
use, select the Queue 0 image and override above, acquire the exclusive
lease and run `g2cf-rot --queue-preflight` before opening the queue.

```rust
use g2cf_exec::rot::{Angle, ImagePlan};
use g2cf_exec::runtime::rot::with_queue;

fn clockwise(rgb: &[u8]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let plan = ImagePlan::new(641, 479, 3, 1928, Angle::Cw90)?;
    assert_eq!(plan.output_size(), [479, 641]);
    assert_eq!(plan.jobs(), 16);
    with_queue(|queue| queue.rotate(&plan, rgb))
}
```

Input padding between rows is skipped. The result packs rows tightly
and preserves channel order across tile boundaries. `Angle::Ccw90`
reverses the direction. `Angle::HalfTurn` uses two clockwise passes
and needs one dense intermediate image. Multiple rotations can share
a [queue](src/runtime/rot/queue.rs). Compare `plan.jobs()` with
`queue.remaining_jobs()` before submitting. Each pair includes host
reference checks, uploads, hardware execution and guarded readback.

`g2cf-rot --queue-images` is the opt-in hardware sweep. The HL-225
qualification returned 22,405,659 exact image bytes, including padded
RGB and 1080p inputs. Session setup and the required lease are the
same as for the paired Queue 0 tests.

### Grayscale JPEG pilot

`g2cf-dec sim-pilot` runs a built-in 48 × 48 grayscale frame through
the build `0x1f84` simulator. To compare your own frame with an independent
decoder, run

```sh
g2cf-dec sim-pilot --input frame.jpg --compare reference.y8
```

The pilot accepts 8-bit grayscale baseline JPEGs with 1 × 1 sampling,
embedded tables, no restart interval and a file size of at most 65,536
bytes. The optional reference must be 2,304 packed gray bytes. The two
software decoders and the simulated scan must agree exactly. The
external reference may differ by at most one gray level per pixel.
Use `g2cf-dec sim-pilot --export DIR` with a new directory to export
the built-in frame and its reference. This command is separate from
`--input` and `--compare`.

### Hardware coverage

The decoder is a fixed-function unit outside the 17 slots. Only the
guarded register probe has been exercised on hardware. JPEG and
postprocessing run in simulation. H.264, HEVC and VP9 support covers
headers and register planning. `trace::activity::coresight` parses a
separately obtained capture offline. It cannot acquire a physical trace.

### Additional image digests

Use the four [V5 Compact images](#v5-image-preflight) for the compute
part of the seven- and fifteen-role configurations. The remaining
image identities below are SHA-256 hashes. The experimental paths pin
the exact configurations above. Do not substitute older ROT builds,
even for a boot test. Early builds could time out when SCAL placed
binary and shared memory in the same extension slot.

| Selection | Filename | SHA-256 |
|---|---|---|
| ROT direct | `eng_g2cf_rot.bin` | `8df0b4fe5b0c35c19947d2f417e0ca9b9baf51aad0affabb1c9c2b8d32206897` |
| ROT Queue 0 | `eng_g2cf_rot.bin` | `32a593b1df5b8c3c5ad14ee93c47186241d9216b4a59b226eabf64be503440fb` |
| PDMA direct | `eng_g2cf_pdma_rx.bin` | `79f42fc4d95b1d230125e741509e5d403d0cb5595e4e5fb1f4059ec8e08def64` |
| PDMA direct | `eng_g2cf_pdma_tx.bin` | `bf5cf1efafa065be1bdafa95faa97817f7f50b699f537d263f2977835c5b86a5` |
| PDMA GPQ1 | `eng_g2cf_pdma_rx.bin` | `afc30e490892dae50fbb095f3c077d45e614aa3cb9a7790340a7e89dbd9f9abb` |
| PDMA GPQ1 | `eng_g2cf_pdma_tx.bin` | `bbb38b6709c76fe9da9106e4dd6663df71289326c9f98dfc2dd2cd67569a2614` |
| PDMA GPQ2 RX | `eng_g2cf_pdma_rx.bin` | `5cf63db07ca454c43d53ff069dd4a99e89cd0cdc5f5d65a62bc42d0882f9f5f3` |
| Collective schedulers | `sched_g2cf_garbage_reduction.bin` | `8292b2ecf7c5cf88612305aa1bb8b44a8b9c114de084fad2b786d733da943b85` |
| Collective schedulers | `sched_g2cf_scaleup_recv.bin` | `6a3c1aa4f84d6ddff3e0886c9c48b500c2bb901eaf65994acd4b19a23787a931` |
| Collective schedulers | `sched_g2cf_scaleup_send.bin` | `2168a7ad8dfef83cd401391ca1c138f3312274239a4df42dc19340217c9f8c90` |
| Collective schedulers | `sched_g2cf_scaleout_recv.bin` | `8b61fbed51b43a21c1f9583e19f0f14df402ff9d65c91bdc83909e31110d7081` |
| Collective schedulers | `sched_g2cf_scaleout_send.bin` | `3c1009f934d8f897a56952057e47f4fdc011aaf90efbc9b9bec40da03235bc8e` |
| Network eDMA, NCP2 | `eng_g2cf_edma_nic_pm.bin` | `5d66ddae3801c97850a24f7613575e968f2f641511dae84eb929224df3a406bc` |
| Network eDMA, NCP2 | `eng_g2cf_edma_nic_sm.bin` | `dc165d15c63387af5750598831ec36c959aa5be8e134bbb68f2fdc4b4e372905` |
| Network eDMA, NCP2 | `eng_g2cf_edma_nic_slave.bin` | `114fdadb4f6eb20640d44776c59e5ac68e653ebbabf5f0f7e2e0c2cd6bc5b7fc` |
| Network eDMA, staging | `eng_g2cf_edma_nic_pm.bin` | `8bcf38c2223422bbf4b974defe84c50cb3cea5982fa4a85de3950f838d2bd070` |
| Network eDMA, staging | `eng_g2cf_edma_nic_sm.bin` | `90911429e358614f56bbb29f7f5865eecf714004c5dd9f476bf051feec53a7d0` |
| Network eDMA, staging | `eng_g2cf_edma_nic_slave.bin` | `4472d02f45ba322df0d1cc098861ee95e892a5108061a04f61072ea267f94867` |
