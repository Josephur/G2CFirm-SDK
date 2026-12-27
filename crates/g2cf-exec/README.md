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

## Exchanges between cards

Two to four cards in one machine can gather each other's data inside one
program. The [two-card](examples/card_exchange_two.rs) and
[four-card](examples/card_exchange_four.rs) examples share a
[complete producer and reader](examples/card_exchange/mod.rs) and run offline.

```rust
nodes.push(Node { op: Operation::ExternalSignal(plan.signal_op(card, 0)?), after: vec![0] });
nodes.push(Node { op: Operation::ExternalWait(plan.wait_op(card, 0)?), after: vec![1] });
nodes.push(Node { op: Operation::Tpc(reader), after: vec![2] });
plan.append_closing_nodes(card, &mut nodes, vec![3])?;
```

The signal means "my send buffer is ready". The wait means "all peer parts
are here". Bytes are gathered unchanged. For a sum, add a compute node with a
fixed card order.

1. Open every card with `DagSession::open_exchange(module, config, exchange_bytes)`.
   Prepare ordinary programs, stage kernels and fill buffers as usual.
2. Call `ExchangeSession::join(sessions, timeout_secs)` with the sessions in
   module order. It checks the links and the image.
3. Build one `ExchangePlan` for the group. Register it with
   `prepare_exchange` or `prepare_tiled_exchange` in a slot from 0 to 23.
   Use `prepare_exchange_reusing` when compute scratch, such as SRAM
   tiles, is rewritten inside the program.
4. Call `run(slot)`. Use `arm(slot)` early and `submit()` later to hide the
   start. `run_local` runs an ordinary program of one card in between.
5. Call `close()`.

**Image.** Set `SCAL_CFG_OVERRIDE_PATH` to [compute-net.json](compute-net.json)
and `HABANA_SCAL_BIN_PATH` to a private directory with links to the 16 other
stock files and this scale-up NIC image:

| File | SHA-256 |
|---|---|
| `eng_g2cf_nic_scale_up.bin` | `03bfe56d17411359fa58b5f646ec73fe1a7285aab46b94f96a8fa783cc9234a7` |

**Compact MME.** For routed `Operation::CompactMme` trains, set
`SCAL_CFG_OVERRIDE_PATH` to [mme-sram-net.json](mme-sram-net.json) instead and
add `eng_g2cf_mme.bin` (`dca3b85620811966ad48de8a38e012b0b15af9c268b9440633087f37a33fda00`)
to the same directory. Allocate the route words with
`alloc_compact_routes(card, bytes)`: one four-byte word per physical MME
descriptor pair in execution order, zero for an ordinary one. Split a train at
an exchange into two nodes with consecutive route slices.

**Rules**

* One process owns all cards of the group, and one thread uses it. Hold an
  exclusive lease for every card.
* Only stock compute images or the Compact MME image above. Custom
  network-engine roles and all other custom compute images are refused in a
  group.
* The exchange buffer is one range below 4 GiB per card, including a private
  1 MiB. Other memory keeps its 64-bit addresses. `shared_bytes` is at most
  96 MiB minus 8 KiB.
* A send has at most 16 MiB per peer, 16-byte alignment and a length in
  multiples of 16 bytes. TPC views need 128-byte alignment.
* `ExchangeStepSpec` supports `all_gather`, `all_gather_uneven`,
  `all_reduce_gather`, `broadcast`, `send_recv` / `send_recv_matrix`,
  `reduce_scatter`, and opt-in 2-card `all_reduce_hw_add_2card`
  (`HwReduction::{Fp32Add, Bf16Add}`, HBM-only, refused on `> 2` cards). Use
  `FixedOrderReduce::{fp32,bf16}(2..=8)` for bit-exact fixed-order compute
  reductions.
* Call `submit_report()`, `run_report()`, or `last_report()` for per-phase host
  timings (`ExchangeRunReport`) and opt-in `set_device_span_timestamps(true)`
  for 50 MHz MME CP0 entry/exit device spans.
* `ExchangeWaiter::ComputeEdma(0)` moves `ExternalWait` off `MME CP0` so
  independent MME products can overlap with arrival waits (`Mme0` stays the
  default).
* Keep a send buffer unchanged until the next wait, and the last one until
  the program has drained. Every reader needs an edge from its wait.
* One exchange is in flight at a time. `with_two_in_flight()` accepts
  programs with exactly two exchanges.
* A program can be longer than the compute queue. The host refills the queue
  while the cards run, in batches of at most 42 credits. `queue_stats()` shows
  how often it found a queue empty before a refill. The group drains fully
  between programs.
* Scratch spans passed to `prepare_exchange_reusing` need an edge from the last
  reader to the next writer. `with_tiled_reuse` finds data edges only. Keep
  receive buffers outside these spans. In a serial program, rewrite the send
  source of exchange `k` only after the wait of exchange `k + 1`: its own wait
  proves that this card received, not that the peers did.
* After an error the group is finished. On `NOT_DRAINED` the memory stays
  mapped until the process exits: end the process, then run the printed
  health check before using the cards again.

Independent work may sit between a signal and its wait, and the transfer runs
meanwhile. The MME queue looks for the arrival only after its own products
there have finished, so put unrelated matrix work after the wait. One
independent TPC node directly before the wait can share its dispatch when both
depend on just the same signal. `g2cf-net --dry-run prog-exchange` compiles the
measured cases without a card. Its other subcommands are bring-up tests.

**Five to eight cards** have never run on hardware. The packet model covers
them, and `ExchangeScale::QualifyFiveToEight` or `--qualify-5-8` opens them for
a first test. Without that choice they are refused.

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
| `eng_g2cf_mme.bin` for SRAM B | `26d0a54ac45332447ad3ac15ba38553566539019c040168747dc87fdc6147993` |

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
| `--probe-p2p` | Read sysfs for PCI candidates and shared ancestry on Linux x86-64 |
| `--probe-dmabuf` | Run discovery, then export and release a temporary 32 MiB dma-buf on accel0 |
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

## Space for run tables

Compact programs keep their run tables in one private pool, where small
tables share pages. `DagSession::free_compact_table_runs` counts its free
records and `CompactTrain::run_records` those of a train. `prepare` returns
`PacketError::CompactTableSpace` when no free piece holds the table, before
it uploads or reserves anything. The pool holds 8,192 records. A table takes
its record count rounded up to an even number. Use
`largest_compact_table_runs` for the longest table that still fits and
`PreparedDag::compact_records` for the whole table of a program. The
[example](examples/table_pool.rs) runs offline by default.

## Compiling routed programs on the host

`Dag::new_tiled_mixed_routed` compiles a graph with `Operation::CompactMme`
nodes without a device, with the code that
`DagSession::prepare_tiled_mixed_pipeline` uses. Describe the owner with a
`CompactOwner`, or read it from an open session with `compact_owner()`.
The result reports `window_increments()`, `command_pages()` and
`compact_records()`. The page count is exact for final addresses and an
estimate for placeholders. A misplaced train returns `PacketError::RouteBase`.
A product of several tiles that exceeds the completion depth returns
`PacketError::Tiles`, which names the product and the counts. The
[example](examples/host_compile.rs) runs offline by default.

## Stock matrix walks

Use `prepare_tiled_windows` for hardware row loops, products above
2,048 rows, column walks wider than 8,192 and panels with more than
256 rows reading A from SRAM. Call `requires_stock_tiling()` on a
`Gemm` or `Fp32Gemm` plan to check for this restriction. Other graph
policies reject these plans before emitting commands. A loop counts
as one tile even when it covers several row blocks. Recompute the
schedule from `tile_count()` after selecting the mapping.

The policy works on stock and Compact owners. On a Compact owner, prepare
routed products as separate programs: a graph for tiled windows cannot
contain `Operation::CompactMme`. On one HL-225 all outputs matched separate
owners. A switch between a routed and a windowed program cost 94–99 µs of
host time, or about 10 µs with retained profiles. Windowed programs drained
2–4% slower than on a stock owner with the Reports image, 6–7% slower with
SRAM B and about 27% slower with the plain Compact image. Prefer the
Reports image with completion reports and profiles for mixed work. The
[example](examples/compact_windows.rs) runs offline by default.

For `Gemm::bf16_nk`, `with_row_block`, `with_row_loop`, `with_split_rows` and
`with_split_loop`, each of A, B and C can be in HBM or SRAM, starting on
a 128-byte line. Device runs used a BF16 output in SRAM from a row loop and
an FP8 A in SRAM for a split loop, with identical results. Other SRAM
placements are checked offline only.

### Rows that hold several heads

The rows of B may lie further apart than their width, in whole 128-byte lines,
in `Gemm::bf16_nk`, `with_row_block`, `with_row_loop`, `with_split_rows` and
`with_split_loop` (K through 4,096). A and C stay dense.

`with_diagonal_halves()` computes the first half of the rows of A with the
first half of the heads and the second with the second. It is a different
result than the whole product, so it is opt-in.

FP8-143 inputs take an exponent bias of 3, 7, 11 or 15, for A and B each on
its own.

| Storage of B | Shapes | Result |
| --- | --- | --- |
| N rows of K, `Gemm` and `Fp32Gemm` | M even through 2,048. K a multiple of 256 through 2,048. N a multiple of 512 through 4,096 | All N columns. Equal to the whole product only if each half of the rows of A is zero in the other half of K, which the plan cannot check |
| K rows of N, `Fp32Gemm` | M even through 2,048. K 256 to 4,096. N 512 or 1,024 | Two blocks of N / 2 columns by M / 2 rows. The rest of C keeps its bytes |

A graph treats the two blocks as separate writes. A reader must take whole
blocks. One launch can read the blocks of P products through one tensor, for
example to add up the pages of a cache. With the outputs one after the other,
J heads a product and R = M / J rows a head, its axes are:

| Axis | Size | Stride in elements |
| --- | --- | --- |
| columns of half the heads | N / 2 | 1 |
| rows of a head | R | N |
| heads of a half | J / 2 | R · N |
| halves | 2 | (M / 2) · N + N / 2 |
| products | P | M · N |

The tensor starts at C of the first product, and an axis of size 1 has stride 0.
`Dag::with_tiled_reuse` and `Dag::with_data_dependencies` add the edges to all
products. A view with a missing product, fewer rows or columns, or the
unwritten blocks is refused.

A graph can also read columns out of rows that it wrote densely before.

For 8 heads of 128 columns and 32 rows of A a head, 4,096 positions took:

| Product | Input | One product a head | Halves |
| --- | --- | ---: | ---: |
| K rows of N, FP32 store | BF16 | 22.7 µs | 8.0 µs |
| K rows of N, FP32 store | FP8-143 | 12.8 µs | 5.6 µs |
| N rows of K | BF16 | 6.6 µs | 6.3 µs |
| N rows of K | FP8-143 | 5.8 µs | 4.5 µs |

Above 256 rows of A each engine reads its half of B more than once. Cut such a
step into two products and measure it: 512 rows over N rows of K took 10.5 µs
as halves against 6.8 µs. The [example](examples/shared_rows.rs) checks the bits.

### Panels with an FP32 store

`Fp32Gemm::bf16_panel_nk` and `Fp32Gemm::fp8_143_panel_nk` take the shapes of
the `Gemm` panels: M 256 to 1,024 by 256, K through 32,768 and N through
262,144, both by 128. Widths above 8,192 need `prepare_tiled_windows`. B and C
are in HBM. A may be in SRAM for 256, 512 or 1,024 rows. FP8 inputs take any
exponent bias.

Choose the walk with `with_panel_walk(height, width, hold)`. The initial walk of
256 by 512 can be slower than the 64-row tiles of `Fp32Gemm::new` at K = 128.
With a chosen walk panels were 1.10 to 2.55 times as fast. `hold` needs FP8
inputs and K up to 5,120, and returns `None` for BF16. V5 mixed programs refuse
FP32 panels. The [example](examples/fp32_panels.rs) lists all plans offline.

## Native FP32 batches

Use `g2cf_mme_desc::DenseF32Batch` for independent products with FP32
inputs **and** FP32 output. Each engine consumes one work descriptor for
the whole batch. This is an explicit operation because the matrices must
be packed together and the consumer waits for the last member.
`Fp32Gemm` still accepts the existing lower-precision inputs.

For `C[i] = A[i] × B[i]`, pass a count of 1 through 256, or a multiple
of 8 from 264 through 1024, and a logical
shape `[m, k, n]`. Each dimension can independently be 64 or 128. Use
`Fp32Matrix::new(address, capacity_bytes, row_stride_elements)` for
each entire stack. Allocate each stack in session-owned user HBM with
a 128-byte aligned base, packed rows and no gaps between matrices.
The read-only inputs may coincide for a Gram matrix. Keep C disjoint
from both inputs, including across batch members.

| Physical storage | Constructor or argument | Row stride |
|---|---|---:|
| A, M × K | `DenseF32Batch::new` | K |
| A, K × M | `DenseF32Batch::transposed_a` | M |
| B, K × N | `BLayout::Kn` | N |
| B, N × K | `BLayout::Nk` | K |
| C, M × N | Output view | N |

With an open `DagSession` named `s`, stock or Compact, and three such
views, the complete batch is one node.

```rust
use g2cf_exec::packets::dag::{Node, Operation};
use g2cf_mme_desc::{BLayout, DenseF32Batch};

let batch = DenseF32Batch::new(count, [m, k, n], BLayout::Kn, a, b, c)?;
let nodes = vec![Node { op: Operation::DenseF32(batch), after: vec![] }];
let program = s.prepare_tiled_windows(|bind| bind.with_tiled_dependencies(nodes))?;
s.verify_program(&program)?;
let report = s.run(&program)?;
s.release(program)?;
```

Use stock tiled windows only. A graph for them excludes Compact MME nodes,
parallel GEMMs and compute eDMA.
Handle the new `Operation::DenseF32` variant in any
exhaustive matches. For a residual, append an FP32 TPC add before
inferring dependencies. The product is stored first. Accumulation order
and rounding can differ from a scalar CPU loop or a fused state update,
unless the batch is strict.

### Strict accumulation

`batch.strict()` selects FP32 type 0x0e instead of 0x0a. Every output is then
a plain chain of fused multiply-adds in ascending K order from +0. A result
below the normal range becomes +0 after each step. Vector code or a host loop
that follows the same rules gives the same bits.

```rust
let batch = DenseF32Batch::new(count, [m, k, n], BLayout::Kn, a, b, c)?.strict();
```

It works with every shape, count, storage order and selection. The default
stays 0x0a, which is faster and accumulates in a device-specific order. On
one HL-225, 128 products of 128 × 128 × 128 took 32.3 µs instead of 24.6 µs.
See `DenseF32Batch::strict` for the rules for subnormals, NaN and infinities.
An ordinary `fma` followed by a flush differs from them in one case: an
exact result of 2^-126 × (1 − 2^-24) becomes zero. The `step` function of
the [example](examples/dense_f32/strict.rs) handles it.

### Output updates and K halves

Two explicit selections change what a batch computes. Both need complete
groups of eight. The add supports up to 384 members, the K half up to
192, and a plan holds at most one. Encode a selected plan with
`selected_descriptor`. Its `descriptor` refuses it, so code expecting the
complete product never encodes a different one.

- `batch.add_to_output()?` computes `C[i] = C[i] + A[i] × B[i]`. Memory
  adds each FP32 result once, rounding to nearest even. The destination
  must lie inside a single dense FP32 store earlier in the same graph.
  The seed must have no reader before the update, and no byte may be updated
  twice. Disjoint updates can share one seed. Later readers wait for every
  overlapping update. On one HL-225 all 7,864,320 checked sums matched a
  separate TPC add bit for bit. Both differed from the host only where the
  exact sum is subnormal.
- `batch.k_half(KHalf::Lower)?` or `KHalf::Upper` reduces over physical
  K rows 0–63 or 64–127. It requires `DenseF32Batch::transposed_a`,
  `BLayout::Kn` and a 128 × 128 × 128 shape. Strides, member steps and the
  declared footprints of the whole stacks are unchanged.

Use `prepare_tiled_windows` and `with_tiled_dependencies`. The other
dependency helpers and policies refuse an update. A graph with an update
may also contain ordinary GEMMs with BF16 or FP32 output and TPC
launches. Paired reductions are excluded. Run the complete
program with `run`, `run_sequence`, `run_streamed` or an unmarked sequence
profile. Every run stores the seed again before adding. Marker, worker
and split queue traces refuse such a program. A partial product is the
caller's to combine. One operation cannot both select a half and add.

To rewrite scratch storage within one graph, see
[ordered reuse](#ordered-reuse-of-scratch). A
rewrite can also start a new seed for later updates.

The [example](examples/dense_f32.rs) defaults to offline checks on
x86-64 Linux. From the workspace root, run

```sh
cargo run --locked --release -p g2cf-exec --example dense_f32 -- offline
```

The optional [add kernel](tpc/fp32-add.c) uses a pinned instruction
image. To check its text offline with the qualified TPC compiler, run

```sh
tpc-clang -march=gaudi2 -O2 -x c++ -c crates/g2cf-exec/tpc/fp32-add.c -o target/fp32-add.o
objcopy --only-section=.text -O binary target/fp32-add.o target/fp32-add.bin
target/release/examples/dense_f32 check-add target/fp32-add.bin
```

All other modes require the stock preflight, an exclusive device lease
and a separate process per run. Use `pilot` before `full` for products,
`strict-pilot` before `strict` for the strict type,
then `chain-pilot target/fp32-add.bin` before `chain target/fp32-add.bin`
for alternating TPC and MME operations. The paired comparisons use
`forward` and `reverse` for products, or `add-forward` and `add-reverse`
with the add text path for a dependent residual. `strict-forward` and
`strict-reverse` compare the two FP32 types.
`pages target/fp32-add.bin` compares offline page counts with the pages a
session keeps and places programs in a fragmented command arena.
`check-add` prints the same counts without a device.

## Resident compute graphs

Use `runtime::dag::DagSession` for repeated stock MME and TPC submissions.
Choose HBM and command capacity with `DagConfig`. Allocate data and stage
authenticated kernels in that session. Prepare each graph with explicit
predecessors. Dense, aligned subviews may cover adjacent producer slices
of the same element type. The graph rejects gaps and conflicting writes.
Keep the session and resources alive until every submission has drained.
Use selective download for readback.

### Reading results on the host

`download_range` returns a new vector. For large or repeated reads, use
`consume_range(buffer, offset, bytes, |piece| ...)`. It lends the bytes in
ascending pieces of `DagSession::READ_PIECE_BYTES`, with a shorter last one.
Copy what you need during the call: the next piece may already be on its
way. An error or panic from the closure ends the read after the transfer in
flight completes, and the session stays usable. A panic inside
`with_flights` with an outstanding ticket still taints it. A failed transfer
always taints the session. The [example](examples/host_reads.rs) runs
offline by default.

The runtime checks free capacity in the SCAL pool before reserving
HBM. It can fall back to multiple segments on fragmentation. For
a single large allocation, check `hbm_max_alloc()` before binding it.
Use `open_segmented` to set a segment limit. The H6 table has its own
allocation outside the caller's segments.

The standalone fixtures accept `--dag ADD`, `--dag-resident ADD SPECIAL H6`
or `--dag-slices PAIR`. Use a separate exclusive lease for each mode.
Build the packed pair with `crates/g2cf-exec/tpc/build-pair.sh target/pair.bin`.

### Uploading from worker threads

`DagSession::upload_buffers(count, bytes)` lends pinned buffers of up to 8 MiB
that any thread can fill. `upload_from(dst, offset, buffer, bytes)` sends one
without a host copy and returns while the transfer runs. The session owns the
buffer until the card has read it. Take it back with `uploaded`,
`wait_uploaded` or `finish_uploads`. Offsets and lengths need no alignment.
At most three transfers are in flight. Reads, programs and `upload_range` wait
for the uploads that they depend on.

Ask `upload_space` for the free pinned bytes first. A fresh session had room
for 59 buffers of 2 MiB. A request that does not fit allocates nothing. If a
buffer outlives its session, the card stays open until the buffer is dropped.
A refused `upload_from` returns the buffer in its `UploadError`. A failed
transfer taints the session.

On one busy server 4 GiB in 2 MiB buffers, filled by eight threads, took these
median times:

| Buffers | Earlier `upload_range` | `upload_range` | `upload_from` |
| ---: | ---: | ---: | ---: |
| 1 | 1,867 ms | 1,867 ms | 1,278 ms |
| 8 | 622 ms | 493 ms | 415 ms |
| 36 | 717 ms | 548 ms | 427 ms |

The documentation of `upload_buffers` has a complete loader. The
[example](examples/upload_buffers.rs) runs offline by default. Its `check` and
`time` modes need an exclusive card lease.

### Shared memory sizing

Set `DagConfig::shared_bytes` in 4 KiB units, starting at 256 KiB. The
default is 1 MiB. Use the smallest arena that fits the programs you
need to keep resident. The runtime reserves the entire request on open.

| MME | Offline check | Maximum | Additional setup |
| --- | --- | ---: | ---: |
| Stock | `validate()` | `MAX_STOCK_SHARED_BYTES` (128 MiB minus 8 KiB) | 8 KiB |
| Stock with a wide SCAL override | `validate_wide()` | `MAX_STOCK_WIDE_SHARED_BYTES` (224 MiB minus 8 KiB) | 8 KiB |
| Compact, Reports or SRAM B | `validate_compact()` | `MAX_COMPACT_SHARED_BYTES` (128 MiB minus 12 KiB) | 12 KiB |
| Compact, Reports or SRAM B with a wide SCAL override | `validate_compact_wide()` | `MAX_COMPACT_WIDE_SHARED_BYTES` (224 MiB minus 12 KiB) | 12 KiB |

The MME selection determines the limit, including when a caller supplies
an external NIC image. SCAL must provide one contiguous `hbm_shared`
allocation for the request and setup pages, even with segmented global
HBM. The whole mapping must fit ARC region 5. Offline validation cannot
establish how much contiguous space is available on the device.

Stage kernels before sizing the remaining command space. Each code window
uses 64 KiB, with up to 60 KiB of initial alignment padding at the top.
Inspect `total_command_pages()` and `free_command_pages()`. A single
program can still fail to fit if free pages are fragmented. Increasing
a request from 64 to 80 MiB adds 4,096 raw pages. This does not change
completion credits, graph limits or the number of descriptors in a list.

To size programs before opening the card, bind their nodes to placeholder
`Arena` spans and call `Dag::command_pages_upper_bound`. It covers one
command image under any policy. Add `Dag::TPC_NODE_PAGES` for each kernel
that needs H6. Put the totals in a `CommandFootprint` and use its
`shared_bytes()`. The sum is sufficient but can be much larger than the
pages kept after preparation.

For programs of `prepare_tiled_windows` and
`prepare_tiled_windows_reusing`, call
`Dag::tiled_window_pages(&nodes, &reuse, depth)` instead. It runs the
session's own encoder and returns the pages the program keeps. The stock
depth is 128, and an open session reports it as `completion_depth()`. The
count is exact for the addresses in the nodes. With placeholder addresses
it is an estimate, not a bound, so keep the sizes, order and alignment of
the real allocations. Nodes with kernels that need H6 are refused: use the
bound for those programs.

If a program does not fit, preparation returns an error that downcasts to
`PacketError::CommandSpace` and leaves the session unchanged. Release
prepared programs and try again.

For a stock arena above 128 MiB, point `SCAL_CFG_OVERRIDE_PATH` at
[`full-sram-wide.json`](full-sram-wide.json), or at
[`stock-sram-wide.json`](stock-sram-wide.json) for the stock SRAM openers.
For Compact, Reports or SRAM B, use
[`mme-sram-wide.json`](mme-sram-wide.json) in place of `mme-sram.json`.
A custom deployment selects the same pool with
`Overrides::set_wide_shared(true)`.
The file must match exactly. These are optional because every session then
has 96 MiB less `global_hbm`. A fixed request above 128 MiB without the
file fails before the device opens. Build larger plans with
`StockCommandPlan::new_wide`. SCAL's own 32 MiB pool shares the 256 MiB
ARC window, so 224 MiB is the most a session can address.

To choose the data size at open as well, offer complete `DagCandidate`s,
largest first, to `DagSession::open_choosing`,
`open_compact_mme_reports_choosing` or `runtime::custom::open_dag_choosing`.
The runtime opens the device once, reads both free pools and allocates the
first candidate that fits. It returns the session, the index and the
measured sizes. If none fits, the error lists those sizes. A failed
allocation is an error, and nothing smaller is tried.

#### Choose a complete set at load time

Size each candidate from the maximum simultaneously resident
`CommandFootprint`. Count a shared program or code window once. Obtain
counts from `session.command_footprint()` with matching encoding options,
bindings and shapes, or use conservative estimates. Include temporary
programs that coexist with retained work.

```rust
use g2cf_exec::runtime::dag::{CommandFootprint, DagSession, StockCommandPlan};

fn open(hbm_bytes: u64, budget: u64) -> Result<(DagSession, bool), Box<dyn std::error::Error>> {
    let required = CommandFootprint { command_pages: 640, kernel_windows: 3 };
    let optional = CommandFootprint { command_pages: 128, kernel_windows: 0 };
    let mut plan = StockCommandPlan::new(required, budget)?;
    let mut offers = vec![plan];
    if plan.try_include(optional)? {
        offers.push(plan);
    }
    let session = DagSession::open_planned(hbm_bytes, &offers)?;
    let use_optional = session.shared_bytes() > offers[0].shared_bytes();
    Ok((session, use_optional))
}
```

The byte budget covers the entire allocation, including setup. The
planner reserves worst-case alignment once and enforces the stock limit.
A refused group leaves the plan unchanged. Supply strictly increasing
arena sizes. If two sets fit in the same minimum arena, offer the more
useful one at that size. Each set must work independently.

The runtime chooses the largest offered size that fits the current free
bytes of `hbm_shared`. It leaves excess capacity free and returns an error
if the smallest set cannot fit or the selected allocation fails. Use
`open_stock_sram_planned` for the stock SRAM reservation, or
`runtime::custom::open_stock_dag_planned` with a separately validated
NIC image. Prepare only the selected programs. The session stays at that
size until close.

On one HL-225 with SCAL 1.24.2, stock MME and NICs and verified H6,
11 runs exercised every usable page across 64, 80, 96, 120, 127 and 127.9921875 MiB
requests. At the largest size, both SRAM profiles recovered all
32,750 usable pages. The fixture checked BF16 products, mixed FP32
chains across allocation boundaries, exhaustion, reuse and stale
handles. The tests measure capacity and correctness. External NIC
combinations need separate integration checks.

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

### Skipping empty tiles of an FP32 product

`CompactTrain::from_fp32(product, routes)` turns each tile of a checked
`Fp32Gemm` into a slot. For slot `s`, the host writes
`rows << 16 | s % count()` for a live tile or `0` for an empty one, and may
rewrite the words between runs. Empty tiles and clipped rows keep their
output bytes.

* Inputs are BF16 with dense `BLayout::Nk` B. The output is FP32.
* One train covers 1–64 equal tiles of at most 64 rows. See
  `Fp32Gemm::tile_shape`. Split taller products by rows.
* A and C pitches reach 65,536 elements. Larger ones return
  `PacketError::Pitch`.
* Only the image behind `DagSession::open_compact_mme_sram_b` accepts these
  runs. V5 programs refuse them.

On one HL-225, a 256 × 128 × 65,536 product took 37.6 µs with 8 of 64
tiles live, 79.7 µs with all live, and 78.9 µs as a packed stock list. Keep
the stock list when most tiles have work. All 60 output comparisons matched
on every byte. A or C in SRAM and routes written by a TPC are untested. The
`compact_tiles` example checks the plans offline.

### Slots of up to 128 rows

`CompactTrain::new` takes slots of up to `MAX_COMPACT_ROWS`, 128, rows. A
route word stays `rows << 16 | matrix`, or 0 for an empty slot. Slots above
64 rows read B once for all their rows and keep its storage order and every
pitch. Lists of up to 64 rows keep their encoding.

| Question | Answer |
|---|---|
| Shapes above 64 rows | N up to 1,024 at any K a train accepts, and N up to 4,096 with K up to 1,024 and no gaps in A. BF16 with K×N weights, FP8-143 with K×N or N×K. Other shapes return `PacketError::Job`. |
| Firmware | Dense K×N trains run on every accepted Compact image. Pitched and N×K trains above 64 rows need `CAP_COMPACT_ROWS_128`, which the current SRAM B image reports. |
| Still at most 64 rows | `CompactTrain::from_fp32`, and pitched and N×K trains in V5 programs. |

Choose the height from the live rows, since a slot has a fixed cost and
reads all of B. Median times on one HL-225 in microseconds:

| Product per slot | Live rows | 64 slots of 64 rows | 32 slots of 128 rows |
|---|---|---:|---:|
| BF16 2,048 × 1,024 | 32 × 128 | 158.0 | 101.7 |
| BF16 1,024 × 512 | 32 × 128 | 61.4 | 45.1 |
| FP8-143 2,048 × 1,024 | 32 × 128 | 92.2 | 63.8 |
| FP8-143 4,096 × 1,024 | 32 × 128 | 156.5 | 100.5 |
| BF16 2,048 × 1,024 | 32 × 64 | 92.0 | 92.0 |

`Gemm::with_short_rows()` offers the same mapping to other planners. The
`compact_rows` example checks the plans offline.

### Empty slots at the end of a list

The current Reports and SRAM B images complete a run of empty slots at the
end of a routed list with one packet per engine. A 64-slot list without live
slots took 27.0 µs instead of 37.8 µs in BF16. Full lists were no slower.
Outputs, completion objects and counters stay the same.

`CompactSetupPolicy::end_trains_early` controls it and is on by default. Set
it to `false` before you prepare a program to opt out. It has no effect on
images without `CAP_COMPACT_EARLY_END`, in pipelined lists with DMA between
the slots, in V5 programs, or when fewer than four empty slots follow.

A list loses time when a TPC program of its own publishes its route words.
Programs of four layers with six 64-slot lists each, change per list:

| Route words from | 48 live slots | 32 | 16 | 0 |
| --- | ---: | ---: | ---: | ---: |
| the host, FP8-143 | −0.5 µs | −3.0 µs | −7.2 µs | −11.4 µs |
| one TPC program a layer, FP8-143 | −0.5 µs | −2.3 µs | −5.1 µs | −8.3 µs |
| one TPC program a list, FP8-143 | +1.1 µs | +4.1 µs | +6.1 µs | +7.8 µs |
| one TPC program a list, BF16 | 0.0 µs | +1.7 µs | +3.7 µs | +7.8 µs |

So the default leaves out programs in which more than one list in six has such
a program. `end_fused_trains_early` adds them. Measure before you turn it on.

A host that writes control blocks itself sets
`CTRL_FLAG_COMPACT_EARLY_END` together with `CTRL_FLAG_COMPACT_BUCKETS`. It
then promises that all route words of a list are final before the first empty
slot is read.

## Compact completion reports

Select the session opener explicitly. All images use the
[Compact SRAM override](mme-sram.json). Keep the staged image private
to the process. A failed live check terminates the run.

| Image | SHA-256 | Both MME cores |
|:--|:--|:--|
| Original Compact | `ea2502fe92eb28deb6eb275d5452bf463209eed1b05de97644c40f94a73a2269` | `0x1ff` |
| Compact, GCC 16.2 | `f84ceac2e650360ee2fbf0182e28094df96d77142d39ab4eec4113089f76bcff` | `0x1ff` |
| Compact with SRAM B | `26d0a54ac45332447ad3ac15ba38553566539019c040168747dc87fdc6147993` | `0x7fff` |
| Compact with SRAM B, prior build | `bbd277507535dece55d1e35405271544efadf85b8a5c35acad4599891294a713` | `0x1fff` |
| G2R1 unified default (ARCv2 ASM + retained profiles + early list end) | `dca3b85620811966ad48de8a38e012b0b15af9c268b9440633087f37a33fda00` | `0x27ff` |
| G2R1 ARCv2 ASM without profiles (opt-out) | `41871b32a9e25e3dc91cbabb142bc327bf2eabbcb027b2291a9e026e52917e78` | `0x23ff` |
| G2R1 prior default without the early list end | `abcfd127b63ac2b985c24cb216f023143fa94d4f27f7c113450822e39751ba05` | `0x7ff` |
| G2R1 prior opt-out without the early list end | `fdb30fb85985d78f8e42a6d8ee955c420d2b8a70a92256c6c5c5d4b9d8fa3797` | `0x3ff` |
| G2R1 prior GCC 13.1 `-O2` with retained profiles | `94fb77845f2e5a23443d950b8314be0df42c25642f3727c142c85ce34973e506` | `0x7ff` |
| G2R1 prior GCC 13.1 `-O2` without profiles | `ff0373702979000347be001e8e23f8721648cb4aeb4d15c769dac179d762419c` | `0x3ff` |
| G2R1 sequential reads | `645661f15496ea5d652f0845f41354b6336c33255eb4c684fb3a76c38275585c` | `0x3ff` |
| G2R1 paired reads | `31d2ed263eed0dcb50c8677b93abf11983bd559a4ffc27a0ddf2a50fdda25a8f` | `0x3ff` |
| G2R1 direct offset | `eb97c311e8fab444fc061b9aa6c33b319b7c62da64b9dc8256a6fd94cd434506` | `0x3ff` |
| G2R1 deferred waits | `6607b9e1911ac06528fed9d7e7a7f79ceb7ac72954a9e3ef1698615feaadcbf7` | `0x3ff` |
| G2R1 deferred waits and profiles | `a4b305f4ca1ef57a73af2c7d13889b5bb3c4496629334d494ff2a6bf68c95d0e` | `0x7ff` |

`DagSession::open_compact_mme` accepts both `0x1ff` builds.
`DagSession::open_compact_mme_sram_b` accepts both SRAM B images.
`DagSession::open_compact_mme_reports` accepts the listed G2R1 images. Use
the unified default build (`dca3b856…`), which includes the retained
profile selector and the early list end. The no-profiles build
(`41871b32…`), the prior builds and the seven older G2R1 images remain
accepted. The image controls initial command
fetch order. Sessions start with serial MMIO. For parallel MMIO,
call `set_parallel_mme_readback(true)` on an idle owner with two CPUs.

A Compact session starts with `CompactSetupPolicy::default()`. It
selects retained profiles with the fast handshake where the image
offers them, shares one table between programs whose Compact records
are identical, carries verified idle state between programs and ends lists
early where the image can. Call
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

The order of independent nodes also decides which lists can overlap.
`Launch::starts_list_after(previous)` reports whether two TPC launches need
separate lists, so you can plan node order around it.

### Ordered reuse of scratch

A stock tiled graph or a mixed pipeline can rewrite storage that you declare
as scratch. For
example, a producer and a consumer can pass a long input through two SRAM
slots in turn. All other bytes keep single assignment.

```rust
let program = s.prepare_tiled_windows_reusing(&[slot], |bind| {
    bind.with_tiled_reuse(nodes, &[slot])
})?;
```

- Add an `after` edge from each last reader of the old contents to the
  operation that rewrites them. Every earlier reader and writer must be an
  ancestor of the rewrite. These edges are never inferred, and a missing one
  is refused.
- The rewrite must contain each earlier read or write that it touches. It
  cannot read the bytes it writes.
- Later readers depend on the newest write. Their edges are inferred as
  usual.
- Each declared span must lie inside one data buffer of the session. Pass
  the same spans to both calls, because preparation repeats every check.
- For programs with Compact MME trains, use
  `prepare_tiled_mixed_pipeline_reusing`. A train may read `A` or `B` from a
  reused span. Its output, its route words and routed FP32 products may not
  touch one. `examples/mixed_bank_reuse.rs` shows two alternating SRAM banks.

### Sparse counter checks

By default every run reads all eight private SOBs after the drain. On one
HL-225 host that read took a median of 9.39 µs per program. With many short
programs you can opt in to fewer reads.

```rust
s.set_sob_audit_interval(std::num::NonZeroU32::new(64))?;
```

Each run then reads only the counters it signals and still requires their
exact values. With an interval of 64 the reads fell to a mean of 0.71 µs per
program. All eight are read at least once per interval and by `audit_sobs`.

The mode is off by default because it reports an unexpected signal on any
other counter late, at the next full read. Call `audit_sobs` before
the host uses device results. It needs selective clearing, which is on by
default. Flights always read every counter.

## Sequence measurements

Use `DagSession::run_sequence_profiled` for host phases on unchanged resident
programs. Use `run_sequence_traced` for additional rank-zero QMAN markers.
Both execute the sequence once. Tracing requires a free 4 KiB command page
at the end of the pool per occurrence, including repeats. The reported
`wall` excludes staging and readback. Device spans and gaps are 50 MHz
ticks on the tested HL-225. They include scheduling and waits. They do
not measure per-engine utilization.

### Timing individual windows

Use `run_window_timeline(&programs)` for the original resident commands.
It returns the sequence profile and a host record for every synchronous
window. `submitted` and `completed` are offsets from `trace.started`.
Their difference includes the doorbell and the completion check.
`dispatches` is a half-open range in the program's `dispatch_map()`.
`program` is the occurrence index, so repeated handles remain distinct.

For a selected step use `run_queue_timeline(&mut plan)` with a plan
from `prepare_queue_trace`. It returns the host records and per-dispatch
queue coverage from that same execution. Release the plan after use.
Each method executes once and advances state. Keep the caller's run, step
and invocation IDs with the result. Host time and QMAN ticks have
different origins. A queue may wait, and a gap between windows includes
host checks. Neither establishes physical engine utilization.

These paths are opt-in because of host bookkeeping, extra command pages
for marked traces and marker readback. The [example](examples/window_timeline.rs)
runs offline by default. Its `--live` option requires an exclusive stock
full-SRAM session. Refill inputs and use ordinary, unmarked calls when
comparing performance.

```sh
cargo run --locked -p g2cf-exec --example window_timeline
```

### Ranking saved queue intervals

The optional [queue report](../../scripts/queue_report.py) uses the Python 3
standard library. It reads one `write_workers_tsv` export at a time. Keep
the device and host clock brackets, graph metadata and request ID with
each file. Use the report from the same call that advanced your program.

```rust
use g2cf_exec::runtime::dag::{DagSession, PreparedDag};

fn measure(
    s: &mut DagSession,
    programs: &[&PreparedDag],
    out: &mut impl std::io::Write,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut plan = s.prepare_queue_trace(programs)?;
    let measured = s.run_queue_timeline(&mut plan);
    let released = s.release_queue_trace(plan);
    let sample = measured?;
    released?;
    let trace = &sample.trace;
    let capture = &trace.capture;
    eprintln!("device {:?}, host ns {:?}", capture.device_ticks, capture.host_ns);
    eprintln!("--workers {} --dispatches {} --span {}",
        capture.queues.workers.len(), trace.dispatches.len(),
        capture.queues.coverage.span_ticks);
    trace.write_workers_tsv(out)?;
    Ok(())
}
```

From the workspace root, use a fresh file per capture. Supply the printed
counts and tick span to detect incomplete exports. For example, the
wrapping clock test has 54 workers, four marked dispatches and 20 ticks.

```sh
python3 scripts/queue_report.py workers.tsv --workers 54 --dispatches 4 --span 20
python3 scripts/queue_report.py workers.tsv --json
python3 -B scripts/check_queue_report.py
```

`exclusive` counts ticks covered only by one marked dispatch. Its sum
plus shared and uncovered ticks equals the first-to-last marker span.
`end_gap` compares the last rank timestamp of each participating engine
in a dispatch. A single engine has no such comparison. The JSON output
includes tied last ranks and tick offsets from the earliest marker.
Queue intervals include waits and inactive ranks. End gaps may overlap
other work. Neither identifies physical utilization or recoverable time.
An export alone cannot prove freshness or completeness.

### Queue entry waits

For a resident graph, `split_queue_trace_pages` checks eligibility and
counts the command space needed per occurrence. Prepare the trace once
and call `run_prepared_split_queues` for each measured replay.

```rust
use g2cf_exec::runtime::dag::{DagSession, PreparedDag};

pub fn trace_entry(session: &mut DagSession, graph: &PreparedDag)
    -> Result<(), Box<dyn std::error::Error>>
{
    let pages = graph.split_queue_trace_pages()?;
    let mut plan = session.prepare_split_queue_trace(&[graph])?;
    assert_eq!(plan.command_pages(), pages);
    let result = session.run_prepared_split_queues(&mut plan);
    session.release_split_queue_trace(plan)?;
    for worker in result?.queues.workers {
        println!("{:?} rank {} entry {} ticks, remaining {} ticks",
            worker.envelope.engine, worker.rank, worker.wait_ticks,
            worker.post_fence_ticks);
    }
    Ok(())
}
```

Each active queue has an outer interval. A rank with a static dependency
also records an interior timestamp after its own entry fence and any
counter adjustment. In `SplitQueueProfile`, `envelope_coverage` includes
the entry wait and `post_fence_coverage` excludes it. Both include queue
overhead. Physical engine activity and idle time remain unknown.

This opt-in diagnostic adds timing overhead. It requires one ordinary
work descriptor per list, full TPC grids and at most one compute eDMA
stage with all five ranks active on every row. Compact, virtual waits,
later gates and idle ranks fail before trace staging. Use the two-marker
`prepare_queue_trace` for broader graphs. For offline preflight with the
authenticated BF16 add fixture use `g2cf-queue-trace --entry ADD.bin --verify-offline`.
For the three live serial controls, use stock workers, the full SRAM
configuration and an exclusive lease. Replace `--verify-offline` with
`--single`, `--forward` or `--reverse`. The checker compares the marked
work lists. It leaves static synchronization relays outside the intervals.

For a dispatch without dependencies, use `--independent` and
`--independent-reverse`. An HL-225 recorded three-way queue overlap
in all 180 scored marked captures across three processes. In the two
runs with complete call timing the split path added a median 34–35 µs
per call, including the marker download. The 50 MHz clock has a
20 ns unit, with observed marker steps of 80 ns in these captures.

## Checked TPC special functions

`KernelSpec::authenticate` scans full and paired compressed Gaudi 2 bundles.
It refuses a text that [loses a register write](#kernels-that-lose-a-register-write).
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

## Kernels that lose a register write

HL-225 runs this pair without a fault and with a wrong address:

```text
mov.i32 S0, S24;  nop; nop; nop      // S0 gets a new address
ld_l_v auto_inc=1 V4, S0; nop; ...   // loads from the old one
```

`tpc-clang` can emit it, and a pinned digest does not protect against it.
The write of Sn is lost when the next instruction is `ld_l_v` or `st_l_v`,
or a `low` or `high` form, with `auto_inc` through Sn and both of these hold:

1. The first instruction writes a scalar register from the load slot (`mov`,
   `ld_l` or `ld_g`) or by an `auto_inc`. This can be the write of Sn or
   another one beside a scalar-unit write of Sn.
2. The first instruction leaves the number n in the slot that the second one
   uses. An empty slot counts as 0, so S0 is the usual victim. A local vector
   access through Sm leaves m.

Accesses without `auto_inc` and consecutive increments in one slot are right.
Put any instruction between the two, or drop `auto_inc`. The two halves of a
compressed word, loop back edges and loop exits count as neighbours. Jumps
are not followed.

`KernelSpec::authenticate` returns `PacketError::StaleAddress` with the
register and both byte offsets. `Kernel::stale_addresses` lists every pair.
Check raw texts or ELF objects before you update their pins:

```sh
cargo run --locked -p g2cf-exec --example stale_scalar -- scan kernel.o other.bin
```

The check found every lost write among 6,994 cases on one HL-225. It also
refuses a loop exit that would be right after two or more passes, because
the text does not show the count.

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
| ROT axes | [rot-axes.json](rot-axes.json) | `g2cf-rot --axes-preflight` | All eight orientations on Queue 0, including tiled interleaved images |
| PDMA TX FP32 ADD | [pdma_tx_receipt.json](pdma_tx_receipt.json) | `g2cf-pdma --preflight-fp32-add` | One H2D FP32 addition followed by an ordinary transfer |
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
distinguishes direct, Queue 0 and axes images and checks both ranks.
The Queue 0 image requires a fresh, exclusive completion group.

### Local byte exchanges

[LocalExchange](src/collective/exchange.rs) packs
byte slices for broadcast, gather, scatter, all-gather and all-to-all
on **one device**. Use `model` without hardware or run the same plan
through [Profile::with_exchange](src/runtime/collective/group/exchange.rs)
with the eight-role or 15-role copy profile. Each participant owns a
slice in one HBM allocation. No NIC port, peer or network route is opened.

```rust
use g2cf_exec::collective::LocalExchange;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The size matrix is sender-major. A zero skips a transfer.
    let plan = LocalExchange::all_to_all(2, &[2, 1, 0, 1])?;
    let data: [&[u8]; 2] = [b"abc", b"d"];
    let wanted = vec![b"ab".to_vec(), b"cd".to_vec()];
    assert_eq!(plan.model(&data)?, wanted);

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if std::env::var_os("G2CF_RUN_LOCAL_EXCHANGE").is_some() {
        use g2cf_exec::runtime::collective::Profile;
        let profile = Profile::Collective { copy: true };
        let got = profile.with_exchange(plan.arena_bytes(), |queue| {
            queue.run(&plan, &data)
        })?;
        assert_eq!(got, wanted);
    }
    Ok(())
}
```

The example uses the eight-role configuration. Set
`G2CF_RUN_LOCAL_EXCHANGE` only inside an exclusive lease after preflight.
Choose `Profile::StockNic { copy: true }` for the combined configuration.
One callback can run multiple plans. Reserve the largest `arena_bytes()`
and check `remaining_copies()` before each call. A session admits up to
32,767 three-worker copies. That limit is tested offline. The largest
live session below used 555. The plan also limits the logical size matrix
to 32,767 cells and the page-rounded arena to 8 MiB.

* Each nonempty piece uses at least three 128-byte blocks, split
  across the three workers. Sources and destinations have separate
  storage with at least 128 bytes of guard space between them.
* Broadcast and all-gather forward the previous destination after all
  ranks retire. The packet addresses and completion order establish
  forwarding. A read directly from the origin would produce identical
  output bytes. All-to-all sends the nonempty cells directly. Gather
  and all-gather concatenate in sender order. The host packs the input
  and unpacks the output. It does no intermediate forwarding.
* The owner checks the complete arena twice with different staging
  fill patterns before the first copy and again after the last.
  It derives expected bytes from the original input, including padding,
  guards and unused space. Each aligned guard word depends on its
  position so a copy extending one block into the next guard is visible.
  Invalid input lengths consume no receipt.
  A transfer or verification failure closes admission for that session.

Run `g2cf-collective exchange-audit` offline. After the profile's
preflight, use `--exchange-sweep --copy` or `--exchange-sweep --all --copy`
under an exclusive lease. Each sweep checked 555 copies and 619,048
output bytes. Use `--exchange-limit` in place of `--exchange-sweep` to
check the maximum arena with 4,194,048 output bytes.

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

### Host-to-HBM FP32 addition

The trial uses the [dedicated patch](pdma_tx_receipt.json), ordinary
direct RX and a separate TX image. Run
`g2cf-pdma-check --tx-reduce-receipt --tx TX.bin` to check the TX
container offline. Run `g2cf-pdma --preflight-fp32-add` to check the
runtime and both image hashes before opening a device.

**Interruption risk.** Limit this trial to a supervised exclusive lease.
A stall or forced teardown can leave the write-reduction setting enabled.
Ordinary workers do not clear it on startup. Only clean completion has been
qualified. If the owner is lost mid-trial, suspend reuse until the hardware
owner verifies recovery and ordinary copy behavior.

With an exclusive lease, `g2cf-pdma --fp32-add` checks one case.
`--fp32-add-sweep` checks multiple sizes. The owner verifies the
data receipt, the separate clear receipt and an ordinary copy after
the addition. Both receipts must settle before reuse. The
[wire contract](src/pdma/reduce_receipt.rs) admits one aligned,
unfragmented FP32 H2D operation into HBM. Queue reductions, casting,
strides, gates and other destinations are outside this trial.
Existing direct and stock-queue commands keep their original profiles.

### Measured weight staging

If a graph uses a weight once, start with direct HBM. Reusing a large
operand in several products can repay the cost of a fresh eDMA copy.
Measure the same graph with your input sizes and wait policy. Include
the copies and completion checks in the timed interval. Allocate SRAM
scratch through the same session.

1. Build ordinary MME and TPC nodes in execution order with any required
   control dependencies. For direct HBM, call `b.stage_weights(nodes, &[])`
   in `prepare_long_pipeline`. For each staging candidate, call
   `b.stage_weights(nodes, pairs)` in `prepare_edma_pipeline`.
2. Warm and time the alternatives in alternating orders. Check outputs
   and guard regions, then release the calibration plans. Exclude
   unstable results before selecting the production plan.
3. Use `prepare_weight_staging` with the original nodes. It infers data
   edges, checks the bindings of every candidate and builds only the
   winner. A tie favors direct HBM, then the first candidate. Every
   run of a staged plan recopies the selected inputs. For residency
   across separate calls, see `WeightPlacement`.

```rust
use g2cf_exec::{
    arena::Span,
    packets::dag::Node,
    runtime::dag::{DagSession, PreparedDag, WeightStaging},
};
use std::{error::Error, time::Duration};

fn prepare_measured(
    session: &mut DagSession,
    nodes: Vec<Node>,
    source: Span,
    scratch: Span,
    direct: Duration,
    staged: Duration,
) -> Result<PreparedDag, Box<dyn Error>> {
    let pair = [[source, scratch]];
    let choices = [WeightStaging { bindings: &pair, elapsed: staged }];
    session.prepare_weight_staging(direct, &choices, |_| Ok(nodes))
}
```

Each candidate supplies one or two independent `[HBM B, SRAM scratch]`
pairs. Use the exact read-only B span and an unused span of equal size.
Matching B inputs move together. For a pitched matrix, end both spans at
the last logical element and match all row views. The copy skips row
padding. Row bytes and pitch must be multiples of 128, and at most 1,280
pitched rows are supported. Only ordinary supported pipelines qualify.

The [example](src/bin/edma/staging.rs) uses a median and at least 20
paired wins over HBM in 30 rounds. On one HL-225, for two 8 MiB BF16
weights and 24-row products, direct HBM won at one use of the second
weight. At 19 uses, staging only that weight saved 10.71–11.75% of
graph wall time across four runs. No reuse threshold is built in.
With the stock compute scheduler, the full SRAM configuration and an
exclusive device lease, run `g2cf-dag-edma --staging ADD.bin 19` using
the BF16 add kernel. Repeat with `--reverse` and with `--spin` before
the optional `--reverse`.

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

The default sends each phase's image lanes and table page in one PDMA
batch. The 21-image sweep took 1,789.17 ms at the median on an HL-225,
down from 2,052.99 ms before the host and transfer changes. The new
host code with separate transfers took 1,811.09 ms. Each arm ran once
in each of the six possible orders after warmup. All arms checked both
128 KiB lanes and the full 4 KiB page before and after every job.
Use `queue.set_transfer_batching(false)` before checking the remaining
budget, or run `g2cf-rot --queue-images --separate-transfers`.

### Eight image orientations

Use this profile when the `rot-axes` worker is available. Give the
caller the orientation value and already decoded pixels. The
[orientation enum](src/rot/axes.rs) accepts EXIF values 1 through 8.
For descriptor tables, convert with `wire_code` and `from_wire`.
The descriptor field has a different numbering convention.

```rust
use g2cf_exec::rot::{ImagePlan, Orientation};
use g2cf_exec::runtime::rot::with_axes_queue;

pub fn orient(rgb: &[u8], tag: u8) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let plan = ImagePlan::oriented(641, 479, 3, 1928, Orientation::try_from(tag)?)?;
    assert_eq!(plan.jobs(), 16);
    with_axes_queue(|queue| queue.rotate(&plan, rgb))
}
```

Use `g2cf-rot axes-audit` offline. For hardware, use the axes
patch and image, the stock compute scheduler and `--axes-preflight`.
`--axes-images` checked all eight transforms on seven shapes on an
HL-225, including 1080p RGB. All 59,748,424 bytes matched. An
independent plane sweep with `--axes-sweep` checked 7,680 paired
jobs with both dense and padded pitches. For caller-defined plane
placement, use `OrientedPlane` and `Queue::submit_oriented`.
Some orientations require an extra source guard row or host channel
reordering. One-pass half turns are the default on the axes profile.

On the 21-image rotation workload, `--axes-rotations` took 1,337.42 ms
at the median. The same worker with `--axes-rotations --two-pass`
took 1,790.73 ms. The original Queue 0 worker with `--queue-images`
took 1,790.49 ms. Each ran 12 times after warmup. All 22,405,659 bytes
matched every time. The one-pass half turns reduced the total number of
paired jobs from 537 to 402. Both directions of quarter turn already
use one pass.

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
headers and register planning. `trace::activity::coresight` parses offline
captures and supports opt-in live CoreSight common-clock hardware activity
tracing via `runtime::coresight` and `g2cf-queue-trace --coresight`.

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
| ROT axes | `eng_g2cf_rot_axes.bin` | `3b310ac5c72b943b5c5a31b43d2b2e60ceaf0771395a9f6272109c4fae4970d2` |
| PDMA TX FP32 ADD | `eng_g2cf_pdma_tx_reduce_fp32_add_receipt.bin` | `b97c20142f7254419d3f60b6bd779510999c6356748bedd01941b8f926f80e85` |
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
