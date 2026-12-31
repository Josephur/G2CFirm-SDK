# G2CFirm SDK

Three Rust crates for Intel Gaudi 2. The workspace builds offline with Rust
and Cargo. It has no external Rust dependencies.

| Crate / Dir | Purpose |
| --- | --- |
| [g2cf-proto](crates/g2cf-proto) | `no_std` firmware ABI types, control blocks, register definitions and validation |
| [g2cf-mme-desc](crates/g2cf-mme-desc) | `no_std` MME descriptor construction for BF16, FP8 and native FP32 GEMMs |
| [g2cf-exec](crates/g2cf-exec) | Direct-SCAL memory plans, command encoding and an opt-in Linux x86-64 runtime |
| [include](include) | Frozen C11 / assembly-safe MME firmware ABI headers (`g2cf_mme_abi.h`, `g2cf_mme_report_abi.h`, `g2cf_mme_profile_abi.h`) |

## Build with OpenRattle

The same three library sources build natively on Linux x86-64-v3 with glibc, Python 3 and a C11 compiler. The SDK checks the [source, compiler and standard library pins](scripts/openrattle_pin.py). If you have a matching build, set `RATTLE_HOME` to the `rattle` directory inside the checkout and skip the bootstrap.

For a clean build, install Git, GCC, rustup, Bash, GNU coreutils and Bazelisk as `bazel`. Keep the sibling AnTT and x86 model sources in the checkout. Run these commands from the SDK root. The bootstrap needs network access, about 32 GiB of memory and several hours on a typical workstation. See the [compiler build instructions](https://github.com/openrattleorg/rattle/blob/3d22193931f0e99a0a9a245365735cbd0e3807e6/rattle/README.md#building-from-source).

```sh
src=$(mktemp -d)
git clone https://github.com/openrattleorg/rattle.git "$src/openrattle"
git -C "$src/openrattle" checkout --detach 3d22193931f0e99a0a9a245365735cbd0e3807e6
export RATTLE_HOME="$src/openrattle/rattle"
(cd "$RATTLE_HOME/../antt" && rustup target add x86_64-unknown-linux-musl)
(cd "$RATTLE_HOME" && ./bootstrap.sh)
(cd "$RATTLE_HOME" && bazel build --//bazel:rattle=//:bootstrapped --output_groups=code \
    //library/core //library/os //library/access //library/heap \
    //library/global //library/alloc //library/std)
```

Build the SDK in a new directory. The offline adapter test also uses stable Rust and GNU objdump.

```sh
work=$(mktemp -d)
python3 -B scripts/check_sdk_host.py
python3 -B scripts/openrattle_sdk.py "$work/sdk" --all-tools
```

Omit `--all-tools` to build just the libraries and the two offline clients. Use `--tool NAME` to include a particular command. The driver checks the compiler and standard library, builds the protocol, descriptor and execution crates, then runs the reservation and host contracts before publishing the directory. It never runs a device command.

Every compile pass uses a private copy of the SDK inputs. A full build requires the complete command list in the driver. Links, special files, unreadable inputs or a changed source inventory fail the build. The compiler and its tools resolve relative paths in `CC` and `PATH` from the checkout root. The manifest identifies the copied inputs, and the checkout remains editable.

Use the library interfaces, bodies, exports and objects from one build. Link the generated imports with `g2cf_exec_host.o`, which implements the Linux signal, child process and store fence boundary. The [driver](scripts/openrattle_sdk.py) shows the order. Verify the source and artifact hashes in `sdk.json` against a trusted build. This host image uses `--unproved`. Offline checks provide no device qualification or firmware change.

Applications can inspect the memory required by a DAG before opening a session. The [reservation contract](crates/g2cf-exec/tests/reservation.rs) exercises the planner and descriptor encoding. Use `Deployment::run` to launch a client with the staged firmware settings on both native and Cargo builds. The parent keeps its own environment.

## Use from Cargo

Choose a reviewed SDK commit. From your application's directory, pin all
required crates to the same full Git revision. For example, if `SDK_REV`
contains that revision, run

```sh
cargo add --git https://github.com/Josephur/G2CFirm-SDK --rev "$SDK_REV" g2cf-proto g2cf-mme-desc g2cf-exec
```

Commit the resulting manifest and lockfile. The SDK repository has its own
history. Use the SDK commit ID in Cargo, even when selecting a snapshot by
its upstream source revision.

## Verify a checkout

From the workspace root, run

```sh
cargo test --workspace --locked --offline
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo doc --workspace --no-deps --locked --offline
cargo run --locked --offline -p g2cf-exec --example fp8_pipeline
cargo run --locked --offline -p g2cf-exec --example dense_f32 -- offline
cargo run --locked --offline -p g2cf-exec --example long_kn -- offline
cargo run --locked --offline -p g2cf-exec --example fp8_rows -- offline
cargo run --locked --offline -p g2cf-exec --example host_reads -- offline
cargo run --locked --offline -p g2cf-exec --example upload_buffers -- offline
cargo run --locked --offline -p g2cf-exec --example shared_rows -- offline
cargo run --locked --offline -p g2cf-exec --example fp32_panels -- offline
cargo run --locked --offline -p g2cf-exec --example stale_scalar -- offline
cargo run --locked --offline -p g2cf-exec --example window_timeline
cargo run --locked --offline -p g2cf-exec --example compact_tiles -- offline
cargo run --locked --offline -p g2cf-exec --example compact_rows -- offline
cargo run --locked --offline -p g2cf-exec --example compact_windows -- offline
cargo run --locked --offline -p g2cf-exec --example fp32_tiles -- offline
cargo run --locked --offline -p g2cf-exec --example host_compile -- offline
cargo run --locked --offline -p g2cf-exec --example idle_table -- offline
cargo run --locked --offline -p g2cf-exec --example table_pool -- offline
cargo run --locked --offline -p g2cf-exec --example refused_route -- offline
cargo run --locked --offline -p g2cf-exec --example card_exchange_two
cargo run --locked --offline -p g2cf-exec --example card_exchange_four
cargo run --locked --offline -p g2cf-exec --example card_exchange_eight
cargo run --locked --offline -p g2cf-exec --example dynamic_bases
cargo run --locked --offline -p g2cf-exec --bin g2cf-rot -- audit
cargo run --locked --offline -p g2cf-exec --bin g2cf-rot -- image-sweep
cargo run --locked --offline -p g2cf-exec --bin g2cf-rot -- axes-audit
cargo run --locked --offline -p g2cf-exec --bin g2cf-collective -- exchange-audit
cargo run --locked --offline -p g2cf-exec --bin g2cf-dec -- sim-pilot
```

These checks require no card, firmware images, SDK installation or device
permissions. On-device execution requires compatible runtime libraries,
an exclusive accelerator lease and a successful preflight. See the
[execution guide](crates/g2cf-exec/README.md) before using the runtime.
The TPC, eDMA and scheduler firmware fixtures are experimental.

The minimum toolchain is Rust 1.87. The two `no_std` crates also check
on bare-metal AArch64. Offline planning, including the MME context replay
validator, builds on AArch64 Linux. Direct-SCAL execution targets Linux
x86-64. On dynamically linked Linux x86-64 with glibc, the loader tests
use a C11 compiler (`cc` or `CC`) to build temporary test libraries.
They need no vendor installation or hardware.

## Snapshots

### Authoritative per-DAG and session SRAM footprint (`SramFootprint`, `#265`)

- Added `SramFootprint` (`capacity_bytes()`, `used_bytes()`, `high_water_bytes()`, `free_bytes()`, `is_empty()`, and `peak(other)`) in `g2cf_exec::packets::dag` (re-exported in `g2cf_exec::runtime::dag` and `g2cf_exec::runtime::dag::session`), computed authoritatively during `Dag` validation from the merged union of validated MME, TPC, eDMA, `CompactTrain`, and exchange SRAM access intervals (zero firmware changes, zero per-step card access).
- Added `Dag::sram_footprint()`, `PreparedDag::sram_footprint()`, `DagSession::sram_allocated()`, and `DagSession::prepared_sram_peak()` (tracking per-slot footprints across prepare, release, and `reset_programs()`).
- Previous snapshot: `61c11cd` (upstream `ec54fdd6`).

### Bounded `ST_TNSR` partial stores vs `ST_TNSR_SQZ` fail-closed scan (`#263`)

- Replaced the overly broad `.tpc_metadata` `partialStore != 0` rejection with a TPC `.text` VLIW instruction scan (`tpc/scan.rs` + `Kernel::binary` / `Kernel::elf`) that fails closed with `PacketError::SqueezeStore` on `ST_TNSR_SQZ` (Store-slot opcode `0x16`) across both uncompressed 256-bit and compressed 128-bit memory slots while allowing ordinary bounded `v_*_st_tnsr_partial` (`ST_TNSR` opcode `11` + `SW_PARTIAL`) objects with non-zero `.tpc_metadata` `partialStore`.
- Added `tpc::tpc_metadata_partial_store(metadata)` to inspect the `.tpc_metadata` `partialStore` bitmask (`u16` at bytes `42..44`), while `check_tpc_metadata` validates structural length (`>= 44` bytes).
- Previous snapshot: `d186dcb` (upstream `be2d312d`).

### `CompactTrain::fp32_with_layout` and `open_compact_mme_sram_b` session parity

- Added `CompactTrain::fp32_with_layout` (`Input::Bf16`/`Fp8_143`, `BLayout::Kn`/`Nk`, user HBM or device `SRAM-B` strided weight banks, 4-byte FP32 `C` output, `rows <= 64` or `128` via `Fp32Gemm::is_short_rows`, multi-tile `n.div_ceil(tile_width)` including narrower final tail column tiles, column-tile-outer / logical-slot-inner WD ordering collapsing `run_records()` to `col_tiles`, and `SRAM-B` `reuse` compatibility) with zero firmware binary changes.
- Added `DagSession::open_compact_mme_sram_b_segmented` and `open_compact_mme_sram_b_choosing`, admitted `Images::DagCompactSramB` (`caps = 0x7fff`) across joined `mme-sram-net.json` and 224 MiB `mme-sram-net-wide.json` exchange sessions, and verified `set_mme_completion_reports(true)` parity.
- Previous snapshot: `71cb34b` (upstream `62077b88`).

### Per-launch dynamic base registers, multi-process `ExchangeParticipant`, `g2cf-mme-desc` SRAM/short-row/B-stationary, and `.tpc_metadata` `partialStore` guard

- Added engine-agnostic per-launch dynamic base registers on `PreparedDag` (`g2cf_proto::qman` `QMAN_WR64_BASE_ADDR0..15` + `WREG64_SHORT`/`WREG64_LONG` + H6-3262 `QmanDelay`, `DynamicDagBinder`, `DagSession::prepare_dynamic*`, `run_with_bases*`, `run_sequence_with_bases`, and `examples/dynamic_bases.rs`) with zero firmware changes.
- Added multi-process per-rank `ExchangeParticipant` + `RankConnectInfo` + `LiveSingleRankFabric`, `224 MiB` wide joined `hbm_shared` (`compute-net-wide.json` / `mme-sram-net-wide.json`), Compact MME completion reports and `CompactSetupPolicy` / `prepare_tiled_windows_reusing` across `join_ready()`, and raised `MAX_EXCHANGE_BYTES` to `64 MiB`.
- Allowed valid Gaudi 2 SRAM VAs on `DenseF32Batch` operands, generalized `Fp32Gemm::or_short_rows` (`Rows::Short` + `out_roi = 256` fix when `short && loops > 1`), and added opt-in B-stationary full-`M` hardware walks (`MAX_SB_LINES`, `MAX_SB_REUSE`, `Rows::BStationary`, `Gemm::*_b_stationary`).
- Added fail-closed `.tpc_metadata` `partialStore != 0` (`ST_TNSR_SQZ`) guard in `g2cf-exec` TPC kernel loading and DAG validation (`allow_partial_store()` opt-in).
- Previous snapshot: `9cf8d46` (upstream `dd30c91e`).

### Standalone Direct-SCAL V1 MME (`MODE_INDEXED` and `MODE_ROUTED`) checks

- Added `g2cf-direct --mme-v1`, `--mme-v1-preflight`, and offline `--mme-v1-check` plus `Train::stock` so callers can exercise V1 `MODE_INDEXED` and `MODE_ROUTED` (including `0xFFFF` and `ENTRY_SKIP_NULL_DESC` skips, asymmetric per-engine addresses, and passthrough restore) directly through Direct-SCAL with zero external runtime dependency.
- Previous snapshot: `0b5d0ef` (upstream `1d3a6924`).

### Frozen MME C ABI headers, caller-accepted `libhl-thunk.so` digests, and `DagSession::is_tainted()`

- Added the three frozen MIT/Apache-2.0 MME ABI headers under `include/` (`g2cf_mme_abi.h`, `g2cf_mme_report_abi.h`, `g2cf_mme_profile_abi.h`), giving C/C++ and assembly callers the same public wire/DCCM ABI surface as `g2cf-proto`.
- Added `runtime::accept_thunk_builds` so callers can explicitly allowlist their own verified `libhl-thunk.so` SHA-256 digests alongside the stock library.
- Added `DagSession::is_tainted()` so callers can tell whether a DAG session is tainted without parsing error strings.
- Checked active ports once more after the teardown abort deadline in multi-card exchange teardown, checked the last byte and padding of pitched DAG views, and verified clean-snapshot C, Rust, and OpenRattle client builds.
- Previous snapshot: `e7b6d68` (upstream `b2feb3d6`).

### Held cards in the probe tools and earlier rotator refusals

- `g2cf-net` with `nic-prog-check`, `nic-qprobe` or `order-stress` keeps its
  device mappings until the process exits when a queue did not drain (exit
  code 4). `order-stress` then also leaves its monitors and SOBs alone.
- A rotator queue refuses an orientation that its worker image does not
  implement before it allocates the output. It used to refuse while encoding
  the first job. The queue keeps its staging buffers when an input is refused.

Existing signatures, command streams and firmware image pins are unchanged.
These changes were checked on the host only.

The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/d12a6f04f8ef96d1d6a089a3a9692354bc4be8de)
corresponds to upstream revision `dc704cc`.

### Session budget breakdown and undrained exchanges

- `DagCandidate::breakdown(profile, resident)` reports the pool requirements
  of a session, the contents of its command arena and the limits that apply.
  It opens no card. Ordinary DAG opens take their sizes from the same
  calculation. Exchange sessions and planned opens differ, as `DagProfile`
  explains. Allocation sizes, limits and errors are unchanged.
- The standalone `g2cf-net prog-exchange` keeps its device mappings until the
  process exits when the cards did not drain (exit code 4). It used to
  release them. A failed close after a run that passed now fails the command.
- `g2cf-net prog-exchange --chain` runs exchanges whose sends depend on the
  previous receive. See `--help`.

Existing signatures, command streams and firmware image pins are unchanged.
On HL-225 cards, the allocations of stock, planned and segmented Compact
sessions and of a two-card exchange session were identical before and after
the change. The undrained path and `--chain` were checked on the host only.

The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/2c6db6be)
covers upstream `922cfbe`.

### Plain DAG overrides

Write `g2cf_exec::runtime::dag_override(image, wide)` unchanged to the file
named by `SCAL_CFG_OVERRIDE_PATH` before opening a plain MME DAG session.
For `firmware::MmeImage::Reports`, use
`runtime::dag::DagSession::open_compact_mme_reports` with either size.
The wide pool takes 96 MiB from global HBM per card. Firmware pins and
open checks are unchanged.

The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/52f10b8844c71f9adf9b94407d96aac0e4b5371b)
covers upstream `587f2de`.

### Collectives, ExchangeRunReport, BAR0 audit trim, eDMA arrival waits, and opt-in 2-card NIC ADD

Existing signatures, descriptors, default command streams, and firmware image
pins (`03bfe56d` and `dca3b856`) are unchanged. All additions below are opt-in
or backward-compatible on the same pinned firmware images:

- **Additional collective patterns & 16 MiB transfers:** `ExchangeStepSpec`
  adds `broadcast`, `send_recv` / `send_recv_matrix`, and `reduce_scatter`
  (preserving `all_gather`, `all_gather_uneven`, and `all_reduce_gather`).
  `MAX_EXCHANGE_BYTES` increases from 8 MiB to 16 MiB (covering 9 MiB/peer
  transfers). `FixedOrderReduce::{fp32,bf16}(2..=8)` provides 14 pinned native
  Gaudi 2 TPC fixed-order reduction kernels for bit-exact `reduce_scatter` and
  `all_reduce` in left-to-right card order `0..C-1`.
- **`ExchangeRunReport`, 50 MHz CP0 entry/exit span, and BAR0 audit reduction:**
  `ExchangeSession` keeps `submit()` and `run()` unchanged and adds
  `submit_report()`, `run_report()`, `last_report()`, and opt-in
  `set_device_span_timestamps(true)` (2-page static-only MME CP0 entry/exit
  timestamps, zero overhead when disabled). Targeted 2- to 5-word BAR0 readers
  and steady-state clean audits cut host BAR0 read words per `arm + submit` by
  43–61% (full audit) and 67% (steady-state clean audit) in offline verification
  while preserving every fail-closed check.
- **MME-overlapping exchange waits:** `ExchangeWaiter::ComputeEdma(0)` executes
  `ExternalWait` on compute eDMA rank 0's private monitor so independent MME
  products can overlap with arrival waits (`ExchangeWaiter::Mme0` remains the
  default with identical command streams; `ExchangeWaiter::Tpc` stays refused).
- **Opt-in 2-card NIC hardware sum on arrival:** `ExchangeStepSpec::all_reduce_hw_add_2card`
  with `HwReduction::{Fp32Add, Bf16Add}` emits a peer-readiness barrier followed
  by a 2-card NIC `ADD` write (`> 2` cards and SRAM remain refused; plain writes
  remain the default).

**Qualification status:** All four additions passed offline workspace tests,
packet-model replays, clippy, rustdoc, and image-checked dry runs. Live HL-225
qualification for these four additions is pending (all prior `fc65d51` paths
remain unchanged and verified on HL-225 modules 0–3).

The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/fc65d51eae2e4c1de07c9ed6f9d1aa88db393fd3)
corresponds to upstream revision `634b350c`.

### Compact MME, joined eDMA, and multi-window card exchanges

Existing signatures, descriptors, command images and image pins are unchanged.
The additions below extend the opt-in card-to-card exchange API on two to four
cards.

- **Compact MME on joined sessions:** Routed `Operation::CompactMme` trains now
  cross exchange barriers using [mme-sram-net.json](crates/g2cf-exec/mme-sram-net.json)
  with the unified Compact MME image (`dca3b856`) and `nic-up-prog` (`03bfe56d`).
- **Resident SRAM scratch reuse:** `ExchangeSession::prepare_exchange_reusing`
  accepts reusable compute scratch spans (with `ExchangeLayout::Plain` or
  `ExchangeLayout::Tiled`) while rejecting any overlap with receive buffers.
- **Joined five-rank compute eDMA:** `Operation::Edma` nodes now act as
  producers before `ExternalSignal` and readers after `ExternalWait`.
- **Multi-window long programs:** One NIC schedule spans up to 512 exchanges
  across multiple compute CG windows (up to 8,192 DAG nodes) without a full
  drain. `ExchangeSession::queue_stats()` reports submissions, `empty_refills`,
  and peak credits/bytes per card. The host poll loop samples one active NIC
  port per round with a targeted 2-word BAR0 status read so multi-card refills
  run without host polling stalls.
- **Five to eight cards (opt-in, offline only):** `ExchangeScale::QualifyFiveToEight`
  and `examples/card_exchange_eight.rs` pass offline packet replay across all
  168 directed ports; live runs stay limited to two to four cards until
  qualified on eight-card hardware.

On HL-225 modules 0-3 (driver 1.24.2), all runs verified bit-exact outputs,
exact ordinary local runs before/between/after exchanges, clean drains and zero
hard resets through 45 s delayed health checks:

| Check on four cards | Details | Measured result |
| --- | --- | --- |
| Compact MME idle and loaded | 56 payload checks, 448 timed steps | p50 10.88-13.52 us loaded (14 / 56 KiB per peer) |
| Joined eDMA short | 24 payload checks, 28 local runs | p50 5.84-7.76 us idle, 12.96-13.76 us loaded (14 / 56 KiB) |
| 512-step joined eDMA | 37 windows per card, 14 KiB per peer | `empty_refills=0` on all 4 cards, 7.13 ms total, p50 6.32 us, p99 7.04-7.20 us |

Not qualified on hardware yet: continuous multi-window runs under concurrent
load, 24-slot endurance, timing breakdown controls, five to eight cards, and
missing-sender timeout/recovery.

The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/33262c3ab516c6156ab06d0b8b8a9210a09a2528)
corresponds to upstream revision `c5fc566e`.

### Two to four cards can exchange data inside one program

Existing signatures, descriptors, command images and image pins are unchanged.
The exchange API is new and opt-in. It is a first version: read the limits.

A card starts its prepared sends when its own data is ready, and its TPC or
MME queues wait until all peer parts have arrived. The host takes no step
between exchanges. One program holds up to 512 of them.

| Function | Use |
| --- | --- |
| `DagSession::open_exchange` | One compute session per card, with a buffer the peers may write |
| `ExchangeSession::join` | Join two to four idle sessions into one group |
| `ExchangePlan`, `ExternalSignal`, `ExternalWait` | Describe the exchanges and place them in a graph |
| `prepare_exchange`, `prepare_tiled_exchange` | Register a program in one of 24 slots |
| `run`, or `arm` and `submit` | Run it. `run_local` runs ordinary single-card programs in between |

See [exchanges between cards](crates/g2cf-exec/README.md#exchanges-between-cards)
for the image, the rules and a complete example.

On HL-225 modules 0-3 every byte was exact in 11 runs with TPC readers and 6
with stock MME readers, on two and four cards, and no card reset. The ranges
below are the medians of the four cards, from 8 exchanges each.

| Reader on four cards | 14 KiB per peer | 56 KiB per peer |
| --- | ---: | ---: |
| TPC, cards otherwise idle | 5.8-6.5 us | 7.4-8.1 us |
| Stock MME, cards otherwise idle | 5.8-6.4 us | 7.4-8.2 us |
| TPC, with an independent 8 MiB copy | 9.1-11.0 us | 9.2-13.1 us |
| Stock MME, with that copy and a matrix product | 17.1-17.3 us | 17.4 us |

The first exchange of a program took up to 17 us. A matrix product placed
between a signal and its wait delays the arrival check, so the last row is not
a transfer time. The rise with only the TPC copy is not explained yet.

Not available yet: Compact MME, compute eDMA nodes in a joined session, one
program across several submissions, more than four cards. A card that stops
answering has been tested offline only.

The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/0f2c3c29fd18bfc712aae278011677cc6e2a541a)
corresponds to upstream revision `907655b0`.

### SRAM banks can be reused inside one Compact MME program

Existing signatures, descriptors, command images and image pins are unchanged.
The names below and `PacketError::RoutedReuse` are new.

One program can now unpack weights into two SRAM banks in turn while Compact
MME trains read the other bank. Before, each bank could be written once per
program, so long work needed one program per round or one HBM bank per round.

```rust
let program = s.prepare_tiled_mixed_pipeline_reusing(&[bank0, bank1], |bind| {
    bind.with_tiled_reuse(nodes, &[bank0, bank1])
})?;
```

| Function | Use |
| --- | --- |
| `prepare_tiled_mixed_pipeline_reusing` | Tiled mixed programs, with or without Compact trains |
| `prepare_mixed_pipeline_reusing` | The untiled throughput policy |
| `Dag::new_tiled_mixed_routed_reusing` | Compile and count pages on the host |

- Each rewrite needs an `after` edge from every earlier reader and writer of
  the bank. A missing edge is refused, never guessed.
- A Compact train may read `A` or `B` from a reused bank. Its output, its
  route words and routed FP32 products may not touch one (`RoutedReuse`).

On one HL-225 all outputs matched exactly in three shapes. The program with
two SRAM banks drained in 55.6 us against 67.7 us with one HBM bank per round
(10 rounds, 4 slots of 4 rows), and in 118.1 us against 156.4 us (12 rounds,
16 slots of 128 rows). Run `examples/mixed_bank_reuse.rs` to compare your own
shapes.

This snapshot also accepts a second build of `libhl-thunk.so`. The vendor
package compiles that library when it is installed, so its digest differs
between hosts. If your host is refused with `unverified libhl-thunk.so build`,
report the digest and the package version.

The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/9846555b6e6e15b0673374f02e1f9a2dfbae5db1)
corresponds to upstream revision `c8d33b22`.

### A pause of the host no longer loses an MME answer

Signatures, descriptors, command images and image pins are unchanged.

The host read the answer of an engine, then the clock. If the process was
paused between the two for longer than the limit, an answer that had arrived
in the meantime counted as missing, and the session ended. A wait now gives up
only after a read that follows the limit. This covers completion reports, mode
changes and retained profiles.

Take this snapshot if you use completion reports on a busy host. A limit of
zero now looks twice. The change was tested offline only.

The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/5cf27d4c70df9f17b6f9ac22def0856e0408b461)
corresponds to upstream revision `05046df0`.

### The wait for an MME completion report ends at a limit

Descriptors, command images, image pins and existing signatures are unchanged.
`MmeReportPending`, `MME_REPORT_LIMIT` and the methods below are new.

This matters if you use `set_mme_completion_reports(true)`. The host waited
without end for an engine that never answered, also during the probe of the
first enable. The wait now ends after 2 s with an error of its own:

```rust
if let Some(late) = error.downcast_ref::<MmeReportPending>() {
    log(late.request(), late.engines(), late.waited());
    while session.pending_mme_report().is_some() && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(10));
    }
}
session.close()?;
```

| Method | Use |
| --- | --- |
| `set_mme_report_limit(limit)` | Change the 2 s, also before the first enable |
| `pending_mme_report()` | Ask whether a report is still missing. It only reads |
| `mme_reports_left()` | Requests left before the numbers of the session run out |

After the error the session refuses all work and sends nothing more to the
card, because the engine can still write. The results of the running program
are not verified. Once both engines have answered, `close` works as usual. If
a report is still missing at `close` or at the drop, the card stays open and
SCAL, the mappings and all memory of the session stay in place until the
process ends. The SDK never resets the card.

The numbers cannot start again within a session, because the firmware accepts
only the next one. Before they run out, open a new session between two
requests, or turn the reports off and go on with serial readback.

On one HL-225, seven late cases returned the error, received the report
afterwards and closed cleanly, and each following session gave exact results.
They used a limit of zero. An engine that never answers was tested offline
only, and so was a session that keeps its memory. Speed was not measured
again.

```sh
cargo run --locked --release -p g2cf-exec --example refused_route -- late
```

This check needs a card, the default Reports image and its SCAL override.

The timing modes of the `fp8_rows` example now take the exponent biases. On
one HL-225 the 112 timed plans were as fast at 3/11 and 15/15 as at 7/7, within
the variation between two processes.

The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/0b105dee8012585a5a5ae0af9f902ac65c3b375d)
corresponds to upstream revision `9dcad446`.

### All FP8-143 exponent biases on every matrix walk

Signatures, image pins and the descriptors of plans accepted before are
unchanged.

FP8-143 inputs have an exponent bias of 3, 7, 11 or 15. Every walk now takes
all four, for A and B each on its own.

| Walk | Before | Now |
| --- | --- | --- |
| Split rows, split loops, panels, repeated walks | 7 | 3, 7, 11, 15 |
| Row blocks, row loops, diagonal halves | 3, 7 | 3, 7, 11, 15 |

Check this when you upgrade: at the added biases, options such as
`with_split_rows()` and `with_row_block()` return a plan where they returned
`None`, and its tile count differs. Compute completion and route budgets from
`tile_count()` of the plan you use. The FP32 K×N constructors above 2,048 rows
and the N×K constructors accept these biases too. The automatic 128-row tile
is still selected at biases of 7 only.

On one HL-225 all 28,932 calls matched the 64-row products, the exact integer
reference, or both. Row blocks, split rows and both loops ran at all 16 pairs,
the other walks at 6 to 9 pairs each. Speed was not measured and no complete
model was run.

The examples `nk_widths` and `narrow_rows` gained more heights, SRAM and
placement cases. `refused_route` now also covers two flights at once and an
operand in SRAM. The `window_timeline` example works again.

```sh
cargo run --locked --release -p g2cf-exec --example narrow_rows -- offline
```

The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/e680cea6f11f08942362c73eefb88e16c9fa1429)
corresponds to upstream revision `f8f58069`.

### A refused route word has its own error

Signatures, image pins, descriptors, command images and error texts are
unchanged. `RouteRefusal`, `RouteFault`, `report::read_pair` and
`report::validate_pair` are new.

The MME firmware refuses a route word that names a matrix past the end of its
table, or that asks for no rows or too many. It then completes every later
slot without work, so the program still drains. The session now returns an
error you can tell from all others:

```rust
if let Some(refusal) = error.downcast_ref::<RouteRefusal>() {
    log(refusal.engines(), refusal.program(), refusal.window());
}
```

It is returned only if everything submitted has drained, all eight completion
counters are exact, both engines passed every descriptor, and nothing else
differs from the configuration. A timeout, a CPU exception, a missing signal or
a fault during setup keeps its plain error. Converting the error to text loses
the type, so check it before you wrap it.

Discard the results of the program, close the session and open a new one.
Products after the refused word did not run, but the programs behind them did.
Flights share one check at the last wait. After a refusal, treat every flight
since the queue was last empty as invalid, and `program()` is `None`.

On one HL-225, 13 cases covered single programs, sequences, streamed programs,
retained profiles, route words written by a TPC program, several completion
windows and a flight. After each one a new session opened normally and its
first run was exact. A refusal on only one engine, two flights at once and the
image with pitched views were not tested on a card.

```sh
cargo run --locked --release -p g2cf-exec --example refused_route -- offline
```

The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/e09f8d08b2dc5389d32086f1bdbba8f548746c1d)
corresponds to upstream revision `9d1eef55`.

### Large graphs are checked much faster

Signatures, image pins, inferred edges, command images and errors are
unchanged.

The dependency helpers and the constructors no longer compare each node with
all nodes before it. In an offline graph of 3,000 nodes the inference fell from
98 to 3 ms and the constructor with its encoding from 79 to 8 ms. Measure your
own graph, or this one:

```sh
cargo run --locked --release -p g2cf-exec --example prepare_time
```

If you pass complete edges only to skip the inference, you can go back to
`with_tiled_dependencies` or `with_tiled_reuse`. The constructor still checks
every graph in full.

Old and new code gave equal results on 100,000 random graphs, with the same
command images. A user later measured a complete model on a card: one prepare
call fell from 217–334 to 24–41 ms, with equal outputs and step times. A session
still prepares programs only while nothing is in flight.
The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/5a7dd4717cc1a70e9e5e51ef4f47c8fc88c15d27)
corresponds to upstream revision `f670f76a`.

### Late uploads are reported when a session closes

Image pins, descriptors, command lists and signatures are unchanged.

`DagSession::close` lets uploads that are still running end first. If the last
one ended late or unexpectedly, `close` now returns that error, where it
returned `Ok` before. The session still closes completely. Dropping a session
prints the error. You no longer need `finish_uploads` before `close` to see it.
If several steps of a close fail, the error names each of them.

On one HL-225, sessions closed and dropped with uploads in flight ended without
an error. A late transfer was not provoked there. An offline test covers it.
The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/f78aa5f106dd8f6cbb46f6979038b0f1f70bfa21)
corresponds to upstream revision `135a0fe4`.

### Early list ends only where they are faster

Image pins and descriptors are unchanged. A Compact program leaves out the
early end of its lists when more than one routed list in six has a TPC program
of its own that publishes its route words. The early end was up to 7.8 µs a
list slower there. Other programs keep it, with up to 11.4 µs a list less. See
[empty slots](crates/g2cf-exec/README.md#empty-slots-at-the-end-of-a-list).

When upgrading:

* `CompactSetupPolicy` has a new field, `end_fused_trains_early`, which is off
  by default. Add it to struct literals or end them with
  `..CompactSetupPolicy::default()`.
* If you set `end_trains_early` to `false` only because it was slower, you can
  go back to the default.

This was measured on one HL-225 with programs of four layers. Afterwards a
complete FP8 mixture-of-experts model ran a step as fast as with the early end
off, with the same replies.
The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/5e3b63f527343fd08b460ee521c61c8bb7b93f27)
corresponds to upstream revision `de940c0a`.

### One view of many value products

Descriptors, command lists and image pins are unchanged, and every view that a
graph accepted before is still accepted.

One launch can read the stored blocks of many K×N products in diagonal halves
through one tensor. Before, each block needed a tensor of its
own. The view must consist of whole blocks, and all products must be
ancestors. See
[rows that hold several heads](crates/g2cf-exec/README.md#rows-that-hold-several-heads)
for the axes. In the same way a view may now skip holes between dense writes.

The check was tested offline, also against 20,000 random views. Since
then a complete 27B model used such views on a card with BF16 and with FP8
weights and gave the same replies as before.
The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/75b9dea8451a6345ec325439430409e1c0853091)
corresponds to upstream revision `4aa486c7`.

### BF16 weights in SRAM for long N×K products

Descriptors of existing plans and image pins are unchanged.

`Gemm::bf16_long_nk` and `with_repeated_nk` take B on a 128-byte line of
device SRAM, for K through 32,768. `with_b_address` moves such a plan between
HBM and SRAM. A and C stay in user HBM. FP8-143 products, `with_tall_nk` and
panels still need B in HBM. `Input::takes_packed_b` tells which addresses are
accepted.

`with_b_address` also accepts SRAM for plans of `Gemm::bf16_nk`, whose
constructor did so before. Code that relied on that error needs its own check.

On one HL-225, 1,260 calls with B in SRAM matched an exact reference in every
byte. Speed was not compared and no complete model was run.
The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/f216be89635fd687286fe21b59feaba3de3951a6)
corresponds to upstream revision `8a9f6088`.

### FP8 at exponent bias 3 in row blocks, row loops and halves

Descriptors of existing plans and image pins are unchanged.

`with_row_block`, `with_row_loop` and `with_diagonal_halves` take FP8-143
inputs at an exponent bias of 3 or 7, for A and B each on its own. They took
only 7 before. `Gemm::fp8_143` and `Fp32Gemm::fp8_143` also return a plan at
these biases for N×K products of 2,560 to 8,192 rows that fit
`with_row_block`. Split rows, panels and repeated walks still need 7.

On one HL-225 all pairs of 3 and 7 gave the same bits as the ordinary
products. Speed at bias 3 was not measured and no complete model was run.
The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/538303734e5d42d6482b9c41f9f855c9f6c965be)
corresponds to upstream revision `1d91e0a8`.

### Compact slots of up to 128 rows and early list ends

The current Reports and SRAM B images of the matrix engine are new. Resident
sessions still accept the previous ones.

* A `CompactTrain` slot holds up to 128 rows. On one HL-225, 4,096 live rows
  of a BF16 2,048 × 1,024 product took 101.7 µs in 32 slots instead of
  158.0 µs in 64. FP8-143 took 63.8 µs instead of 92.2 µs. See
  [tall slots](crates/g2cf-exec/README.md#slots-of-up-to-128-rows).
* The new images complete the empty slots at the end of a list together. A
  64-slot list with no live slot took 27.0 µs instead of 37.8 µs. See
  [empty slots](crates/g2cf-exec/README.md#empty-slots-at-the-end-of-a-list).

When upgrading:

* `MmeImage::Reports` and `MmeImage::SramB` in a firmware plan now select the
  new files, `dca3b856…` and `26d0a54a…`. A plan that finds the old file fails
  its digest check. Supply the new file, or keep the old one as an external
  image. `DagSession` openers take either.
* `CompactSetupPolicy` has a new field, `end_trains_early`. Add it to struct
  literals or end them with `..CompactSetupPolicy::default()`.
* `MAX_COMPACT_ROWS` is 128 instead of 64. Check code that sizes its slots
  from it.
* The capability word of the new images includes bits 13 and 14. Test single
  capability bits instead of comparing the whole mask.

Outputs matched 64-row slots bit for bit for every row count from 1 to 128 on
one HL-225. No complete model was run.
The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/76e69cd12dfa7163cbe8454700179a3fa79a39b2)
corresponds to upstream revision `e54552fc`.

### Uploads from worker threads, shared K/V rows, FP32 panels and a kernel check

Descriptors of existing plans and image pins are unchanged.

* `DagSession::upload_buffers` lends pinned memory that worker threads fill,
  and `upload_from` sends it without a host copy or a wait. On one busy server
  4 GiB took 415 ms instead of 622 ms with eight 2 MiB buffers. `upload_range`
  now copies and transfers at the same time and took 493 ms. See
  [uploading](crates/g2cf-exec/README.md#uploading-from-worker-threads).
* Rows of B may lie further apart in the taller walks, and
  `with_diagonal_halves()` computes only the blocks that belong together, so
  one product can read rows that hold several heads. FP32 values of 8 heads
  took 8.0 µs instead of 22.7 µs. See
  [rows that hold several heads](crates/g2cf-exec/README.md#rows-that-hold-several-heads).
* A graph can read columns out of rows that it wrote densely before.
* `Fp32Gemm::bf16_panel_nk` and `fp8_143_panel_nk` store FP32 results of panels
  with K through 32,768. With a chosen walk they were 1.10 to 2.55 times as
  fast as 64-row tiles. See
  [FP32 panels](crates/g2cf-exec/README.md#panels-with-an-fp32-store).
* `KernelSpec::authenticate` refuses TPC texts in which HL-225 silently uses an
  old local memory address. See
  [the rule](crates/g2cf-exec/README.md#kernels-that-lose-a-register-write).

When upgrading:

* Scan your TPC kernels with `--example stale_scalar -- scan FILE...` first. A
  text with the pair now returns `PacketError::StaleAddress`. An exhaustive
  `match` on `PacketError` needs the new arm.
* `completions()` counts one TX completion per
  `DagSession::UPLOAD_PIECE_BYTES` (512 KiB) of `upload` and `upload_range`
  instead of one per 8 MiB.
* `Gemm::bf16_nk` and the walks above accept strided rows of B that they
  refused before.
* `DagSession::close` returns an error if an `UploadBuffer` is still in use.

Outputs matched ordinary products bit for bit on one HL-225. Failed transfers
were tested against a model only. No complete model was run.
The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/b5dbe94147c3aabbdfc561382f84ec8ad9cfb70b)
corresponds to upstream revision `cf5d911c`.

### Longer reductions, strict FP32, FP8 row loops and faster host reads

Descriptors of existing plans and image pins are unchanged.

* `Fp32Gemm::new` takes dense BF16 K×N products with K through
  `MAX_DENSE_KN_K`, 32,768, in steps of 128. Each output is one sum with one
  store. N is 128 or 256, M at most 2,048, and all operands are in user HBM.
  Call `with_split_rows` for one tile per 512 rows. On one HL-225 that took
  47.8 µs instead of 178.3 µs at K = 32,768. `MAX_BF16_K` stays 8,192 for
  other products.
* `DenseF32Batch::strict` computes each output as a chain of fused
  multiply-adds in ascending K order, which vector or host code can repeat
  bit for bit. It is slower than the default type. See
  [strict accumulation](crates/g2cf-exec/README.md#strict-accumulation).
* `with_row_block` and `with_row_loop` take FP8-143 N×K products with both
  exponent biases at 7, for BF16 and FP32 stores. Every output had the same
  bits as with 64-row tiles. On one HL-225 no tested shape was slower, and
  4,096 × 512 × 4,096 with an FP32 store took 64.9 µs instead of 111.1 µs.
* `DagSession::consume_range`, also on flights and prefetch sessions, lends a
  resident range to the host in pieces without a vector. With one copy,
  1 GiB took 179 ms instead of 974 ms on a busy server. `download_range`
  keeps its signature and took 371 ms instead of 849 ms. See
  [reading results](crates/g2cf-exec/README.md#reading-results-on-the-host).

When upgrading:

* `completions()` counts one RX completion per
  `DagSession::READ_PIECE_BYTES` (1 MiB) of a read instead of one per 8 MiB.
* `Gemm::fp8_143` and `Fp32Gemm::fp8_143` return a plan for N×K products of
  2,560 to 8,192 rows that fit `with_row_block`. They returned `Error::Rows`
  before. These plans and all row loops need `prepare_tiled_windows`.
* FP8 row blocks with a BF16 store share one list there. Recompute credits
  after you select a row mapping.

Outputs matched host models on one HL-225. The long products ran with operand
magnitudes from 2^-5 to 2^4. Compare bits on your own data if it is outside
that range. No complete model was run.
The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/300fe29841a00e07ddfbfd70b36e4903e2cc6a0a)
corresponds to upstream revision `1d45aa85`.

### Shared FP32 lists, mixed Compact owners and host compilation

Image pins are unchanged. One default changes the encoded plan, with exact
outputs. `prepare_tiled_mixed_pipeline` and the tiled window builders now
group eligible tiles of products with FP32 output, as they do for BF16. On
one HL-225 such drains took 1.6–5.1 times less time. Isolated slow calls
were more frequent, 25 against 10 of 1,280, with an unknown cause.
Recompute completion credits and command pages.
`prepare_mixed_pipeline` keeps one dispatch per tile.

* `prepare_tiled_windows` and `prepare_tiled_windows_reusing` work on
  Compact owners, for programs without routed products. The cost depends on
  the MME image. See
  [stock matrix walks](crates/g2cf-exec/README.md#stock-matrix-walks).
* `Dag::new_tiled_mixed_routed` compiles routed programs without a device
  and reports their completions, command pages and table records. See
  [host compilation](crates/g2cf-exec/README.md#compiling-routed-programs-on-the-host).
* Run tables of Compact programs share pages, so the private pool is no
  longer limited to 128 tables. New calls count its free records. See
  [space for run tables](crates/g2cf-exec/README.md#space-for-run-tables).
* A TPC-only program leaves the active run table installed. The next run of
  the same Compact program skips the installation. Flights do not.
* Compact, Reports and SRAM B sessions reach
  `MAX_COMPACT_WIDE_SHARED_BYTES`, 224 MiB with setup, with the optional
  `mme-sram-wide.json`. Every session then has 96 MiB less `global_hbm`.
  See [shared memory sizing](crates/g2cf-exec/README.md#shared-memory-sizing).

When upgrading, add `PacketError::RouteBase`, `PacketError::Tiles` and
`PacketError::CompactTableSpace` to exhaustive matches. A wrong route base
was `PacketError::Address` before.

Outputs were checked on one HL-225 with fixtures. No complete model was run.
The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/e2cf892131bede4c16d9346600a82eed51b43989)
corresponds to upstream revision `63cbdb25`.

### Exact page counts, skipped tiles and device open retries

Image pins are unchanged.

* `Dag::tiled_window_pages` counts the command pages that a program of
  `prepare_tiled_windows` or its reusing variant keeps, without a device.
  Pass the depth from `DagSession::completion_depth`, 128 on stock SCAL.
  The count is exact for the addresses in the nodes and an estimate for
  placeholder addresses. Eight programs on one HL-225 kept exactly the
  counted 36 pages, under a bound of 1,001. Nodes with kernels that need H6
  are refused. See
  [shared memory sizing](crates/g2cf-exec/README.md#shared-memory-sizing).
* Tiled window programs now take the first free run that fits their real
  size, so small programs fill small holes. One program still needs one
  contiguous run.
* `CompactTrain::from_fp32` skips empty tiles of a BF16 N×K product with
  FP32 output. It needs the SRAM B image. See
  [skipping empty tiles](crates/g2cf-exec/README.md#skipping-empty-tiles-of-an-fp32-product).
* A device open that returns `-1` with `ENOMEM` is tried up to six times,
  2 s apart. Other errors still fail at once. This was checked offline only.
  See [device open errors](FIRMWARE.md#diagnose-a-failed-device-open).

When upgrading, add `PacketError::Pitch` to exhaustive matches.
The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/c3059239140db4969d766d813b5fa9b0f51983d6)
corresponds to upstream revision `45f3774b`.

### Exact FP8-143 widths

Image pins are unchanged.

* `fp8_143_long_nk`, `with_repeated_nk`, `with_tall_nk` and
  `fp8_143_panel_nk` now take K from 128 and N in steps of 128, as the BF16
  walks do. FP8 weights at such widths need no zero padding. Repeated and
  panel walks need both exponent biases at 7. On one HL-225 the exact width
  finished sooner in 3,176 of 3,384 pairs. Gains were small at N = 5376.
* By default, tiled graphs also group aligned, dense `Gemm::fp8_143` N×K
  products of up to 256 rows, or of more than 64 tiles. Recompute credits
  and command pages before upgrading an existing schedule.
* `with_panel_walk` with `hold = true` returns `None` for every BF16 panel
  again. The previous snapshot accepted K up to 2560, which has not run on
  a card.

The previous snapshot listed `Gemm::bf16_nk` at N = 128 or 256 in shared
lists as untested. All 608 device calls have since matched separate
dispatches.

### Exact matrix widths, short FP8 lists and larger command arenas

Image pins are unchanged. Two defaults change the encoded plan, with
exact outputs:

* `Fp32Gemm::new` and `Fp32Gemm::fp8_143` use one 128-row activation for
  dense K×N products with M = 128, K = 4096 and N = 1024 or 2048. On one
  HL-225 each product took 41–77% less time in a chain of 16.
  `tile_count()` is then 1, so recompute budgets. `without_short_rows()`
  returns to 64-row tiles. B must be 128-byte aligned in `with_b_address`.
* Tiled mixed and tiled window builders group dense FP8-143 N×K products
  of up to 64 rows and 2–64 tiles at any K, as they do for BF16 K×N.

New options and limits:

* `bf16_long_nk`, `with_repeated_nk`, `with_tall_nk` and `bf16_panel_nk`
  take K from 128 and N in steps of 128, without zero padding. In `with_panel_walk`
  the *width* is still a multiple of 512. For N = 3840 pass 4096: the last
  block clips. A width of 3840 returns `None`, which `unwrap_or` hides.
* `Gemm::bf16_nk` takes N = 128 and 256. `with_tall_rows`,
  `with_split_rows` and `with_split_loop` take N = 128, and tall rows also
  accept SRAM.
* `Dag::command_pages_upper_bound` bounds the pages of a node list before
  the card is opened. `CommandFootprint::shared_bytes` turns a total into
  an arena size.
* Compact, Reports and SRAM B sessions accept arenas up to
  `MAX_COMPACT_SHARED_BYTES`, 128 MiB with setup. Stock sessions reach
  224 MiB with an optional SCAL override. See
  [shared memory sizing](crates/g2cf-exec/README.md#shared-memory-sizing).
* `DagSession::open_choosing` and `open_compact_mme_reports_choosing` open
  the first of several complete sizes that fits the measured free pools.

When upgrading, add `PacketError::CommandSpace` to exhaustive matches. A
program that does not fit the free command pages now returns it instead
of `PacketError::Length`. The text is still "insufficient free shared HBM
command pages".

The changes were checked on hardware separately. `CommandSpace` was
checked offline only.
The [previous snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/30f60847e14f221e4fa8cd3a0f1ef3adbfc1660a)
corresponds to upstream revision `bb5a934`.

### Shorter schedules for 512-row tiles

These options are explicit. Existing graphs, defaults and image pins are
unchanged.

* [Output updates and K halves](crates/g2cf-exec/README.md#output-updates-and-k-halves)
  let a native FP32 batch add to an earlier store in memory, or reduce over
  half of K.
* [Ordered reuse of scratch](crates/g2cf-exec/README.md#ordered-reuse-of-scratch)
  lets a tiled graph rewrite declared storage, such as two SRAM slots used
  in turn.
* [Sparse counter checks](crates/g2cf-exec/README.md#sparse-counter-checks)
  read only the counters a program signals. An unexpected signal on any
  other counter is then reported later.
* [Stock matrix walks](crates/g2cf-exec/README.md#stock-matrix-walks) accept
  SRAM for A, B and C in row blocks, split rows and their loops.
* `Launch::starts_list_after` shows where a new TPC list must begin.

In trials on one HL-225, changes built on these options each cut the prompt
time of one FP8 workload by 0.6–4.3% with identical outputs. Measure your
own graph before choosing.

### Programmable TPC compiler

The [offline compiler](crates/g2cf-exec/tpc/README.md#programmable-compiler)
turns a short text program of vector operations and reductions into packed
TPC instructions with Cargo alone. Try it with `g2cf-tpc compile`, or use
`tpc::native::compiler::Program` from Rust.

### Submission windows

[Per-window timing](crates/g2cf-exec/README.md#timing-individual-windows)
records each host submission and completion on a resident sequence. An
optional trace joins queue coverage to those same windows in one run.
Use the [offline report](crates/g2cf-exec/README.md#ranking-saved-queue-intervals)
to rank dispatches and compare engine end markers in a saved worker trace.

### Native FP32 batches

[Dense FP32 batches](crates/g2cf-exec/README.md#native-fp32-batches)
use one MME work descriptor per engine for 1 to 256 packed products,
or a multiple of 8 from 264 through 1024.
A, B and C are FP32. Both input storage orders are available for each
operand. Each of M, K and N must be 64 or 128. Callers choose
`Operation::DenseF32` with stock `prepare_tiled_windows` and should add
a case for it in exhaustive Rust matches. Existing product APIs and
firmware profiles are unchanged.

### Packed weights and mixed compute lists

For dense projections with B already stored as N rows of K, use
`Gemm::bf16_long_nk` or `Gemm::fp8_143_long_nk`. Both accept 1–256
rows and K up to 32768 in steps of 128. BF16 takes K from 128 and N in
steps of 128, and so does FP8-143. Use 128-byte-aligned user HBM addresses with element strides
K, K and N. BF16 B may also be in device SRAM. Each output traverses K before one final BF16 conversion.
FP8-143 exponent biases are independent. Channel scaling remains a
separate operation. The original constructors keep their limits.

For 1–16 rows, `g.with_repeated_nk(32768).unwrap_or(g)` can reuse A
in the MME scratch buffers while computing consecutive columns.
It accepts column limits from 2,048 to 32,768 in steps of 1,024.
N must be at least 2,048. The final N mod 1,024 columns, when present,
use their own descriptor. Allow up to 2,176 lines of A per port, computed
as `ceil(M / 2) * K * input_bytes / 128`. FP8-143 takes any exponent
bias on each input. This leaves the user SRAM allocation unchanged.

Choose the geometry before computing the physical descriptor count
with `g.tile_count()`. Rebuild completion and route budgets whenever
the count changes. Keep the original plan when reusing existing
tables. The 32,768-column limit improved submit-to-drain time in
621 of 672 paired stock measurements on one HL-225. Measure with
the intended list cuts, especially for smaller products.

For 128 or 256 rows, `g.with_tall_nk().unwrap_or(g)` selects a full
height tile with 512 columns when the plan qualifies. This may read
A more often and can change the physical tile count. Size command
storage and route tables after choosing the geometry.

`DagSession::prepare_tiled_mixed_pipeline` groups eligible tiles. A
dense BF16 product with K×N weights can occupy one list of 2–64
tiles for up to 64 rows, as can a dense FP8-143 product with N×K
weights. Packed N×K products in the long geometry
can span consecutive lists of up to 64 tiles in one completion
window. Consumers wait for the entire product. The wider row range
also applies to existing dense FP8-143 products with matching
geometry, so tiled dispatch boundaries can change. In Compact tables,
reserve a zero route word per physical tile. For example, a 243-tile
packed product alone needs four list completions and 243 route words.
Use `DagBinder::with_tiled_dependencies` inside the binding closure for
graphs of up to 4096 logical nodes. A product that cannot join a
packed list falls back individually. Subsequent eligible products
can still share lists. Compare with `prepare_mixed_pipeline` when
delaying independent work matters.

Stock MME sessions can fit complete program sets to available shared
HBM at open with `StockCommandPlan`. The maximum is 128 MiB including
the two setup pages, or 224 MiB with a wide SCAL override. Explicit `DagConfig::shared_bytes` requests exclude
those pages. The default remains 1 MiB. Compact, Reports and SRAM B
accept 128 MiB including three setup pages. See
[shared memory sizing](crates/g2cf-exec/README.md#shared-memory-sizing)
for alignment, setup costs and the conditions checked on hardware.

For stock MME and TPC graphs that exceed one completion group's
credits, use `DagSession::prepare_tiled_windows` with the same
binding closure. Inspect `PreparedDag::window_increments()` for the
planned splits. Each complete signal group must fit one window and
the program must fit one contiguous shared allocation. The session
retains cumulative signal counts until the final clear. Use `run`
for a checked drain at each boundary, or `run_streamed` to check
the final counters only. Additional drains can increase host time.
This option excludes Compact MME, parallel GEMMs and compute eDMA.

Stock windows also group complete BF16-input, FP32-output products
of 2–64 tiles with one column tile per row block. Both B layouts
qualify with dense, 128-byte-aligned HBM views and K and N multiples
of 128 through 4096. The final tile gates all consumers. FP8-143 products with explicit split rows can also use these lists.
Other FP32 products keep the ordinary dispatch path.

On dense BF16 input views in HBM or SRAM, `g.with_tall_rows().unwrap_or(g)`
selects up to 256 rows per tile for an `Fp32Gemm` with M = 96–2048
in steps of 32, K = 256–4096 in steps of 128 and N = 128, 256 or 512.
This changes the number of descriptors. Plan from `tile_count()`
and measure on the intended workload before opting in.

`DagSession::prepare_parallel_gemms` can run two independent narrow
BF16 products sharing the same A view on separate MME planes. Bind
the primary node and a `ParallelGemm` companion, compute dependencies
with `DagBinder::with_parallel_dependencies`, and return the nodes
and companions together. Account for **one** Compact zero route word
for the pair. Both results share a completion. A short product may
wait for a longer neighbor. This policy is separate from tiled lists,
weight staging, flights and compute eDMA.

### Dense row and column choices

Use these options with stock MME and `prepare_tiled_windows`. Other
graph policies reject plans that report `requires_stock_tiling()`.
These include row loops, products above 2,048 rows, walks wider
than 8,192 columns and panels above 256 rows reading A from SRAM.
Make the choice before computing dependencies, command space and
credits. Use `tile_count()` on the chosen plan. Each activation completes K and
writes its own output region once. The options change traffic and list
boundaries. Keep the original plan where a shorter list costs more.

| Operation | Input views | Choice |
| --- | --- | --- |
| Wide columns, short K | Dense BF16 or FP8-143 A and transposed B. K 128–1024 by 128, N 128, 256 or 512–4096 by 512 | `Gemm::bf16_nk` stores BF16. Use `Fp32Gemm::new` with `BLayout::Nk` for FP32 output, or the `fp8_143` constructors for FP8 inputs. All support `with_row_block(rows)` with 128, 256 or 512 rows for M = 96–2048 in steps of 32. M may also be a multiple of 512 through 8192 with 512-row blocks. |
| Narrow columns | Dense BF16 or FP8-143 A and B, `BLayout::Kn`, K 256–4096 by 128, N = 128 or 256 | `Fp32Gemm::with_split_rows()` divides a block of up to 512 rows between both engines. Requires M divisible by 16. Both engines read B, which can cost more for small M. The FP32 constructors select this mapping for M above 2048, in multiples of 512 through 8192. |
| Long K | Dense BF16 or FP8-143, B in HBM as N rows of K. M 256–1024 by 256. K 128–32768 and N 128–262144, both by 128 | `Gemm::bf16_panel_nk` and `Gemm::fp8_143_panel_nk` store BF16. `with_panel_walk(height, width, hold)` selects a height of 256 or 512 dividing M and a width of 512–32768 by 512. |

For the first two choices each of A, B and C can be in HBM or SRAM.

For M a multiple of 512 from 1024 through 8192, `with_row_loop()` for
wide columns and `with_split_loop(keep)` for narrow columns cover every
row with one activation per engine. Each engine signals
once after its last row block, and `tile_count()` becomes 1. The row
loop normally reads B for every block. The split loop can retain B
with `keep = true` when K × input bytes ≤ 4096. A shorter command
list can save space without reducing elapsed time. Compare both
versions on matching inputs before changing an existing schedule.

Align all bases to 128 bytes. FP8-143 inputs take an exponent bias of 3, 7,
11 or 15, for A and B each on its own. Use
`hold = true` only for FP8-143 panels with K ≤ 5120. This reuses A in
the matrix engines' own scratch buffers. With `false`, each column
iteration reads A again. A panel keeps B and C in HBM.

A panel of 256, 512 or 1024 rows can also read A from session-owned
SRAM. A 768-row panel keeps A in HBM. Allocate the
complete A view, bind the producer and every reader to that view, and
preserve it through completion. The caller pays the allocation. Compare
the complete producer and consumer sequence with the HBM version.
Check output accuracy separately when changing formats. Each output
format has its own rounding behavior.

### Device scheduling and program reuse

The firmware profiles and all library dependencies are unchanged from
[`b23611f5`](https://github.com/Josephur/G2CFirm-SDK/commit/b23611f5ea34ba0e3f6e8c07727567bd4cd06064).
Two defaults change device commands. An authenticated TPC program that
fits in the lower 32 KiB uses the short instruction fetch. A program
must stop within its authenticated text. Use `with_full_prefetch` on
the authenticated program to request the former size. The code slot
still occupies 64 KiB. For eligible Compact graphs,
`prepare_mixed_pipeline` also considers list boundaries that remove
at least two MME-to-TPC relays without enlarging the image or adding
windows. Use `prepare_greedy_mixed_pipeline` to keep the old cuts.

Three optional changes need application input or measurement.

* Pass sorted right-hand node indices to `DagBinder::with_adjacent_pairs`
  to allow independent TPC and GEMM neighbors to run together. Keep
  mandatory edges in `Node::after`. Both the original ordering and the
  resulting joins must fit the edge budget. This can increase contention.
* Use `KernelWindow::pack` to suggest groups from a launch profile. Only
  use reviewed position-independent code. Every entry must terminate
  within its own text. Inspect offsets, stage each window once and use
  its `entry` method with the original authenticated kernel when binding.
  Mixed lookup windows require H6 throughout. `with_growth_prefetch`
  gives the control that forces a fetch on regrowth.
* Measure `DagBinder::stage_weights_after` with the same inputs and wait
  policy as direct HBM. Supply the elapsed times and per-weight counts
  of leading HBM readers to `DagSession::prepare_weight_schedule`. The
  first SRAM reader waits for its copy. Early reads can compete with
  the copy, so retain the direct control.

These choices depend on the graph. Measure whole calls and check outputs
for each workload. The checked diagnostics include `--dag-adjacent`,
`--dag-tpc-fetch`, `--dag-tpc-window`, `--dag-tpc-coverage` and
`--dag-tpc-pack` in `g2cf-direct`, and `--staging` with `--after` in
`g2cf-dag-edma`. Live runs still need exclusive access and the matching
artifacts described in [the firmware guide](FIRMWARE.md).

### Device open diagnostics

When `hlthunk_open` fails, the Direct runtime keeps its return value and
[reports the last OS error](FIRMWARE.md#diagnose-a-failed-device-open)
when available. It captures the error before the signal restore hook runs.
The lease policy and firmware images are unchanged from
[`85e73a57`](https://github.com/Josephur/G2CFirm-SDK/commit/85e73a57932d8a5c06ec956d5baa628f02e89210).

### Weight placement, queue timing, local exchanges and oriented images

All existing profiles keep the worker images and checksums from
[`91bcb70b`](https://github.com/Josephur/G2CFirm-SDK/commit/91bcb70b98a91bed6a5724dd97af148c33bdad87).
[Measured weight staging](crates/g2cf-exec/README.md#measured-weight-staging)
lets a graph choose between direct HBM and fresh copies into one or
two SRAM banks. Existing graphs keep their placement. The
[rotation queue](crates/g2cf-exec/README.md#whole-image-rotation)
now batches the table and image transfers by default. All before and
after checks remain enabled. Use `queue.set_transfer_batching(false)`
to send the ranges separately. The new [entry wait diagnostic](crates/g2cf-exec/README.md#queue-entry-waits)
separates leading dependencies from the remaining queue interval.

Two new profiles need their own separately supplied workers. Use
[oriented images](crates/g2cf-exec/README.md#eight-image-orientations)
for one-pass half turns and reflections. The [TX addition trial](crates/g2cf-exec/README.md#host-to-hbm-fp32-addition)
checks an FP32 sum and a following ordinary transfer under the same
owner. The TX trial is isolated because recovery after interruption is
unverified. Stock NIC images remain in place in both profiles.

[Local byte exchanges](crates/g2cf-exec/README.md#local-byte-exchanges)
use the existing collective and combined copy profiles. Run
`g2cf-collective exchange-audit` offline. These operations copy between
local HBM buffers on a single device. Remote transport remains outside
the profile.

### DMA control correction and receipt checks

Upgrade the [affected images](FIRMWARE.md#dma-image-compatibility)
alongside this SDK before using replacement PDMA or network eDMA.
Earlier workers could treat a software tag as a DMA address control.
The encoders now leave those bits clear. The descriptor layouts and
Rust call signatures are unchanged. The new
[PDMA checks](crates/g2cf-exec/README.md#pdma-descriptor-rings)
cover strided transfers, early cancellation and address carry.

Stock firmware, the compute eDMA graph, MME, V5, ROT and the decoder
keep their existing image selections. External role overrides still
require an explicit ABI and digest.

### Whole-image rotation and external JPEG tests

[ImagePlan and Queue::rotate](crates/g2cf-exec/README.md#whole-image-rotation)
handle padded, interleaved images through the existing Queue 0 firmware.
The [offline JPEG pilot](crates/g2cf-exec/README.md#grayscale-jpeg-pilot)
accepts external 48 × 48 grayscale files. The signal hook, per-role
overrides and image hashes from [`bfaff271`](https://github.com/Josephur/G2CFirm-SDK/commit/bfaff271a669a591f22ec3c83e672b848ef0c952)
remain compatible. This is a host library update. No new device images
are required.

### Service shutdown

The first SCAL load can change SIGINT, SIGTERM and SIGPIPE even during a
failed open. A service can now register its own setup function once with
`g2cf_exec::runtime::install_signal_restore_hook` before preflight.
See [shutdown and broken pipes](FIRMWARE.md#preserve-shutdown-and-broken-pipe-handling)
for the timing, cleanup checks and limits of the hook. This opt-in change
keeps the image pins and default behavior of the
[per-role snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/0d00e8a2a3a8e9316107fcffd5dfb312a6121f4b).

### Per-role firmware selection

An engine can now [replace an individual firmware image](FIRMWARE.md),
keep the remaining stock or G2CF roles, and validate the complete selection
before launching a child. Standard profiles retain their existing pins.
Start with the [custom DAG example](crates/g2cf-exec/examples/custom_dag.rs)
for the stock scheduler and a selectable MME. The
[V5 example](crates/g2cf-exec/examples/custom_v5.rs) uses a compatible
custom compute scheduler. Firmware images are supplied separately.

This snapshot adds ROT, PDMA, local collective and decoder tools. The
[role guide](crates/g2cf-exec/README.md#additional-hardware-roles) lists
the tested configurations, including one that keeps both NIC images
stock. JPEG decode is a simulator test. Multi-host collectives and video
decode have no qualified execution path in these tools.

When upgrading from `c7dd673`, check exhaustive `CpucpPacketId` matches
for `MemoryConsumptionSet`, `DriverVersionSet` and `EarlyWriteRespSet`.
Applications can continue to use the same stock and Compact compute
entry points. To change a firmware role, choose an explicit new profile
or a checked custom deployment.

### Compute and streaming

The [compute snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/c7dd67380f31c849f491d40ed7143d46b77483a5)
corresponds to upstream revision `0eb83240`. It added FP8-143 inputs with BF16 or FP32 stores, native
TPC quantization and activation kernels, and checked eDMA copies in compute
graphs. It also added two in-flight submissions, selective SRAM refresh,
Compact SRAM weights and the opt-in V5 scheduler with streamed feedback.
Start with [the offline example](crates/g2cf-exec/examples/fp8_pipeline.rs)
and the [runtime guide](crates/g2cf-exec/README.md#choosing-a-compute-path).
The stock route still works without custom images. V5 needs a compatible
set of four separately supplied images.

When upgrading from `5e8a28f`, check exhaustive matches on `Group` and
`Operation` for `Edma`, and on the native BF16 `Image` for `PhasedSilu8`
and `PhasedSiluMul8`. `RunProfile` has two more fields, `inter_window_gap`
and `streaming`. `CpucpPacket::build` initializes the fence to
`CPUCP_PACKET_PENDING` (`u32::MAX`). Check the completion fence before
using the response.

The [unified MME snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/5e8a28f1267e135cf4bfe14d58ce3f292eeec32b)
corresponds to upstream revision `5770bcbb`. It added accepted pins for the unified `arc-2026.09`
(GCC 16.2 `-O2` + ARCv2 assembly) MME default image (including G2P1
retained profiles with zero measured drain overhead), its opt-out
no-profiles ARCv2 assembly MME build, and the qualified V4-burst Stage-5
scheduler default image. `DagSession::open_compact_mme_reports` accepts
both new ARCv2 assembly builds and still accepts all seven earlier G2R1
images; `runtime::scheduler_graph` accepts the new V4-burst scheduler
build alongside the two legacy `-Os` builds. See the
[execution guide](crates/g2cf-exec/README.md#compact-completion-reports)
for the MME image digests.

The [fast-defaults snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/48a97cef4bc6759539c83eff9d21f75025b799b6)
corresponds to upstream revision `0bce7146`. It made the faster Compact
MME image and `CompactSetupPolicy::default()` setup path the default
(shared identical tables, carried verified idle state and fast profile
handshake; `CompactSetupPolicy::NONE` turns these off;
`set_completion_spin_limit` stays off because it occupies a host CPU) and
added schedules for resident graphs on one session:
`prepare_fast_sync`, `prepare_planned`, `prepare_pipelined`,
`prepare_long_pipeline`, `prepare_long_runs`, `prepare_wide_pairs`,
`prepare_short_programs`, `prepare_reused_contexts`,
`prepare_routed_pipeline`, `prepare_mixed_pipeline` and
`prepare_reduction_pipeline`. Each keeps the same graph, edges and
completion checks, so compare elapsed time on the intended workload.
Other additions are retained Compact profiles
(`install_compact_profiles`), per-dispatch queue attribution
(`run_attributed_queues`), resident scheduler graphs
(`runtime::scheduler_graph`) and packed BF16 row kernels in the native
TPC generator. All device features require separate runtime verification.

The [completion reports snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/81edf6239e58af82d4c4b1b59ecf1cadd0260c73)
corresponds to upstream revision `a52708d8`. It added optional G2R1
completion reports, checked MME → TPC → MME fusion, ordered TPC lists,
scheduling for independent MME and TPC work, batched stock chains, typed
TPC launches, mixed scheduler steps and a
[native Rust TPC generator](crates/g2cf-exec/tpc/README.md). The
[parallel reader snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/7819b9578e797f264ce8bee33904e406dbc74a77)
corresponds to upstream revision `e23882a7`.

`DagSession::set_parallel_mme_readback(true)` enables a second reader for paired MME snapshots on an idle Compact owner with at least two available CPUs. The default is serial. `RunProfile::mme_readback` is included in `mme_check`. Measure whole-sequence latency before enabling the helper.

`DagSession::run_sequence_queues` executes a resident sequence once with per-worker queue markers. Reserve the sum of `PreparedDag::queue_trace_pages` in contiguous trailing command space. `trace::analyze` reports queue coverage including waits and ranks with no assigned data. Uncovered intervals can include control work. Arithmetic activity and true hardware idle time are unknown.

`DagSession::prepare_paired_relays` can combine an eligible TPC signal and the following MME relay in a single dispatch. It preserves the producer and consumer work and all fences. Compare `window_increments()` and elapsed time against `prepare_windowed` on the intended workload. Fewer increments can still cost more time.

`DagSession::prepare_windowed` retains a single immutable Compact table across multiple drained completion windows. `PreparedDag::window_increments` exposes the checked counts. Use `prepare_grouped` for stock-only graphs.

`DagSession::prepare_grouped` can now share a completion signal across independent stock projections in a Compact graph. Route producers and each Compact train retain separate synchronization. `prepare` keeps the per-node schedule.

Use `KernelSpec::authenticate_u32_slice` and `U32Slice::descriptor` to bind a checked output interval inside an aligned TPC descriptor. The authenticated code must limit writes to that interval. Compact tables can combine adjacent stock descriptors across TPC work.

Use `Operation::Reduction` with `PairedReduction` to accumulate a packed 4096 × 2048 product in two K slices and store once. The two descriptors share one dispatch and support BF16 or FP32 output.

`DagSession::run_sequence` can align the next Compact table during activation. The runtime checks both cores and retains reset handling for the first graph and cursor wrap.

Verified H6 sessions admit the immediate BF16 exponential and reciprocal lookups emitted by the supported TPC compiler.

Checked sequences can report host phases and optional device publication boundaries for each entry.

Use `DagSession::prepare_grouped` for grouped completion signals on checked stock graphs. Compact programs keep their existing fences and reset behavior.

Use `DagSession::run_sequence` to validate a sequence of resident programs before the first submission and drain each program in order. Keep inputs resident between programs.

The current snapshot supports 128 simultaneously prepared Compact MME programs per session.
The [unified MME snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/4770376942bd2300aa120fb7c3e407879e602da0)
corresponds to upstream revision `d6156b64` and added producer-fenced Compact MME trains
in mixed resident graphs. The
[large HBM snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/5d9391387c3885bf352f43698f94265d3031d35c)
corresponds to upstream revision `bec3b56d` and added large contiguous and segmented HBM arenas
to resident sessions. The
[small VLM snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/554ac5c87d9540c81b5e4d53a5789940d46f97e4)
corresponds to upstream revision `6e075caf` and sets the small VLM mode on authenticated H6
launches in standalone and resident graph sessions. The
[resident graph snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/b9dc7a7b17ce4c4a47d466ab54a43638dd6e8cd5)
corresponds to upstream revision `c7c5682e` and added resident MME and TPC graphs, checked dense
slices, mixed H6 execution, reciprocal and exponential lookup support
and a separate Compact Mode 3 MME runtime. The
[H6 snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/dbccdf95311e05fd089cb9b59994b664a0a38768)
corresponds to upstream revision `6b039dba` and added authenticated TPC instruction checks and
owner-scoped installation of H6 special-function tables. The
[FP32 snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/20b5c53a1d61f6f79d17c6d501e0028134fa1e04)
corresponds to upstream revision `8c3b33df` and added direct FP32 output,
independent batches and explicit physical B layout. The [chain snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/043adcce66e66b1cea8e54d5784e6b68c28dc041)
corresponds to upstream revision `2594ffd5` and introduced strided BF16
geometry, checked TPC launches and MME → TPC → MME chains.
The [initial snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/c8bf06ee4aadae4f42b8da4e71012e0ac598ba06)
corresponds to upstream revision `44437fa4`. Extended modes require their
own image capability checks.

## Source

This snapshot uses the three crates from G2CFirm revision
`8dde532bfd06d2d2a0084d9ea192c2879e145b8e` with the device open diagnostics
backported from `6b5ef28828ded73a41f20e9303aac47f578db796`.
This revision adds the scheduling and program reuse changes through
`50fc9dac7b542e7f46d012d7b7d45d6016a9f76a` and the parallel, tiled
and packed product library changes through upstream revision
`82f5f22007433f76acac9dbbbfffdfeecfe33e86`. Stock completion windows
and the tiled fallback fix come from upstream revision
`f7296183128a8eb58b120cc2c7ca4740326fbbe1`. Dense row tiles and
stock FP32 list grouping come from upstream revision
`936725213da6e10b7733e1f2ae60bfd1f1073860`. MME column reuse and
physical transposed weight validation come from upstream revision
`7b0c16b82eceac9996ba68d232181fabc5c4588b`. Native FP32 batches and
their guarded example come from upstream revision
`6ea97220ab1b6eabb487d88473804d3564eb3609`. The window timing APIs and
example come from upstream `9d35654580bdb3290fffd55533b0aed66ba16b5a`.
The offline worker report comes from upstream revision
`48592912406c0bebaedfb9d596de9b998ed67d0f`. Its SDK tests use synthetic
inputs. Image pins and hardware dependencies are unchanged.
The stock MME shared allocation checks come from upstream revision
`13acccf1c47f2fbe09faba28d13d7a31b9aabd04`. Load-time planning and the larger
stock limit come from upstream `7767d412dc2549ee57232dd7540ba95bd999a0d5`.
Dense row blocks, split planes and full-K matrix panels come from
upstream `adeaebed03f5f505cfe235ac5dd26d6da6c0b650`. Stock row loops,
wider panels and the larger native FP32 batches come from upstream
`c6b85bc4ae4472020bc27debad3402ad9e46d2ae`. The programmable TPC compiler
comes from upstream `71de50abf76e3d0b3b56ba7714b2f7ce75e24c5b`. Output updates,
K halves, ordered scratch reuse, sparse counter checks, SRAM operands in
matrix walks and the TPC list query come from upstream
`514ba5283a123df05545af8270e7673b4634454d`.

The SDK ships the Rust implementations, tests and local C11 loader
fixtures. Checks against matching firmware C headers and ARC executables
run in the upstream tree. Firmware sources, binaries and vendor libraries
are distributed separately.

Exact N×K widths, 128-column and 128-row plans, short FP8-143 lists,
`PacketError::CommandSpace`, plan selection at open, the command page
bound and the larger arenas come from upstream revision
`9ad4f6868af2d8f989b0a306c48bdb2c3e23be49`.

Exact FP8-143 N×K widths and the BF16 hold check come from upstream
revision `45f3774b00071ed354c74da230fe92c3cfbb729c`.

The tiled window page count, FP32 tile trains and device open retries come
from upstream revision `63cbdb259532ef9ef48b75f0b990ad05c915e7ec`.

Shared FP32 tile lists, windows on Compact owners, host compilation, shared
run-table pages, table retention and the 224 MiB Compact arena come from
upstream revision `1d45aa8542700a9393653b40234720e5c9af3551`.

Longer BF16 reductions, strict FP32 accumulation, FP8 row loops and host
reads in pieces come from upstream revision `cf5d911c0aec643f9de45503fe0686d098e4f1bb`.

Upload buffers, shared K/V rows, FP32 panels and the stale address check come
from upstream revision `e54552fcc717e3a9170f61eeea05ffa20a07b5f3`.

Taller Compact slots and early list ends come from upstream revision
`1d91e0a863c363ee22a23ae81452e5ea6d6fcb84`.

FP8 exponent bias 3 in the row walks comes from upstream revision
`8a9f6088768587c6b5a5c0464a7527f4e8666edc`.

BF16 weights in SRAM for long N×K products come from upstream revision
`4aa486c7f74a3e1916ee63db14d055d29401d9eb`.

Views of many value products come from upstream revision
`de940c0aa6ff41b41eef94ad94bb316b1d51603b`.

The choice of programs with early list ends comes from upstream revision
`135a0fe457879af85c76c761bf70fe0a7b686df6`.

The report of late uploads at a close comes from upstream revision
`f670f76abf093d0f53254674eb9627f1a6f59e1e`.

The faster graph checks come from upstream revision
`9d1eef556cb5f85a76e246419d82c4ec02033150`.

The error for a refused route word comes from upstream revision
`f8f58069154fb8b35eb0ecc2e7b3000af2db163c`.

All FP8 exponent biases on every walk come from upstream revision
`9dcad446dbbc0905f79c0701e015fdce84d1b393`.

The limit for completion reports comes from upstream revision
`05046df0d7991dfc7795be3974b9e7264b874924`.

The second look after the limit comes from upstream revision
`c8d33b22fa45ffddd5bff4987190ae6abe221bea`.

The reuse of SRAM banks with Compact MME comes from upstream revision
`907655b08c1541dc6af548c745d46344d17fb171`.

Exchanges between two to four cards come from upstream revision
`c5fc566ea1ee6deea518d8728a313fda4d8180c0`.

Compact MME, joined eDMA, SRAM scratch reuse and multi-window card exchanges
come from upstream revision `634b350c932b91cb303742036354088e8f29a6d0`.

Collectives (`broadcast`, `send_recv`, `reduce_scatter`, fixed-order FP32/BF16
`all_reduce`, 16 MiB cap), `ExchangeRunReport` with 50 MHz CP0 entry/exit
timestamps and BAR0 audit reduction, `ExchangeWaiter::ComputeEdma(0)`, and
opt-in 2-card NIC `ADD` come from upstream revision
`587f2de5b1e5f1c5d838ba0d002ac10e53d2170b`.

The plain DAG override accessor comes from upstream revision
`1e94774170b2b0a669a412ea7f2cc8537edbc149`.

The session budget breakdown, the kept mappings of an undrained standalone
exchange and the long exchange chains come from upstream revision
`dc704ccfeecd650e4a237d14858d1cdcec940460`.

The held cards of the probe tools and the earlier rotator refusals come from
upstream revision `b2feb3d6bc27bca6fd6cece5fc37b1c20d395127`.

The frozen MME C ABI headers in `include/`, caller-accepted `libhl-thunk.so`
digests, `DagSession::is_tainted()`, pitched DAG view checks, and post-deadline
teardown port rechecks come from upstream revision
`1d3a6924849ff47de1f322acccdbe7bb6ade4502`.

The standalone Direct-SCAL V1 MME (`MODE_INDEXED` and `MODE_ROUTED`) checks and
`Train::stock` come from upstream revision
`dd30c91e58edb7f6d651ac5e942d814bfd8257fd`.

Per-launch dynamic base registers on `PreparedDag`, multi-process
`ExchangeParticipant` / `224 MiB` wide joined shared / Compact reports across
`join_ready()` / `64 MiB` `MAX_EXCHANGE_BYTES`, `DenseF32Batch` SRAM VAs /
generalized short rows / B-stationary full-`M` walks, and the fail-closed
`.tpc_metadata` `partialStore` guard come from upstream revision
`62077b88b5a5b33ca1142a46234356d7e4d5cf7e`.

`CompactTrain::fp32_with_layout` and `open_compact_mme_sram_b` session parity
come from upstream revision `be2d312d677988340c586c130a84da1c720b6102`.

The `ST_TNSR_SQZ` (store opcode `0x16`) fail-closed scan and bounded
`ST_TNSR` partial-store fix come from upstream revision
`ec54fdd6b4b14309319c2a8ed3f61b8d46110b54`.

Authoritative per-DAG and session SRAM footprint accounting (`SramFootprint`,
`Dag::sram_footprint()`, `PreparedDag::sram_footprint()`,
`DagSession::sram_allocated()`, and `DagSession::prepared_sram_peak()`) comes
from upstream revision `e91f0ffe616f1a63d7a3199734d6ebad2041a1ac`.

## License

Available under either the [MIT license](LICENSE-MIT) or the
[Apache License, Version 2.0](LICENSE-APACHE), at your option.
