# Replace one Stage 5 firmware image

An engine can supply its own scheduler or worker **in place of a G2CF or stock image**.
The other slots keep the site's choices. The portable `g2cf_exec::firmware` module
prepares and verifies a Gaudi 2 SCAL 1.24.2 plan offline. It adds no dependencies,
does not open a device and needs no vendor library to plan a deployment. Image
files come from the integrator and the site's own stock installation.

1. Pick the baseline and [verify one replacement](#verify-one-replacement).
2. [Deploy a checked plan](#deploy-a-checked-plan) in an isolated directory on
   Unix. A fresh child process can use it without changing the parent.
3. Use the engine's own host implementation for a new ABI. Two existing
   hosts can keep their compute protocol while loading a replacement.
   See [the stock-scheduler DAG adapter](#keep-the-stock-scheduler-and-select-an-mme)
   and [the V5 adapter](#run-compatible-custom-compute-firmware).

A digest authenticates a file only when the expected digest comes from a
trusted channel. No digest, wrapper or successful plan establishes that a
program is safe, implements the specified ABI, handles the selected physical
cores or works with its peers. The usual typed execution APIs keep their
release checks. This mechanism does not flash the card.

## Verify one replacement

An engine author with a linked ARC ELF can package it with the separate
`g2cf-img` tool from the firmware project.
The SDK needs only wrapped images.
Here `my_tpc.bin` covers the TPC cluster. The four example values describe the
author's own ABI. Use the actual values compiled into your release.

```sh
g2cf-img pack-external-arc tpc ./my_tpc.elf ./my_tpc.bin 0x31435058 1 0x1 0x3000
g2cf-img verify-external-arc tpc ./my_tpc.bin "$SHA256" 0x31435058 1 0x1 0x3000
```

Set `SHA256` to the independently authenticated 64-digit hexadecimal SHA-256
of the **complete wrapped file**, without a prefix or whitespace. The
packager reports that digest for the release author. The offline example
prints a manifest, or the exact guarded JSON patch with `--patch`.

```sh
cargo run --locked --offline -p g2cf-exec --example custom_firmware -- \
  "$STOCK_DIR" --compute "$G2CF_DIR" \
  --override tpc ./my_tpc.bin "$SHA256" 0x31435058 1 0x1 0x3000

cargo run --locked --offline -p g2cf-exec --example custom_firmware -- \
  "$STOCK_DIR" --compute "$G2CF_DIR" \
  --override tpc ./my_tpc.bin "$SHA256" 0x31435058 1 0x1 0x3000 --patch
```

Use at most one baseline flag immediately after the stock directory. Repeat
`--override ROLE FILE SHA256 MAGIC ABI CAPS CONTROL` for distinct roles in a
single request. The example accepts decimal and `0x` numbers. It reads each
selected file, including disabled clusters, before printing anything. It
never writes a directory or runs the program.

| Baseline | Flag followed by image directory | G2CF files before overrides | Resource layout |
|---|---|---:|---|
| `Base::Stock` (default) | Omit the flag and directory | 0 | `Stock` |
| `Base::G2cfDag(MmeImage::Compact)` | `--mme-compact` | 1 | `FullSram` |
| `Base::G2cfDag(MmeImage::Reports)` | `--mme-reports` | 1 | `FullSram` |
| `Base::G2cfDag(MmeImage::SramB)` | `--mme-sram-b` | 1 | `FullSram` |
| `Base::G2cfCompute` | `--compute` | 4 | `FullSram` |
| `Base::G2cfLocal` (preview) | `--local` | 7 | `FullSram` |
| `Base::G2cfStockNic` (preview) | `--stock-nic` | 15 | `FullSram` |

Each DAG baseline changes only the MME. All three files are named
`eng_g2cf_mme.bin`, so keep the releases in separate directories.
`Choice::Mme` selects a specific release in a later layer.
The four compute pins are V5 Prefix, Mode 5 TPC, Compact MME and streaming
eDMA. The local preview adds both PDMA workers and ROT, retaining the entire
stock network stack. The 15-image preview adds the five collective schedulers
and the guarded physical-copy network eDMA PM, SM and slave. Same-named
preparation-only eDMA images fail the digest check. **Both NIC images stay
stock in every baseline.** A change to either requires an explicit external
selection. The preview sets have partial qualification for local work.
Neither establishes distributed traffic, end-to-end collective compatibility
or permission to use a network endpoint. External mixtures need independent
qualification. Extra verification, staging and any requalification are opt-in.

## Precedence and paired changes

`Overrides::new(base)` starts a site policy. Call `site.layer()` to freeze
its effective choices as another caller's baseline, including earlier
external replacements. A clone preserves the same baseline and pending
selections. Changes affect only that instance. Later explicit selections
win. `Choice::Inherit` restores the layer's baseline, `Choice::Stock` forces
the original vendor slot, and `Choice::G2cf` selects the catalog pin for that
slot. There is no built-in NIC replacement. A site can also make a baseline
entirely out of its own images.

```rust
use g2cf_exec::firmware::{Abi, Base, Choice, External, Overrides, Role, digest};

fn select(site: &Overrides, expected_pin: &str, new_pin: &str)
    -> g2cf_exec::firmware::Result<Overrides>
{
    let mut request = site.layer();
    let abi = Abi {
        magic: 0x31435058, version: 1, caps: 1, control_offset: 0x3000,
    };
    let binary = External::new("my_tpc.bin", digest(new_pin)?, abi)?;
    request.set_if(&[(Role::Tpc, digest(expected_pin)?, Choice::External(binary))])?;
    Ok(request)
}

fn engine_request(release_pin: &str) -> g2cf_exec::firmware::Result<Overrides> {
    let site = Overrides::new(Base::G2cfStockNic);
    let old_tpc = site.image(Role::Tpc)?.sha256_hex();
    // Authenticate the release pin in the calling application.
    select(&site, &old_tpc, release_pin)
}
```

For a coupled scheduler/worker change, pass both
`(role, expected_previous_digest, choice)` entries to **one** `set_if`.
Every condition sees the same previous selection. A stale pin, duplicate
role, invalid ABI or filename collision rejects the entire edit. This
atomicity applies to the policy in memory. `verify` separately authenticates
the files before producing any usable `Plan`.

* Call `selected.verify(|role, basename| ...)` with a bounded trusted reader
  returning `std::io::Result<Vec<u8>>`. Select the source root by
  `selected.image(role)?.source()` before entering the reader, as in the
  example. The engine, site and vendor may use separate roots.
* `Plan::files()` gives the 17 requirements in stock order.
  `Plan::replacement(role)` retains exact verified bytes for G2CF or external
  images. It returns `None` for stock. Keep vendor files installed in place.
  `Image::check` revalidates each final file. `Plan::manifest_json()` includes
  filenames, slot pointers, source, size, full digests, external ABI values
  and the SHA-256 of `Plan::patch_json()` including its final line feed.
* Apply exactly one patch to the **original** 1.24.2 default document.
  Regenerate it from the layered selection instead of stacking patches.
  All RFC 6902 `test` operations precede edits. They guard slot identities,
  scheduler/core and QMAN mapping, queue and member assignments, and memory
  regions. Port availability still comes from the site.
* `Layout::Stock` keeps resources unchanged. `PrivateSync` verifies the
  existing SM2 pools and SM3 completion allocation, then appends SM2 SOBs
  512–519 and monitors 640–663. `FullSram` also changes
  `tpc_barrier_in_sram` from true to false. `set_layout` is independent of
  slot changes. Restoring one stock file leaves the layout unchanged.
  Use a matching layout and prove the whole combination before launch.

## Slot keys

The number in the first column is the array index within `/gaudi2/cores`,
not necessarily a physical ARC ID. `Role::pointer()` returns the exact
`binary_name` JSON pointer. SCAL appends `.bin` once.

| Slot | CLI and manifest key | Scope |
|---|---|---|
| Scheduler 0 | `sched-compute` | ARCFARM_0 |
| Scheduler 1 | `sched-scaleout-recv` | ARCFARM_1 |
| Scheduler 2 | `sched-scaleout-send` | ARCFARM_2 |
| Scheduler 3 | `sched-garbage-reduction` | DCORE1_MME_0, physical ARC 4 |
| Scheduler 4 | `sched-scaleup-recv` | ARCFARM_3, physical ARC 3 |
| Scheduler 5 | `sched-scaleup-send` | DCORE3_MME_0 |
| Cluster 0 | `tpc` | All compute TPCs |
| Cluster 1 | `mme` | Both compute MMEs |
| Cluster 2 | `edma` | Compute eDMA |
| Cluster 3 | `edma-nic-pm` | Cluster default for DCORE2_EDMA_1 |
| Cluster 3, member 1 | `edma-nic-sm` | DCORE3_EDMA_0 |
| Cluster 3, member 2 | `edma-nic-slave` | DCORE3_EDMA_1 |
| Cluster 4 | `pdma-rx` | PDMA_0 |
| Cluster 5 | `pdma-tx` | PDMA_1 |
| Cluster 6 | `nic-scaleup` | Stock scale-up NICs by default |
| Cluster 7 | `nic-scaleout` | Stock scale-out NICs by default |
| Cluster 8 | `rot` | Both rotators |

## Author an external image

Choose a unique basename matching `[a-z][a-z0-9_-]{0,59}\.bin`.
Reserved device names and catalog names are excluded. The SHA-256 pin must
be nonzero. Author a little-endian ARC program with a reset and a trap
vector at HBM offsets 0 and 4. Both point to even executable addresses
inside the 256 KiB HBM image starting at `0x40000000`, outside the vectors,
tag and metadata mirror. Keep this four-word tag file-backed at HBM
offset `0x80`. The offline verifier checks each word exactly. The separately
pinned G2CF Compact MME has an older eight-word tag. An externally built MME
uses the four-word external format even when it implements that same runtime ABI.

| HBM offset | Little-endian u32 | Example |
|---|---|---|
| `0x80` | Nonzero caller magic | `0x31435058` |
| `0x84` | Nonzero ABI version | `1` |
| `0x88` | Capability bits defined by the caller | `1` |
| `0x8c` | Byte offset of the private control block in DCCM | `0x3000` |

For example, reserve `.g2cf_tag 0x40000080 : { KEEP(*(.g2cf_tag)) }`
in your linker script. A source declaration for that section is

```c
#include <stdint.h>
__attribute__((used, section(".g2cf_tag")))
const uint32_t identity[4] = { 0x31435058u, 1u, 1u, 0x3000u };
```

Reserve at least 32 bytes in writable non-executable, zero-initialized
DCCM. A new private ABI needs identity, capabilities, state, fault,
heartbeat, sequence and acknowledgement fields. Use the **entire exact
role-specific control layout** when implementing a published protocol.
The existing workers have additional fields and different offsets.
Use a four-byte aligned offset of at least `0x424` for engines or
`0x59c` for schedulers to leave the stock register and checkpoint area
intact. `Role::control_limit()` is exclusive. Only the four ARCFARM
schedulers can use offsets up to `0x10000` exclusive. The two MME-hosted
schedulers and every engine use the lower `0x8000` bytes. Check the full
control area, all queues and any temporary storage for overlap. The caller
must verify boot identity and state on every active core before submission.

### Existing guarded version tags

If a previously built image already carries `[marker, magic, version,
!marker]`, select that format explicitly with `External::with_guarded_tag`
or add `--guarded-tag OFFSET MARKER` directly after its `--override`
arguments. The byte offset is relative to HBM, aligned to four bytes,
at least `0x80` and outside the metadata mirror. The marker must be
neither zero nor all ones. The checker reads exactly those four words.
It never searches the image or falls back to a different tag.

This format carries no capabilities or DCCM address. Specify zero for
the declared capabilities, obtain the control offset from the trusted
release and verify its actual layout at boot. The manifest records
`external_abi.guarded_tag`. A guarded version tag cannot substitute
for a V5 compute identity.
Keep normal SCAL initialization, stock mode, diagnostics and fault handling
in your firmware. An ABI tag alone implements none of these.

The strict ELF packer requires a file-backed vector table and tag plus a
writable, non-executable `PT_LOAD` covering the control prefix in a
`NOLOAD` section. The checked wrapper starts with a 44-byte class-specific
header (configuration version `0x1a`, firmware 2.0), zero DCCM at offset
`0x2c` and HBM immediately after that. DCCM occupies 32 KiB in an engine
wrapper and 64 KiB in a scheduler wrapper. The same 44-byte header appears
again at HBM offset `0x38000`. A wrapped file is exactly `0x4802c` or
`0x5002c` bytes. Offline checks on a wrapped file verify its structure and
identity. Only a source and ELF audit can establish what executes there.

## Evidence and verification

The Tier B [HCL host interface][host] defines the register arrays, class
UUIDs and metadata. The [SCAL firmware loader][loader] resolves basenames,
reuses images by name and selects a wrapper size by class. The external
four-word tag is a G2CF integration convention. The stock slot indices,
assignments, private resource guards and 17 stock digests target the
Tier C SCAL 1.24.2 package with library SHA-256
`14f8b63e2592569a7b79ddd5215382d9ac959416f759bc34112e348343cccaa0`.
Other releases need independent catalog and topology validation.

Offline tests checked every slot, paired rollback, malformed containers,
control boundaries and deterministic output. An independent check against
the installed 1.24.2 configuration validated each baseline, an additional
ROT slot on the four-image baseline and an external guarded NIC image on
each single-MME baseline. Changing the pin, capabilities or role class,
repeating a role and reusing a reserved filename all failed. These checks
opened no device. The TPC tag above is an authoring example. Replace its
digest and values with your own release data.

[host]: https://github.com/HabanaAI/HCL/blob/11f9114b88038174d8b2c9ac09e2295b75455078/dependencies/qman_fw/engines-arc/include/gaudi2_arc_host_packets.h#L511-L760
[loader]: https://github.com/heyuanliu-intel/Intel_Gaudi3_Software/blob/6de1f66a4ab658685f23dbe007bdc9eb8fe8dbdf/scal/src/platform/gaudi2/scal_init_gaudi2.cpp#L1393-L1445

## Deploy a checked plan

On Unix, use a protected parent directory and an absolute, canonical
destination that does not yet exist. The stock directory is the site's
existing firmware installation. The following function takes the plan from
`Overrides::verify`. The caller supplies a trusted child executable that
understands the selected wire protocol.

```rust
use g2cf_exec::firmware::Plan;
use std::{io, path::Path, process::{Command, ExitStatus}};

fn launch(plan: &Plan, destination: &Path, stock: &Path, engine: &Path)
    -> io::Result<ExitStatus>
{
    let deployment = plan.stage(destination, stock)?;
    let mut child = Command::new(engine);
    deployment.configure(&mut child)?;
    child.status()
}
```

`stage` writes the checked replacement bytes in `images/`, links unchanged
images to their exact stock paths, writes `manifest.json` and writes
`config.json` last. It refuses to overwrite an existing destination.
`configure` rechecks the files and sets `HABANA_SCAL_BIN_PATH` and
`SCAL_CFG_OVERRIDE_PATH` on that child only. It clears
`HABANA_SCAL_DEBUG_BIN_PATH` on the child. It does not acquire a lease or
initialize SCAL.

Before opening SCAL in the child, reconstruct the plan from trusted release
pins. Call `plan.check_deployment(destination, stock)?`, then
`deployment.check_active()?`. Keep the parent directories, private files,
vendor installation and loader environment protected against concurrent
writers through shutdown. Check failure stops startup. Leave an incomplete
directory unused. After all children close, the application can remove
its private directory. To roll back, launch a new process with the previous
plan. Never switch images underneath an active context.

## Keep the stock scheduler and select an MME

The [DAG example](crates/g2cf-exec/examples/custom_dag.rs) selects
`stock`, `compact`, `reports` or `sram-b`. It uses `Layout::FullSram` for
all four choices. Each invocation needs a fresh destination. For `stock`
the MME directory argument is unused.

```sh
cargo build --locked -p g2cf-exec --example custom_dag
target/debug/examples/custom_dag --preflight reports \
  "$STOCK_DIR" "$REPORTS_DIR" "$PRIVATE_PARENT/check" --segmented
```

`--stage` only writes a checked deployment. `--preflight` also verifies
the child environment, loader and profile without opening a card. Under
an exclusive lease, `--round-trip` runs two guarded BF16 identity products.
Add `--h6 TABLE` last to verify the caller-provided H6 file before opening
the device and install it using the scheduler selected by this deployment.
The standard H6 digest check still applies. Reports and SRAM-B enable
completion reports. All round trips check close before reporting success.
On HL-225 with SCAL 1.24.2 all four profiles passed with a contiguous
32 MiB HBM allocation and again with four 8 MiB segments. Both NIC
clusters kept their installed images throughout these eight runs. The
complete sweep also passed with H6 enabled.

An integrator can explicitly replace one or both NIC slots in this plan.
Declare the readable, side-effect-free DCCM prefix with
`External::with_nic_discovery(NicDiscovery { words, heartbeat_word })`.
The CLI equivalent is `--nic-discovery WORDS HEARTBEAT_WORD` after the
tag arguments. Use 8–32 words and a zero-based heartbeat index in that
range after the identity. Both are relative to `control_offset`. Include
the state and fault fields needed by the boot validator. An image
requiring a larger or noncontiguous area needs its own host integration.

The common engine type must be 7 for scale-up and 8 for scale-out.
For an existing guarded image that leaves this word at zero, explicitly
select `External::with_zero_nic_kind(arc_word)` after the guarded tag and
NIC discovery declarations. The CLI takes `--zero-nic-kind ARC_WORD` in
the same position. This requires zero on every core of the selected
cluster. Each private sample must contain that core's physical ARC ID
(45–68) at the specified zero-based word index, distinct from the
magic, version and heartbeat. The manifest records this index as
`external_abi.nic_discovery.zero_kind_arc_word`. Other slots retain
their own type checks. A stale type, rank substituted for a physical ID,
or ID change while waiting for heartbeat progress fails admission.

Use `runtime::custom::dag_preflight` and the unsafe `custom::open_dag`
entry point. It rejects undeclared prefixes, duplicate cores and missing
external clusters. In addition to standard SCAL health checks, it polls
the declared private heartbeat for up to three seconds. The first two
words of every sample must match magic and version. For standard tags,
word 2 must equal the declared capability mask. `NicBinding` gives the
engine both samples, the release identity and SCAL status. Check the
private state, fault and remaining protocol fields for each rank. Reject
inconsistent observations because volatile reads can span an update.
Stock slots incur no private reads.

The external code must be independently audited and trusted before it
boots. It must leave compute, synchronization and memory ownership intact,
including during failure and shutdown. NICs must stay idle or operate
under an independently managed lifetime. The adapter owns the only
compute handle. It supplies no writable mapping, shutdown hook, transport
or permission to transmit. Quiesce all independently managed work before
closing the session, even on failure. The external NIC path passed offline
manifest and deployment checks only. Keep a stock-slot fallback.

## Run compatible custom compute firmware

The Linux x86-64 `runtime::custom` adapter supports independent replacements
of the compute scheduler, MME, TPC and compute eDMA roles on the full SRAM
layout. It requires the other 13 stock images, including both NICs. An
external build carries the declared control identity at HBM offset `0x80`.
The built-in MME pin retains its historical image tag.

| Role | DCCM control offset | Magic | ABI | Capabilities |
|---|---|---|---|---|
| Compute scheduler | `0x3000` | `0x31533247` | 1 | `0x7f` or `0xff` |
| Compact MME | `0x2400` | `0x314d3247` | 1 | `0x1ff` |
| TPC | `0x3000` | `0x31543247` | 1 | `0x3f` |
| Compute eDMA | `0x3000` | `0x31443247` | 1 | `0x1f` |

`runtime::custom::preflight` checks the active deployment and pinned
libraries without opening a device. The live `unsafe` entry point
`runtime::custom::with_program_owner` requires an independent code audit,
a trusted release, an exclusive card lease and full protocol compatibility.
A worker that signals before DMA completes can corrupt host memory. The
adapter retains the V5 live discovery, generation checks, retirement proofs
and close checks. The caller owns any other protocol and its host driver.
A separately packaged image does not enter a standard runtime allowlist.

The [complete example](crates/g2cf-exec/examples/custom_v5.rs) substitutes
a previously qualified V5 scheduler under the name `caller_v5.bin`. Its
reviewed digest is fixed in the example. Prepare one unused destination
per invocation. `COMPUTE_DIR` supplies the unchanged Compact MME, Mode 5
TPC and streaming eDMA images. `--stage` needs no device or SCAL libraries.
`--preflight` also checks the child loader in a fresh process.

```sh
cargo build --locked -p g2cf-exec --example custom_v5
target/debug/examples/custom_v5 --preflight \
  "$STOCK_DIR" "$COMPUTE_DIR" "$CALLER_BIN" "$PRIVATE_PARENT/check"
```

Under the card queue's exclusive lease, use `--round-trip` with another
fresh destination to repeat the data check. On 2026-12-14 UTC, an HL-225
running SCAL 1.24.2 loaded the alternate scheduler
`ef111947b29a081fd1614d7cb6a4204b2e699e44892c9b2898f86570126fc189`.
The external packer reproduced the original wrapped bytes from the linked
ELF. The standard V5 preflight refused the modified configuration. The
explicit adapter found the selected `0x7f` scheduler in place of `0xff`,
verified the worker group and all 26 empty queues, wrote and read 8,192
bytes twice with complementary patterns, and closed cleanly. This test
establishes the override path for that specific combination. It makes no
compatibility or speed claim for a third-party implementation.
