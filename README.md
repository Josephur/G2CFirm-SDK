# G2CFirm SDK

Three Rust crates for Intel Gaudi 2. The workspace builds offline with Rust
and Cargo. It has no external Rust dependencies.

| Crate | Purpose |
| --- | --- |
| [g2cf-proto](crates/g2cf-proto) | `no_std` firmware ABI types, control blocks, register definitions and validation |
| [g2cf-mme-desc](crates/g2cf-mme-desc) | `no_std` MME descriptor construction for BF16 and FP8 GEMMs |
| [g2cf-exec](crates/g2cf-exec) | Direct-SCAL memory plans, command encoding and an opt-in Linux x86-64 runtime |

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
```

These checks require no card, firmware images, SDK installation or device
permissions. On-device execution requires compatible runtime libraries,
an exclusive accelerator lease and a successful preflight. See the
[execution guide](crates/g2cf-exec/README.md) before using the runtime.
The TPC, eDMA and scheduler firmware fixtures are experimental.

## Snapshots

The current snapshot adds strided BF16 geometry, checked TPC kernel launches
and MME → TPC → MME command chains. The [initial SDK snapshot](https://github.com/Josephur/G2CFirm-SDK/tree/c8bf06ee4aadae4f42b8da4e71012e0ac598ba06)
corresponds to upstream revision `44437fa4`. Pin that SDK commit to keep
the earlier descriptor and execution APIs. Both snapshots use the same
`g2cf-proto` tree.

## Source

This snapshot contains the three crates from G2CFirm revision
`2594ffd5bad03182d06bc0b1b10ac3aa3c6acfcf`. The SDK ships their Rust
implementation and tests. The checks against the four matching firmware C
headers run in the upstream tree. Firmware sources, binaries and vendor
libraries are distributed separately.

## License

Available under either the [MIT license](LICENSE-MIT) or the
[Apache License, Version 2.0](LICENSE-APACHE), at your option.
