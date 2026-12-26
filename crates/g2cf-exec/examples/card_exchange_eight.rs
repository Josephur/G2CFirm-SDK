// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline TPC gather across all 28 pairs. Never opens a device.
#[path = "card_exchange/mod.rs"]
mod example;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    example::run(&[0, 1, 2, 3, 4, 5, 6, 7])
}
