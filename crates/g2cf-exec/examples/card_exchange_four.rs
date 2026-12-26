// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline four-card gather on all six pairs.
#[path = "card_exchange/mod.rs"]
mod example;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    example::run(&[0, 1, 2, 3])
}
