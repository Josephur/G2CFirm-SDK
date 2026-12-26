// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline two-card gather on a crossed pair.
#[path = "card_exchange/mod.rs"]
mod example;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    example::run(&[0, 2])
}
