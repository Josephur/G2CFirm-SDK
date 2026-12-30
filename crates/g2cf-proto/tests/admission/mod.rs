// SPDX-License-Identifier: MIT OR Apache-2.0
//! What the comparisons with the separately proved OpenRattle program share.
//! Each case is one question with its answer, see openrattle/proofs.toml.

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn bytes(hex: &str) -> Vec<u8> {
    assert!(hex.len().is_multiple_of(2));
    (0..hex.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&hex[at..at + 2], 16).unwrap())
        .collect()
}

/// Seeded and repeatable on every host.
pub fn random() -> impl FnMut() -> u64 {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    }
}

/// Counter addresses on either side of each edge of the four blocks.
pub fn counters() -> Vec<u32> {
    let blocks = [0xf410_0000u32, 0xf430_0000, 0xf450_0000, 0xf470_0000];
    let edges = |first: u32| (first - 4..=first + 4).chain(first + 0x7ff8..=first + 0x8000);
    blocks.into_iter().flat_map(edges).collect()
}

/// Every answer must be reached often enough for the comparison to mean something.
pub fn assert_reached(cases: &[(String, String)], answers: &[&str], least: usize) {
    for start in answers {
        let n = cases.iter().filter(|(_, a)| a.starts_with(start)).count();
        assert!(n >= least, "{n} cases answer {start}");
    }
}

/// Write every question with its answer for scripts/check_proofs.py.
pub fn write(cases: &[(String, String)]) {
    let path = std::env::var_os("G2CF_CASES").expect("set G2CF_CASES to a new file");
    let text: String = cases.iter().map(|(q, a)| format!("{q}\t{a}\n")).collect();
    std::fs::write(path, text).unwrap();
}
