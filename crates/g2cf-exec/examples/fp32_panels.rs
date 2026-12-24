// SPDX-License-Identifier: MIT OR Apache-2.0
//! N×K panel products with an FP32 store against the 64-row FP32 tiles, the
//! BF16 panel and a host reference. Offline by default. Live modes require
//! an exclusive lease and the images and SCAL override of the named owner.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "fp32_panels/live.rs"]
mod live;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "fp32_panels/plans.rs"]
mod plans;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> plans::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args[..] {
        [] | ["offline"] => plans::offline(),
        ["pilot", owner] => live::run(owner, |c| live::check(c, &plans::checked()[..2])),
        ["check", owner] => live::run(owner, |c| live::check(c, &plans::checked())),
        ["biases", owner, a, b] => {
            let bias = [a.parse()?, b.parse()?];
            let mut cases = plans::checked();
            cases.retain(|c| c.fp8);
            cases.iter_mut().for_each(|c| c.bias = bias);
            live::run(owner, |c| live::check(c, &cases))
        }
        ["graph", owner] => live::run(owner, live::graph),
        ["lists", owner] => live::run(owner, live::lists),
        ["forward", owner] => live::run(owner, |c| live::timed(c, false)),
        ["reverse", owner] => live::run(owner, |c| live::timed(c, true)),
        _ => Err("usage: fp32_panels [offline | {pilot | check | graph | lists | forward | reverse} {stock | compact} | biases {stock | compact} BIAS_A BIAS_B]".into()),
    }
}

#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("the Direct-SCAL example targets x86-64 Linux")
}
