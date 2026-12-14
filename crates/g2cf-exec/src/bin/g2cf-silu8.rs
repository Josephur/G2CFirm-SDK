// SPDX-License-Identifier: MIT OR Apache-2.0
//! Explicit qualification of the packed, phased eight-row activations.
use g2cf_exec::tpc::native::bf16::Image;
use std::{env, fs, io::Write};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const USAGE: &str = "g2cf-silu8 emit silu|silu-mul FILE
g2cf-silu8 audit [H6]
g2cf-silu8 smoke silu|silu-mul H6
g2cf-silu8 bench H6 [--reverse]";

fn image(name: &str) -> Result<Image> {
    match name {
        "silu" => Ok(Image::PhasedSilu8),
        "silu-mul" => Ok(Image::PhasedSiluMul8),
        _ => Err(USAGE.into()),
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    if let ["emit", name, file] = args[..] {
        let image = image(name)?;
        let text = image.emit()?;
        let info = image.verify(&text)?;
        fs::File::create_new(file)?.write_all(&text)?;
        println!("{image:?} {info:?}");
        return Ok(());
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use g2cf_exec::runtime::native_bf16::phased;
        use std::path::Path;
        match args[..] {
            ["audit"] => return phased::audit(None),
            ["audit", h6] => return phased::audit(Some(Path::new(h6))),
            ["smoke", name, h6] => return phased::smoke(image(name)?.plan().kernel, Path::new(h6)),
            ["bench", h6] | ["bench", h6, "--reverse"] => {
                return phased::benchmark(Path::new(h6), args.len() == 3);
            }
            _ => {}
        }
    }
    Err(USAGE.into())
}
