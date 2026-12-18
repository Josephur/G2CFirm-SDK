// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline raw text generation and verification. No device access.
use g2cf_exec::{
    kernel::Kernel,
    tpc::native::{Plan, Pointwise},
};
use g2cf_proto::crypto::sha384;
use std::{
    env,
    error::Error,
    fs,
    io::{Read, Write},
};

const USAGE: &str = "usage: g2cf-tpc emit|check copy|add|add-mul|xor-add 1|2|4|8 FILE
       g2cf-tpc compile|verify SOURCE 1|2|4|8 FILE";

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [mode, kernel, width, path] = args.as_slice() else {
        return Err(USAGE.into());
    };
    if matches!(mode.as_str(), "compile" | "verify") {
        use g2cf_exec::tpc::native::compiler::Program;
        let mut source = String::new();
        fs::File::open(kernel)?
            .take(65537)
            .read_to_string(&mut source)?;
        let program = Program::parse(&source)?;
        let width = width.parse()?;
        let (text, report) = if mode == "compile" {
            let image = program.compile(width)?;
            fs::File::create_new(path)?.write_all(&image.text)?;
            (image.text, image.report)
        } else {
            let mut text = Vec::new();
            fs::File::open(path)?.take(32769).read_to_end(&mut text)?;
            let report = program.verify(width, &text)?;
            (text, report)
        };
        println!("offline only, unroll {width}, {report:?}");
        println!(
            "inputs {:?}, outputs {:?}",
            program.inputs(),
            program.outputs()
        );
        digest(&text, path);
        return Ok(());
    }
    let kernel = match kernel.as_str() {
        "copy" => Pointwise::Bf16Copy,
        "add" => Pointwise::Bf16Add,
        "add-mul" => Pointwise::Bf16AddMul,
        "xor-add" => Pointwise::U32XorAdd,
        _ => return Err(USAGE.into()),
    };
    let plan = Plan {
        kernel,
        unroll: width.parse()?,
    };
    let text = match mode.as_str() {
        "emit" => plan.emit()?,
        "check" => {
            let mut bytes = Vec::new();
            fs::File::open(path)?.take(2049).read_to_end(&mut bytes)?;
            bytes
        }
        _ => return Err(USAGE.into()),
    };
    let info = plan.verify(&text)?;
    plan.authenticate(Kernel::binary(&text)?)?;
    if mode == "emit" {
        fs::File::create_new(path)?.write_all(&text)?;
    }
    println!("{plan:?} {info:?}");
    digest(&text, path);
    Ok(())
}

fn digest(text: &[u8], path: &str) {
    for byte in sha384(text) {
        print!("{byte:02x}");
    }
    println!("  {path}");
}
