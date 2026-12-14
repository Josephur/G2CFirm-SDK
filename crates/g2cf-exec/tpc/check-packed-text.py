#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Optional offline round trip of the pinned native text with Gaudi 2 tools."""

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile


NATIVE = Path(__file__).resolve().parents[1] / "src/tpc/native"
ASSEMBLER = [
    "tpc-clang", "-cc1as", "-triple", "tpc", "-target-cpu", "gaudi2",
    "-filetype", "obj", "-instr-compress",
]


def assembly(disassembly):
    lines = [".text", "main:"]
    label = None
    for raw in disassembly.splitlines():
        match = re.match(r"^\s*([0-9a-f]+):\s*(.+)", raw)
        if not match:
            continue
        pc = int(match[1], 16)
        op = match[2].split("//")[0].strip()
        if op.startswith("loop "):
            if label is not None:
                raise ValueError("multiple loops")
            # The objdump displacement names the final physical loop word.
            # The assembler's label names the first issue after that word.
            prefix, displacement = op.rsplit(",", 1)
            label = pc + int(displacement) + 32
            op = prefix + ", .Lend"
        if pc == label:
            lines.append(".Lend:")
        lines.append(op)
    if lines.count(".Lend:") != 1:
        raise ValueError("missing loop target")
    return "\n".join(lines) + "\n"


MANIFESTS = {
    "base": ("quant/manifest.sha384", 88),
    "wide": ("quant/wide.sha384", 60),
    "phased": ("bf16/phased.sha384", 2),
    "activation": ("quant/activation.sha384", 14),
}


def check(executable, work, suite):
    def run(*args):
        return subprocess.run(args, cwd=work, check=True, text=True, stdout=subprocess.PIPE).stdout

    # An assembler .incbin wrapper avoids depending on an installed kernel
    # or constructing vendor ELF metadata. The disassembler gets an explicit
    # target since the input contains only the locally generated text.
    (work / "wrap.s").write_text('.text\nmain:\n.incbin "input.bin"\n')
    path, expected = MANIFESTS[suite]
    pins = (NATIVE / path).read_text().splitlines()
    if len(pins) != expected:
        raise ValueError("unexpected manifest length")
    for line in pins:
        digest, name = line.split()
        if suite == "phased":
            arguments = [name.removesuffix("-128-8-phased.bin")]
        else:
            arguments = name.removesuffix(".bin").rsplit("-", 2)
        raw = work / "input.bin"
        raw.unlink(missing_ok=True)
        run(executable, "emit", *arguments, raw.name)
        original = raw.read_bytes()
        if hashlib.sha384(original).hexdigest() != digest:
            raise ValueError(f"{name} failed manifest validation")
        run(*ASSEMBLER, "wrap.s", "-o", "wrap.o")
        listing = subprocess.run(
            ["tpc-llvm-objdump", "--triple=tpc", "--mcpu=gaudi2", "-d", "--no-show-raw-insn", "wrap.o"],
            cwd=work, check=True, text=True, capture_output=True,
        )
        for warning in listing.stderr.splitlines():
            if "No .tpc_metadata section" not in warning:
                raise ValueError(f"{name} unexpected disassembler diagnostic {warning}")
        (work / "replay.s").write_text(assembly(listing.stdout))
        run(*ASSEMBLER, "replay.s", "-o", "replay.o")
        run("objcopy", "--only-section=.text", "-O", "binary", "replay.o", "replay.bin")
        if (work / "replay.bin").read_bytes() != original:
            raise ValueError(f"{name} did not reassemble byte-for-byte")
    print(f"PASS {len(pins)} packed Gaudi 2 images reassembled byte-for-byte")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    suites = parser.add_mutually_exclusive_group()
    for name in ("wide", "phased", "activation"):
        suites.add_argument("--" + name, action="store_const", dest="suite", const=name, default="base",
                            help="verify " + MANIFESTS[name][0])
    parser.add_argument("generator", type=Path, help="g2cf-quant, g2cf-silu8 with --phased, or g2cf-activation with --activation")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="g2cf-assembly-") as folder:
        check(args.generator.resolve(strict=True), Path(folder), args.suite)
