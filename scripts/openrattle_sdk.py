#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Build the public host SDK and run its offline client on Linux x86-64."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

from openrattle_pin import COMPILER_SHA256, LIBRARIES, LIBRARY_SHA256, REVISION
from openrattle_pin import checkout, digest, standard_library

ROOT = Path(__file__).resolve().parents[1]
CRATES = ROOT / "crates"
EXEC = CRATES / "g2cf-exec"
BINS = EXEC / "src" / "bin"
LIBS = ("g2cf-proto", "g2cf-mme-desc", "g2cf-exec")


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def source_digest():
    """Cover the shared sources, embedded data and the native build recipe."""
    inputs = [Path(__file__).resolve(), ROOT / "scripts" / "openrattle_pin.py",
              EXEC / "tests" / "reservation.rs", EXEC / "tests" / "host_contract.rs",
              EXEC / "adapter" / "g2cf_exec_host.c"]
    for name in LIBS:
        inputs.extend(p for p in (CRATES / name / "src").rglob("*") if p.is_file())
    inputs.extend(EXEC.glob("*.json"))
    inputs.extend(p for p in (EXEC / "tpc").rglob("*") if p.is_file())
    result = hashlib.sha256()
    for path in sorted(inputs):
        result.update(f"{digest(path)}  {path.relative_to(ROOT)}\n".encode())
    return result.hexdigest()


def compile_crate(compiler, out, name, source, folder, inputs):
    """Emit the interface, bodies and host object from the same inputs."""
    unit = out / name
    source = source.relative_to(ROOT)
    folder = folder.relative_to(ROOT)
    settings = ["--crate-name", name, "--edition", f"{name}/2024",
                "--source-folder", f"{name}/{folder}"]
    if name in {"g2cf_exec", "host_check"}:
        settings.extend(("--feature", f"{name}/host-adapter"))
    imports = []
    for base in inputs:
        imports.extend(("--interface", base.with_suffix(".rti"),
                        "--codegen-interface", base.with_suffix(".rtc")))
    print(f"Compiling {name}", flush=True)
    run(compiler, "interface", *settings, *imports, "--codegen-output",
        unit.with_suffix(".rtc"), "--output", unit.with_suffix(".rti"), source)
    run(compiler, "bodies", *settings, *imports, "--export-output",
        unit.with_suffix(".rtg"), "--output", unit.with_suffix(".rtb"), source)
    run(compiler, "object", "--crate-name", name, *imports, "-O3",
        "--output", unit.with_suffix(".rto"), unit.with_suffix(".rtb"),
        *(base.with_suffix(".rtg") for base in inputs))
    return unit


def build(home, out, programs):
    source_id = source_digest()
    compiler = home / "build" / "rattle"
    cc = os.environ.get("CC", "cc")
    libraries = standard_library(home)
    inputs = libraries.copy()
    adapter = out / "g2cf_exec_host.o"
    run(cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
        "-c", EXEC / "adapter" / "g2cf_exec_host.c", "-o", adapter)
    for name in LIBS:
        folder = CRATES / name
        inputs.append(compile_crate(compiler, out, name.replace("-", "_"),
                                    folder / "src" / "lib.rs", folder, inputs))

    def link(name, source):
        crate = name.replace("-", "_")
        unit = compile_crate(compiler, out, crate, source, EXEC, inputs)
        objects = [p.with_suffix(".rto") for p in [unit, *inputs]]
        imports = unit.with_suffix(".imports.o")
        image = unit.with_suffix(".image")
        run(compiler, "imports", "--crate-name", crate, "--output", imports, *objects)
        # The host contract uses pthread_sigmask. Older glibc releases
        # provide it in libpthread instead of libc.
        run(cc, imports, adapter, "-o", image, "-ldl", "-pthread")
        run(compiler, "link", "--unproved", "--library-crates", ",".join(LIBRARIES),
            "--crate-name", crate, "--output", out / name, "--image", image, *objects)
        return out / name

    # The client exercises the public planner and descriptor encoder. Never
    # launch a selected device program as part of a host build.
    client = link("sdk-check", EXEC / "tests" / "reservation.rs")
    run(client)
    host_check = link("host-check", EXEC / "tests" / "host_contract.rs")
    subprocess.run([host_check], check=True, timeout=30)
    for name in programs:
        link(name, BINS / f"{name}.rs")
    if checkout() != home or libraries != standard_library(home):
        raise SystemExit("the OpenRattle toolchain changed during compilation")
    if source_id != source_digest():
        raise SystemExit("SDK sources changed during compilation")
    evidence = {
        "source_sha256": source_id,
        "link": "unproved",
        "revision": REVISION,
        "compiler_sha256": COMPILER_SHA256,
        "standard_library_sha256": LIBRARY_SHA256,
        "programs": programs,
        "artifacts": {p.name: digest(p) for p in sorted(out.iterdir())},
    }
    (out / "sdk.json").write_text(json.dumps(evidence, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for library objects and programs")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tool", action="append", choices=sorted(p.stem for p in BINS.glob("*.rs")))
    group.add_argument("--all-tools", action="store_true", help="link every public command")
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        parser.error("the native SDK host adapter requires Linux x86-64")
    out = args.output.absolute()
    if out.exists() or out.is_symlink():
        parser.error("use a new output directory")
    home = checkout()
    tools = sorted(p.stem for p in BINS.glob("*.rs")) if args.all_tools else sorted(set(args.tool or []))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp) / "build"
        work.mkdir()
        build(home, work, tools)
        work.rename(out)
    print(f"SDK and {len(tools)} commands built in {out}. Unproved host link.")


if __name__ == "__main__":
    main()
