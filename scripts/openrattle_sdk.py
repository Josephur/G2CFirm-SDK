#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Build the public host SDK and run its offline client on Linux x86-64."""

import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import platform
import stat
import subprocess
import tempfile

# Record both recipe files before loading the pin. A checkout can change
# between importing the build driver and entering main().
SCRIPT = Path(__file__).resolve()
RECIPE = {p.name: p.read_bytes() for p in (SCRIPT, SCRIPT.with_name("openrattle_pin.py"))}

from openrattle_pin import COMPILER_SHA256, LIBRARIES, LIBRARY_SHA256, REVISION
from openrattle_pin import checkout, digest, standard_library

ROOT = SCRIPT.parents[1]
CRATES = ROOT / "crates"
EXEC = CRATES / "g2cf-exec"
BINS = EXEC.relative_to(ROOT) / "src" / "bin"
LIBS = ("g2cf-proto", "g2cf-mme-desc", "g2cf-exec")

# A release made from an incomplete checkout must not silently lose a command.
PROGRAMS = frozenset({
    "g2cf-activation", "g2cf-bf16", "g2cf-collective", "g2cf-dag-edma",
    "g2cf-dec", "g2cf-direct", "g2cf-matrix", "g2cf-net", "g2cf-pdma",
    "g2cf-pdma-capture", "g2cf-pdma-check", "g2cf-quant", "g2cf-queue-trace",
    "g2cf-roles", "g2cf-rot", "g2cf-sched-graph", "g2cf-sched-program",
    "g2cf-silu8", "g2cf-stream", "g2cf-tpc",
})


def run_cc(*args):
    """Keep the compiler wrapper in the checkout. Give it absolute snapshot paths."""
    subprocess.run([os.environ.get("CC", "cc"), *args], cwd=ROOT, check=True)


def source_files(root):
    """Enumerate exactly the SDK inputs, propagating every directory read error."""
    def checked(path, directory=False):
        mode = path.lstat().st_mode
        expected = stat.S_ISDIR if directory else stat.S_ISREG
        if not expected(mode):
            raise SystemExit(f"unexpected SDK input type at {path.relative_to(root)}")
        return path

    def tree(folder):
        for entry in checked(folder, directory=True).iterdir():
            if stat.S_ISDIR(entry.lstat().st_mode):
                yield from tree(entry)
            else:
                yield checked(entry)

    checked(root, directory=True)
    scripts = checked(root / "scripts", directory=True)
    crates = checked(root / "crates", directory=True)
    for name in RECIPE:
        yield checked(scripts / name)
    for name in LIBS:
        crate = checked(crates / name, directory=True)
        yield from tree(crate / "src")
    implementation = crates / "g2cf-exec"
    for entry in implementation.iterdir():
        if entry.name.endswith(".json"):
            yield checked(entry)
    yield from tree(implementation / "tpc")
    tests = checked(implementation / "tests", directory=True)
    for name in ("reservation.rs", "host_contract.rs"):
        yield checked(tests / name)
    adapter = checked(implementation / "adapter", directory=True)
    yield checked(adapter / "g2cf_exec_host.c")


def source_digest(root=ROOT):
    """Keep the public manifest format independent of the checkout location."""
    result = hashlib.sha256()
    for path in sorted(source_files(root)):
        result.update(f"{digest(path)}  {path.relative_to(root)}\n".encode())
    return result.hexdigest()


def input_state(root):
    """Catch edits of already hashed inputs while we check the rest of the tree."""
    def entry(path):
        info = path.lstat()
        return (path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    return sorted(entry(path) for path in source_files(root))


def snapshot(root, dest):
    """Copy by value. All frontend passes and the C adapter use this one tree."""
    expected = source_digest(root)
    for path in sorted(source_files(root)):
        target = dest / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as out:
            out.write(path.read_bytes())
    for name, contents in RECIPE.items():
        if (dest / "scripts" / name).read_bytes() != contents:
            raise SystemExit(f"SDK recipe changed since startup: {name}")
    if source_digest(dest) != expected:
        raise SystemExit("SDK sources changed while copying")
    return expected


def compile_crate(run, compiler, out, name, source, folder, inputs):
    """Emit the interface, bodies and host object from the same inputs."""
    unit = out / name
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


def build(home, out, programs, root, source_id):
    def run(*args):
        subprocess.run(args, cwd=root, check=True)

    implementation = EXEC.relative_to(ROOT)
    compiler = home / "build" / "rattle"
    compile_unit = partial(compile_crate, run, compiler, out)
    libraries = standard_library(home)
    inputs = libraries.copy()
    adapter = out / "g2cf_exec_host.o"
    run_cc("-std=c11", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
           "-c", root / implementation / "adapter" / "g2cf_exec_host.c", "-o", adapter)
    for name in LIBS:
        folder = Path("crates") / name
        inputs.append(compile_unit(name.replace("-", "_"), folder / "src" / "lib.rs",
                                   folder, inputs))

    def link(name, source):
        crate = name.replace("-", "_")
        unit = compile_unit(crate, source, implementation, inputs)
        objects = [p.with_suffix(".rto") for p in [unit, *inputs]]
        imports = unit.with_suffix(".imports.o")
        image = unit.with_suffix(".image")
        run(compiler, "imports", "--crate-name", crate, "--output", imports, *objects)
        # The host contract uses pthread_sigmask. Older glibc releases
        # provide it in libpthread instead of libc.
        run_cc(imports, adapter, "-o", image, "-ldl", "-pthread")
        run(compiler, "link", "--unproved", "--library-crates", ",".join(LIBRARIES),
            "--crate-name", crate, "--output", out / name, "--image", image, *objects)
        return out / name

    # The client exercises the public planner and descriptor encoder. Never
    # launch a selected device program as part of a host build.
    client = link("sdk-check", implementation / "tests" / "reservation.rs")
    run(client)
    host_check = link("host-check", implementation / "tests" / "host_contract.rs")
    subprocess.run([host_check], cwd=root, check=True, timeout=30)
    for name in programs:
        link(name, BINS / f"{name}.rs")
    if checkout() != home or libraries != standard_library(home):
        raise SystemExit("the OpenRattle toolchain changed during compilation")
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
    group.add_argument("--tool", action="append", metavar="NAME", help="link a public command")
    group.add_argument("--all-tools", action="store_true", help="link every public command")
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        parser.error("the native SDK host adapter requires Linux x86-64")
    out = args.output.absolute()
    if out.exists() or out.is_symlink():
        parser.error("use a new output directory")
    home = checkout()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp) / "build"
        work.mkdir()
        root = Path(temp) / "inputs"
        source_id = snapshot(ROOT, root)
        try:
            available = {p.stem for p in (root / BINS).iterdir() if p.suffix == ".rs" and p.is_file()}
        except FileNotFoundError:
            # A snapshot has no directory for an empty command set.
            available = set()
        if args.all_tools and available != PROGRAMS:
            missing = sorted(PROGRAMS - available)
            extra = sorted(available - PROGRAMS)
            raise SystemExit(f"unexpected SDK command inventory: missing {missing}, extra {extra}")
        tools = sorted(available if args.all_tools else set(args.tool or []))
        for name in tools:
            if name not in available:
                parser.error(f"unknown SDK tool {name}")
        build(home, work, tools, root, source_id)
        before = input_state(ROOT)
        if (source_id != source_digest(root) or source_id != source_digest(ROOT)
                or before != input_state(ROOT)):
            raise SystemExit("SDK sources changed during compilation")
        work.rename(out)
    print(f"SDK and {len(tools)} commands built in {out}. Unproved host link.")


if __name__ == "__main__":
    main()
