#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Test the Linux host adapter and pin checks without a compiler checkout."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import openrattle_pin as pin
import openrattle_sdk as sdk
from openrattle_sdk import EXEC, source_digest


class HostChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_adapter(self):
        c = self.root / "adapter.o"
        exe = self.root / "host-contract"
        subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O2", "-Wall", "-Wextra",
                        "-Wpedantic", "-Werror", "-c", EXEC / "adapter/g2cf_exec_host.c",
                        "-o", c], check=True)
        code = subprocess.check_output(
            ["objdump", "--disassemble=g2cf_exec_host_sfence", c], text=True)
        self.assertRegex(code, r"\bsfence\b\s*\n")
        # Type-check the native-only wrappers in ordinary CI too. This does
        # not replace running the same contract under the pinned frontend.
        subprocess.run(["rustc", "--edition", "2024", "-Dwarnings", "--cfg",
                        'feature="host-adapter"', "-C", f"link-arg={c}",
                        EXEC / "tests/host_contract.rs", "-o", exe], check=True)
        subprocess.run([exe], timeout=30, check=True)

    def test_compiler_pin(self):
        binary = self.root / "build/rattle"
        binary.parent.mkdir()
        binary.write_bytes(b"old bootstrap")
        with self.assertRaisesRegex(SystemExit, "missing executable"):
            pin.check_compiler(self.root)
        binary.chmod(0o700)
        with self.assertRaisesRegex(SystemExit, "wrong OpenRattle compiler"):
            pin.check_compiler(self.root)
        with patch.object(pin, "COMPILER_SHA256", pin.digest(binary)):
            pin.check_compiler(self.root)

    def test_library_pin(self):
        library = self.root / "bazel-bin/library"
        expected = hashlib.sha256()
        for name in pin.LIBRARIES:
            (library / name).mkdir(parents=True)
            for kind in ("rti", "rtc", "rtg", "rtb", "rto"):
                relative = f"{name}/{name}.{kind}"
                path = library / relative
                path.write_text(relative)
                expected.update(f"{pin.digest(path)}  {relative}\n".encode("ascii"))
        with patch.object(pin, "LIBRARY_SHA256", expected.hexdigest()):
            self.assertEqual(pin.standard_library(self.root),
                             [library / name / name for name in pin.LIBRARIES])
            body = library / "std/std.rtb"
            body.write_bytes(b"stale")
            with self.assertRaisesRegex(SystemExit, "wrong OpenRattle library"):
                pin.standard_library(self.root)
            body.unlink()
            with self.assertRaisesRegex(SystemExit, "missing OpenRattle library input"):
                pin.standard_library(self.root)

    def test_public_commands(self):
        binaries = sdk.ROOT / sdk.BINS
        self.assertEqual(sdk.PROGRAMS, {p.stem for p in binaries.glob("*.rs") if p.is_file()})

    def test_checkout_relative_compiler(self):
        tools = self.root / "tools"
        tools.mkdir()
        for name, body in (("cc", 'exec sdk-compiler "$@"'),
                           ("wrapper", 'exec ./tools/sdk-compiler "$@"'),
                           ("sdk-compiler", 'cat "$1" > "$2"')):
            program = tools / name
            program.write_text("#!/bin/sh\n" + body + "\n")
            program.chmod(0o700)
        inputs = self.root / "inputs"
        inputs.mkdir()
        source = inputs / "adapter.c"
        source.write_text("snapshot")
        search = os.pathsep.join(("tools", os.defpath))
        with patch.object(sdk, "ROOT", self.root), patch.dict(os.environ, PATH=search):
            for cc in ("cc", "tools/wrapper"):
                with self.subTest(cc=cc):
                    os.environ["CC"] = cc
                    output = self.root / "object"
                    sdk.run_cc(source, output)
                    self.assertEqual(output.read_text(), "snapshot")
                    output.unlink()
            os.environ["CC"] = "absent-compiler"
            with self.assertRaises(FileNotFoundError):
                sdk.run_cc()

    def test_embedded_inputs(self):
        baseline = source_digest()
        for name in ("combined.json", "tpc/examples/copy.tpc", "src/host.rs"):
            def changed(path):
                return "0" * 64 if path == EXEC / name else pin.digest(path)
            with patch("openrattle_sdk.digest", changed):
                self.assertNotEqual(baseline, source_digest(), name)


class SourceChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "checkout"
        self.out = self.root.parent / "build"
        self.crate = self.root / "crates/g2cf-exec"
        for path in ("scripts/openrattle_sdk.py", "scripts/openrattle_pin.py",
                     "crates/g2cf-proto/src/lib.rs", "crates/g2cf-mme-desc/src/lib.rs",
                     "crates/g2cf-exec/src/lib.rs", "crates/g2cf-exec/src/bin/sample.rs",
                     "crates/g2cf-exec/tests/reservation.rs", "crates/g2cf-exec/tests/host_contract.rs",
                     "crates/g2cf-exec/adapter/g2cf_exec_host.c", "crates/g2cf-exec/sample.json",
                     "crates/g2cf-exec/tpc/examples/copy.tpc"):
            target = self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(path)
        for name, contents in sdk.RECIPE.items():
            (self.root / "scripts" / name).write_bytes(contents)

    def test_checkout_changed_between_compile_and_execution(self):
        # Exercise the interval before either module can read its own source.
        for name, old in sdk.RECIPE.items():
            with self.subTest(name=name):
                path = self.root / "scripts" / name
                loaded = compile(old, str(path), "exec", dont_inherit=True)
                path.write_bytes(old + b"\nREPLACEMENT = True\n")
                with self.assertRaisesRegex(SystemExit, "SDK recipe changed during import"):
                    exec(loaded, {"__file__": str(path), "__name__": path.stem})
                path.write_bytes(old)

    def test_recipe_changed_after_import(self):
        for name, contents in sdk.RECIPE.items():
            with self.subTest(name=name):
                path = self.root / "scripts" / name
                path.write_bytes(contents + b"\n# changed recipe\n")
                with self.assertRaisesRegex(SystemExit, "recipe changed since startup"):
                    self.build_with(lambda *args: self.fail("started with a changed recipe"))
                self.assertFalse(self.out.exists())
                path.write_bytes(contents)

    def test_no_directory_or_file_links(self):
        for name in ("src", "src/bin", "tests", "adapter", "tpc/examples",
                     "sample.json", "src/lib.rs", "adapter/g2cf_exec_host.c"):
            with self.subTest(name=name):
                path = self.crate / name
                moved = path.rename(self.root.parent / "moved")
                path.symlink_to(moved)
                with self.assertRaisesRegex(SystemExit, "unexpected SDK input type"):
                    sdk.source_digest(self.root)
                path.unlink()
                moved.rename(path)
        (self.crate / "tpc/missing").symlink_to("missing-input")
        with self.assertRaisesRegex(SystemExit, "unexpected SDK input type"):
            sdk.source_digest(self.root)

    def test_no_special_files(self):
        os.mkfifo(self.crate / "src/pipe")
        with self.assertRaisesRegex(SystemExit, "unexpected SDK input type"):
            sdk.source_digest(self.root)

    def test_directory_errors_propagate(self):
        iterdir = Path.iterdir

        def unreadable(folder):
            if folder == self.crate / "tpc/examples":
                raise PermissionError("input unavailable")
            return iterdir(folder)

        with patch.object(Path, "iterdir", unreadable), self.assertRaises(PermissionError):
            sdk.source_digest(self.root)

    def test_change_during_copy(self):
        def change_after_hash(root):
            result = source_digest(root)
            if root == self.root:
                (self.crate / "src/lib.rs").write_text("changed")
            return result

        with patch.object(sdk, "source_digest", change_after_hash):
            with self.assertRaisesRegex(SystemExit, "changed while copying"):
                sdk.snapshot(self.root, self.out)

    def build_with(self, action):
        with (patch.object(sdk, "ROOT", self.root),
              patch.object(sdk, "PROGRAMS", frozenset({"sample"})),
              patch.object(sdk, "checkout", return_value=self.root.parent),
              patch.object(sdk, "build", side_effect=action),
              patch.object(sys, "argv", ["openrattle_sdk.py", "--all-tools", str(self.out)])):
            sdk.main()

    def test_incomplete_or_unexpected_release(self):
        binaries = self.root / sdk.BINS
        (binaries / "sample.rs").unlink()
        with self.assertRaisesRegex(SystemExit, "missing .*sample"):
            self.build_with(lambda *args: self.fail("started an incomplete build"))
        self.assertFalse(self.out.exists())
        (binaries / "sample.rs").touch()
        (binaries / "extra.rs").touch()
        with self.assertRaisesRegex(SystemExit, "extra .*extra"):
            self.build_with(lambda *args: self.fail("started an unexpected build"))
        self.assertFalse(self.out.exists())

    def test_snapshot_has_no_live_inputs(self):
        def compile_copy(home, out, tools, root, source_id):
            self.assertEqual(tools, ["sample"])
            self.assertEqual(source_id, source_digest(self.root))
            live = self.crate / "src/lib.rs"
            original = live.read_bytes()
            live.write_text("temporary edit")
            self.assertEqual((root / live.relative_to(self.root)).read_bytes(), original)
            self.assertEqual(source_digest(root), source_id)
            live.write_bytes(original)
            (out / "sdk.json").write_text(source_id)

        self.build_with(compile_copy)
        self.assertEqual((self.out / "sdk.json").read_text(), source_digest(self.root))
        self.assertEqual(list(self.out.iterdir()), [self.out / "sdk.json"])

    def test_edit_during_final_hash(self):
        edit = False

        def digest(path):
            result = pin.digest(path)
            if edit and path == self.crate / "src/lib.rs":
                path.write_text("edit during final inventory")
            return result

        def compile_copy(home, out, tools, root, source_id):
            nonlocal edit
            (out / "sdk.json").write_text(source_id)
            edit = True

        with patch.object(sdk, "digest", digest):
            with self.assertRaisesRegex(SystemExit, "changed during compilation"):
                self.build_with(compile_copy)
        self.assertFalse(self.out.exists())

    def test_never_publish_stale_inputs(self):
        for live in (True, False):
            def change_during_build(home, out, tools, root, source_id):
                target = self.root if live else root
                (target / sdk.BINS / "late.rs").write_text("new command")
                (out / "sdk.json").write_text(source_id)

            with self.subTest(live=live):
                with self.assertRaisesRegex(SystemExit, "changed during compilation"):
                    self.build_with(change_during_build)
                self.assertFalse(self.out.exists())
                self.assertEqual(list(self.root.parent.iterdir()), [self.root])
                (self.root / sdk.BINS / "late.rs").unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
