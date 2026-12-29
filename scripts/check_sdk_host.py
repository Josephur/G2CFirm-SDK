#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Test the Linux host adapter and pin checks without a compiler checkout."""

import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import openrattle_pin as pin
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

    def test_embedded_inputs(self):
        baseline = source_digest()
        for name in ("combined.json", "tpc/examples/copy.tpc", "src/host.rs"):
            def changed(path):
                return "0" * 64 if path == EXEC / name else pin.digest(path)
            with patch("openrattle_sdk.digest", changed):
                self.assertNotEqual(baseline, source_digest(), name)


if __name__ == "__main__":
    unittest.main()
