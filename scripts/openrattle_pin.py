# SPDX-License-Identifier: MIT OR Apache-2.0
"""Identity checks shared by the native SDK and the reserve proof."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys


def recipe_source(path, code):
    """Bind the recorded bytes to the module Python is actually executing."""
    data = Path(path).read_bytes()
    if compile(data, code.co_filename, "exec", dont_inherit=True) != code:
        raise SystemExit(f"SDK recipe changed during import: {Path(path).name}")
    return data


# The interpreter may have read an earlier checkout, including a cached module.
PIN_SOURCE = recipe_source(__file__, sys._getframe().f_code)

REVISION = "3d22193931f0e99a0a9a245365735cbd0e3807e6"
COMPILER_SHA256 = "56431b9348f10d2917dfc0c80005c7b9ef1e30dbfaa1401a9e655662d837ad07"
LIBRARY_SHA256 = "fb672be57440f920e3402428d3b071bf1eba957669a773c091933094309678cf"
LIBRARIES = ("core", "os", "access", "heap", "global", "alloc", "std")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_compiler(home):
    # The bootstrapped Bazel target copies this ignored file, so Git identity
    # alone cannot distinguish a current compiler from a stale bootstrap.
    binary = home / "build" / "rattle"
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise SystemExit(f"missing executable {binary}, bootstrap the pinned OpenRattle checkout")
    if digest(binary) != COMPILER_SHA256:
        raise SystemExit(f"wrong OpenRattle compiler, expected SHA-256 {COMPILER_SHA256}")


def checkout():
    if not os.environ.get("RATTLE_HOME"):
        raise SystemExit("set RATTLE_HOME to the pinned OpenRattle source directory")
    home = Path(os.environ["RATTLE_HOME"]).resolve()
    git = ["git", "-C", str(home)]
    if (not (home.parent / "FORK-CHANGES.yaml").is_file()
            or subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION
            or subprocess.run([*git, "diff", "--quiet", "HEAD", "--", ":/"]).returncode):
        raise SystemExit(f"expected a clean OpenRattle checkout at {REVISION}")
    check_compiler(home)
    return home


def standard_library(home):
    """Bind all five artifacts of each standard crate, including their names."""
    library = home / "bazel-bin" / "library"
    fingerprint = hashlib.sha256()
    for name in LIBRARIES:
        for suffix in ("rti", "rtc", "rtg", "rtb", "rto"):
            path = Path(name) / f"{name}.{suffix}"
            if not (library / path).is_file():
                raise SystemExit(f"missing OpenRattle library input {path}")
            fingerprint.update(f"{digest(library / path)}  {path}\n".encode("ascii"))
    if fingerprint.hexdigest() != LIBRARY_SHA256:
        raise SystemExit(f"wrong OpenRattle library, expected SHA-256 {LIBRARY_SHA256}")
    return [library / name / name for name in LIBRARIES]
