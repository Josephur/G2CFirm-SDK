#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Optional offline compiler comparison for the original BF16 copy fixture.
set -euo pipefail
src=${1:?usage: build-copy.sh path/to/ga_copy_gaudi2.c output.bin}
out=${2:?supply an output path}
source_hash=24b639bbd353767d19ca7606c8bd67319dba42004b31519d8b2f328f33132e40
text_hash=81bbe964e6bb1ddbd07142c4c6858b572abf20d106661d512810a3dec055b460
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -- "$src" "$tmp/ga_copy_gaudi2.c"
(
    cd "$tmp"
    printf '%s  ga_copy_gaudi2.c\n' "$source_hash" | sha256sum --check
    tpc-clang -march=gaudi2 -O2 -x c++ -c ga_copy_gaudi2.c -o copy.o
    objcopy --only-section=.text -O binary copy.o copy.bin
    printf '%s  copy.bin\n' "$text_hash" | sha256sum --check
)
cp -- "$tmp/copy.bin" "$out"
