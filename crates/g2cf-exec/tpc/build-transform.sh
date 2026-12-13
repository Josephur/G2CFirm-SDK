#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Offline, Gaudi 2 TPC compiler 2.7.33. Only publish the reviewed instruction stream.
set -euo pipefail
out=${1:?usage: build-transform.sh output.bin}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -- "$(dirname "$0")/transform.c" "$tmp/transform.c"
(
    cd "$tmp"
    tpc-clang -march=gaudi2 -O2 -x c++ -c transform.c -o transform.o
    objcopy --only-section=.text -O binary transform.o transform.bin
    echo '75678f5069d6e57a4bcec1678a8508bf7cd1a414a995d67ebeea7ca7c38fdfe7  transform.bin' | sha256sum --check
)
cp -- "$tmp/transform.bin" "$out"
