#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Offline, Gaudi 2 TPC compiler 2.7.33. Only publish the reviewed instruction stream.
set -euo pipefail
out=${1:?usage: build-route-slice.sh output.bin}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -- "$(dirname "$0")/route-slice.c" "$tmp/route-slice.c"
(
    cd "$tmp"
    tpc-clang -march=gaudi2 -O2 -x c++ -c route-slice.c -o route.o
    objcopy --only-section=.text -O binary route.o route.bin
    echo 'e5781336e5ee603f28925b49ef09c6bf5078bfa62281f0ad3f092b105183e4dc  route.bin' | sha256sum --check
)
cp -- "$tmp/route.bin" "$out"
