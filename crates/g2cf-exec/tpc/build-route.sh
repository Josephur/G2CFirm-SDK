#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Offline, Gaudi 2 TPC compiler 2.7.33. Only publish the reviewed instruction stream.
set -euo pipefail
out=${1:?usage: build-route.sh output.bin}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -- "$(dirname "$0")/route.c" "$tmp/route.c"
(
    cd "$tmp"
    tpc-clang -march=gaudi2 -O2 -x c++ -c route.c -o route.o
    objcopy --only-section=.text -O binary route.o route.bin
    echo '0a7b0c8be869fe2b85c28ce5bf10a862d43c216c37b95bb9acb2a068accdbe94  route.bin' | sha256sum --check
)
cp -- "$tmp/route.bin" "$out"
