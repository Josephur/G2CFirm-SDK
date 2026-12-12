#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Offline, Gaudi 2 TPC compiler 2.7.33. Only publish the reviewed instruction stream.
set -euo pipefail
out=${1:?usage: build-add.sh output.bin}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -- "$(dirname "$0")/add.c" "$tmp/add.c"
(
    cd "$tmp"
    tpc-clang -march=gaudi2 -O2 -x c++ -c add.c -o add.o
    objcopy --only-section=.text -O binary add.o add.bin
    echo 'ca53d4130e8b755f74920c8a436d123e47db610f5272113a8de625592bbc5482  add.bin' | sha256sum --check
)
cp -- "$tmp/add.bin" "$out"
