#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Offline, Gaudi 2 TPC compiler 2.7.33. Only publish the reviewed instruction stream.
set -euo pipefail
out=${1:?usage: build-add-mul.sh output.bin}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -- "$(dirname "$0")/add-mul.c" "$tmp/add-mul.c"
(
    cd "$tmp"
    tpc-clang -march=gaudi2 -O2 -x c++ -c add-mul.c -o add-mul.o
    objcopy --only-section=.text -O binary add-mul.o add-mul.bin
    echo 'c1f851fcb44d0663ae3fb84ac5e762ce7af31fffc4211b8e5cc825744e704a0f  add-mul.bin' | sha256sum --check
)
cp -- "$tmp/add-mul.bin" "$out"
