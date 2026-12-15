#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Offline, Gaudi 2 TPC compiler 2.7.33. Only publish the reviewed instruction stream.
set -euo pipefail
out=${1:?usage: build-add.sh output.bin [sub.bin]}
if (( $# > 2 )) || { (( $# == 2 )) && [[ -z $2 || $out == "$2" ]]; }; then
    echo 'usage: build-add.sh output.bin [sub.bin]' >&2
    exit 2
fi
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -- "$(dirname "$0")/add.c" "$tmp/add.c"
(
    cd "$tmp"
    tpc-clang -march=gaudi2 -O2 -x c++ -c add.c -o add.o
    objcopy --only-section=.text -O binary add.o add.bin
    echo 'ca53d4130e8b755f74920c8a436d123e47db610f5272113a8de625592bbc5482  add.bin' | sha256sum --check
    if (( $# == 2 )); then
        # Same tensor and bias contract, opposite arithmetic for the
        # stale-instruction control in the coverage sweep.
        sed 's/v_bf16_add_b/v_bf16_sub_b/' add.c > sub.c
        tpc-clang -march=gaudi2 -O2 -x c++ -c sub.c -o sub.o
        objcopy --only-section=.text -O binary sub.o sub.bin
        echo 'c86653c902e707e1ac1c58e666105837225c3e9590026991e7785f44a3ee0a20  sub.bin' | sha256sum --check
    fi
)
cp -- "$tmp/add.bin" "$out"
if (( $# == 2 )); then
    cp -- "$tmp/sub.bin" "$2"
fi
