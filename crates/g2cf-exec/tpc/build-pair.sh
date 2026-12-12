#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Offline, Gaudi 2 TPC compiler 2.7.33. Only publish the reviewed instruction stream.
set -euo pipefail
out=${1:?usage: build-pair.sh output.bin}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -- "$(dirname "$0")/pair.c" "$tmp/pair.c"
(
    cd "$tmp"
    tpc-clang -march=gaudi2 -O2 -x c++ -c pair.c -o pair.o
    objcopy --only-section=.text -O binary pair.o pair.bin
    echo 'ee5bf70eee717361eee60770949584352a30dec8b115de74043811d73cef75b2  pair.bin' | sha256sum --check
)
cp -- "$tmp/pair.bin" "$out"
