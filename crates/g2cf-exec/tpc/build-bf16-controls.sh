#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Optional, offline-only benchmark inputs. No generated file enters Cargo.
set -euo pipefail
out=${1:?usage: build-bf16-controls.sh output-directory}
src=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
"$src/build-special.sh" "$work"
(
    cd "$work"
    build() {
        local name=$1 lanes=$2 group=$3
        shift 3
        local stem=$name-$lanes-$group
        tpc-clang -march=gaudi2 -O2 -x c++ -c -DLANES="$lanes" -DGROUP="$group" \
            "$@" "$src/bf16-controls.c" -o "$stem.o"
        objcopy --only-section=.text -O binary "$stem.o" "$stem.bin"
        tpc-llvm-objdump --triple=tpc --mcpu=gaudi2 -d "$stem.o" >"$stem.dis"
    }
    for group in 4 8 16; do
        build sum 128 "$group" -DSUM
        build squares 128 "$group" -DSQUARES
    done
    for group in 1 4 8; do
        build sum 2048 "$group" -DSUM
        build squares 2048 "$group" -DSQUARES
    done
    for group in 4 8; do
        build silu 128 "$group" -DSILU
        build silu-mul 128 "$group" -DSILU_MUL
    done
    build rms 2048 1 -DRMS
    build keep 2048 1 -DRMS -DKEEP
    sha384sum --check "$src/bf16-controls.sha384"
)
mkdir -p -- "$out"
cp -- "$work"/*.{bin,dis} "$out/"
