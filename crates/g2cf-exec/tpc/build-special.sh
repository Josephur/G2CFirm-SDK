#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Offline only. Keep disassemblies beside the reviewed raw images.
set -euo pipefail
out=${1:?usage: build-special.sh output-directory}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -- "$(dirname "$0")/special.c" "$tmp/special.c"
(
    cd "$tmp"
    tpc-clang -march=gaudi2 -O2 -x c++ -c special.c -o special.o
    tpc-clang -march=gaudi2 -O2 -DCONTROL -x c++ -c special.c -o control.o
    tpc-clang -march=gaudi2 -O2 -DRECIP_EXP -x c++ -c special.c -o recip-exp.o
    for image in special control recip-exp; do
        objcopy --only-section=.text -O binary "$image.o" "$image.bin"
        tpc-llvm-objdump --arch-name=tpc --mcpu=gaudi2 -d "$image.o" > "$image.dis"
    done
    sha256sum --check <<'PINS'
32e4c5cbb765c29407726dc74267809f887fba184d0f2531bc6428da7ad734a4  special.bin
34816de8db4216ee1592f49b4adaa83e3163f04db9dc522f83646f81dc8abfbb  control.bin
c4a78945373b39c4bce1a1ce8f6a460bd08f129dfb03f5bc6c65b25709f10c16  recip-exp.bin
PINS
)
mkdir -p -- "$out"
cp -- "$tmp"/{special,control,recip-exp}.{bin,dis} "$out/"
