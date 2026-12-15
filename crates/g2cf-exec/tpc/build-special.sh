#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Offline only. Keep disassemblies beside the reviewed raw images.
set -euo pipefail
out=${1:?usage: build-special.sh output-directory}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cp -- "$(dirname "$0")/special.c" "$(dirname "$0")/vlm-rmsnorm.c" "$(dirname "$0")/bf16-silu.c" "$(dirname "$0")/vlm-slab.c" "$tmp/"
(
    cd "$tmp"
    tpc-clang -march=gaudi2 -O2 -x c++ -c special.c -o special.o
    tpc-clang -march=gaudi2 -O2 -DCONTROL -x c++ -c special.c -o control.o
    tpc-clang -march=gaudi2 -O2 -DRECIP_EXP -x c++ -c special.c -o recip-exp.o
    tpc-clang -march=gaudi2 -O2 -x c++ -c vlm-rmsnorm.c -o vlm-rmsnorm.o
    tpc-clang -march=gaudi2 -O2 -x c++ -c bf16-silu.c -o bf16-silu.o
    tpc-clang -march=gaudi2 -O2 -x c++ -c vlm-slab.c -o vlm-slab.o
    for image in special control recip-exp vlm-rmsnorm bf16-silu vlm-slab; do
        objcopy --only-section=.text -O binary "$image.o" "$image.bin"
        tpc-llvm-objdump --arch-name=tpc --mcpu=gaudi2 -d "$image.o" > "$image.dis"
    done
    sha256sum --check <<'PINS'
32e4c5cbb765c29407726dc74267809f887fba184d0f2531bc6428da7ad734a4  special.bin
34816de8db4216ee1592f49b4adaa83e3163f04db9dc522f83646f81dc8abfbb  control.bin
c4a78945373b39c4bce1a1ce8f6a460bd08f129dfb03f5bc6c65b25709f10c16  recip-exp.bin
2eba2107e97d59d1f8de36cc66c7ea1fe74c95a4279cf516e31c3713bb3a72a2  vlm-rmsnorm.bin
d97a6c72ec1c8d27e0493cd598d7461f7f6977f181d0eb332a6fb5f227c10109  bf16-silu.bin
0bb82199795f264184511240b8bc284ba984c1607bfee3b2fcf558c09f41cbf6  vlm-slab.bin
PINS
)
mkdir -p -- "$out"
cp -- "$tmp"/{special,control,recip-exp,vlm-rmsnorm,bf16-silu,vlm-slab}.{bin,dis} "$out/"
