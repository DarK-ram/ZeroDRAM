#!/bin/bash
# pace.sh: all variants that this CPU can run
cd "$(dirname "$0")/.."; mkdir -p build; sed -n '/^void feed(/,/^}/p' src/strips.cpp > build/feed.inc
c="${CXX:-c++} -std=c++20 -O2 -march=x86-64-v3 -ffp-contract=off -Iinclude -Isrc -Ibuild bench/pace.cpp -pthread"
f=$(cat /proc/cpuinfo 2> /dev/null | grep -m1 flags); grep -m1 "model name" /proc/cpuinfo
for i in avx2 avxvnni avx512; do
    case $i in avx2) o= ;; avxvnni) o=-mavxvnni; [[ $f = *" avx_vnni"* ]] || continue ;; avx512) o="-mavx512f -mavx512bw -mavx512cd -mavx512dq -mavx512vl -mavx512vnni"; [[ $f = *avx512_vnni* ]] || continue ;; esac
    for v in "0 0" "1 0" "7 0" "5 0" "7 1024" "7 3072"; do
        set -- $v; [[ $i = avx2 && $1 = 5 ]] && continue
        $c $o -DVARIANT=$1 -DFAR=$2 -o build/pace-$i-$1-$2 &
    done; wait
done
for i in avx2 avxvnni avx512; do for v in 0-0 1-0 5-0 7-0 7-1024 7-3072; do [ -f build/pace-$i-$v ] && echo "== $i $v" && build/pace-$i-$v x; done; done
