#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
echo "== ASAN smoke =="
gcc -O1 -g -march=native -fsanitize=address,undefined -fopenmp src/xp_fgt_63d.c -o /tmp/fgt_asan -lm
/tmp/fgt_asan smoke
echo "== -O3 full (N=1M) =="
gcc -O3 -march=native -ffp-contract=off -fopenmp src/xp_fgt_63d.c -o /tmp/fgt_rel -lm
/tmp/fgt_rel
