#!/usr/bin/env bash
set -e
cd /mnt/c/Users/Yuri/Documents/xeno-repos/xpv4-claim-audit
echo "== ASAN smoke =="
gcc -O1 -g -march=native -fsanitize=address,undefined -fopenmp xp_fgt_exact.c -o /tmp/fgt_asan -lm
/tmp/fgt_asan smoke
echo "== -O3 full (N=1M) =="
gcc -O3 -march=native -ffp-contract=off -fopenmp xp_fgt_exact.c -o /tmp/fgt_rel -lm
/tmp/fgt_rel
