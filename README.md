# XPv4 FGT 63D

**Exact Gaussian kernel density and mean-shift in 63 dimensions**, by lifting
the Gaussian into a dot product and pruning with the XPv4 page hierarchy.

The lifted identity `K = [x, -0.5*||x||^2]`, `Q = [beta*8*q, beta*8]` gives
`<Q,K>/8 = beta*<q,x> - 0.5*beta*||x||^2`, which is the Gaussian exponent up to a
constant. A branch-and-bound over super-pages (dual AABB/ball bound) then prunes
almost every page, and the survivors are evaluated exactly.

## Measured on this machine (i7-7660U, 2 cores, WSL Ubuntu, gcc 13.3)

N = 1,048,576 points, 4 mean-shift steps:

| sigma | XPv4 | exact GT | chunks opened | logKDE XPv4 | logKDE GT |
|---:|---:|---:|---:|---:|---:|
| 0.50 | 5.912 ms | 83.89 ms | 2 / 65,536 | 0.5756 | 0.5756 |
| 0.35 | 14.374 ms | 88.28 ms | 1,879 / 65,536 | 2.8761 | 2.8761 |
| 0.25 | 14.035 ms | 148.52 ms | 945 / 65,536 | 2.3284 | 2.3284 |
| 0.18 | 11.430 ms | 97.63 ms | 692 / 65,536 | 1.3332 | 1.3332 |

Total 45.75 ms vs 418.31 ms (9.1x) on two cores. The ASAN/UBSAN smoke run gives
the same logKDE values bit-for-bit.

The exactness is real but conditional: the pure-int8 L0 path is **not** exact
(it gave logKDE 0.6185 vs 0.5756 at sigma 0.50), because the int8 quantization
misrepresents the lifted `-0.5*||x||^2` term at small sigma. Exactness holds
only after the surviving chunks are reranked in FP32, as done here.

## Honest limits

- The printed metric `DistToMode` does **not** decrease: 1.1301 -> 0.0687 ->
  0.0714 -> 0.0742 -> 0.0819. It measures the distance to the planted cluster
  center, while mean-shift converges to a mode of the full KDE, which need not
  be that center. So this run does not demonstrate convergence to the planted
  mode; it demonstrates exact KDE evaluation.
- Speedups vary a lot (1.4x to 14x here; the author's 8-core run reported 0.7x
  to 175x) because they are dominated by scheduling and by how many chunks
  survive, which depends on the data.
- The data is seeded per thread, so different thread counts produce different
  point clouds and different chunk counts.
- `D = 63` and 16-point chunks are compile-time constants.

## Build and run

Linux or WSL (POSIX, AVX2 + FMA):

```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp src/xp_fgt_63d.c -o xp_fgt -lm
./xp_fgt          # N = 1,048,576
./xp_fgt smoke    # N = 8,192
```

The shared AVX2 helpers (int8 dot, box bound, vector exp, ...) are the same ones
used across the XPv4 prototypes.

## License

MIT.
