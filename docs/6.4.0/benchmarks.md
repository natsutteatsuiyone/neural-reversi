# Benchmarks — v6.4.0

Comparison against [v6.3.0](../6.3.0/benchmarks.md). Problem files live in [`problem/`](../../problem/).

## Summary

- **Endgame:** 4.6%–15.2% faster across all suites (1.05×–1.18×) on Ryzen 9 9950X3D, driven by 5.3%–18.5% fewer nodes from main-network endgame ProbCut (screened with the small network at ≤20 empties) and additional endgame/stability cutoffs. On Apple M5, FFO #40–59 is 12.1% faster (1.14×), combining 6.0% fewer nodes with 6.9% higher NPS (`591.0M → 631.9M`) from fused NEON evaluation kernels.
- **Midgame (depth 15, `hard-30.obf`):** Wall time unchanged (`2.435s` vs `2.448s`), while accuracy improved (`Score ±3`: 85.5% → 87.9%, `MAE`: 1.67 → 1.56). Switching midgame parallelism from YBWC to Lazy SMP raised throughput 5.2× (`53.1M → 276.1M` NPS) across 5.2× more total nodes.

## Environments

| Machine    | CPU                          | Threads |    Hash | Notes                       |
|:-----------|:-----------------------------|--------:|--------:|:----------------------------|
| `9950X3D`  | AMD Ryzen 9 9950X3D          |      32 | 2048 MB | CPB disabled unless `(CPB)` |
| `Apple M5` | Apple M5 (MacBook Air, 2026) |      10 | 2048 MB | —                           |

## Endgame Solving

| Test                                     | Config        | Problems | Depth | Time (6.4.0) | Time (6.3.0) | Δ Time |              Nodes | Δ Nodes |           NPS |
|:-----------------------------------------|:--------------|:--------:|:-----:|-------------:|-------------:|-------:|-------------------:|--------:|--------------:|
| [FFO #40–59](benchmarks/fforum-40-59.md) | 9950X3D       |       20 | 20–34 |       5.691s |       6.029s |  -5.6% |     12,018,856,184 |   -6.0% | 2,111,902,286 |
| [FFO #40–59](benchmarks/fforum-40-59.md) | 9950X3D (CPB) |       20 | 20–34 |       5.123s |       5.370s |  -4.6% |     12,064,947,514 |   -5.3% | 2,354,899,823 |
| [FFO #40–59](benchmarks/fforum-40-59.md) | Apple M5      |       20 | 20–34 |      17.646s |      20.071s | -12.1% |     11,150,821,776 |   -6.0% |   631,888,493 |
| [FFO #60–79](benchmarks/fforum-60-79.md) | 9950X3D       |       20 | 24–36 |     156.469s |     184.418s | -15.2% |    272,542,786,419 |  -18.5% | 1,741,824,318 |
| [FFO #60–79](benchmarks/fforum-60-79.md) | 9950X3D (CPB) |       20 | 24–36 |     141.210s |     164.525s | -14.2% |    272,996,892,253 |  -17.9% | 1,933,263,445 |
| [Hard-20](benchmarks/hard-20.md)         | 9950X3D       |      276 |    20 |       1.680s |       1.795s |  -6.4% |      1,322,594,071 |  -11.4% |   786,888,913 |
| [Hard-25](benchmarks/hard-25.md)         | 9950X3D       |      311 |    25 |      22.182s |      24.473s |  -9.4% |     40,800,149,211 |  -12.1% | 1,839,310,249 |
| [Hard-30](benchmarks/hard-30.md)         | 9950X3D       |      289 |    30 |     649.831s |     746.719s | -13.0% |  1,298,861,103,032 |  -13.5% | 1,998,767,321 |
| [Small-35](benchmarks/small-35.md)       | 9950X3D       |       30 |    35 |   7,462.711s |   8,314.563s | -10.2% | 12,916,969,525,788 |  -12.5% | 1,730,868,130 |

*Negative `Δ Time` and `Δ Nodes` indicate reductions (faster / fewer nodes) relative to v6.3.0.*

## Evaluation Accuracy (depth 15)

289 positions from `hard-30.obf` searched at depth 15 on `9950X3D` ([full log](benchmarks/hard-30-depth15.md)). v6.4.0 searches the midgame with Lazy SMP and `Mid` selectivity (v6.3.0 used YBWC at `73%`).

| Metric      |          v6.4.0 |          v6.3.0 |  Change |
|:------------|----------------:|----------------:|--------:|
| Total time  |          2.435s |          2.448s |   -0.5% |
| Total nodes |     672,296,566 |     130,053,393 |   5.17× |
| NPS         |     276,051,805 |      53,124,216 |   5.20× |
| Best move   | 79.6% (230/289) | 80.3% (232/289) | -0.7 pp |
| Top 2 move  | 99.3% (287/289) | 98.3% (284/289) | +1.0 pp |
| Top 3 move  | 100.0% (289/289) | 100.0% (289/289) | ±0.0 pp |
| Score ±3    | 87.9% (254/289) | 85.5% (247/289) | +2.4 pp |
| Score ±6    | 99.3% (287/289) | 99.3% (287/289) | ±0.0 pp |
| Score ±9    | 100.0% (289/289) | 100.0% (289/289) | ±0.0 pp |
| MAE         |            1.56 |            1.67 |   -0.11 |
| RMSE        |            2.00 |               — |       — |
