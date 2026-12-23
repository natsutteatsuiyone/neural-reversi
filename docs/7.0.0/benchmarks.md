# Benchmarks — v7.0.0

Comparison against [v6.4.0](../6.4.0/benchmarks.md). Problem files live in [`problem/`](../../problem/).

## Environments

| Machine   | CPU                 | Threads |    Hash | Notes                       |
|:----------|:--------------------|--------:|--------:|:----------------------------|
| `9950X3D` | AMD Ryzen 9 9950X3D |      32 | 2048 MB | CPB disabled unless `(CPB)` |

The endgame results were measured with a PGO (profile-guided optimization) build of `cli`, produced by `cargo make build-pgo cli`.

## Endgame Solving

| Test                                     | Config        | Problems | Depth | Time (7.0.0) | Time (6.4.0) | Δ Time |              Nodes | Δ Nodes |           NPS |  Δ NPS |
|:-----------------------------------------|:--------------|---------:|:-----:|-------------:|-------------:|-------:|-------------------:|--------:|--------------:|-------:|
| [FFO #40–59](benchmarks/fforum-40-59.md) | 9950X3D       |       20 | 20–34 |       4.940s |       5.691s | -13.2% |     12,030,106,215 |   +0.1% | 2,435,120,199 | +15.3% |
| [FFO #40–59](benchmarks/fforum-40-59.md) | 9950X3D (CPB) |       20 | 20–34 |       4.473s |       5.123s | -12.7% |     12,129,902,893 |   +0.5% | 2,711,802,623 | +15.2% |
| [FFO #60–79](benchmarks/fforum-60-79.md) | 9950X3D       |       20 | 24–36 |     126.559s |     156.469s | -19.1% |    273,650,752,577 |   +0.4% | 2,162,236,510 | +24.1% |
| [FFO #60–79](benchmarks/fforum-60-79.md) | 9950X3D (CPB) |       20 | 24–36 |     112.732s |     141.210s | -20.2% |    272,903,356,990 |   ±0.0% | 2,420,812,318 | +25.2% |
| [Hard-20](benchmarks/hard-20.md)         | 9950X3D       |      276 |  20   |       1.043s |       1.680s | -37.9% |      1,520,134,522 |  +14.9% | 1,456,291,155 | +85.1% |
| [Hard-25](benchmarks/hard-25.md)         | 9950X3D       |      311 |  25   |      16.990s |      22.182s | -23.4% |     36,794,724,155 |   -9.8% | 2,165,666,849 | +17.7% |
| [Hard-30](benchmarks/hard-30.md)         | 9950X3D       |      289 |  30   |     540.426s |     649.831s | -16.8% |  1,226,519,100,168 |   -5.6% | 2,269,540,506 | +13.5% |
| [Small-35](benchmarks/small-35.md)       | 9950X3D       |       30 |  35   |   5,511.753s |   7,462.711s | -26.1% | 12,507,404,327,572 |   -3.2% | 2,269,224,149 | +31.1% |

*Negative `Δ Time` and `Δ Nodes` indicate reductions (faster / fewer nodes) relative to v6.4.0.*

Scores match v6.4.0 on all 946 problems.

## Evaluation Accuracy (depth 15)

289 positions from `hard-30.obf` searched at depth 15 on `9950X3D` ([full log](benchmarks/hard-30-depth15.md)). Both versions use `Mid` selectivity.

| Metric      |           v7.0.0 |           v6.4.0 |  Change |
|:------------|-----------------:|-----------------:|--------:|
| Total time  |           1.420s |           2.435s |  -41.7% |
| Total nodes |      383,144,579 |      672,296,566 |  -43.0% |
| NPS         |      269,890,659 |      276,051,805 |   -2.2% |
| Best move   |  84.1% (243/289) |  79.6% (230/289) | +4.5 pp |
| Top 2 move  |  99.3% (287/289) |  99.3% (287/289) | ±0.0 pp |
| Top 3 move  | 100.0% (289/289) | 100.0% (289/289) | ±0.0 pp |
| Score ±3    |  89.3% (258/289) |  87.9% (254/289) | +1.4 pp |
| Score ±6    |  99.0% (286/289) |  99.3% (287/289) | -0.3 pp |
| Score ±9    |  99.7% (288/289) | 100.0% (289/289) | -0.3 pp |
| MAE         |             1.49 |             1.56 |   -0.07 |
| RMSE        |             1.94 |             2.00 |   -0.06 |
