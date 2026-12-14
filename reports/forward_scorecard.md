# Forward scorecard

Updated 2026-12-14. 8 weeks logged, 6 with realised moves.

## Frozen model, 5-day prediction vs realised

Prediction = the frozen coefficients named in each row's `model_version` (v1 fitted to 2021-12-31, or
v2-rolling, the latest five-year window) applied to last week's control changes.
Hit rate = share of weeks with the right sign. MAE is compared with predicting no change.

| asset | weeks | direction hit rate | mean error (realised - pred) | MAE | MAE of no change |
|---|---:|---:|---:|---:|---:|
| gold | 6 | 0.67 | -1.23% | 3.14% | 3.32% |
| silver | 6 | 0.83 | -2.12% | 4.50% | 5.10% |

## Probabilities: Brier score (lower is better)

0 of 5 questions resolved. Pooled over every logged probability on a resolved question.

| forecaster | probabilities scored | Brier |
|---|---:|---:|
| me | 0 | - |
| claude | 0 | - |
| market | 0 | - |

## Rows

| week | model | pred gold | realised gold | pred silver | realised silver | GPR | GPR change | my tension | Claude tension |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-10-28 | v2-rolling | +0.27% | +0.53% | -0.71% | -2.53% | 165 | -56 |  | 6.0 |
| 2026-11-02 | v2-rolling | +0.47% | +3.59% | +1.01% | +3.57% | 165 | -56 |  |  |
| 2026-11-09 | v2-rolling | -0.12% | -6.57% | -2.50% | -11.65% | 98 | -68 |  |  |
| 2026-11-16 | v2-rolling | +0.35% | -5.37% | +0.81% | -8.09% | 114 | -80 |  |  |
| 2026-11-23 | v2-rolling | +0.28% | -0.65% | -1.97% | -0.81% | 190 | +25 |  |  |
| 2026-11-30 | v2-rolling | +0.83% | +3.19% | +0.49% | +3.92% | 150 | -39 |  |  |
| 2026-12-07 | v2-rolling | -1.21% | - | -0.58% | - | 137 | +31 |  |  |
| 2026-12-14 | v2-rolling | +0.44% | - | -1.02% | - | 167 | +66 |  |  |
