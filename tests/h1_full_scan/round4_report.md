# Pipeline on the 65k database

Source: the existing 65,536-point scan (training-set density 0.2048 points/kA^4).

## 5% walk (stop when a band's usable fraction reaches 25%)

| band | points | usable | rate |
|---|---:|---:|---:|
| 0-5% | 3277 | 1 | 0.0% |
| 5-10% | 3277 | 43 | 1.3% |
| 10-15% | 3277 | 98 | 3.0% |
| 15-20% | 3277 | 266 | 8.1% |
| 20-25% | 3276 | 601 | 18.3% |
| 25-30% | 3277 | 896 | 27.3% **stop** |
| 30-35% | 3277 | 983 | 30.0% |
| 35-40% | 3277 | 1119 | 34.1% |

Region = bands 0-30%: 19661 points, 1905 usable (9.7%).

## Ripple model (usable points only, 20% held out)

- median relative error **5.2%**, p90 17.4%
- R2(log) 0.565, Spearman 0.770, bias (median pred/act) 1.025
- low tail (eps<=0.15, N=13): median 15.6%, bias 1.11

## Existence model

Bayesian logistic with 80 RBF centres, sigma=0.687; alpha chosen by 5-fold log-loss: **0.03** (CV log-loss 0.0938).

| features | log-loss | Brier | AUC | ECE | top-100 | top-400 |
|---|---:|---:|---:|---:|---:|---:|
| quadratic (old) | 0.1072 | 0.0308 | 0.981 | 0.024 | 91% | 81% |
| RBF (new) | 0.0850 | 0.0243 | 0.987 | 0.015 | 99% | 82% |

alpha grid (CV log-loss): 0.03:0.0938, 0.1:0.0990, 0.3:0.1049, 1.0:0.1160

## What robustness costs (measured, (PF,HW) neighbourhood)

| local usable rate floor | N | best eps | PF | HW | IVF | OVF | target radius |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 1369 | 0.0815 | 2.02 | 0.04 | -43 | -45 | 0.1149 |
| 0.4 | 1173 | 0.0815 | 2.02 | 0.04 | -43 | -45 | 0.1149 |
| 0.5 | 1030 | 0.0924 | 2.50 | 0.07 | -67 | -49 | 0.1127 |
| 0.6 | 897 | 0.1022 | 2.55 | 0.01 | -44 | -52 | 0.1280 |
| 0.7 | 772 | 0.1162 | 2.71 | 0.09 | -50 | -56 | 0.1161 |
| 0.8 | 637 | 0.1234 | 2.87 | 0.01 | -80 | -46 | 0.1192 |

## Model-proposed candidates (ranked by predicted ripple only)

Support box (1-99% of the measured usable points): PF 1.98-4.73, HW 0.03-9.63, IVF -119--41, OVF -60--21.

Candidates must also pass an absolute usability-probability floor p >= 0.1.

| # | PF | HW | IVF | OVF | pred eps | pred usable |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.37 | 0.40 | -41 | -59 | 0.1097 | 0.113 |
| 2 | 2.69 | 0.22 | -45 | -59 | 0.1209 | 0.147 |
| 3 | 2.56 | 0.53 | -43 | -57 | 0.1218 | 0.124 |
| 4 | 2.40 | 0.90 | -41 | -54 | 0.1219 | 0.106 |
| 5 | 2.44 | 1.07 | -43 | -59 | 0.1238 | 0.124 |
| 6 | 2.59 | 0.09 | -42 | -52 | 0.1238 | 0.110 |
| 7 | 2.39 | 1.30 | -43 | -55 | 0.1274 | 0.103 |
| 8 | 2.76 | 0.56 | -41 | -58 | 0.1297 | 0.219 |
