# Round-1 active-learning test (CN-H1, target a = 0.10 m)

## Setup

- D0: 1024 points in the +-25% box (PF/HW 3.75-6.25, IVF -100..-60, OVF -50..-30 kA), 986 target-valid, eps0 in-sample median error 0.95%, R2(log) 0.963; p0 AUC inside D0 0.9319
- R_low = p0 >= 0.8 and eps0 <= 0.1125 (lowest 15% of the gated points): 28615 of 262144 box points, 61% of them at PF < 1 kA
- design: 2001 points, bands [[0.0, 0.05, 250], [0.05, 0.1, 300], [0.1, 0.15, 350], [0.15, 0.25, 500], [0.25, 0.45, 600]] (predicted-eps percentile, count); the two lowest bands are half space filling and half active-subspace refinement
- active subspace of eps0 over R_low: eigenvalues [9.853e+00 1.219e-01 4.952e-02 1.604e-06], cumulative [0.983 0.995 1.    1.   ]; dominant direction (PF,HW,IVF,OVF) [-0.921 -0.345 -0.04  -0.177]

## What the oracle found

- 2001 points: 1478 with an axis, 517 with a LCFS, 257 with a target surface (12.8%)
- eps of the valid points: min 0.0983, median 0.2396, max 0.5074
- reference for scale: 65k database min 0.0815, median 0.5452

## Does the ranking predict feasibility?

| predicted band | N | valid | valid frac | actual eps min | actual eps med | predicted eps med | leverage h |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0%-5% | 250 | 0 | 0.0% | nan | nan | 0.0404 | 3.7 |
| 5%-10% | 300 | 1 | 0.0% | 0.1558 | 0.1558 | 0.0734 | 2.0 |
| 10%-15% | 350 | 8 | 0.4% | 0.0983 | 0.1349 | 0.1001 | 2.1 |
| 15%-25% | 500 | 29 | 1.4% | 0.1181 | 0.1923 | 0.1368 | 1.7 |
| 25%-45% | 600 | 219 | 10.9% | 0.1284 | 0.2477 | 0.2247 | 0.7 |

## Accuracy on the explore set

| model | N | median rel err | p90 | R2(log) | Spearman |
|---|---:|---:|---:|---:|---:|
| eps0 (D0 only, out of sample) | 257 | 8.11% | 26.04% | 0.406 | 0.795 |
| eps1 (round 1 only, 5-fold CV) | 257 | 4.45% | 13.72% | 0.767 | 0.882 |

- existence: p0 AUC 0.506 (D0 only, out of sample); p1 AUC 0.986 (round 1 only, 5-fold CV)

## Baseline: did the model help?

A random batch of the same size (2001 points, drawn from the 65k Sobol database) is the no-model control:

| | model-guided batch | random batch |
|---|---:|---:|
| target-surface fraction | 12.8% | 37.4% |
| best eps found | 0.0983 | median 0.1155 (p10 0.0829, p90 0.1449) |
| P(random beats the model batch) | - | 21.7% |

## Candidates

**stage4_p70**
```text
currents (kA) = [  9.941   6.55  -41.841 -23.756]
predicted eps = 0.0147   predicted p = 0.708
verified: valid=False, actual eps=None, lcfs_dr=None
```
**stage4_p90**
```text
currents (kA) = [  9.35    5.555 -42.054 -23.937]
predicted eps = 0.0384   predicted p = 0.907
verified: valid=False, actual eps=None, lcfs_dr=None
```
**stage4_support**
```text
currents (kA) = [  3.968   2.376 -44.73  -52.813]
predicted eps = 0.2536   predicted p = 0.903
verified: valid=True, actual eps=0.259544071483328, lcfs_dr=0.10499999999999998
```
**stage1_probe**
```text
currents (kA) = [ 1.30000e-02  5.40000e-02 -1.17307e+02 -5.81790e+01]
predicted eps = 0.0066   predicted p = 0.909
verified: valid=False, actual eps=None, lcfs_dr=None
```

- best of the whole round (oracle): eps 0.0983 at PF/HW/IVF/OVF [ 2.220e+00  1.000e-02 -9.124e+01 -3.689e+01]
- 65k reference best: eps 0.0815 at [ 2.020e+00  4.000e-02 -4.256e+01 -4.481e+01]
