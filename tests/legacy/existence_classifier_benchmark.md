# Target-surface-existence benchmark

Contiguous region: training `PF 2-5, HW 1.5-4, IVF -100..-60, OVF -50..-30`; extrapolation `PF 2-5, HW 0-1.5, same IVF/OVF`. kA.

Internal = 20% stratified hold-out inside training region; in-sample = fitted training points.

Data: {'train_N': 1233, 'train_pos': 1005, 'train_neg': 228, 'fit_N': 986, 'internal_N': 247, 'extrap_N': 735, 'extrap_pos': 498, 'extrap_neg': 237}

## Metrics

| model | set | N | pos/neg | AUC | accuracy | precision | recall | Brier | logloss | mean p |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bayesian logistic | in_sample | 986 | 804/182 | 0.9957 | 0.9807 | 0.9864 | 0.9900 | 0.0203 | 0.0766 | 0.8144 |
| Bayesian logistic | internal | 247 | 201/46 | 0.9945 | 0.9636 | 0.9800 | 0.9751 | 0.0256 | 0.0865 | 0.8094 |
| Bayesian logistic | extrap | 735 | 498/237 | 0.8807 | 0.8136 | 0.8312 | 0.9096 | 0.1511 | 0.6570 | 0.7388 |
| GP classification | in_sample | 986 | 804/182 | 0.9940 | 0.9604 | 0.9581 | 0.9950 | 0.0466 | 0.1797 | 0.8017 |
| GP classification | internal | 247 | 201/46 | 0.9936 | 0.9555 | 0.9612 | 0.9851 | 0.0504 | 0.1892 | 0.8003 |
| GP classification | extrap | 735 | 498/237 | 0.8862 | 0.8068 | 0.8156 | 0.9237 | 0.1322 | 0.4078 | 0.7260 |

Logistic alpha=0.03; GP ell=0.5.
