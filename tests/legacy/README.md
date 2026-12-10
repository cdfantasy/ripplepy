# 归档脚本（历史记录，不要用于新结果）

这些脚本产生了文章叙事成形之前的中间结果。它们**不是当前流程**，
保留在这里只为可追溯。

| 文件 | 内容 | 为什么归档 |
|---|---|---|
| `active_learning_round1.py` | 第一轮：小盒子建模 + 2001 点分档实测 | 分档是 0–5/5–10/10–15/15–25/25–45%，取样用 `linspace` 而非 Sobol；存在性模型用的是二次特征 |
| `h1_round2.py` | 第二轮：粗扫 180 点 + PF/HW 密网格 800 点 | 区域规则（PF 汇总可用率 10%→50%）是临时办法，已被 5% 份额走查取代 |
| `h1_round3.py`, `h1_round3_low.py` | 第三轮设计（13,108 / 3,280 点） | **单位 bug**：TF 用 A、四个电流用 kA；重跑会产生假磁面。已修但未重跑，仅存档 |
| `h1_round3_offline.py` | 第三轮离线版（65k 子集） | 停止规则是“累计可用 ≥300”，存在性模型仍是二次特征 |
| `h1_round3_plot.py`, `h1_round3_compare.py`, `h1_round3_driver.py` | 第三轮的绘图/对比/无人值守驱动 | 所依赖的 `round3_analysis.npz` 已不存在 |
| `existence_classifier_benchmark.py/.md` | 早期 Bayesian logistic vs GP 对比 | 两者都用了二次特征，结论已被 RBF 特征版本取代 |
| `invariant_torus_prototype.py/.md` | 不变环面原型 | 属于另一条（torux）技术路线的探索，未进入当前主线 |
| `torux_h1_source.py` | torux 线圈源构造 | 同上；当前流程不使用 torux |
| `test_flux_cache_quad.py` | 通量缓存的小测试 | 与主线无关 |

**当前流程见 `tests/h1_common.py` 和 `tests/h1_round4.py`。**
