# CN-H1 电流空间研究 — 交接说明

最后更新：2026-12-10

---

## 0. 一句话

在一台电流可调的仿星器（CN-H1）上，用实空间场线计算建立有效波纹度数据库，
说明"波纹度最低"不是一个可优化的内点，而是被"磁面存在性"截断的边界；
最终交付的是**边界内侧的低波纹度可用窗口**，以及窗口内"波纹度—鲁棒性"的取舍关系。

---

## 1. 环境

| 项 | 值 |
|---|---|
| Python | `/home/usc/code/anaconda3/envs/ripplepy/bin/python`（3.12.16） |
| 包 | `ripplepy` 0.1.0（editable）、numpy、scipy、h5py |
| 绘图 | 只有 `simsopt` 环境装了 matplotlib（`/home/usc/code/anaconda3/envs/simsopt/bin/python`） |
| 依赖 torux | **不需要**。torux 那条线已归档，当前流程不 import 它 |

分析脚本只需要 numpy/scipy/h5py；只有"真算新点"才需要 ripplepy + mgrid。

---

## 2. 数据资产与迁移

### 在 git 里（clone 即得）

| 文件 | 大小 | 内容 |
|---|---:|---|
| `tests/h1_full_scan/scan_all_pm100_n65536_res01.h5` | 65 MB | **主数据库**，65,536 个电流点 |
| `tests/h1_full_scan/round4_verify.h5` | 小 | 全密度候选的实测结果（8 点） |
| `tests/h1_full_scan/round4_low_verify.h5` | 小 | 1/8 密度候选的实测结果（8 点） |
| `tests/h1_full_scan/round4_models.npz` | 小 | 区域模型参数（RBF 中心、协方差、二次系数） |
| `tests/h1_full_scan/round4_candidates.csv` 等 | 小 | 候选点电流表 |
| `tests/h1_full_scan/round4_report.md` | — | 主结果 |
| `tests/h1_full_scan/round4_density_report.md` | — | 密度对照 |
| `tests/h1_full_scan/round1_report.md`、`round2_report.md` | — | 前两轮历史结果 |

### 不在 git 里，必须手工拷贝

```text
tests/test_file/mgrid_h1_design.nc   →  实际是符号链接，指向
/home/usc/zkg/1_work/1_H1_design/coils/mgrid_h1_design.nc
```

**只有"重新做场计算"才需要它。** 纯分析（读数据库、拟合、出表）不需要。

拷贝命令：

```bash
scp -r usc@<server>:/home/usc/zkg/1_work/1_H1_design/coils/mgrid_h1_design.nc tests/test_file/
```

### 数据库结构（只读也要知道）

```text
samples                    (65536, 5)   电流，单位 A：[TF, PF, HW, IVF, OVF]
scalars/lcfs_a, lcfs_dr, lcfs_iota, lcfs_residual, status, n_faces, axis_R ...
profile/a, profile/eps, profile/iota, profile/residual, profile/geom_ok ... (65536, 64)
```

`profile/eps` 是逐面波纹度；目标面是 `a = 0.10 m`，在 profile 上线性插值得到。
判定"可用"：`lcfs_a > 0.10` 且 profile 跨过 0.10。

---

## 3. 代码结构

```text
tests/
├── h1_common.py          共享工具：路径、读库、盒子定义、二次模型、logistic、扫描配置
├── h1_round4.py          ★ 当前流程（analyze / verify）
├── h1_round4_density.py  密度对照实验
├── plot_scan_db.py       数据库通用绘图（电流对图、物理量图）
├── h1_full_scan.py       65k 扫描的驱动（生成主数据库）
├── legacy/               历史脚本，见 legacy/README.md
└── h1_full_scan/         数据与报告
```

`h1_round4.py` 的两条子命令：

```bash
python tests/h1_round4.py --stage analyze    # 18 秒，只用数据库，不需要 mgrid
python tests/h1_round4.py --stage verify --processes 8   # 真算候选点，约 3 分钟
```

---

## 4. 故事与步骤（每一步的数字）

**① 小盒子 Sobol**：围绕标准位形 `[50, 5, 0, −80, −40] kA` 各方向 ±25%，
1,024 个点，986 个有目标磁面，波纹度 0.289–0.725。

**② 两个模型**
- 波纹度：ln ε 的四电流二次回归，盒内中位误差 **0.96%**、p90 2.85%、R² 0.963；
- 磁面存在性：Bayesian logistic + **RBF 特征**（80 个中心，σ 由中心间距定），
  α 由 5 折交叉的对数损失选。

**③ 盒内与全盒预测**
- 盒内：0.96%；
- 在 24,540 个可用点上：中位 **5.0%**、p90 25.6%、R²(log) 0.900、排序相关 0.983；
- 模型自身的最小值在 PF→0 的角落（预测 0.0057），该点没有磁面——这正是需要存在性模型的原因。

**④ 存在性约束**：初始模型在盒外**排序能力只有 0.506**（等于抛硬币），
所以第一轮的"约束"是弱先验，可行性由实测获得。

**⑤ 5% 份额逐档走查**（从最低处往高走，直到某档可用率 ≥25%）

| 档位 | 点数 | 可用 | 可用率 |
|---|---:|---:|---:|
| 0–5% | 3,277 | 1 | 0.03% |
| 5–10% | 3,277 | 43 | 1.3% |
| 10–15% | 3,277 | 98 | 3.0% |
| 15–20% | 3,277 | 266 | 8.1% |
| 20–25% | 3,276 | 601 | 18.3% |
| **25–30%** | 3,277 | 896 | **27.3% → 停** |

再训练集 = 0–30%：**19,661 个点，1,905 个有磁面（9.7%）**。

**⑥ 区域内重训**
- 波纹度：中位 **5.2%**、p90 17.4%、R²(log) 0.565、Spearman 0.770、偏差 1.025；
- 存在性（RBF）：对数损失 **0.085**、Brier 0.024、AUC **0.987**、校准误差 0.015、
  前 100 个点里 **99%** 真有磁面。

**⑦ 约束下提点**（实测可用点的 1%–99% 框内，绝对可用概率 ≥0.10，按预测波纹度排序）：
8 个候选 → 2 个有磁面：

| PF | HW | IVF | OVF | 预测 | 实测 |
|---:|---:|---:|---:|---:|---:|
| 2.69 | 0.22 | −45 | −59 | 0.121 | **0.1145** |
| 2.59 | 0.09 | −42 | −52 | 0.124 | **0.1021** |

**反面对照**：完全不加可用概率约束时，8 个候选**全部无磁面**（0/8）——
模型会把候选推到 PF≈2.0、HW 0.04–0.83，预测 0.095–0.109，实际都没有闭合面。
这是"存在性约束必要"的直接证据。

**⑧ 交付的取舍曲线**（实测，(PF,HW) 平面的邻域可用率）

| 邻域可用率要求 | 能做到的最低波纹度 | 位置 |
|---:|---:|---|
| 0.2–0.4 | **0.0815** | PF 2.02, HW 0.04 |
| 0.5 | 0.0924 | PF 2.50, HW 0.07 |
| 0.6 | 0.1022 | PF 2.55, HW 0.01 |
| 0.7 | 0.1162 | PF 2.71, HW 0.09 |
| 0.8 | 0.1234 | PF 2.87, HW 0.01 |

参照：标准位形 **0.4375**；全库最低 **0.0815**；
交付点比标准低 **3.8–4.3 倍**。

---

## 5. 如何复现

```bash
# 1) 分析（只用仓库里的数据库，18 秒）
/home/usc/code/anaconda3/envs/ripplepy/bin/python tests/h1_round4.py --stage analyze
# 输出：tests/h1_full_scan/round4_report.md、round4_models.npz、round4_candidates.csv

# 2) 密度对照（约 1 分钟）
/home/usc/code/anaconda3/envs/ripplepy/bin/python tests/h1_round4_density.py

# 3) 真算候选点（需要 mgrid + ripplepy，约 3 分钟）
/home/usc/code/anaconda3/envs/ripplepy/bin/python tests/h1_round4.py --stage verify --processes 8
```

重新做场计算的配置（必须与数据库一致）：

```text
nfp=3, full_torus=False, rmin=1.10, rmax=1.35, rstep=0.05
axis_nphi=180, n_axis_tries=3
walk: dr 0.02–0.60 step 0.01, eps on every surface
profile_nturn=200, profile_npart=500, residual_tol=0.1
```

电流单位：扫描 API 要**安培**；设计脚本里内部用 kA，写 CSV 时要乘 1e3。

---

## 6. 已知问题（务必先看）

1. **低尾仍是弱点**。ε≤0.15 的留出点只有 13 个，中位误差 15.6%、偏差 1.11。
   模型只能"接近最低"，不能"找到最低"。
2. **存在性模型必须用 RBF 特征**。早期版本误用了和波纹度模型相同的 15 项二次多项式，
   会把边界口袋的概率压到 0.02（实际 20%）。**不要退回二次特征。**
3. **候选点的支撑约束**。现在用"实测可用点的 1%–99% 包围盒"，密度降低时这个盒子太宽，
   模型会外推到死区（1/8 密度实测 0/8 可用）。降密度时需加回"靠近实测可用点"的约束。
4. **循环性**：全库最低点 0.0815 落在再训练集（0–30%）内部。写文章时不能宣称
   "模型发现了新的最低点"，只能说"模型识别窗口，最低值来自实测"。
5. **第一轮的存在性约束是弱的**（盒外 AUC 0.506）。叙事上可以保留"约束"，
   但不能写它起了筛选作用。
6. **单位**：`legacy/` 里的第三轮脚本曾有 kA/A 混用 bug（已修但未重跑），不要拿来出结果。

---

## 7. 下一步

1. **VMEC/NEO 复核** 3–5 个点：标准位形、0.0815、0.1021、0.1145、一个无磁面对照。
2. **可选：加密低值薄片**（PF 1.6–3.2、HW 0–0.8，约 8,400 点、2.5 小时），
   把低值样本从 73 个提到约 700 个，才谈得上解决低尾。
3. **可选：全档位复核**两个交付点（更大的 nturn/npart），确认 ε 变化 <5%。
4. 出图：数据库电流对图 + 物理量图用 `tests/plot_scan_db.py`；
   流程结果用 `round4_report.md` 里的表。
