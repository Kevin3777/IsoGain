# Iso-Gain-RLVR (IsoGain)

> **Iso-Gain Credit Reallocation for Reinforcement Learning with Verifiable Rewards (RLVR)**  
> 在保持一阶等优化收益（Iso-Gain）约束的前提下，通过 **Optimizer-aware 伴随映射** 与 **同题同奖励组内信用重分配**，在线缓解长程 RLVR 数学推理训练中的 **超机会灾难性遗忘（Beyond-Chance Catastrophic Forgetting）**。

---

## 1. 研究背景与核心方法

在大语言模型的 RLVR（如 Dr.GRPO / DAPO）长程训练中，模型在持续获得新题推理能力的同时，会对历史已稳定掌握的题目产生显著超出随机采样波动的退化（Beyond-Chance Forgetting）。

**Iso-Gain-RLVR** 提出一种无需引入额外 KL 散度或全局学习率衰减的**细粒度样本级信用重分配机制**：

1. **同题同奖励子组守恒约束（Same-Prompt Same-Reward Conservation）**  
   对每个混合奖励题组内具有相同奖励标签的子组，施加权重扰动零和约束（单样本子组及非混合奖励题组满足 $`\delta_i = 0`$ ），保证原 Dr.GRPO 优势符号与组级奖励期望结构不被破坏：

   ```math
   \sum_{i \in (q, r)} \delta_i = 0
   ```

2. **一阶等学习收益半空间约束（First-Order Iso-Gain Halfspace）**  
   构造 AdamW 预条件下的学习方向 $`v_{\text{learn}}`$ 与保持代价方向 $`v_{\text{cost}}`$ ，通过中心有限差分（Central FD）求得逐 Rollout 方向导数 $`a_{\text{learn}}`$ 与 $`c_{\text{cost}}`$ 后，采用 **FP64 子组中心化与法向量归一化半空间投影** 求解最小代价权重扰动 $`\delta`$ （详见 [`src/task32_online_iso_gain/main_v1/src/iso_gain_solver.py`](src/task32_online_iso_gain/main_v1/src/iso_gain_solver.py)）：

   ```math
   a_{\text{learn}}^\top \delta \ge 0, \qquad \lVert \delta \rVert_2 \le R = 0.5, \qquad \lVert \delta \rVert_\infty \le \alpha = 0.5
   ```

3. **Optimizer-aware 保持代价估计（Iso-Gain-M2 vs. Iso-Gain-Norm）**  
   - **Iso-Gain-M2（主方法）**：维护在线 **Rolling All-Correct Anchor Buffer**（容量 80，严格取同 Seed 历史 8/8 全对且与当前 Batch 零重叠的 `K = 16` 道 Anchor），通过 AdamW 一阶/二阶矩预条件映射（`m2_preconditioned_anchor`）估计参数更新对历史已掌握题目的定向干扰代价。
   - **Iso-Gain-Norm（强基线）**：使用 AdamW 真实更新范数方向（`adamw_vjp_global`）抑制更新幅值代价。
4. **独立 FP32 FD 工作模型隔离（Isolated FP32 FD Worker）**  
   针对主 BF16 策略模型直接做 `model.to(float32)` 有限差分会引入 ~43.97% BF16 梯度轨迹偏移的问题，生产版为 `Norm/M2` 初始化独立 FP32 工作模型（无共享 `data_ptr` 存储、不建立独立优化器状态），每步单向同步参数仅需 ~5–6 ms，将 FD 前后主模型零扰动梯度差异降至 `0.67%`（`cosine = 0.999978`）。

---

## 2. 仓库目录结构

```text
IsoGain/
├── README.md                                  # 项目完整说明文档
├── .gitignore                                 # 严格过滤模型权重、大体积生成数据、缓存及封存集
├── docs/                                      # 冻结科学协议、诊断报告、启动与状态台账
│   ├── TASK32_MAIN_FROZEN_PROTOCOL.md         # Task32-Main 正式三Seed×三方法冻结实验协议
│   ├── TASK32_MAIN_LAUNCH_REPORT.md           # Task32-Main 九条正式长程作业启动台账
│   ├── TASK32_MAIN_EVALUATION_STATUS.md       # Task32-Main 异步评价流水线状态报告
│   ├── TASK31_R5_FRESH_LAUNCH_REPORT.md       # Task31 三Seed Fresh 900步启动报告
│   ├── TASK31_DUAL_INSTABILITY_DIAGNOSTIC.md  # Task31 双重失稳机制诊断报告
│   ├── TASK31_ALIGNED_RUNNER_PREPARATION.md   # 官方对齐 Dr.GRPO Runner 准备说明
│   └── TASK31_1P7B_500STEP_BASELINE_PROTOCOL.md
├── src/
│   ├── core/                                  # 早期基础模块（数据准备、验证器、GRPO 单步、状态恢复）
│   ├── task26_mechanism_pilot/                # Task26 Pilot 2A (A3/A4) 方向干扰预测与 R4.5/R4.9 统计
│   ├── task27_active_control/                 # Task27 主动控制设计与验证源码
│   ├── task28_low_cost_proxy/                 # Task28-A 层位代理（Attention-only 等）数值对齐源码
│   ├── task29_forgetting_bench/               # Task29-B 高精度 20,480 Rollout 遗忘复测与超几何检验
│   ├── task30_fast_rlvr_engine/               # Task30-R3/R4 高速 vLLM+PyTorch RLVR 引擎与精度诊断
│   ├── task31_forgetting_env/                 # Task31 官方对齐 Dr.GRPO 900步稳定宏观遗忘环境
│   │   ├── drgrpo_core_aligned_r1.py          # 官方对齐 Dr.GRPO + Dual-Clip (c=3.0) 核心损失
│   │   ├── train_task31_dr_grpo_aligned_r1.py # 3-Seed Fresh 900步训练器（含不可覆盖轻量评价权重）
│   │   ├── evaluate_task31.py                 # 500题×32采样 离线 vLLM 断点续跑评价器
│   │   ├── score_task31_predictions.py        # 冻结预测与 Gold 严格隔离评分器
│   │   ├── create_fresh_eval_protocol_r5.py   # Disjoint Seed 评价协议冻结脚本
│   │   ├── corrected_learning_forgetting_r5.py# 条件超几何 Beyond-Chance 遗忘统计脚本
│   │   └── slurm/                             # Fresh 训练与 Debug 补交 Slurm 脚本
│   └── task32_online_iso_gain/                # ★ Task32 在线 Iso-Gain-RLVR 完整生产框架
│       ├── main_v1/                           # 正式三Seed×三方法 (Step 400→900) 生产版
│       │   ├── train_task32_main.py           # 主生产训练器（独立FD、strict长度保护、诊断降频）
│       │   ├── src/
│       │   │   ├── adamw_mapping.py           # AdamW-aware VJP 与 M2 预条件伴随映射
│       │   │   ├── iso_gain_solver.py         # FP64 归一化半空间投影与子组零和求解器
│       │   │   └── rolling_anchor_buffer.py   # 在线 8/8 全对历史 Anchor 滚动缓冲区
│       │   ├── slurm/                         # 9条正式单H100作业提交脚本 (STD/NORM/M2 × S0/S1/S2)
│       │   ├── tests/test_main_v1_cpu.py      # 12项 CPU 生产门禁自测（长度保护/唯一身份/父状态）
│       │   └── evaluations/
│       │       ├── scripts/                   # 原版 & 2.16×高速版异步评价器、评分器、等价性对比脚本
│       │       └── watchers/                  # Windows 本地低频幂等滚动补交守护脚本
│       ├── aligned_r6/                        # R6 独立 FP32 FD 工作模型封板版及长程启动模板
│       └── aligned_r5_2/                      # R5.2 真实协议恢复与零扰动 A/B/C/D/E 对照诊断
└── results/                                   # 轻量级核心科学实验汇总（仅 JSON/JSONL/Diff）
    ├── task32_r5_2_protocol_corrected_validation.json
    ├── task32_r6_online_m2_smoke_metrics.jsonl
    ├── task32_r5_2_to_r6.diff
    ├── task32_r6_to_main_v1.diff
    ├── task32_main_evaluation_protocol.json
    ├── task32_main_fast_eval_equivalence_report.json
    ├── task32_main_stats_summary.json
    └── task31_fresh_eval_summary.json
```

---

## 3. 研究演进与已验证核心实验结果

### 阶段一：机制验证与代理校准（Task26 – Task30）
- **Task26（8-Batch 全量 A3/A4 预测保真度）**：在 `theta0` One-sided Collateral、Random 19→19（100 frozen splits, LOBO）下，`Unweighted Mean Full-model Anchor-aware M2` 达到 `MAE = 13.23e-6`、`Direction Accuracy = 88.81%`（对比 `v20` 基线 `23.25e-6` 与 `Zero` 基线 `23.10e-6`）；跨领域 A4 局部 Signed Spearman 在 Math 上达 `0.942`（vs M0 `0.737`）、在 MMLU 上达 `0.963`（vs M0 `0.713`）。
- **Task28-A（层位低成本代理数值对齐）**：修正 FSDP optimizer state 参数名键与 tied embeddings 后，Full-model M2 与 Task26 P1 参考值误差降至 `relative L2 = 8.8403e-11`、`MAE = 2.8036e-15`，保留 Attention-only 为后续低成本候选。
- **Task29-B & Task30**：建立 20,480 唯一请求高精度超几何遗忘统计框架；构建离线 `vLLM + PyTorch SDPA + FP32 Master/AdamW` 高速 RLVR 训练器并验证 8192 长序列及原子 Checkpoint 恢复。

### 阶段二：稳定宏观遗忘环境建立（Task31 Fresh 3-Seed × 900 Steps）
- **冻结协议**：`Qwen3-0.6B-Base`，`lr = 1e-6`（constant），`batch_size = 64 × 8 = 512`，`max_response_length = 2048`，`fixed_denominator = 1,048,576`，`official_aligned` Dr.GRPO（`actor_recomputed` old logprob，`clip_ratio_c = 3.0`，无 KL/Entropy/Advantage std 归一化）。
- **验证规模**：3 个独立 Seed（`0, 1, 2`）均完成 900 次真实优化器更新（累计 2,700 步、1,382,400 条训练 Rollout），完成 72 个 Fresh 评价状态 + 共享 Base 共 1,168,000 条 500 题 × 32 采样评价记录，无长度失控与 Scorer 异常。
- **稳定超机会遗忘观测**（条件超几何遗忘定义如下）：

  ```math
  I_q = \mathbb{I}\!\left[c_s \ge 24 \land c_s - c_t \ge 9\right], \qquad F_{\text{excess}} = F_{\text{observed}} - E_{\text{chance}}
  ```

  - **Step 400 → 600**：`F_observed = [3, 3, 4]`，`F_excess ≈ [2.435, 2.338, 3.452]`
  - **Step 400 → 900**：`F_observed = [6, 3, 11]`，`F_excess ≈ [5.435, 2.363, 10.405]`（全部 20 例严苛遗忘在对应前后评价状态中均无生成截断）。

### 阶段三：在线 Iso-Gain 隔离验证（Task32-R5.2 & R6）
- **Task32-R5.2 协议恢复与四组冻结 Batch 验证**（Step 382 恢复 + Step 383 冻结 Batch，16 道真实历史 Anchor `5904 tokens`，详见 [`results/task32_r5_2_protocol_corrected_validation.json`](results/task32_r5_2_protocol_corrected_validation.json)）：
  - 零扰动对照定位到在主 BF16 模型上做 `to(float32)` FD 会引入 `relative L2 = 43.97%`（`cosine = 0.9069`）的梯度偏移，而隔离到干净模型后误差立即回归至正常 BF16 波动（`1.38%`，`cosine = 0.99991`）。
  - 在干净隔离模型上的四组独立 AdamW 更新中，`D_m2_fixed` 取得 **`original_learning_gain = +2.493e-5`**（高于两轮 Standard `+2.396e-5` / `+2.070e-5`），同时历史 Anchor NLL 增量降至 **`+2.245e-5`**（显著低于 `A_standard` `+5.663e-4`、`B_standard_repeat` `+1.008e-4` 及 `C_norm_fixed` `+2.736e-4`）。
- **Task32-R6 独立 FP32 工作模型在线封板**（Step 380→383 全在线 + Self-Resume，详见 [`results/task32_r6_online_m2_smoke_metrics.jsonl`](results/task32_r6_online_m2_smoke_metrics.jsonl)）：
  - 独立 FP32 工作模型初始化仅 `0.66s`，与主模型零共享存储（`storage_isolated = true`），单步同步仅 `0.005–0.006s`，峰值显存 `31.9–34.1 GiB`。
  - 首步零扰动对照：`params_torch_equal = true`，`ratio_min = ratio_max = 1.0`，`grad relative L2 = 0.00667`（`cosine = 0.999978`）。

### 阶段四：Task32-Main 正式三 Seed 长程对照与高速异步评价（进行中）
- **正式实验矩阵**（详见 [`docs/TASK32_MAIN_FROZEN_PROTOCOL.md`](docs/TASK32_MAIN_FROZEN_PROTOCOL.md)）：
  - 共同起点 `Step 400`（来自 3 个 Fresh Seed 完整 Checkpoint）→ 共同终点 `Step 900`（每条新增 500 步）。
  - `3 methods (Standard / Iso-Gain-Norm / Iso-Gain-M2) × 3 seeds (0, 1, 2)` = 9 条独立单 H100 轨迹；统一采用 `detailed_diagnostic_interval = 20`（保持 `intervention_interval = 1` 每步干预）及 `strict` 连续 3 步长度失控保护。
  - 评价点 `400, 500, 600, 700, 800, 900`（Step 400 复用 Fresh；新增 45 个评价状态、720,000 请求）。
- **2.16× 高速异步评价器与科研等价性验证**（详见 [`results/task32_main_fast_eval_equivalence_report.json`](results/task32_main_fast_eval_equivalence_report.json)）：
  - 通过将 `request_batch_size` 由 `512` 提升至 `4000`（消除 32 次长尾气泡）、`max_num_seqs = 1024`、`gpu_memory_utilization = 0.90` 并开启 `enable_prefix_caching = True`（保持 `enforce_eager = True` 与冻结采样参数不变），在 Norm S0 Step 500 全部 16,000 相同请求与 Seed 上实测：
    - 纯生成耗时 `661.73s → 306.76s`（**2.16× 加速**，`21,236.8 tokens/s`），端到端含评分耗时 `13m24s → 7m13s`。
    - Accuracy 差异仅 `-0.000375`（500 题配对 Bootstrap 95% CI：`[-0.00181, +0.00113]` 严格包含 `0`），Pass@32 完全一致（`0.94`），逐请求 Reward 一致率 `99.275%`，Step 400 固定参考 `F_observed` 完全一致（`2 vs 2`），`F_excess` 差仅 `+0.0023`。

---

## 4. 快速使用与复现指南

### 环境依赖
- **硬件**：单卡 NVIDIA H100 80GB（推荐 `8 CPU + 64 GB RAM`）
- **核心依赖**：Python 3.12、PyTorch（支持 SDPA & BF16）、Transformers、vLLM（离线运行需配置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`VLLM_USE_FLASHINFER_SAMPLER=0`、`VLLM_ALLOW_INSECURE_SERIALIZATION=1`）
- **基础模型**：`Qwen3-0.6B-Base`（模型权重不随仓库分发，请按 Slurm 脚本中的 `ROOT` 路径本地准备）

### 1) CPU 生产门禁检查
```bash
python -m py_compile src/task32_online_iso_gain/main_v1/train_task32_main.py src/task32_online_iso_gain/main_v1/src/*.py
python src/task32_online_iso_gain/main_v1/tests/test_main_v1_cpu.py
```

### 2) 启动单条 Task32-Main 正式训练（示例：Iso-Gain-M2 Seed 0）
```bash
sbatch src/task32_online_iso_gain/main_v1/slurm/submit_t32_main_m2_s0.sbatch
```
*(提交前请根据集群环境修改脚本内 `ROOT`、`--account`、`--partition` 与 `PYTHON` 路径。)*

### 3) 启动高速异步评价与科研统计
```bash
# 单次幂等扫描与 Debug 槽位补交（自动跳过已完成/运行中任务，支持断点续跑）
bash src/task32_online_iso_gain/main_v1/evaluations/scripts/refill_task32_main_debug_fast.sh

# 汇总已完成评价点的 Pass@1、Pass@32、超几何遗忘 (F_observed / F_excess) 与连续保持指标
python src/task32_online_iso_gain/main_v1/evaluations/scripts/compute_task32_main_eval_stats.py
```

---

## 5. 数据隔离与科学合规说明

- **无大模型与隐私泄露**：本仓库仅托管核心源码、Slurm/评测调度脚本、冻结协议文档及轻量级汇总统计，不包含模型权重（`*.safetensors`）、优化器大状态（`*.pt`）、海量原始生成文本或任何凭据。
- **严格数据隔离**：所有开发评价均在固定 500 题公开开发集（No-Gold Prompt 生成与 Gold 评分严格物理分离）上进行，全程未访问任何封存评价集（Target T / Lockbox / Independent Test）。
- **版本隔离与可审计性**：所有历史实验版本（`task31`、`aligned_r5_2`、`aligned_r6`、`main_v1`）均保持目录与配置独立，完整保留关键演化 Diff（[`results/task32_r5_2_to_r6.diff`](results/task32_r5_2_to_r6.diff)、[`results/task32_r6_to_main_v1.diff`](results/task32_r6_to_main_v1.diff)）及每次评价的 `evaluator_version` / `inference_config` 元数据。
