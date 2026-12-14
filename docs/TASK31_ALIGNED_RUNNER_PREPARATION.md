# Task31-R4.1: 官方对齐候选训练器准备与版本隔离报告

> 状态：CPU_PREPARATION_COMPLETE | 本轮不提交新 GPU 训练 | 历史 `src/train_task31_dr_grpo.py`、`src/drgrpo_core.py`、`runs/T31-H/`、`runs/T31-N/` 保持只读未修改。

## 1. 独立版本隔离结构（`aligned_r1/`）
- `aligned_r1/src/drgrpo_core_aligned_r1.py`（独立派生，不修改原 `src/drgrpo_core.py`）
- `aligned_r1/src/train_task31_dr_grpo_aligned_r1.py`（显式 `from drgrpo_core_aligned_r1 import ...`）
- `aligned_r1/tests/test_drgrpo_aligned_r1_cpu.py`（CPU 数学与梯度累积等价单测）

## 2. 核心修复与双目标模式
1. **Checkpoint 机制分离**：
   - **完整恢复 Checkpoint**：保留 `save_full_checkpoint`（含模型参数、FP32 Master、AdamW、Scheduler、RNG、Sampler 游标、Anchor Buffer、有效 Step）。
   - **轻量推理 Checkpoint**：新增 `save_lightweight_eval_checkpoint`，在 `eval_checkpoints/step_{step:06d}/` 独立原子发布推理权重与 `EVAL_READY.json`，不含 Optimizer 状态，不被滚动恢复槽覆盖。
2. **双目标模式（`objective_mode`）**：
   - `original`：严格保留历史 `drgrpo_loss` 行为。
   - `official_aligned`：支持可选 `clip_ratio_c`（Dual-Clip）与 `log_ratio_clamp`（默认 `None`，标记 `NOT_VERIFIED`，待 R4.0 审计确认后启用）。
3. **停止规则参数化（`length_protection_mode`）**：
   - `strict`（默认）：保留原连续 3 步 `mean_length >= 0.9 * max_response_length` 且 `truncation_fraction >= 0.5` 停止保护。
   - `warning_only`：仅记录 `LENGTH_PROTECTION_WARNING`，保留非有限参数/梯度/OOM 安全保护。

## 3. CPU 数学单测结果
- `py_compile`：`drgrpo_core_aligned_r1.py` & `train_task31_dr_grpo_aligned_r1.py` 通过。
- `test_drgrpo_aligned_r1_cpu.py`：**`CPU_MATH_TESTS_PASSED: loss_orig=0.875000, loss_dual=0.750000`** 与 **`CPU_R1_INTERFACE_TESTS_PASSED`**（覆盖 `original` 不变、`official_aligned` Dual-Clip、`old_logprob_mode` 拒绝未配置 `official_aligned`、`--resume_from_checkpoint` 外部只读隔离与自身 `latest_recovery` 优先、`eval_steps` 含 350 及非覆盖冲突保护）。

## 4. 后续候选训练配置（本轮均不提交）
- **Candidate A（历史原始对照）**：`start = T31-N Step300 (只读)`, `objective_mode = original`, `lr = 1e-6`, `end_step = 380`, 输出 `aligned_r1/runs/T31-N-ORIGINAL-S300-S380/`。
- **Candidate B（官方对齐诊断）**：`start = T31-N Step300 (只读)`, `objective_mode = official_aligned`, `lr = 1e-6`, `end_step = 380`, `eval_checkpoints = Step300/320/340/350/360/380`, 输出 `aligned_r1/runs/T31-N-ALIGNED-S300-S380/`。
- **Candidate C（原始终止状态恢复）**：`start = T31-N Step350 (只读)`, `objective_mode = original`, `length_protection_mode = warning_only`, `end_step = 370`, 输出 `aligned_r1/runs/T31-N-RECOVERY-S350-S370/`。

## 5. Task32 接口保留
- 保持 Task32-R3 与 Task32-R4 现有实现不变；待 Task31 官方对齐目标最终确定后，再统一 `g0` 基础梯度、AdamW 伴随映射、Learn/Retention 系数、有限差分与 Weighted Backward。
