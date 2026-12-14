# Task31: Qwen3-1.7B-Base 500-Step Standard RLVR Baseline Protocol

> 状态：FROZEN_FOR_EXECUTION | 模型：`Qwen3-1.7B-Base` | 方法：Standard RLVR (GRPO/DAPO) | 目标步数：500 effective optimizer steps

## 1. 训练配置与科学定义
- **Global Batch**：32 prompts × 8 rollouts = 256 rollouts/step（计划总计 128,000 rollouts）
- **Microbatch**：待 `bench_task30_r3_perf.py` 实测选型（候选 `2/4/8/16/32`，以端到端耗时最短且数值正确为准）
- **Optimizer & LR**：FP32 Master AdamW（`lr=1e-6`，`betas=(0.9, 0.999)`，`eps=1e-8`，`weight_decay=0.0`，不机械拉伸 100 步调度器，保持恒定 LR + 预设 Warmup）
- **有效步计数规则**：仅当存在有效混合奖励组（`mixed_groups > 0`）且发生真实非零参数更新时计为 1 个 `effective_step`；跳过更新的 Batch 不计入。

## 2. 数据隔离与 Rolling All-Correct Buffer
- **严格隔离**：`Training` 与 `Learning Dev`、`Retained Set`、`Independent Test`、`Lockbox` 严格互斥。
- **Rolling All-Correct Buffer 资产**：每步记录 `question_id, optimizer_step, rollout_index, reward, semantic_correct, format_valid, generated_length, finish_reason`，并在过滤前完整保存 8/8 全对题的合法训练轨迹 Token、Mask 及首次/最近全对 Step 元数据，服务后续 Task27-B 与正式在线 Iso-Gain。

## 3. Checkpoint 与恢复计划
- **模型权重保存**：`Step0, Step10, Step20, Step50, Step100, Step150, Step200, Step300, Step400, Step500`
- **完整可恢复状态保存**（含 model weights, FP32 master weights, optimizer state, scheduler state, effective step, data cursor, RNG state, rollout seed progress）：`Step50, Step100, Step200, Step300, Step400, Step500`
- **临时同步快照清理**：每步 vLLM 临时权重同步快照仅作瞬时同步，及时清理避免占用磁盘。

## 4. 并行 Checkpoint 评价与科学边界
- **独立评价**：复用 Task29 vLLM 批量评价框架，在独立 GPU 上对保存的 Checkpoint 评价 `Learning Dev`、`Retained Set`、`No-op` 采样波动、Beyond-Chance Forgetting、Gross Gain/Loss、截断率与完成长度，**不暂停主训练等待评价**。
- **科学边界**：500 步为预先确定的开发阶段训练预算，不以必须出现遗忘为成功条件；若 500 步后仍未出现明确宏观遗忘，如实报告。
