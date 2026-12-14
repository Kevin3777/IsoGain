# Task32-Main｜正式三 Seed 长程 Iso-Gain 冻结实验协议

## 1. 冻结科研矩阵
- **模型**: `Qwen3-0.6B-Base`
- **共同起点**: `Step 400`（`cursor = 25600`，分别来自 Fresh `S0`、`S1`、`S2` 的 `checkpoints/step_000400`）
- **共同终点**: `Step 900`（每条新增 500 次有效 Optimizer 更新；`Step 600` 作为预定中期观察点）
- **随机种子**: `seed ∈ {0, 1, 2}`
- **对照方法**:
  1. `standard`: 标准 `official_aligned` Dr.GRPO（不创建 FP32 FD 工作模型、不重分配权重）
  2. `iso_gain_norm`: `gain_constraint=halfspace`, `total_radius=0.5`, `alpha=0.5`, `intervention_interval=1`（使用 AdamW update-norm 方向 + 独立 FP32 FD 工作模型）
  3. `iso_gain_m2`: `gain_constraint=halfspace`, `total_radius=0.5`, `alpha=0.5`, `intervention_interval=1`, `K=16`, `M=1`, `anchor_buffer_capacity=80`（使用 FP64 归一化投影器 + 独立 FP32 FD 工作模型 + 同 Seed 历史 8/8 全对 Anchor）

## 2. 冻结训练目标与优化器配置
- `objective_mode = official_aligned`
- `old_logprob_mode = actor_recomputed`
- `clip_ratio_c = 3.0`, `clip_range = 0.2`
- `log_ratio_clamp = null`（与已验证 Fresh 底座完全一致；注：官方 `verl` 默认配置外本实现未开启额外 log-ratio clamp，且各方法保持完全一致）
- `lr = 1e-6` (`scheduler = constant`)
- `batch_size = 64`, `group_size = 8`, `micro_responses = 8`, `max_response_length = 2048`, `fixed_denominator = 1048576`
- `AdamW`: `betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=0.01`, `global_gradient_clip = 1.0`
- **长度失控保护**: `mean_response_length >= 0.9 * 2048 (1843.2)` 且 `truncation_fraction >= 0.5` 连续 `3` 步触发；跨 Resume 保留连续异常计数，触发后保存完整恢复点并发布终止轻量评价权重后正式停止。
- **详细诊断降频**: `detailed_diagnostic_interval = 20`（按绝对训练 Step 执行更新前后详细评价，保留首步 `401` 与终点 `900`；`intervention_interval = 1` 保持每步干预不变）。

## 3. Checkpoint 与异步评价协议
- **共同评价点**: `400, 500, 600, 700, 800, 900`（`Step 400` 复用对应 Fresh 已完成评价；新增 `3 × 3 × 5 = 45` 个评价状态）
- **永久完整恢复点**: `500, 600, 700, 800, 900`（`--checkpoint-save-every 10000`，仅上述里程碑及终止状态写入 `checkpoints/`，其余步写入 `recovery/rolling_{0,1}`）
- **评价规模**: 固定 500 题开发集 × 32 次独立采样 = `16,000` 请求 / Checkpoint（共 `720,000` 新增评价请求），不访问 `Target T`、Lockbox 或封存评价集。

## 4. 冻结统计定义
- **学习收益**: `accuracy_gain = Accuracy(t) - Accuracy(400)`（Pass@1 与 Pass@32）
- **严苛遗忘**: `F_observed = count(c_s >= 24 and c_s - c_t >= 9)`；对称获得 `L_observed_symmetric = count(c_t >= 24 and c_t - c_s >= 9)`；条件超几何机会期望 `E_chance` 与 `F_excess = F_observed - E_chance`（保留负值）。
- **连续保持指标**: 对 `Step 400` 达到 `24/32` 的共同已掌握题目集合，统计后续平均正确概率变化、平均正向退化幅度与单题变化分布。
- **相邻过程**: `400→500`, `500→600`, `600→700`, `700→800`, `800→900`。
