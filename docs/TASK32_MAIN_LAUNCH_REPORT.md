# Task32-Main｜九条正式长程训练启动报告

## 1. 集群资源、配额与父 Checkpoint 核查
- **分区与资源**:
  - `acd_u`: `UP`, `MaxTime = 7-00:00:00`, `PreemptMode = OFF`, `PriorityTier = 100`, `gres/gpu = 280`
  - `acd_ue`: `UP`, `MaxTime = 7-00:00:00`, `PreemptMode = OFF`, `PriorityTier = 200`, `gres/gpu = 280`
- **磁盘空间与策略**: `/data` (`/LK02`) 总容量 `17P`，已用 `23T`（`1%`），inode 已用 `2%`，空间充足。采用默认策略：永久完整恢复点保留 `500,600,700,800,900` 与 5 个独立轻量评价权重。
- **父 Step400 完整 Checkpoint**:
  - `S0`: `aligned_fresh_v1/runs/T31-N-ALIGNED-FRESH-S0/checkpoints/step_000400` (`complete=true, step=400, cursor=25600, permanent=true`)
  - `S1`: `aligned_fresh_v1/runs/T31-N-ALIGNED-FRESH-S1/checkpoints/step_000400` (`complete=true, step=400, cursor=25600, permanent=true`)
  - `S2`: `aligned_fresh_v1/runs/T31-N-ALIGNED-FRESH-S2/checkpoints/step_000400` (`complete=true, step=400, cursor=25600, permanent=true`)

## 2. 生产源码与 CPU 生产检查
- **生产目录**: `/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task32_online_iso_gain/main_v1/`
- **核心 Runner**: `main_v1/train_task32_main.py`（从 `aligned_r6` 派生，Diff 保存于 `main_v1/reports/r6_to_main_v1.diff`），新增/确认：
  - 真实 `strict` 长度失控保护（连续 3 步触发，跨 Resume 保留窗口，触发后保存完整恢复点与终止轻量评价权重并安全停止）；
  - 唯一 `--run-id` 贯穿 `run_config.json`、`metrics.jsonl`、`eval_checkpoints` 及 `request_id`；
  - 详细诊断降频 `detailed_diagnostic_interval = 20`（保持 `intervention_interval = 1`）。
- **CPU 生产检查全部通过**:
  - `PY_COMPILE_OK`、`BASH_N_9_OK`、`MAIN_V1_CPU_PRODUCTION_CHECKS_PASSED`（长度保护 3 步触发/清零/跨 Resume 恢复 + 9 个 `run_id`/`out_dir`/`TMPDIR` 唯一性）、`MAIN_PREFLIGHT_OK`。

## 3. 九条正式作业提交台账（`1×H100, 8 CPU, 64G, 36:00:00`）

| 方法 | Seed | `run_id` | Job ID | 分区 | 步数 | 独立输出目录 |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| `iso_gain_m2` | `0` | `T32-MAIN-M2-S0-S400-S900` | `1129898` | `acd_ue` | `400→900` | `main_v1/runs/T32-MAIN-M2-S0-S400-S900` |
| `iso_gain_m2` | `1` | `T32-MAIN-M2-S1-S400-S900` | `1129899` | `acd_ue` | `400→900` | `main_v1/runs/T32-MAIN-M2-S1-S400-S900` |
| `iso_gain_m2` | `2` | `T32-MAIN-M2-S2-S400-S900` | `1129900` | `acd_ue` | `400→900` | `main_v1/runs/T32-MAIN-M2-S2-S400-S900` |
| `iso_gain_norm` | `0` | `T32-MAIN-NORM-S0-S400-S900` | `1129902` | `acd_ue` | `400→900` | `main_v1/runs/T32-MAIN-NORM-S0-S400-S900` |
| `iso_gain_norm` | `1` | `T32-MAIN-NORM-S1-S400-S900` | `1129904` | `acd_ue` | `400→900` | `main_v1/runs/T32-MAIN-NORM-S1-S400-S900` |
| `iso_gain_norm` | `2` | `T32-MAIN-NORM-S2-S400-S900` | `1129906` | `acd_ue` | `400→900` | `main_v1/runs/T32-MAIN-NORM-S2-S400-S900` |
| `standard` | `0` | `T32-MAIN-STANDARD-S0-S400-S900` | `1129907` | `acd_u` | `400→900` | `main_v1/runs/T32-MAIN-STANDARD-S0-S400-S900` |
| `standard` | `1` | `T32-MAIN-STANDARD-S1-S400-S900` | `1129908` | `acd_u` | `400→900` | `main_v1/runs/T32-MAIN-STANDARD-S1-S400-S900` |
| `standard` | `2` | `T32-MAIN-STANDARD-S2-S400-S900` | `1129909` | `acd_u` | `400→900` | `main_v1/runs/T32-MAIN-STANDARD-S2-S400-S900` |
