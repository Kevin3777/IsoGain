# Task31-R5｜Aligned Fresh 三 Seed 并行训练启动报告

## 1. 在途基线作业核查（Job 1111579）
- **Job ID**: `1111579`（`t31-n-aligned`，`acd_u`，`1×H100`，节点 `ACD1-9`）
- **实时状态**: `RUNNING`（已运行 `00:31:39`）
- **最新训练进度**（来自 `aligned_r1/runs/T31-N-ALIGNED-S300-S380/metrics.jsonl`）：
  - `global_step = 321`（目标 `380`）
  - `mean_reward = 0.7793`（`399 / 512` 正确）
  - `mean_response_length = 569.16`，`p95_response_length = 1259`，`truncation_fraction = 0.0176`
  - `length_runaway_local_flag = false`（`strict` 模式正常）
  - `step_seconds = 78.44s`
- **结论**: `1111579` 健康运行，未触发长度失控或崩溃，满足并行启动 Fresh 训练的条件。

## 2. 官方 Scheduler / Warmup 核查
- 核查固定官方仓库（`upstream/beyond-chance`）：
  - `examples/agn/grpo_v1_overrides.sh` 与 `examples/agn/run_agn.sh` 未覆盖 `lr_warmup_steps`。
  - `verl/trainer/config/_generated_ppo_trainer.yaml` 默认配置为 `lr_warmup_steps_ratio: 0.0`、`lr_warmup_steps: -1`（即无 warmup，constant LR）。
- **结论**: `aligned_fresh_v1` 保持 constant `lr = 1e-6`，与官方配置及 `1111579` 一致。

## 3. Fresh 三 Seed 独立训练矩阵（已提交）
所有源码与脚本均隔离在 `/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR/artifacts/p1b1_v2/task31_forgetting_environment/aligned_fresh_v1/`，未修改原始 `src/`、`runs/T31-H`、`runs/T31-N` 及 `1111579` 使用的 `aligned_r1/src/`。

| Run ID | Job ID | 分区 | 资源 | 状态 | Seed | 模型 | 步数 | 独立输出目录 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `T31-N-ALIGNED-FRESH-S0` | `1112290` | `acd_u` | `1×H100, 36h` | `PD` | `0` | `Qwen3-0.6B-Base` | `0 → 900` | `aligned_fresh_v1/runs/T31-N-ALIGNED-FRESH-S0` |
| `T31-N-ALIGNED-FRESH-S1` | `1112291` | `acd_u` | `1×H100, 36h` | `PD` | `1` | `Qwen3-0.6B-Base` | `0 → 900` | `aligned_fresh_v1/runs/T31-N-ALIGNED-FRESH-S1` |
| `T31-N-ALIGNED-FRESH-S2` | `1112293` | `acd_u` | `1×H100, 36h` | `PD` | `2` | `Qwen3-0.6B-Base` | `0 → 900` | `aligned_fresh_v1/runs/T31-N-ALIGNED-FRESH-S2` |

- **冻结算法配置**: `objective_mode=official_aligned`, `old_logprob_mode=actor_recomputed`, `clip_ratio_c=3.0`, `length_protection_mode=strict`, `lr=1e-6`。
- **轻量评价点（25 个）**: `0,20,40,60,80,100,120,140,160,180,200,220,240,260,280,300,340,360,380,400,500,600,700,800,900`。
- **代码与脚本校验**: `patch_fresh_v1.py`（`PATCHED_OK`）、`py_compile`（`PY_COMPILE_OK`）、`bash -n`（`BASH_N_OK`）均已通过。
