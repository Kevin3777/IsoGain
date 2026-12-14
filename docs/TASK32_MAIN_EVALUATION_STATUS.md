# Task32-Main-Eval｜异步评价状态报告

更新时间：`2026-12-14 14:34`

## 1. 九条正式训练进度与已发布 Checkpoint
- `T32-MAIN-NORM-S0-S400-S900` (`1129902`, `acd_ue`, `RUNNING`)：`current_step = 529`，已发布：`step_000500`
- `T32-MAIN-NORM-S1-S400-S900` (`1129904`, `acd_ue`, `RUNNING`)：`current_step = 527`，已发布：`step_000500`
- `T32-MAIN-NORM-S2-S400-S900` (`1129906`, `acd_ue`, `RUNNING`)：`current_step = 526`，已发布：`step_000500`
- `T32-MAIN-M2-S0-S400-S900` (`1129898`, `acd_ue`, `RUNNING`)：`current_step = 527`，已发布：`step_000500`
- `T32-MAIN-M2-S1-S400-S900` (`1129899`, `acd_ue`, `RUNNING`)：`current_step = 525`，已发布：`step_000500`
- `T32-MAIN-M2-S2-S400-S900` (`1129900`, `acd_ue`, `RUNNING`)：`current_step = 526`，已发布：`step_000500`
- `T32-MAIN-STANDARD-S0-S400-S900` (`1129907`, `acd_u`, `PD`)：`current_step = 400`，已发布：`[]`
- `T32-MAIN-STANDARD-S1-S400-S900` (`1129908`, `acd_u`, `PD`)：`current_step = 400`，已发布：`[]`
- `T32-MAIN-STANDARD-S2-S400-S900` (`1129909`, `acd_u`, `PD`)：`current_step = 400`，已发布：`[]`

## 2. 评价协议与隔离路径
- **冻结协议**: `main_v1/evaluations/manifests/task32_main_evaluation_protocol.json`（45 个新增评估臂，500 题 × 32 采样 = 16,000 请求/臂，总计 720,000 请求；`seed_base` 为 `700M–900M` 步长 `25M`，与 Fresh 及互相间绝对不重叠）。
- **Step 400 基线**: 复用已完成 Fresh `S0/S1/S2_step400` 评价，不重跑。
- **已完成 / 部分完成评价**: 当前 `COMPLETED_SCORED = 0 / 45`，`PARTIAL_READY = 0`，`ACTIVE = 5`，`NEW_READY = 1`（`T32-MAIN-M2-S2-S400-S900_step500`，待下一可用槽位补交），`NOT_PUBLISHED = 39`。

## 3. 新提交 Debug 评价作业（`debug`, `1×H100`, `00:30:00`, `SLOT_LIMIT=5`）

| Job ID | Job Name | 方法 | Seed | Step | 待生成请求数 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `1132482` | `t32e-norm-s0-500` | `iso_gain_norm` | `0` | `500` | `16000` |
| `1132483` | `t32e-norm-s1-500` | `iso_gain_norm` | `1` | `500` | `16000` |
| `1132484` | `t32e-norm-s2-500` | `iso_gain_norm` | `2` | `500` | `16000` |
| `1132486` | `t32e-m2-s0-500` | `iso_gain_m2` | `0` | `500` | `16000` |
| `1132487` | `t32e-m2-s1-500` | `iso_gain_m2` | `1` | `500` | `16000` |

## 4. Windows 本地低频滚动补交器
- **脚本**: `D:\AAA_Workspaec\task32_main_eval_staging\watch_task32_main_eval.py`
- **进程 PID**: `30280`（单实例 PID 锁保护，每 `1320s` / 22 分钟执行一次幂等补交与统计更新；集齐 9 条 `Step 500` 后自动打包 `TASK32_MAIN_INTERIM_S500_REVIEW.zip`，集齐 `Step 600` 后自动打包 `TASK32_MAIN_INTERIM_S600_REVIEW.zip`）
- **日志路径**: `D:\AAA_Workspaec\task32_main_eval_staging\watch_task32_main_eval.log`
- **PID 文件**: `D:\AAA_Workspaec\task32_main_eval_staging\watch_task32_main_eval.pid`
- **停止方式**: PowerShell 执行 `Stop-Process -Id 30280`
