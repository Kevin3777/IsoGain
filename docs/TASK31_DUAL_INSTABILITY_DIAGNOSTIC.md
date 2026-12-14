# Task31-R3.1 双训练失稳专项诊断

更新时间：2026-12-13（HPC3，Asia/Shanghai）。本报告仅整理现有训练、rollout、源码和评价任务证据；没有恢复训练、提交训练作业或修改正在运行的任务。

## 结论

**1090670 确实是 FAILED，但不是 Slurm 超时、GPU OOM 或 CUDA/NCCL 崩溃。** 它在优化器步边界完成 Step350、落盘完整恢复点后，满足本地“长度失控”保护条件，主动写入失稳标记并以 ExitCode 20 退出。1090669 也以相同机制在 Step135 退出。两者均已完成最后一个有效训练步并保存可恢复状态；退出码表示保护停止，不表示该步的训练状态未保存。

| 作业 | 设定 | 实际停止 | 原因 | 终端状态 |
|---|---:|---:|---|---|
| 1090669 / T31-H | LR=3e-6 | Step135 | 连续3步平均响应长度≥1843且截断率≥50%；Step133–135触发 | FAILED，ExitCode 20:0 |
| 1090670 / T31-N | LR=1e-6 | Step350 | 同一保护规则；Step348–350触发 | FAILED，ExitCode 20:0 |

Slurm记账的已运行时间分别为 03:04:51 和 07:10:32，均远低于48小时申请时限。没有证据显示Slurm杀作业。

## 触发前兆与终端表现

**H：** Step129 平均长度1417、148条截断；Step130 1583、231条；Step131 1714.5、285条；Step132 1824.6、331条；Step133 1976.7、450条；Step134 2041.1、504条；Step135 2043.75、509条。Step133–135连续触发。终端Step135为512条Reward全0、64个全错题组、0个混合组，梯度范数0；记录的模型更新范数仍非零（0.1247），与全零组内优势下AdamW动量/weight decay可能产生参数变化相容，不能单凭该字段判作错误更新。

**N：** Step346 平均1026、125条截断；Step347 1404.7、250条；Step348 1873.1、439条；Step349 2018.5、495条；Step350 2017.37、500条（97.66%），P95=2048。Step350 Reward为183/512=0.357421875，仍有43个混合奖励组、5个全对组、16个全错组；梯度范数0.08454，更新范数0.06607。故“输出大多截断”和“仍有正Reward”并不矛盾：被截断轨迹中仍可能在上限前产出可识别答案。

审阅包包含 H1–135、N1–350 训练曲线及 H100–135、N280–350 逐步交叉统计。每步从原始rollout重算的rollout数、截断数、mixed/all-correct/all-wrong题组数均与训练指标匹配；终端completion的长度按实际response token计，未发现把padding长度计入响应长度的证据。逐步字段及缺测状态以CSV原值为准。

## 停止规则来源

部署源码 src/train_task31_dr_grpo.py 将此规则明示为“local engineering stop rule; paper v1 supplies no numeric threshold”。条件是 max response length 2048 的0.9倍（整数阈值1843）、截断率≥0.5、连续3个已完成更新。先原子保存完整优化器边界恢复点和失稳标记，再发出 ALGORITHMIC_INSTABILITY_STOP 并 SystemExit(20)；不自动降LR或续跑。该规则是本地保护条件，不是从论文复制的阈值。Task31目录无法取得可用Git历史，故“首次引入”的精确commit/版本无法验证；本次可追溯的最早依据是已部署R3训练源码、run_config和两个run的失稳标记。

## 官方实现定向对照

官方依据为HPC vendored 的固定仓库快照 0a68ea9083ae70390538ebc62c5964568dff3709，源码随ZIP提供。

| 项目 | 对照结果 | 分类 |
|---|---|---|
| Prompt后缀 | 官方 math_dataset.py 与本地均在原题后附加 “Let's think step by step and output the final answer within \\boxed{}.”；Qwen base原始文本，无额外chat template/BOS差异 | 数学/内容一致 |
| Reward scorer | 固定官方 score.py 默认 policy=last、WINDOW=None；本地导入同一打包评分实现。N350的512条按实际vendored scorer CPU重评，512/512与存储Reward一致 | 语义一致；未发现计分假阴性 |
| 用户补充提及的 solution_str[-512:] | 该切片不是此固定官方源码的默认行为；仅作为反事实敏感性测试。若只看末512字符，正Reward且被截断的173条中14条会从1翻为0（8.09%）；占所有183条正Reward为7.65%。159/173仍为正 | 反事实敏感性，不是已部署评分错误 |
| Prompt长度/响应上限 | 官方 run_agn.sh 配置 max_prompt_length=1024，数据配置为不滤除超长prompt、tokenizer truncation=error；官方vLLM路径按 min(response_length, prompt_length + response_length - len(prompt_ids)) 计算可生成长度。本地允许至模型上限4096，response可到2048。实际长prompt题MATH-train-06636为1059 token：H消费2次、N消费6次；官方等价上限会使其最多生成2013 token。本地比该官方路径多35 token | 确认的窄范围采样行为差异；无法解释全部失控 |
| Old logprob | 官方VERL在actor路径重新计算old logprob；本地Trainer使用vLLM采样时保存的sampled logprob。观测 sampler–trainer logprob MAE：H全程median .005849 / p95 .009344 / max .015699；N median .006108 / p95 .011114 / max .015934。H100–135与N280–350局部p95分别 .005747、.006910 | 确认的数值/执行路径差异，可能影响ratio；尚无证据证明其造成长度失控 |
| Dr.GRPO loss、固定分母 | 官方advantage组内中心化、不除标准差；序列token求和后按response上限缩放，512×2048=1,048,576固定分母。本地固定分母及组内中心化一致；本地64个response微批累积形成一次512 response更新 | 数学目标一致；累积顺序有常规浮点差异可能 |
| 梯度裁剪/优化器 | Dr.GRPO实际路径的clip ratio为对称0.2；weight decay .01、AdamW betas .9/.999、eps1e-8、全局裁剪1、constant LR、零warmup均匹配。官方 clip_ratio_high=0.28 属于DAV视频分支，不用于DrGRPO；lr_warmup_steps=10 不在该固定DrGRPO启动配置中（官方为-1/ratio0） | 关键配置等价；用户提及的两项并非本DrGRPO路径的偏差 |
| EOS、mask与截断 | 本地以实际生成token IDs及EOS/长度上限记长度；terminal数据中token长度与mask一致，已完成EOS轨迹以EOS结束，截断标记对应达到长度上限。未发现padding误计或mask错位 | 现有证据下语义一致 |
| vLLM权重同步 | 日志有 RotaryEmbedding: Failed to load weights 警告，但随后记录reload处理完成；已有sync check及采样/Trainer logprob比较继续通过既定检查。未证明存在旧策略权重持续采样，也未做完整逐参数证明 | 未见失效证据；精确全权重一致性未验证 |

官方来源：[pinned score.py](https://raw.githubusercontent.com/zhijie-os/beyond-chance/0a68ea9083ae70390538ebc62c5964568dff3709/examples/agn/score.py)、[Dr.GRPO overrides](https://raw.githubusercontent.com/zhijie-os/beyond-chance/0a68ea9083ae70390538ebc62c5964568dff3709/examples/agn/grpo_v1_overrides.sh)、[launcher](https://raw.githubusercontent.com/zhijie-os/beyond-chance/0a68ea9083ae70390538ebc62c5964568dff3709/examples/agn/run_agn.sh)、[math prompt preprocessing](https://raw.githubusercontent.com/zhijie-os/beyond-chance/0a68ea9083ae70390538ebc62c5964568dff3709/examples/data_preprocess/math_dataset.py)。

## Checkpoints与恢复保护

当前完整恢复点清单（只在审阅包内放置小型完成标记和路径元数据，不含权重/优化器大张量）：

- H：Step100永久点，rolling Step130、Step135。未发现Step120完整模型checkpoint。
- N：Step100/200/300永久点，rolling Step340、Step350；Step350另有独立保护副本 runs/T31-N/preserved/step_000350_from_1090670，记录 resume_authorized:false，原始rolling_1保留。

因此N Step350可供后续审议恢复，但本轮未恢复或提交训练。

## 异步终端评价队列

HPC队列快照时间：2026-12-13 10:26（Asia/Shanghai）。

| Job | 评价点 | 状态 | 进度/备注 |
|---|---|---|---|
| 1100696 | BASE Step0 | COMPLETED | 16,000请求 |
| 1100697 | N Step100 | COMPLETED | 16,000请求 |
| 1100698 | N Step200 | COMPLETED | 16,000请求 |
| 1100699 | H Step100 | COMPLETED | 16,000请求 |
| 1109381 | N Step300 | COMPLETED | 16,000请求，Elapsed 15:40/30:00 |
| 1109382 | N Step340 | RUNNING | 00:01:04/30:00，Debug节点ACD1-63 |
| 1109383 | N Step350 terminal diagnostic | PENDING | QOSMaxCpuPerUserLimit |
| 1109384 | H Step135 terminal diagnostic | PENDING | QOSMaxCpuPerUserLimit |

未提交Step360–900的不存在checkpoint评价。1109381完成后，1109382已启动；其余两个作业仍排队。

## 受控恢复候选（仅准备，未提交）

如果后续审计认为需要继续诊断，可从受保护的N Step350完整恢复点独立恢复，保留LR=1e-6、原AdamW/RNG/Sampler、2048生成上限、Reward与数据流，最多20个step。建议把3步长度条件仅写为诊断告警，不触发这一轮的算法退出；仍保留OOM、NaN/Inf、损坏checkpoint等安全停止。该方案尚未运行，也不代表对根因的确认。

## 交付与边界

本ZIP包含实际部署源码、固定上游源码、CPU复算输出、H/N完整逐步曲线、终端原始rollout窗口、终端训练输入、日志、checkpoint完成标记、已发布评价结果和最新队列/记账快照。未包含模型权重、Trainer/Optimizer张量、完整checkpoint、封存数据或完整的评价completion文本。旧作业batch script已无法从Slurm获取的事实记录于 actual_slurm_scripts/availability.json，没有伪造。

本轮没有新训练提交、没有重新生成数据、没有修改停止规则或现有作业。

