# AgenticArXiv-RL：多轮工具调用中的动态采样与成功门控效率奖励

本项目以监督微调（SFT）模型为起点，在 AgenticArXiv 多轮工具调用环境中比较 7 组配置，考察训练任务池、动态采样和效率奖励如何影响组内奖励差异、任务成功率和生成长度。

**主要结果**　在同一 37 题训练池和采样策略下，加入成功门控效率奖励（G4b → G5）后，240 个训练组中的非零方差组从 144 个增至 157 个，四个评测切分的严格成功率均持平。在所有配置都能稳定完成的 45 道题上，平均助手生成量从 100.4 降至 97.3 Token（−3.1%），平均轮数均为 3.00。与 SFT 基线相比，G5 在 IID 测试集上连续三次严格通过的题数从 13/18 降至 12/18。

## 一、训练问题与方法

实现入口为 `AgenticArxiv/rl/train_grpo.py`。每个训练组包含同一道题的 4 条轨迹。GRPO 根据组内奖励差异计算相对优势。当 4 条轨迹同分时，该组无法通过奖励差异提供学习信号。采用稠密奖励后，即使各条轨迹的得分都很低，扣分较少的错误轨迹也可能获得正优势。

### 任务池与动态采样

- **近端发展区（ZPD）任务池。** 使用冻结的 SFT 模型探测候选题，筛选能区分轨迹表现的任务。项目按任务模板标识（`source_task_id`、`parent_task_id`、`derived_task_id`）和论文实体检查训练池与留出测试集的重叠。
- **正样本锚定。** `--dynamic_sampling_min_max_reward 0.8` 要求选入的有效组至少有一条轨迹的奖励达到 0.8。这个判据衡量奖励是否过线，任务是否严格成功由评测指标单独记录。
- **题族均衡与补齐。** `--dynamic_sampling_max_per_family 1` 将单步选入的同题族有效组限制为 1 个。重采样达到预算后，`--dynamic_sampling_fallback_neutral` 用零优势组补齐批次。

### 成功门控效率奖励

仅在轨迹严格完成目标后计入效率奖励（`--efficiency_bonus_weight 0.15`）。这样，同组中全部成功的轨迹仍可因执行效率不同获得不同奖励。提前调用 `FINISH` 且未完成任务的轨迹无法获得这项加分。

## 二、实验设置

- **训练。** 单卡 NVIDIA RTX 6000D（84 GB），从 `outputs/sft/final` 开始，以 bf16 全参数训练，优化器为 `adamw_torch`。学习率 `5e-6`，每步 4 组、每组 4 条轨迹，`batch_size=16`，`max_turns=6`，`max_completion_length=2048`，`temperature=1.0`，`beta=0`。各 RL 配置训练 60 步，训练种子为 42。
- **评测。** 每题运行 3 次，评测种子为 45。四个切分分别为 `rl_train`（31 题）、`dev`（8 题）、`iid_test`（18 题）和 `ood_test`（4 题）。

| 组别 | 训练任务池 | 奖励设计 | 动态采样与门控策略 | 实验定位 |
| :--- | :--- | :--- | :--- | :--- |
| **G1 (SFT)** | — | — | — | 监督微调基线起点 |
| **G2 (Outcome-Only)** | 31 题 (`v6`) | 稀疏结果奖励（轨迹中的 `reward` 有 8 个取值） | 关闭动态采样 | 衡量结果奖励下的非零方差组占比 |
| **G3 (Baseline DAPO)** | 31 题 (`v6`) | 多粒度稠密奖励 | 关闭动态采样 | 不启用动态采样的稠密奖励基线 |
| **G3b (ZPD + NoDyn)** | 37 题 ZPD (`v8`) | 多粒度稠密奖励 | 关闭动态采样 | 与 G3 对比任务池，与 G4b 对比采样策略 |
| **G4a (Naive DynDAPO)** | 高方差候选池 | 多粒度稠密奖励 | 朴素动态采样（仅过滤 $\sigma=0$，无门控） | 观察朴素采样保留的组及其题族分布 |
| **G4b (ZPD+Bal DynDAPO)** | 37 题 ZPD (`v8`) | 多粒度稠密奖励 | **正样本锚定 ($\max r \ge 0.8$) + 题族均衡 + 中性补齐** | 与 G3b 同池，评估组合采样策略 |
| **G5 (G4b + GatedEff)** | 37 题 ZPD (`v8`) | 稠密 + **成功门控效率奖励 (0.15)** | 同 G4b | 与 G4b 同池，评估增加效率奖励后的变化 |

## 三、实验结果

### 3.1 训练批次的组内奖励与生成量

每个 RL 配置共 60 步，训练批次合计 240 组、960 条轨迹。下表按 `rollout_traces.jsonl` 的原始汇总展示。非零方差组占比以 240 为分母，`infeasible` 占比以非零方差组数为分母。Token 均值以 960 条轨迹为分母，评估动态采样的总开销还需计入重采样时丢弃的候选轨迹。

| 组别 | 有效非零方差组 | 零方差/中性补齐 | 低分非零方差组数¹ | `infeasible` 有效占比 | 非拒绝多轮有效组 | 批次内助手生成 Token 总数 | 每条轨迹平均生成 Token |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G2** | 55 / 240 (22.9%) | 185 (77.1%) | 12 | 12 / 55 (21.8%) | 43 | 114,666 | 119.4 |
| **G3** | 39 / 240 (16.2%) | 201 (83.8%) | 6 | 13 / 39 (33.3%) | 26 | 114,074 | 118.8 |
| **G3b** | 82 / 240 (34.2%) | 158 (65.8%) | 10 | 52 / 82 (63.4%) | 30 | 102,082 | 106.3 |
| **G4a** | 240 / 240 (100.0%) | 0 (0.0%) | **40** | **154 / 240 (64.2%)** | 86 | 77,853 | 81.1 |
| **G4b** | 144 / 240 (60.0%) | 96 (40.0%) | **0** | 60 / 144 (41.7%) | 84 | 111,512 | 116.2 |
| **G5** | **157 / 240 (65.4%)** | **83 (34.6%)** | **0** | **60 / 157 (38.2%)** | **97** | 109,467 | 114.0 |

¹ `scripts/extract_final_patch.py` 以每组首条记录的 `group_reward_std > 1e-6` 判定非零方差，以组内顶层 `reward` 的最大值 `< 0.8` 判定低分。对 G2 的 960 条轨迹按 `(training_step, group_index)` 分成 240 组（每组 4 条），用原始 `reward` 重算组内标准差，逐组判定与日志一致。55 组有非零方差，其中 12 组的最高奖励低于 0.8。例如，第 3 步、第 15 组的奖励为 `[-1.0, -0.25, -1.0, -1.0]`，最高分为 −0.25，组内标准差约为 0.325。

### 3.2 四个切分的主评测

各单元格依次列出 `pass³`（三次均严格成功的题目比例）、`ssr`（三次运行的平均严格成功率）、`tool_acc`（工具准确率）、`false_finish`（错误结束率）和 `avg_tokens`（平均 Token 数）。

| 组别 | `rl_train` (31 题) | `dev` (8 题) | `iid_test` (18 题) | `ood_test` (4 题) |
| :--- | :---: | :---: | :---: | :---: |
| G1 (SFT) | 0.903 / 0.903 / 0.968 / 0.032 / 7125 | 0.500 / 0.500 / 0.750 / 0.125 / 4601 | 0.722 / 0.722 / 0.889 / 0.111 / 6090 | 0.750 / 0.750 / 0.750 / 0.250 / 9236 |
| G2 (Outcome-Only) | 0.903 / 0.903 / 0.903 / 0.097 / 7139 | 0.500 / 0.500 / 0.750 / 0.250 / 5739 | 0.722 / 0.722 / 0.889 / 0.111 / 6108 | 0.750 / 0.750 / 0.750 / 0.250 / 9229 |
| G3 (Baseline DAPO) | 0.903 / 0.903 / 0.903 / 0.097 / 7138 | 0.500 / 0.500 / 0.750 / 0.250 / 4598 | 0.722 / 0.722 / 0.889 / 0.111 / 6107 | 0.750 / 0.750 / 0.750 / 0.250 / 9229 |
| G3b (ZPD + NoDyn) | 0.871 / 0.871 / 0.935 / 0.065 / 7131 | 0.500 / 0.500 / 0.625 / 0.375 / 4683 | 0.667 / 0.667 / 0.778 / 0.222 / 5837 | 0.750 / 0.750 / 0.750 / 0.250 / 9229 |
| G4a (Naive DynDAPO) | 0.871 / 0.871 / 0.903 / 0.097 / 7145 | 0.500 / 0.500 / 0.625 / 0.375 / 4710 | 0.667 / 0.667 / 0.778 / 0.222 / 5788 | 0.750 / 0.750 / 0.750 / 0.250 / 9238 |
| G4b (ZPD+Bal DynDAPO) | 0.903 / 0.903 / 0.968 / 0.032 / 7126 | 0.500 / 0.500 / 0.625 / 0.250 / 4320 | 0.667 / 0.667 / 0.778 / 0.222 / 5861 | 0.750 / 0.750 / 0.750 / 0.250 / 9238 |
| G5 (G4b + GatedEff) | 0.903 / 0.903 / 0.968 / 0.032 / 7122 | 0.500 / 0.500 / 0.625 / 0.250 / 4320 | 0.667 / 0.667 / 0.778 / 0.222 / 5846 | 0.750 / 0.750 / 0.750 / 0.250 / 9234 |

### 3.3 共同成功题上的生成效率

为排除错误提前结束导致轨迹缩短的影响，取全部 7 组均达到 3/3 严格通过的 45 题，其中 `rl_train` 27 题、`dev` 4 题、`iid_test` 11 题、`ood_test` 3 题。下表列出有明细的 4 组。结论适用于这个共同成功子集。

| 组别 | 平均上下文 Token | 平均助手生成 Token | 平均轮数 | 相对 G1 纯助手 Token 变化 |
| :--- | :---: | :---: | :---: | :---: |
| **G1 (SFT)** | 6789.6 | 99.5 | 3.00 | +0.0 (+0.0%) |
| **G4a (Naive DynDAPO)** | 6790.4 | 100.2 | 3.00 | +0.7 (+0.7%) |
| **G4b (ZPD+Bal DynDAPO)** | 6790.6 | 100.4 | 3.00 | +0.9 (+0.9%) |
| **G5 (G4b + GatedEff)** | **6787.4** | **97.3** | 3.00 | -2.2 (-2.2%) |

## 四、如何解读对照实验

**任务池与采样策略。** G3 → G3b 在关闭动态采样的条件下从 31 题切换到 37 题 ZPD 池，非零方差组从 39 增至 82。两池的规模和题目构成都有变化。G3b → G4b 固定 37 题池，启用正样本锚定、题族均衡和中性补齐，非零方差组从 82 增至 144，其中非拒绝多轮有效组从 30 增至 84。

**低分组与错误轨迹。** G4a 的 40 个低分非零方差组中，任务 `augp1_analyze_cv5_ref1_desc_q_axes`（`step=0, group=3`）展示了相对优势的局限。调用正确工具 `analyze_figure` 后遇到 `tool_error` 的轨迹得分 −0.75，优势为 −1.000。误用 `summarize_paper` 的轨迹得分 −0.25，优势为 +1.000。G4b 和 G5 的低分非零方差组数均为 0，符合门控规则。G4a 与 G4b 的采样设置同时有多处变化，且候选池是否相同待确认，因此无法估计其中单项门控对成功率的独立贡献。

**成功率与效率。** G4b → G5 的非拒绝多轮有效组从 84 增至 97，`infeasible` 有效组均为 60 个。两组在各切分的 `pass³`、`ssr`、`tool_acc` 和 `false_finish` 均持平。共同成功题上的平均生成量下降了 3.1 Token。实验仅报告一个训练种子，尚不足以判断这一差异在不同种子下的稳定性。

**留出集上的拒绝行为。** 原始审计在 IID 任务 `ref_ctrl_null_cache` 上记录了拒绝现象。ZPD 配置中 `infeasible` 占有效组的 38.2%–63.4%，可据此提出拒绝类样本影响相似任务的假设。所有 RL 组均使用 `beta=0`，引入轻量 KL 约束（例如 `beta=0.04`）的效果仍需单独对照。

## 五、目录结构与复现

```text
AgenticArXiv-RL/
├── AgenticArxiv/rl/               # GRPO/DAPO 训练主循环、动态采样门控与多粒度奖励实现
├── scripts/
│   ├── eval_model.sh              # 四切分（rl_train / dev / iid_test / ood_test）标准化评测脚本
│   ├── summarize_ablation.py      # 消融总表自动汇总脚本
│   └── extract_final_patch.py     # 训练期梯度质量、Token 统计与案例回放提取脚本
├── artifacts/
│   ├── final_ablation_tables.md   # 完整消融对比数据表
│   └── final_verified_report_data.md # 核验后的训练 Token 与案例回放原始输出
└── README.md
```

### 训练 G5

从仓库根目录在 Bash 中运行。命令依赖已准备好的 SFT 检查点 `outputs/sft/final`、快照 `data/mock_arxiv_snapshot.json` 和切分文件 `data/splits/v8_zpd_rl_train.json`。

```bash
TENSORBOARD_LOGGING_DIR=outputs/g5_dapo_gated_eff/logs \
python -u -m AgenticArxiv.rl.train_grpo \
  --model outputs/sft/final \
  --output_dir outputs/g5_dapo_gated_eff \
  --snapshot data/mock_arxiv_snapshot.json \
  --task_set expanded_parametric \
  --split data/splits/v8_zpd_rl_train.json:rl_train \
  --no-qlora --optim adamw_torch \
  --dapo --beta 0 --dynamic_sampling --allow_zero_variance \
  --dynamic_sampling_std_threshold 0.0 \
  --dynamic_sampling_min_max_reward 0.8 \
  --dynamic_sampling_max_per_family 1 \
  --dynamic_sampling_max_resamples 16 \
  --dynamic_sampling_fallback_neutral \
  --efficiency_bonus_weight 0.15 \
  --lr 5e-6 --batch_size 16 --num_generations 4 --max_turns 6 \
  --max_completion_length 2048 \
  --temperature 1.0 --reward_curriculum_steps 0 --max_steps 60 --seed 42 \
  --report_to tensorboard --run_name g5_dapo_gated_eff \
  --save_rollout_traces --rollout_trace_max_samples 0
```

### 评测与汇总

```bash
bash scripts/eval_model.sh outputs/g5_dapo_gated_eff/final g5_dapo_gated_eff
python scripts/summarize_ablation.py
python scripts/extract_final_patch.py
```
