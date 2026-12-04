# AgenticArXiv-RL：面向多轮工具调用智能体的 DAPO 强化学习消融与防 Reward Hacking 实践

![AgenticArXiv-RL 7-Group DAPO Ablation Overview](imgs/ablation_overview.png)

本项目在 **AgenticArXiv** 多轮工具调用（Multi-turn Tool-Use）环境下，系统探究并解决了将 **GRPO / DAPO** 迁移至高区分度监督微调（SFT）起点时面临的梯度枯竭、毒梯度与 Reward Hacking 问题，并完成了 **7 组严格受控消融实验（`G1`–`G5`，含 `G3b` 扩池解耦对照与 `G4a/G4b` 采样门控对照）** 的全链路验证与量化交付。

### 核心亮点

* **毒梯度清零（`40 → 0`）**：揭示多轮 Agent 场景下即便仅启用结果项奖励（`G2`）或采用朴素动态采样（`G4a`），全失败组仍会因分级失败惩罚产生非零方差并诱发“逆向惩罚”；引入正样本锚定门控（ $\max r \ge 0.8$ ）后，毒梯度彻底清零，`rl_train` 全面恢复至与 SFT 零退化（`pass³ 0.903 / tool_acc 0.968 / false_finish 0.032`）。
* **梯度利用率跃升（`16.2% → 65.4%`）**：通过同池对照（`G3 → G3b → G4b → G5`）彻底解耦“ZPD 扩池”“受控动态采样”与“成功门控效率奖励”三重变量，将非拒绝多轮工具有效更新组从 `26` 组提升至 `97` 组（**3.7×**）。
* **纯净提效且零 Reward Hacking**：在全部 7 组均达成 $3/3$ 严格通过的 **45 题公共子集**上彻底剥离早停假象，`G5` 在保持轮数不变（`3.00` 轮）且零新增 `false_finish` 的前提下，将纯助手生成 Token 压至全组最低（`97.3 tokens`，相对 `G4b` 净降 `3.1%`）。

---

## 一、背景与核心挑战

在多轮工具调用强化学习中，直接复用面向单轮数学推理设计的 GRPO / DAPO 会遭遇三重特有失效模式：

1. **高分起点下的梯度枯竭与采样耗尽**：SFT 基线在常规多轮任务上已具备高准确率，导致标准 GRPO 组内奖励方差频繁归零（ $\sigma = 0$ ），有效梯度更新率不足 20%；而在有限任务池上直接开启原生动态采样（Dynamic Sampling）极易因全对组饱和触发重采样耗尽。
2. **分级失败计分下的“毒梯度（Toxic Gradient）”暗礁**：单轮二值 `0/1` 奖励中全失败组必然满足 $\sigma = 0$；但在多轮 Agent 奖励体系下（包括仅保留分级结果项的 `G2` 与多粒度稠密奖励的 `G3/G4a`），全失败组（ $\max r < 0.8$ ）仍会因报错与否或扣分轻重产生 $\sigma > 0$。GRPO 组内相对优势归一化 $A_i = (r_i - \bar{r})/\sigma$ 会将“扣分较轻的错误轨迹”赋予强正优势，甚至惩罚正确工具探索而奖励避错型错误调用。
3. **拒绝类样本溢出与路径冗余的 Reward Hacking**：动态采样重采样阶段易被高方差的不可行拒绝任务（`infeasible`）垄断，在无 KL 锚点（ $\beta = 0$ ）下诱发对表面相似正常控制题的“拒绝溢出（Refusal Spillover）”；同时，若无成功门控地引入效率奖励，策略易通过“未完成即提前 `FINISH`”刷取高效率分。

---

## 二、核心机制改进

针对上述痛点，本项目在 `AgenticArxiv/rl/`（`train_grpo.py`、`dynamic_sampling.py`、`grpo_reward.py`、`reward.py`）中落地了两项核心机制改进，并配套完整单元测试（`AgenticArxiv/tests/test_gated_dynamic_sampling.py`、`test_gated_efficiency_reward.py`）：

### 1. 零泄漏 ZPD 池 + 正样本锚定与题族均衡动态采样
* **零泄漏 ZPD 扩展池构建**：通过 Frozen-SFT 探测筛选近端发展区（ZPD）高区分度样本（`data/splits/v8_zpd_rl_train.json`），并与留出测试集严格执行任务模板（`source_task_id` / `parent_task_id` / `derived_task_id`）与论文实体零重叠校验。
* **正样本锚定门控（`--dynamic_sampling_min_max_reward 0.8`）**：强制要求保留的采样组内至少存在一条高质量正确轨迹（ $\max r \ge 0.8$ ），从采样层彻底阻断全失败组产生的反向毒梯度。
* **题族单步均衡与中性补齐（`--dynamic_sampling_max_per_family 1` & `--dynamic_sampling_fallback_neutral`）**：限制单步更新中同一题族的配额上限，抑制 `infeasible` 拒绝类样本垄断梯度；当达到最大重采样预算仍未凑满有效组时，以零优势中性样本平滑补齐批次，杜绝训练中断。

### 2. 成功门控效率奖励（Success-Gated Efficiency Reward）
* **严格成功门控**：仅当轨迹严格完成任务目标时才激活效率奖励加成（`--efficiency_bonus_weight 0.15`），切断“未完成即提前 `FINISH`”的 Reward Hacking 路径。
* **高分饱和池二次激活**：纯准确率奖励下，全对多轮轨迹分数锁定在 `[1.0, 1.0, 1.0, 1.0]` 导致后期方差归零；成功门控效率奖励在全对组内部重新拉开 `[0.85, 1.0]` 梯度，二次激活多轮工具题族的训练信号。

---

## 三、受控实验协议与消融矩阵

所有 RL 实验均在单卡 **NVIDIA RTX 6000D（84GB）** 上采用完全一致的受控超参运行：
* **训练配置**：基座 `outputs/sft/final`（全参 bf16，`--no-qlora`，`adamw_torch`），`lr=5e-6`，`batch_size=16`（每步 4 组 $\times$ `num_generations=4`），`max_turns=6`，`max_completion_length=2048`，`temperature=1.0`，`--beta 0`，`max_steps=60`，`seed=42`。
* **四切分零泄漏评测**（每题 `repeat=3, seed=45`，同时报告严格全过率 `pass³` 与平均严格成功率 `ssr`）：`rl_train`（31 题）、`dev`（8 题）、`iid_test`（18 题）、`ood_test`（4 题）。

| 组别 | 训练任务池 | 奖励设计 | 动态采样与门控策略 | 实验定位 |
| :--- | :--- | :--- | :--- | :--- |
| **G1 (SFT)** | — | — | — | 监督微调基线起点 |
| **G2 (Outcome-Only)** | 31 题 (`v6`) | 仅结果项奖励（`outcome=1.0`，含分级失败惩罚） | 关闭动态采样 | 检验关闭过程权重能否消除毒梯度 |
| **G3 (Baseline DAPO)** | 31 题 (`v6`) | 多粒度稠密奖励 | 关闭动态采样 | 标准 DAPO 基线 |
| **G3b (ZPD + NoDyn)** | 37 题 ZPD (`v8`) | 多粒度稠密奖励 | 关闭动态采样 | **隔离“扩池”与“动态采样”的同池对照** |
| **G4a (Naive DynDAPO)** | 高方差候选池 (`v8_high_var`) | 多粒度稠密奖励 | 朴素动态采样（仅过滤 $\sigma=0$，无门控） | 暴露毒梯度与拒绝刷屏失效模式 |
| **G4b (ZPD+Bal DynDAPO)** | 37 题 ZPD (`v8`) | 多粒度稠密奖励 | **正样本锚定 ($\max r \ge 0.8$) + 题族均衡 + 中性补齐** | 验证改进一（门控动态采样）净收益 |
| **G5 (G4b + GatedEff)** | 37 题 ZPD (`v8`) | 稠密 + **成功门控效率奖励 (0.15)** | 同 G4b | 验证改进一 + 改进二协同效果 |

---

## 四、核心实验结果

### 4.1 训练期梯度质量与工程代价审计（`G2` – `G5`）

对全量 60 步（240 采样组 / 960 条 rollout 轨迹）的 `rollout_traces.jsonl` 进行逐组审计：

| 组别 | 有效非零方差组 | 零方差/中性补齐 | 毒梯度数 (`std>0, max<0.8`) | `infeasible` 有效占比 | 非拒绝多轮有效组 | 有效 Rollout 助手生成总 Token | 单条均值生成 Token |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G2** | 55 / 240 (22.9%) | 185 (77.1%) | 12 | 12 / 55 (21.8%) | 43 | 114,666 | 119.4 |
| **G3** | 39 / 240 (16.2%) | 201 (83.8%) | 6 | 13 / 39 (33.3%) | 26 | 114,074 | 118.8 |
| **G3b** | 82 / 240 (34.2%) | 158 (65.8%) | 10 | 52 / 82 (63.4%) | 30 | 102,082 | 106.3 |
| **G4a** | 240 / 240 (100.0%) | 0 (0.0%) | **40** | **154 / 240 (64.2%)** | 86 | 77,853 | 81.1 |
| **G4b** | 144 / 240 (60.0%) | 96 (40.0%) | **0** | 60 / 144 (41.7%) | 84 | 111,512 | 116.2 |
| **G5** | **157 / 240 (65.4%)** | **83 (34.6%)** | **0** | **60 / 157 (38.2%)** | **97** | 109,467 | 114.0 |

> **关于 G2 12 组毒梯度的实证核验**：审计 `g2_dapo_outcome_only.log` 与 `rollout_traces.jsonl` 证实，G2 确实已将全部过程项权重清零（仅保留 `outcome=1.0`），但因 `outcome` 子项本身采用分级计分（如 `0.25` vs `-1.0`）并叠加失败惩罚（总分对应 `-0.25` vs `-1.0`，组内 `std=0.3248`），全失败组依然产生了 12 组毒梯度。

### 4.2 四切分主评测总表（`pass³` / `ssr` / `tool_acc` / `false_finish` / `avg_tokens`）

| 组别 | `rl_train` (31 题) | `dev` (8 题) | `iid_test` (18 题) | `ood_test` (4 题) |
| :--- | :---: | :---: | :---: | :---: |
| **G1 (SFT)** | **0.903 / 0.903 / 0.968 / 0.032** / 7125 | **0.500 / 0.500 / 0.750 / 0.125** / 4601 | **0.722 / 0.722 / 0.889 / 0.111** / 6090 | **0.750 / 0.750 / 0.750 / 0.250** / 9236 |
| **G2 (Outcome-Only)** | 0.903 / 0.903 / 0.903 / 0.097 / 7139 | 0.500 / 0.500 / 0.750 / 0.250 / 5739 | 0.722 / 0.722 / 0.889 / 0.111 / 6108 | 0.750 / 0.750 / 0.750 / 0.250 / 9229 |
| **G3 (Baseline DAPO)** | 0.903 / 0.903 / 0.903 / 0.097 / 7138 | 0.500 / 0.500 / 0.750 / 0.250 / 4598 | 0.722 / 0.722 / 0.889 / 0.111 / 6107 | 0.750 / 0.750 / 0.750 / 0.250 / 9229 |
| **G3b (ZPD + NoDyn)** | 0.871 / 0.871 / 0.935 / 0.065 / 7131 | 0.500 / 0.500 / 0.625 / 0.375 / 4683 | 0.667 / 0.667 / 0.778 / 0.222 / 5837 | 0.750 / 0.750 / 0.750 / 0.250 / 9229 |
| **G4a (Naive DynDAPO)** | 0.871 / 0.871 / 0.903 / 0.097 / 7145 | 0.500 / 0.500 / 0.625 / 0.375 / 4710 | 0.667 / 0.667 / 0.778 / 0.222 / 5788 | 0.750 / 0.750 / 0.750 / 0.250 / 9238 |
| **G4b (ZPD+Bal DynDAPO)** | **0.903 / 0.903 / 0.968 / 0.032** / 7126 | 0.500 / 0.500 / 0.625 / 0.250 / 4320 | 0.667 / 0.667 / 0.778 / 0.222 / 5861 | 0.750 / 0.750 / 0.750 / 0.250 / 9238 |
| **G5 (G4b + GatedEff)** | **0.903 / 0.903 / 0.968 / 0.032** / 7122 | 0.500 / 0.500 / 0.625 / 0.250 / 4320 | 0.667 / 0.667 / 0.778 / 0.222 / 5846 | **0.750 / 0.750 / 0.750 / 0.250** / 9234 |

### 4.3 公共严格成功子集（45 题）纯净推理效率对比

为彻底剥离提前 `false_finish` 少吃工具返回文本（Observation）带来的“虚假省 Token”假象，提取全部 7 组均达成 $3/3$ 严格通过的 **45 道公共子集**（`rl_train=27, dev=4, iid_test=11, ood_test=3`）对比纯净生成效率：

| 组别 | 公共 45 题总上下文 Token | 公共 45 题纯助手生成 Token | 公共 45 题平均轮数 | 相对 G1 纯助手 Token 变化 |
| :--- | :---: | :---: | :---: | :---: |
| **G1 (SFT)** | 6789.6 | 99.5 | 3.00 | +0.0 (+0.0%) |
| **G4a (Naive DynDAPO)** | 6790.4 | 100.2 | 3.00 | +0.7 (+0.7%) |
| **G4b (ZPD+Bal DynDAPO)** | 6790.6 | 100.4 | 3.00 | +0.9 (+0.9%) |
| **G5 (G4b + GatedEff)** | **6787.4** | **97.3** | 3.00 | **-2.2 (-2.2%) / 相对 G4b -3.1 (-3.1%)** |

---

## 五、核心结论与真实案例回放

### 1. 仅关过程奖励（`G2`）无法根治毒梯度，正样本锚定（`G4b/G5`）实现彻底清零
* **G2 实证（`group=22`, `analyze_ro5_ref2_axes`）**：即便仅开启 `outcome=1.0`，轨迹 `R2` 选对了正确工具（`tool=1.0, argument=0.667`）但因环境报错拿到 `-1.0`，而 `R0/R1/R3` 选错工具（`tool=0.5`）未报错拿到 `-0.25` 并获得正优势，直接将 `rl_train` 的 `tool_acc` 从 `0.968` 拉低至 `0.903`、`false_finish` 推高至 `0.097`。
* **G4a 放大实证（`step=0, group=3`, `augp1_analyze_cv5_ref1_desc_q_axes`）**：朴素动态采样将毒梯度放大到 **40 组**——调用正确工具 `analyze_figure` 报错的 `R1` 获负优势 `adv = -1.000`，而误调 `summarize_paper` 避错的 `R2/R3` 反获强正优势 `adv = +1.000`，导致 `rl_train` `pass³` 跌至 `0.871`。
* **门控修复（`G4b / G5`）**：引入 $\max(r) \ge 0.8$ 正样本锚定后，毒梯度严格归 `0`，`rl_train` 全面恢复至 `0.903 / 0.968 / 0.032`。

### 2. 扩池与动态采样解耦（`G3` → `G3b` → `G4b`）及 `infeasible` 拒绝溢出边界
* **同池解耦**：仅切换 37 题 ZPD 池（`G3 → G3b`）即可将有效更新率从 `16.2%` 提至 `34.2%`；同池再开受控动态采样（`G3b → G4b`），有效更新率跃升至 `60.0%`，非拒绝多轮有效更新由 `30` 组增至 `84` 组。
* **拒绝溢出定位（`iid_test`, `ref_ctrl_null_cache`）**：`G1/G2/G3` 在该题均正确调用 `get_paper_cache_status(args={"ref": null})`（`ssr=1.00`，2 轮，`4416 tokens`）；而 37 题 ZPD 池中 `infeasible` 有效梯度占比达 `38.2%–63.4%`，叠加 `--beta 0`（无 KL 回拉 SFT），导致 `G3b/G4b/G5` 将 `ref=null` 误判为缺状态不可行任务并在第 1 轮秒拒（`ssr=0.00`，`2086 tokens`）。

### 3. 成功门控效率奖励（`G5`）实现“二次激活”与零 Reward Hacking 提效
* `G5` 在保持 `0` 毒梯度与四切分零新增退化的前提下，通过在全对组内部重新拉开 `[0.85, 1.0]` 方差，将有效非零方差更新率由 `60.0%` 推高至 **`65.4%`（157/240）**，新增的 13 组有效更新 **100% 落在多轮工具题族**（`84 → 97` 组），并将 `infeasible` 梯度占比压低至 `38.2%`。
* 在公共 45 题上，`G5` 保持 `3.00` 轮与严格成功不变，通过压缩冗余 Thought 表达（如 `read_ai5_default`、`chain_ai5_dl2_tr2`、`qa_cr5_abstract` 均净省 `9.0 tokens / 5.2%–6.3%`）将纯助手生成 Token 压至全组最低。

---

## 六、项目目录结构

> 模型大权重（`outputs/`）、原始训练大日志（`logs/`）与虚拟环境（`.venv/`）已通过 `.gitignore` 排除，不随仓库分发。

```text
AgenticArXiv-RL/
├── AgenticArxiv/
│   ├── agents/                        # 多轮智能体引擎与上下文管理
│   ├── benchmark/                     # 离线评测框架、指标计算与任务切分
│   ├── rl/                            # GRPO/DAPO 核心训练实现
│   │   ├── train_grpo.py              # 训练主循环与门控接入
│   │   ├── dynamic_sampling.py        # 正样本锚定、题族均衡与中性补齐采样器
│   │   ├── grpo_reward.py             # GRPO 规则奖励与成功门控效率奖励
│   │   ├── multiturn_env.py           # 离线多轮工具调用环境
│   │   └── rollout_audit.py           # Rollout 轨迹与异常审计落盘
│   ├── tools/                         # ArXiv 检索、下载、图表提取与分析工具集
│   ├── tests/                         # 单元测试（含动态采样门控与效率奖励测试）
│   ├── requirements.txt               # 核心依赖清单
│   └── requirements-extra.txt         # 扩展/训练依赖清单
├── data/
│   ├── mock_arxiv_snapshot.json       # 离线可复现 ArXiv 环境快照
│   └── splits/                        # v3_81 / v6_grpo_train_local / v8_zpd_rl_train 等切分
├── scripts/
│   ├── eval_model.sh                  # 四切分标准化评测脚本
│   ├── summarize_ablation.py          # 消融总表汇总脚本
│   ├── extract_final_patch.py         # 训练期梯度质量、Token 统计与案例回放脚本
│   └── regenerate_report.py           # 统一实验报告生成脚本
├── artifacts/
│   ├── eval_g*_r3_s45/                # G1–G5 四切分完整评测明细（summary.json / raw_data.csv / traces.jsonl）
│   ├── final_ablation_tables.md       # 完整消融对比数据表
│   ├── final_verified_report_data.md  # 核验后的训练 Token 与案例回放原始输出
│   └── unified_report/report.md       # 统一汇总报告
├── docs/                              # 奖励设计、步级信用分配与训练文档
└── README.md
```

---

## 七、环境安装与快速复现

### 1. 环境准备

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r AgenticArxiv/requirements.txt
pip install -r AgenticArxiv/requirements-extra.txt
```

### 2. 运行核心机制单元测试

```bash
pytest AgenticArxiv/tests/test_gated_dynamic_sampling.py \
       AgenticArxiv/tests/test_gated_efficiency_reward.py \
       AgenticArxiv/tests/test_dynamic_sampling.py \
       AgenticArxiv/tests/test_grpo_reward.py
```

### 3. 复现 `G5` 完整方案训练与四切分评测

训练前请确保 SFT 基座权重位于 `outputs/sft/final`（可先通过 `AgenticArxiv/rl/train_sft.py` 生成）：

```bash
# 1. 启动 G5（ZPD池 + 正样本锚定与题族均衡动态采样 + 成功门控效率奖励）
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

# 2. 运行四切分评测与全量消融审计汇总
bash scripts/eval_model.sh outputs/g5_dapo_gated_eff/final g5_dapo_gated_eff
python scripts/summarize_ablation.py
python scripts/extract_final_patch.py
```

<details>
<summary><b>展开查看对照组 G1 及 G2–G4b 复现参数差异与完整命令</b></summary>

所有 RL 对照组均复用 `G5` 的公共超参（`--model outputs/sft/final --snapshot data/mock_arxiv_snapshot.json --task_set expanded_parametric --no-qlora --optim adamw_torch --dapo --beta 0 --allow_zero_variance --lr 5e-6 --batch_size 16 --num_generations 4 --max_turns 6 --max_completion_length 2048 --temperature 1.0 --reward_curriculum_steps 0 --max_steps 60 --seed 42 --save_rollout_traces --rollout_trace_max_samples 0`），各组相对 `G5` 的差异如下：

| 组别 | 任务切分 (`--split`) | 奖励配置 | 动态采样与门控开关 | 输出目录 (`--output_dir`) |
| :--- | :--- | :--- | :--- | :--- |
| **G1 (SFT)** | —（直接评测基座） | — | — | `outputs/sft/final` |
| **G2** | `v6_grpo_train_local.json:rl_train` | `--reward_profile outcome_only`（仅 `outcome=1.0`） | 关闭 `--dynamic_sampling` | `outputs/g2_dapo_outcome_only` |
| **G3** | `v6_grpo_train_local.json:rl_train` | 默认多粒度稠密奖励 | 关闭 `--dynamic_sampling` | `outputs/g3_dapo_baseline` |
| **G3b** | `v8_zpd_rl_train.json:rl_train` | 默认多粒度稠密奖励 | 关闭 `--dynamic_sampling` | `outputs/g3b_dapo_zpd_nodyn` |
| **G4a** | `v8_high_var_rl_train.json:rl_train` | 默认多粒度稠密奖励 | 仅 `--dynamic_sampling`（无锚定/均衡/中性补齐） | `outputs/g4_dapo_highvar_dyn` |
| **G4b** | `v8_zpd_rl_train.json:rl_train` | 默认多粒度稠密奖励 | 同 `G5`（去掉 `--efficiency_bonus_weight 0.15`） | `outputs/g4b_dapo_zpd_bal` |

```bash
# 公共受控超参
COMMON_ARGS="\
  --model outputs/sft/final \
  --snapshot data/mock_arxiv_snapshot.json \
  --task_set expanded_parametric \
  --no-qlora --optim adamw_torch \
  --dapo --beta 0 --allow_zero_variance \
  --lr 5e-6 --batch_size 16 --num_generations 4 --max_turns 6 \
  --max_completion_length 2048 --temperature 1.0 \
  --reward_curriculum_steps 0 --max_steps 60 --seed 42 \
  --report_to tensorboard --save_rollout_traces --rollout_trace_max_samples 0"

# G1: 直接评测 SFT 基线
bash scripts/eval_model.sh outputs/sft/final g1_sft

# G2: 仅结果项奖励（关闭动态采样）
python -u -m AgenticArxiv.rl.train_grpo $COMMON_ARGS \
  --output_dir outputs/g2_dapo_outcome_only --run_name g2_dapo_outcome_only \
  --split data/splits/v6_grpo_train_local.json:rl_train \
  --reward_profile outcome_only

# G3: 标准多粒度 DAPO 基线（31 题原池，关闭动态采样）
python -u -m AgenticArxiv.rl.train_grpo $COMMON_ARGS \
  --output_dir outputs/g3_dapo_baseline --run_name g3_dapo_baseline \
  --split data/splits/v6_grpo_train_local.json:rl_train

# G3b: 扩池解耦对照（37 题 ZPD 池，关闭动态采样）
python -u -m AgenticArxiv.rl.train_grpo $COMMON_ARGS \
  --output_dir outputs/g3b_dapo_zpd_nodyn --run_name g3b_dapo_zpd_nodyn \
  --split data/splits/v8_zpd_rl_train.json:rl_train

# G4a: 朴素动态采样（高方差池，仅过滤 std=0，无正样本锚定与题族均衡）
python -u -m AgenticArxiv.rl.train_grpo $COMMON_ARGS \
  --output_dir outputs/g4_dapo_highvar_dyn --run_name g4_dapo_highvar_dyn \
  --split data/splits/v8_high_var_rl_train.json:rl_train \
  --dynamic_sampling --dynamic_sampling_std_threshold 0.0 --dynamic_sampling_max_resamples 16

# G4b: ZPD 池 + 正样本锚定与题族均衡动态采样（无效率奖励）
python -u -m AgenticArxiv.rl.train_grpo $COMMON_ARGS \
  --output_dir outputs/g4b_dapo_zpd_bal --run_name g4b_dapo_zpd_bal \
  --split data/splits/v8_zpd_rl_train.json:rl_train \
  --dynamic_sampling --dynamic_sampling_std_threshold 0.0 \
  --dynamic_sampling_min_max_reward 0.8 --dynamic_sampling_max_per_family 1 \
  --dynamic_sampling_max_resamples 16 --dynamic_sampling_fallback_neutral
```

</details>

---

## 八、局限性与后续工作

* **无 KL 约束下的拒绝溢出（`--beta 0`）**：当前沿用 DAPO 默认无参考 KL 惩罚，当 ZPD 池中 `infeasible` 样本占比较高时，对 `ref_ctrl_null_cache` 等边界控制题出现了定向误拒。下一步计划引入轻量 KL 锚点（如 `--beta 0.04`）或对拒绝类任务施加步级配额衰减。
* **SFT 起点轮数已贴近最优下界**：公共 45 题的平均交互轮数在 SFT 起点即达到 `3.00` 轮，且总上下文 Token 绝大部分由定长 System Prompt 与工具返回 Observation 构成，因此效率奖励仅能压缩助手生成段（`-3.1%`）。后续将在更长链路（6–10 轮）与高冗余探索任务上验证更大范围的步数精简收益。
* **评测集规模扩展**：当前 `dev`（8 题）与 `ood_test`（4 题）单题权重较高，后续将扩充跨领域 OOD 测试规模以降低单题波动方差。
