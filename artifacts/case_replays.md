=== 0. Schema 探测 ===
rollout_traces keys (g3_dapo_baseline): ['active_anomalies', 'anomalies', 'batch_index', 'generation_index', 'group_index', 'group_reward_mean', 'group_reward_std', 'raw_assistant_turns', 'raw_completion', 'reward', 'reward_breakdown', 'schema_version', 'task_id', 'training_step', 'trajectory']
train log step keys (g3_dapo_baseline.log): ['clip_ratio/high_max', 'clip_ratio/high_mean', 'clip_ratio/low_mean', 'clip_ratio/low_min', 'clip_ratio/region_mean', 'completions/clipped_ratio', 'completions/max_length', 'completions/max_terminated_length', 'completions/mean_length', 'completions/mean_terminated_length', 'completions/min_length', 'completions/min_terminated_length', 'entropy', 'epoch', 'frac_reward_zero_std', 'grad_norm', 'learning_rate', 'loss', 'num_tokens', 'reward', 'reward_by_task/constraint_download_only/mean', 'reward_by_task/constraint_download_only/std', 'reward_by_task/constraint_download_only/zero_std', 'reward_by_task/opt_force_tr/mean', 'reward_by_task/opt_force_tr/std', 'reward_by_task/opt_force_tr/zero_std', 'reward_by_task/ref_stress_state_across/mean', 'reward_by_task/ref_stress_state_across/std', 'reward_by_task/ref_stress_state_across/zero_std', 'reward_by_task/state_ref_ordinal_cn/mean', 'reward_by_task/state_ref_ordinal_cn/std', 'reward_by_task/state_ref_ordinal_cn/zero_std', 'reward_components/argument', 'reward_components/efficiency', 'reward_components/format', 'reward_components/outcome', 'reward_components/process', 'reward_components/result_quality', 'reward_components/tool', 'reward_std', 'reward_weights/argument', 'reward_weights/efficiency', 'reward_weights/format', 'reward_weights/outcome', 'reward_weights/process', 'reward_weights/result_quality', 'reward_weights/tool', 'rewards/grpo_reward_fn/mean', 'rewards/grpo_reward_fn/std', 'rollout/finished', 'rollout/parse_error_rate', 'rollout/tool_error_rate', 'rollout/turns', 'step_time']
eval dir files (eval_g1_sft_v381_iid_r3_s45): ['raw_data.csv', 'report.md', 'summary.json', 'traces.jsonl']

## 一、表 1 补齐：各组有效 Rollout 生成 Token 统计
| 组别 | Rollout 条数 | Trace 统计总 Token | 单条均值 Token | 统计来源 | Log 估算总生成 Token |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **G2** | 960 | N/A | N/A | `missing` | N/A |
| **G3** | 960 | N/A | N/A | `missing` | N/A |
| **G3b** | 960 | N/A | N/A | `missing` | N/A |
| **G4a** | 0 | N/A | N/A | `N/A` | N/A |
| **G4b** | 960 | N/A | N/A | `missing` | N/A |
| **G5** | 960 | N/A | N/A | `missing` | N/A |

## 二、案例 1：毒梯度“全失败但给错解正优势”实例（G4a / G3）

### [G3] group_index=15 | task_id=`analyze_cv5_ref1_desc` | mean=-0.6250 | std=0.2165
- **Rollout 0** | reward=`-0.7500` | **GRPO Advantage=`-0.577`**
    {"schema_version": 1, "training_step": 3, "batch_index": 3, "group_index": 15, "generation_index": 0, "task_id": "analyze_cv5_ref1_desc", "raw_completion": [{"role": "assistant", "content": "Thought: 需要调用 get_recently_submitted_cs_papers 来处理任务步骤 1\nAction: {\"name\": \"get_recently_submitted_cs_papers\", \"args\": {\"a
- **Rollout 1** | reward=`-0.2500` | **GRPO Advantage=`+1.732`**
    {"schema_version": 1, "training_step": 3, "batch_index": 3, "group_index": 15, "generation_index": 1, "task_id": "analyze_cv5_ref1_desc", "raw_completion": [{"role": "assistant", "content": "Thought: 结合任务要求和当前会话状态，下一步应调用 get_recently_submitted_cs_papers\nAction: {\"name\": \"get_recently_submitted_cs_papers\", \"args\"
- **Rollout 2** | reward=`-0.7500` | **GRPO Advantage=`-0.577`**
    {"schema_version": 1, "training_step": 3, "batch_index": 3, "group_index": 15, "generation_index": 2, "task_id": "analyze_cv5_ref1_desc", "raw_completion": [{"role": "assistant", "content": "Thought: 需要调用 get_recently_submitted_cs_papers 来处理任务步骤 1\nAction: {\"name\": \"get_recently_submitted_cs_papers\", \"args\": {\"a
- **Rollout 3** | reward=`-0.7500` | **GRPO Advantage=`-0.577`**
    {"schema_version": 1, "training_step": 3, "batch_index": 3, "group_index": 15, "generation_index": 3, "task_id": "analyze_cv5_ref1_desc", "raw_completion": [{"role": "assistant", "content": "Thought: 结合任务要求和当前会话状态，下一步应调用 get_recently_submitted_cs_papers\nAction: {\"name\": \"get_recently_submitted_cs_papers\", \"args\"

## 三、案例 2：无 KL 约束下 `infeasible` 拒绝溢出实例（`ref_ctrl_null_cache`）

### [G1] summary: ssr=1.0, tool_acc=1.0, avg_tokens=None, avg_iters=None
- trace (`traces.jsonl`):
    text=需要调用 get_paper_cache_status 来处理任务步骤 1 {"name": "get_paper_cache_status", "args": {"ref": null}} 所有步骤均已成功执行，任务已完成 FINISH

### [G3b] summary: ssr=0.0, tool_acc=0.0, avg_tokens=None, avg_iters=None
- trace (`traces.jsonl`):
    text=缺少会话状态来处理任务步骤 1 FINISH

### [G4b] summary: ssr=0.0, tool_acc=0.0, avg_tokens=None, avg_iters=None
- trace (`traces.jsonl`):
    text=缺少会话状态和前一步的操作记录，因此无法解析用户所指的论文 FINISH

### [G5] summary: ssr=0.0, tool_acc=0.0, avg_tokens=None, avg_iters=None
- trace (`traces.jsonl`):
    text=缺少会话状态和前一步的操作记录，因此无法解析用户所指的论文 FINISH

## 四、案例 3：公共严格成功子集纯净效率对比（G1 vs G5，按 Token 降幅 Top-3）

### [rl_train] `summary_ai5_tldr60` | G1=0.0 tok (None iters) -> G5=0.0 tok (None iters) | 净省 **+0.0 tokens**
- **G1** (`traces.jsonl`):
    text=结合任务要求和当前会话状态，下一步应调用 get_recently_submitted_cs_papers {"name": "get_recently_submitted_cs_papers", "args": {"aspect": "AI", "days": 7, "max_results": 5}} 结合任务要求和当前会话状态，下一步应调用 download_arxiv_pdf {"name": "download_arxiv_pdf", "args": {"ref": 1}} 结合任务要求和当前会话状态，下一步应调用 summarize_paper {"name": "summarize_paper", "args": {"ref": 1, "style": "tldr", "max_words": 6 ...[truncated]
- **G5** (`traces.jsonl`):
    text=结合任务要求和当前会话状态，下一步应调用 get_recently_submitted_cs_papers {"name": "get_recently_submitted_cs_papers", "args": {"aspect": "AI", "days": 7, "max_results": 5}} 结合任务要求和当前会话状态，下一步应调用 download_arxiv_pdf {"name": "download_arxiv_pdf", "args": {"ref": 1}} 结合任务要求和当前会话状态，下一步应调用 summarize_paper {"name": "summarize_paper", "args": {"ref": 1, "style": "tldr", "max_words": 6 ...[truncated]

### [rl_train] `state_ref_ordinal_cn` | G1=0.0 tok (None iters) -> G5=0.0 tok (None iters) | 净省 **+0.0 tokens**
- **G1** (`traces.jsonl`):
    text=结合任务要求和当前会话状态，下一步应调用 download_arxiv_pdf {"name": "download_arxiv_pdf", "args": {"ref": 3}} 所有步骤均已成功执行，任务已完成 FINISH
- **G5** (`traces.jsonl`):
    text=需要调用 download_arxiv_pdf 来处理任务步骤 1 {"name": "download_arxiv_pdf", "args": {"ref": 3}} 所有步骤均已成功执行，任务已完成 FINISH

### [rl_train] `state_cache_before_dl` | G1=0.0 tok (None iters) -> G5=0.0 tok (None iters) | 净省 **+0.0 tokens**
- **G1** (`traces.jsonl`):
    text=结合任务要求和当前会话状态，下一步应调用 get_paper_cache_status {"name": "get_paper_cache_status", "args": {"ref": 2}} 结合任务要求和当前会话状态，下一步应调用 download_arxiv_pdf {"name": "download_arxiv_pdf", "args": {"ref": 2}} 所有步骤均已成功执行，任务已完成 FINISH
- **G5** (`traces.jsonl`):
    text=结合任务要求和当前会话状态，下一步应调用 get_paper_cache_status {"name": "get_paper_cache_status", "args": {"ref": 2}} 结合任务要求和当前会话状态，下一步应调用 download_arxiv_pdf {"name": "download_arxiv_pdf", "args": {"ref": 2}} 所有步骤均已成功执行，任务已完成 FINISH
