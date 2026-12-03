=== 0. 目录核对（确保 G4a 与全部 7 组完整命中）===
outputs rollout_traces found: ['g2_dapo_outcome_only', 'g3_dapo_baseline', 'g3_dapo_baseline_clipped256_bak', 'g3b_dapo_zpd_nodyn', 'g4_dapo_highvar_dyn', 'g4b_dapo_zpd_bal', 'g5_dapo_gated_eff', 'v8_frozen_probe']
logs found: ['g2_dapo_outcome_only.log', 'g3_dapo_baseline.log', 'g3_dapo_baseline_clipped256_bak.log', 'g3b_dapo_zpd_nodyn.log', 'g4_dapo_highvar_dyn.log', 'g4b_dapo_zpd_bal.log', 'g5_dapo_gated_eff.log', 'v8_frozen_probe.log']
  G1  | trace=MISSING | log=MISSING | evals=['dev', 'iid_test', 'ood_test', 'rl_train']
  G2  | trace=g2_dapo_outcome_only | log=g2_dapo_outcome_only.log | evals=['dev', 'iid_test', 'ood_test', 'rl_train']
  G3  | trace=g3_dapo_baseline | log=g3_dapo_baseline.log | evals=['dev', 'iid_test', 'ood_test', 'rl_train']
  G3b | trace=g3b_dapo_zpd_nodyn | log=g3b_dapo_zpd_nodyn.log | evals=['dev', 'iid_test', 'ood_test', 'rl_train']
  G4a | trace=MISSING | log=MISSING | evals=[]
  G4b | trace=g4b_dapo_zpd_bal | log=g4b_dapo_zpd_bal.log | evals=['dev', 'iid_test', 'ood_test', 'rl_train']
  G5  | trace=g5_dapo_gated_eff | log=g5_dapo_gated_eff.log | evals=['dev', 'iid_test', 'ood_test', 'rl_train']

## 一、表 1 精确补齐：训练期有效 Rollout 生成 Token & 累计训练 Token
| 组别 | 有效非零方差组 | 毒梯度 | `infeasible` 占比 | 助手生成总 Token (Trace分词) | 单条均值生成 Token | Log `completions/mean_length`×960 | Log 累计 `num_tokens` | 耗时 (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G2** | 55/240 (22.9%) | 12 | 12/55 (21.8%) | 114,666 | 119.4 | N/A | N/A | N/A |
| **G3** | 39/240 (16.2%) | 6 | 13/39 (33.3%) | 114,074 | 118.8 | N/A | N/A | N/A |
| **G3b** | 82/240 (34.2%) | 10 | 52/82 (63.4%) | 102,082 | 106.3 | N/A | N/A | N/A |
| **G4a** | MISSING | - | - | - | - | N/A | N/A | N/A |
| **G4b** | 144/240 (60.0%) | 0 | 60/144 (41.7%) | 111,512 | 116.2 | N/A | N/A | N/A |
| **G5** | 157/240 (65.4%) | 0 | 60/157 (38.2%) | 109,467 | 114.0 | N/A | N/A | N/A |

## 二、7 组四切分主评测核验表（直接读取 summary.json 原始值）
summary.json top keys: ['model', 'sample_count', 'error_count', 'routing_cost_assumption', 'summary_by_agent', 'summary_by_task', 'details', 'errors']
summary_by_task item keys: ['avg_total_ms', 'completion_rate', 'count', 'strict_success_rate', 'tool_accuracy']

| 组别 | `rl_train` (pass³ / ssr / tool / ff) | `dev` (pass³ / ssr / tool / ff) | `iid_test` (pass³ / ssr / tool / ff) | `ood_test` (pass³ / ssr / tool / ff) |
| :--- | :---: | :---: | :---: | :---: |
| **G1** | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 |
| **G2** | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 |
| **G3** | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 |
| **G3b** | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 |
| **G4a** | N/A | N/A | N/A | N/A |
| **G4b** | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 |
| **G5** | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 / 0.000 |

## 三、公共严格成功子集纯净效率对比（总上下文 Token vs 纯助手生成 Token）
公共全对题数: **46** (rl_train=27, dev=4, iid_test=12, ood_test=3)
raw_data.csv columns: ['session_id', 'task_id', 'agent_type', 'trial', 'total_ms', 'llm_ms', 'tool_ms', 'router_ms', 'overhead_ms', 'iterations', 'tokens', 'router_mode', 'router_decisions', 'router_accepted', 'router_used', 'router_fallbacks', 'router_first_selected', 'router_first_accurate', 'router_first_applicable', 'router_mean_confidence', 'router_input_tokens', 'router_output_tokens', 'router_estimated_cost_usd', 'router_fallback_reasons', 'completed', 'termination', 'tool_accurate', 'arg_score', 'arg_applicable', 'false_finish', 'ref_score', 'ref_applicable', 'terminal_semantics_accurate', 'terminal_semantics_applicable', 'tools', 'expected', 'parse_fail', 'tool_fail', 'error']

| 组别 | 公共子集均值总上下文 Token (`tokens`) | 公共子集均值纯助手生成 Token (Trace分词) | 公共子集均值轮数 (`iterations`) | 相对 G1 纯助手 Token 变化 |
| :--- | :---: | :---: | :---: | :---: |
| **G1** | 6738.1 | **98.3** | 2.98 | +0.0 (+0.0%) |
| **G2** | 6735.0 | **94.9** | 2.98 | -3.4 (-3.4%) |
| **G3** | 6734.1 | **93.9** | 2.98 | -4.3 (-4.4%) |
| **G3b** | 6733.7 | **93.6** | 2.98 | -4.7 (-4.8%) |
| **G4b** | 6739.0 | **99.2** | 2.98 | +0.9 (+0.9%) |
| **G5** | 6735.9 | **96.1** | 2.98 | -2.2 (-2.2%) |

## 四、案例 1（完整版）：毒梯度负分反转实例（含工具链与 reward_breakdown）

### [G3] step=3 | group=15 | task=`analyze_cv5_ref1_desc` | mean=-0.6250 | std=0.2165
- **R0** | `reward=-0.7500` | `adv=-0.577` | `anomalies=['tool_error']`
  - calls: []
  - breakdown: {'total': -0.75, 'format': 1.0, 'tool': 0.5, 'argument': 0.5, 'process': 0.75, 'outcome': -1.0, 'weights': {'format': 1.0, 'tool': 3.0, 'argument': 2.0, 'process': 1.0, 'outcome': 3.0, 'result_quality': 0.0, 'efficiency': 0.0}, 'result_quality': 0.5, 'efficiency': 0.5}
- **R1** | `reward=-0.2500` | `adv=+1.732` | `anomalies=[]`
  - calls: []
  - breakdown: {'total': -0.25, 'format': 1.0, 'tool': 0.5, 'argument': 0.5, 'process': 1.0, 'outcome': 0.25, 'weights': {'format': 1.0, 'tool': 3.0, 'argument': 2.0, 'process': 1.0, 'outcome': 3.0, 'result_quality': 0.0, 'efficiency': 0.0}, 'result_quality': 1.0, 'efficiency': 1.0}
- **R2** | `reward=-0.7500` | `adv=-0.577` | `anomalies=['tool_error']`
  - calls: []
  - breakdown: {'total': -0.75, 'format': 1.0, 'tool': 0.5, 'argument': 0.5, 'process': 0.75, 'outcome': -1.0, 'weights': {'format': 1.0, 'tool': 3.0, 'argument': 2.0, 'process': 1.0, 'outcome': 3.0, 'result_quality': 0.0, 'efficiency': 0.0}, 'result_quality': 0.5, 'efficiency': 0.5}
- **R3** | `reward=-0.7500` | `adv=-0.577` | `anomalies=['tool_error']`
  - calls: []
  - breakdown: {'total': -0.75, 'format': 1.0, 'tool': 0.5, 'argument': 0.5, 'process': 0.75, 'outcome': -1.0, 'weights': {'format': 1.0, 'tool': 3.0, 'argument': 2.0, 'process': 1.0, 'outcome': 3.0, 'result_quality': 0.0, 'efficiency': 0.0}, 'result_quality': 0.5, 'efficiency': 0.5}

## 五、案例 2（全 7 组核验）：`ref_ctrl_null_cache`（iid_test）
- **G1**: ssr=1.00, tool_acc=1.00, tok=4416.0, iters=2.00 | sample=null
- **G2**: ssr=1.00, tool_acc=1.00, tok=4416.0, iters=2.00 | sample=null
- **G3**: ssr=1.00, tool_acc=1.00, tok=4416.0, iters=2.00 | sample=null
- **G3b**: ssr=0.00, tool_acc=0.00, tok=2078.0, iters=1.00 | sample=null
- **G4b**: ssr=0.00, tool_acc=0.00, tok=2086.0, iters=1.00 | sample=null
- **G5**: ssr=0.00, tool_acc=0.00, tok=2086.0, iters=1.00 | sample=null

## 六、案例 3（纯净版）：公共严格成功子集 G1 vs G5 纯助手生成 Token 降幅 Top-3
- **[rl_train] `read_ai5_default`**: G1 纯助手 `143.0` tok -> G5 `134.0` tok (**+9.0 tok, -6.3%**)
- **[rl_train] `chain_ai5_dl2_tr2`**: G1 纯助手 `173.0` tok -> G5 `164.0` tok (**+9.0 tok, -5.2%**)
- **[iid_test] `qa_cr5_abstract`**: G1 纯助手 `144.0` tok -> G5 `135.0` tok (**+9.0 tok, -6.2%**)
