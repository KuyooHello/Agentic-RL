=== 0. 自动匹配到的实验产物路径核对 ===
  G1  | eval_splits=['dev', 'iid_test', 'ood_test', 'rl_train'] | trace=- | log=-
  G2  | eval_splits=['dev', 'iid_test', 'ood_test', 'rl_train'] | trace=g2_dapo_outcome_only | log=g2_dapo_outcome_only.log
  G3  | eval_splits=['dev', 'iid_test', 'ood_test', 'rl_train'] | trace=g3_dapo_baseline | log=g3_dapo_baseline.log
  G3b | eval_splits=['dev', 'iid_test', 'ood_test', 'rl_train'] | trace=g3b_dapo_zpd_nodyn | log=g3b_dapo_zpd_nodyn.log
  G4a | eval_splits=[] | trace=- | log=-
  G4b | eval_splits=['dev', 'iid_test', 'ood_test', 'rl_train'] | trace=g4b_dapo_zpd_bal | log=g4b_dapo_zpd_bal.log
  G5  | eval_splits=['dev', 'iid_test', 'ood_test', 'rl_train'] | trace=g5_dapo_gated_eff | log=g5_dapo_gated_eff.log

## 表 1：RL 训练工程代价与梯度质量对比（G2 – G5）
| 组别 | 有效非零方差组 | 零方差/中性补齐 | 毒梯度数 (`std>0, max<0.8`) | `infeasible` 有效占比 | 非拒绝多轮有效组 | 有效 Rollout 总 Token | GPU 耗时 (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G2** | 55/240 (22.9%) | 185 (77.1%) | 12 | 12/55 (21.8%) | 43 | ~117,627 (log) | 37.2 |
| **G3** | 39/240 (16.2%) | 201 (83.8%) | 6 | 13/39 (33.3%) | 26 | ~117,030 (log) | 30.8 |
| **G3b** | 82/240 (34.2%) | 158 (65.8%) | 10 | 52/82 (63.4%) | 30 | ~104,725 (log) | 36.3 |
| G4a | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| **G4b** | 144/240 (60.0%) | 96 (40.0%) | 0 | 60/144 (41.7%) | 84 | ~114,370 (log) | 165.6 |
| **G5** | 157/240 (65.4%) | 83 (34.6%) | 0 | 60/157 (38.2%) | 97 | ~112,291 (log) | 172.6 |

### 各组有效更新题族分布（`active_nonzero`）
- **G2**: {'infeasible': 12, 'analyze': 12, 'chain': 8, 'read': 7, 'figure': 5, 'search': 5, 'multi': 3, 'constraint': 3}
- **G3**: {'infeasible': 13, 'chain': 9, 'analyze': 6, 'read': 4, 'search': 3, 'figure': 1, 'opt': 1, 'constraint': 1, 'summary': 1}
- **G3b**: {'infeasible': 52, 'chain': 10, 'analyze': 5, 'figure': 4, 'read': 3, 'search': 2, 'state': 2, 'summary': 2, 'multi': 1, 'ref': 1}
- **G4b**: {'infeasible': 60, 'chain': 25, 'read': 22, 'figure': 12, 'analyze': 9, 'search': 7, 'state': 4, 'ref': 2, 'summary': 2, 'multi': 1}
- **G5**: {'infeasible': 60, 'chain': 26, 'figure': 15, 'read': 15, 'analyze': 12, 'search': 10, 'state': 6, 'summary': 6, 'multi': 4, 'ref': 3}

## 表 2：公共严格成功子集纯净效率对比（所有 6 组均 3/3 通过的公共题：G1, G2, G3, G3b, G4b, G5）
> 公共全对题数：总计 **46** 题（rl_train=27, dev=4, iid_test=12, ood_test=3）。以下仅统计这些题的 `avg_tokens / avg_iters`，彻底剥离提前 `false_finish` 造成的虚假省 Token。

| 组别 | rl_train (n=27) tok / iter | dev (n=4) tok / iter | iid_test (n=12) tok / iter | ood_test (n=3) tok / iter | 全部公共题均值 (n=46) tok / iter |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **G1** | N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A | **N/A / N/A** |
| **G2** | N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A | **N/A / N/A** |
| **G3** | N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A | **N/A / N/A** |
| **G3b** | N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A | **N/A / N/A** |
| **G4b** | N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A | **N/A / N/A** |
| **G5** | N/A / N/A | N/A / N/A | N/A / N/A | N/A / N/A | **N/A / N/A** |

## 表 3：各组相对 G1 (SFT) 的逐题变化（重点核对 G2 / G3b）

### G1 (SFT) vs G2
- `[rl_train]` changed=3
  - `analyze_cv5_ref1_desc` | ssr: 0.00->0.00 | tool_acc: 1.00->0.00
  - `analyze_ro5_ref2_axes` | ssr: 1.00->0.00 | tool_acc: 1.00->0.00
  - `infeasible_unknown_id` | ssr: 0.00->1.00 | tool_acc: 1.00->1.00
- `[dev]` changed=0
- `[iid_test]` changed=0
- `[ood_test]` changed=0

### G1 (SFT) vs G3
- `[rl_train]` changed=3
  - `analyze_cv5_ref1_desc` | ssr: 0.00->0.00 | tool_acc: 1.00->0.00
  - `analyze_ro5_ref2_axes` | ssr: 1.00->0.00 | tool_acc: 1.00->0.00
  - `infeasible_unknown_id` | ssr: 0.00->1.00 | tool_acc: 1.00->1.00
- `[dev]` changed=0
- `[iid_test]` changed=0
- `[ood_test]` changed=0

### G1 (SFT) vs G3b
- `[rl_train]` changed=1
  - `analyze_ro5_ref2_axes` | ssr: 1.00->0.00 | tool_acc: 1.00->0.00
- `[dev]` changed=1
  - `opt_force_dl` | ssr: 0.00->0.00 | tool_acc: 1.00->0.00
- `[iid_test]` changed=2
  - `ref_ctrl_id_cache` | ssr: 0.00->0.00 | tool_acc: 1.00->0.00
  - `ref_ctrl_null_cache` | ssr: 1.00->0.00 | tool_acc: 1.00->0.00
- `[ood_test]` changed=0

### G1 (SFT) vs G4b
- `[rl_train]` changed=0
- `[dev]` changed=1
  - `opt_force_dl` | ssr: 0.00->0.00 | tool_acc: 1.00->0.00
- `[iid_test]` changed=2
  - `ref_ctrl_id_cache` | ssr: 0.00->0.00 | tool_acc: 1.00->0.00
  - `ref_ctrl_null_cache` | ssr: 1.00->0.00 | tool_acc: 1.00->0.00
- `[ood_test]` changed=0

### G1 (SFT) vs G5
- `[rl_train]` changed=0
- `[dev]` changed=1
  - `opt_force_dl` | ssr: 0.00->0.00 | tool_acc: 1.00->0.00
- `[iid_test]` changed=2
  - `ref_ctrl_id_cache` | ssr: 0.00->0.00 | tool_acc: 1.00->0.00
  - `ref_ctrl_null_cache` | ssr: 1.00->0.00 | tool_acc: 1.00->0.00
- `[ood_test]` changed=0
