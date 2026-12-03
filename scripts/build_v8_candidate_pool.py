#!/usr/bin/env python3
"""构建严格零泄漏、快照全可执行的候选 RL 任务池（用于冻结策略方差探测）。"""
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "AgenticArxiv"))

from benchmark.task_io import load_tasks
from benchmark.semantic_oracle import attach_expected_paper_ids
from tools.bootstrap import require_all_tools
require_all_tools()
from tools.bootstrap import require_all_tools
require_all_tools()

v3_split = json.loads((REPO_ROOT / "data/splits/v3_81.json").read_text(encoding="utf-8"))
sp = v3_split.get("split", v3_split.get("splits", {}))
train_ids = set(sp["train"])
heldout_ids = set(sp["dev"]) | set(sp["iid_test"]) | set(sp["ood_test"])

all_tasks = load_tasks("expanded_parametric")
by_id = {t["id"]: t for t in all_tasks}
heldout_texts = {by_id[tid]["task"].strip() for tid in heldout_ids if tid in by_id}

candidates = []
skipped_translate = 0
skipped_leak = 0
for t in all_tasks:
    tid = t["id"]
    # 仅允许 v3_81:train 原始题 + 从 train 派生的 augp1_* 题
    if tid not in train_ids and not tid.startswith("augp1_"):
        continue
    if tid in heldout_ids or t["task"].strip() in heldout_texts:
        skipped_leak += 1
        continue
    tools = set(t.get("expected_tools") or [])
    if "get_translated_content" in tools or "translate_arxiv_pdf" in tools:
        skipped_translate += 1
        continue
    candidates.append(t)

# 验证全部候选任务都能通过快照语义预言机（不会在训练时缺 ground truth）
snapshot_path = REPO_ROOT / "data/mock_arxiv_snapshot.json"
valid_ids = []
oracle_failed = []
for t in candidates:
    try:
        attach_expected_paper_ids([dict(t)], snapshot_path)
        valid_ids.append(t["id"])
    except Exception as exc:
        oracle_failed.append((t["id"], str(exc)))

out_obj = {
    "version": 8,
    "status": "candidate_pool_for_variance_mining",
    "task_set": "expanded_parametric",
    "purpose": "Zero-leakage train + parametric-train candidate pool for frozen-SFT variance probing",
    "audit": {
        "heldout_overlap": 0,
        "skipped_leak": skipped_leak,
        "skipped_translate_offline": skipped_translate,
        "oracle_failed": len(oracle_failed),
        "candidate_count": len(valid_ids),
    },
    "split": {
        "rl_train": sorted(valid_ids),
    },
}
out_path = REPO_ROOT / "data/splits/v8_candidate_rl_pool.json"
out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"✅ 已写出 {out_path}")
print(f"   候选任务数: {len(valid_ids)} (原始 train + 参数化派生)")
print(f"   泄漏剔除: {skipped_leak} | 离线未录制译文剔除: {skipped_translate} | 语义预言机剔除: {len(oracle_failed)}")
if oracle_failed:
    print("   预言机未通过样例:", oracle_failed[:3])
