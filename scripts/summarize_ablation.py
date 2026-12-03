#!/usr/bin/env python3
"""Summarize G1-G5 offline evaluation results across 4 splits into Markdown & JSON."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_EXPERIMENTS: List[Tuple[str, str]] = [
    ("G1 (SFT)", "g1_sft"),
    ("G2 (Outcome-Only DAPO)", "g2_outcome_only"),
    ("G3 (Baseline DAPO)", "g3_dapo_base"),
    ("G4a (Naive DynDAPO)", "g4_dapo_highvar_dyn"),
    ("G4b (ZPD+Bal DynDAPO)", "g4b_dapo_zpd_bal"),
    ("G5 (G4b + GatedEff)", "g5_dapo_gated_eff"),
]

SPLITS: List[Tuple[str, str]] = [
    ("rl_train", "v6_rl_train"),
    ("dev", "v381_dev"),
    ("iid_test", "v381_iid"),
    ("ood_test", "v381_ood"),
]


def compute_pass_k(summary_by_task: Dict[str, Dict[str, Any]], k: int = 3) -> Optional[float]:
    if not summary_by_task:
        return None
    scores: List[float] = []
    for task_stats in summary_by_task.values():
        n = int(task_stats.get("count", 0))
        if n < k:
            continue
        ssr = float(task_stats.get("strict_success_rate", 0.0))
        c = int(round(ssr * n))
        c = max(0, min(n, c))
        scores.append(math.comb(c, k) / math.comb(n, k))
    return (sum(scores) / len(scores)) if scores else None


def load_split_metrics(eval_dir: Path, agent: str = "regex") -> Optional[Dict[str, Any]]:
    summary_path = eval_dir / "summary.json"
    if not summary_path.exists():
        return None
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    agent_stats = data.get("summary_by_agent", {}).get(agent, {})
    by_task = data.get("summary_by_task", {})
    return {
        "tasks": len(by_task),
        "samples": int(agent_stats.get("count", data.get("sample_count", 0))),
        "pass3": compute_pass_k(by_task, k=3),
        "strict_success": agent_stats.get("strict_success_rate"),
        "tool_acc": agent_stats.get("tool_accuracy"),
        "arg_acc": agent_stats.get("arg_accuracy"),
        "false_finish": agent_stats.get("false_finish_rate"),
        "avg_tokens": agent_stats.get("avg_tokens"),
        "avg_iters": agent_stats.get("avg_iterations"),
        "parse_fail": agent_stats.get("avg_parse_failures"),
        "tool_fail": agent_stats.get("avg_tool_failures"),
    }


def fmt(val: Optional[float], digits: int = 3) -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts_dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--suffix", type=str, default="r3_s45")
    parser.add_argument("--agent", type=str, default="regex")
    parser.add_argument("--out_md", type=Path, default=Path("artifacts/ablation_summary.md"))
    parser.add_argument("--out_json", type=Path, default=Path("artifacts/ablation_summary.json"))
    args = parser.parse_args()

    all_results: Dict[str, Dict[str, Any]] = {}
    for label, tag in DEFAULT_EXPERIMENTS:
        exp_res: Dict[str, Any] = {}
        any_found = False
        for split_label, split_key in SPLITS:
            eval_dir = args.artifacts_dir / f"eval_{tag}_{split_key}_{args.suffix}"
            metrics = load_split_metrics(eval_dir, agent=args.agent)
            if metrics is not None:
                any_found = True
                exp_res[split_label] = metrics
        if any_found:
            all_results[label] = exp_res

    lines: List[str] = []
    lines.append("### 1. 核心指标总表：pass³（严格全过率）与 pass@1（strict_success_rate）\n")
    lines.append("| 实验组 | rl_train (pass³ / ssr) | dev (pass³ / ssr) | iid_test (pass³ / ssr) | ood_test (pass³ / ssr) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for label, exp_res in all_results.items():
        cells = []
        for split_label, _ in SPLITS:
            m = exp_res.get(split_label)
            if not m:
                cells.append("-")
            else:
                cells.append(f"{fmt(m['pass3'])} / {fmt(m['strict_success'])}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines.append("\n### 2. 效率与防作弊细表（false_finish / avg_tokens / avg_iters / tool_acc）\n")
    lines.append("| 实验组 | 切分 | tasks | pass³ | strict_ssr | tool_acc | false_finish | avg_iters | avg_tokens | tool_fail |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for label, exp_res in all_results.items():
        for split_label, _ in SPLITS:
            m = exp_res.get(split_label)
            if not m:
                continue
            lines.append(
                f"| {label} | {split_label} | {m['tasks']} | "
                f"{fmt(m['pass3'])} | {fmt(m['strict_success'])} | {fmt(m['tool_acc'])} | "
                f"{fmt(m['false_finish'])} | {fmt(m['avg_iters'], 2)} | "
                f"{fmt(m['avg_tokens'], 1)} | {fmt(m['tool_fail'], 2)} |"
            )

    md_text = "\n".join(lines) + "\n"
    print(md_text)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md_text, encoding="utf-8")
    args.out_json.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
