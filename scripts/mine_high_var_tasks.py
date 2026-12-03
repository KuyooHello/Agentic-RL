#!/usr/bin/env python3
"""Mine high-variance RL training tasks from Frozen-SFT rollout_traces.jsonl."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


def load_split_pool(path: Path, split_key: str) -> Tuple[Any, List[str], str]:
    """Load task_ids from split JSON while preserving container format for saving."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw, list(raw), "list"
    if isinstance(raw, dict):
        if split_key in raw and isinstance(raw[split_key], list):
            return raw, list(raw[split_key]), "top_dict"
        for container_key in ("split", "splits"):
            if container_key in raw and isinstance(raw[container_key], dict) and split_key in raw[container_key]:
                return raw, list(raw[container_key][split_key]), f"nested:{container_key}"
    raise ValueError(f"Unsupported split JSON structure in {path} for key '{split_key}'")


def save_split_pool(
    out_path: Path, template: Any, fmt: str, split_key: str, selected_ids: List[str], metadata: Dict[str, Any]
) -> None:
    if fmt == "list":
        payload: Any = selected_ids
    elif fmt == "top_dict":
        payload = dict(template)
        payload[split_key] = selected_ids
        payload["mining_metadata"] = metadata
    elif fmt.startswith("nested:"):
        ckey = fmt.split(":", 1)[1]
        payload = dict(template)
        payload[ckey] = dict(template[ckey])
        payload[ckey][split_key] = selected_ids
        payload["mining_metadata"] = metadata
    else:
        raise ValueError(f"Unknown format: {fmt}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def pop_std(values: List[float]) -> float:
    if not values:
        return 0.0
    m = sum(values) / len(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=Path, default=Path("outputs/v8_frozen_probe/rollout_traces.jsonl"))
    parser.add_argument("--candidate_pool", type=Path, default=Path("data/splits/v8_candidate_rl_pool.json"))
    parser.add_argument("--split_key", type=str, default="rl_train")
    parser.add_argument("--out_split", type=Path, default=Path("data/splits/v8_high_var_rl_train.json"))
    parser.add_argument("--out_report", type=Path, default=Path("artifacts/v8_high_var_mining_report.json"))
    parser.add_argument("--std_eps", type=float, default=1e-4, help="Threshold to count a group as non-zero std")
    parser.add_argument("--min_nonzero_groups", type=int, default=1, help="Minimum groups with std > std_eps")
    parser.add_argument("--min_mean_group_std", type=float, default=0.01, help="Minimum mean group_reward_std")
    parser.add_argument("--min_overall_std", type=float, default=0.02, help="Minimum std across all samples of task")
    parser.add_argument("--min_max_reward", type=float, default=-1e9, help="Minimum max_reward across samples (ZPD anchor)")
    parser.add_argument("--max_tasks", type=int, default=0, help="Optional cap (0 = no cap, keep all qualifying)")
    args = parser.parse_args()

    template, pool_ids, fmt = load_split_pool(args.candidate_pool, args.split_key)
    pool_set = set(pool_ids)

    task_rewards: Dict[str, List[float]] = defaultdict(list)
    task_group_stds: Dict[str, Dict[int, float]] = defaultdict(dict)
    task_group_means: Dict[str, Dict[int, float]] = defaultdict(dict)
    task_anomalous: Dict[str, int] = defaultdict(int)

    total_lines = 0
    with args.traces.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            total_lines += 1
            rec = json.loads(line)
            tid = str(rec["task_id"])
            if tid not in pool_set:
                continue
            gidx = int(rec["group_index"])
            task_rewards[tid].append(float(rec["reward"]))
            task_group_stds[tid][gidx] = float(rec["group_reward_std"])
            task_group_means[tid][gidx] = float(rec["group_reward_mean"])
            if rec.get("active_anomalies"):
                task_anomalous[tid] += 1

    per_task_stats: List[Dict[str, Any]] = []
    buckets = defaultdict(int)
    missing_from_traces = [tid for tid in pool_ids if tid not in task_rewards]

    for tid in pool_ids:
        rewards = task_rewards.get(tid, [])
        if not rewards:
            buckets["missing_in_traces"] += 1
            continue
        gstds = list(task_group_stds[tid].values())
        n_groups = len(gstds)
        nonzero_groups = sum(1 for s in gstds if s > args.std_eps)
        mean_gstd = sum(gstds) / n_groups
        max_gstd = max(gstds)
        mean_r = sum(rewards) / len(rewards)
        overall_s = pop_std(rewards)
        span_r = max(rewards) - min(rewards)

        qualifies = (
            nonzero_groups >= args.min_nonzero_groups
            and mean_gstd >= args.min_mean_group_std
            and overall_s >= args.min_overall_std
            and max(rewards) >= args.min_max_reward
        )
        if qualifies:
            bucket = "selected_high_var"
        elif nonzero_groups == 0 and mean_r >= 0.9:
            bucket = "zero_var_saturated_high"
        elif max(rewards) < args.min_max_reward:
            bucket = "filtered_no_positive_anchor"
        elif nonzero_groups == 0 and mean_r <= 0.1:
            bucket = "zero_var_saturated_low"
        else:
            bucket = "low_var_filtered"
        buckets[bucket] += 1

        per_task_stats.append(
            {
                "task_id": tid,
                "bucket": bucket,
                "n_samples": len(rewards),
                "n_groups": n_groups,
                "nonzero_std_groups": nonzero_groups,
                "nonzero_std_group_rate": round(nonzero_groups / n_groups, 4),
                "mean_group_std": round(mean_gstd, 5),
                "max_group_std": round(max_gstd, 5),
                "overall_std": round(overall_s, 5),
                "mean_reward": round(mean_r, 5),
                "min_reward": round(min(rewards), 5),
                "max_reward": round(max(rewards), 5),
                "reward_span": round(span_r, 5),
                "anomaly_rate": round(task_anomalous[tid] / len(rewards), 4),
            }
        )

    qualifying = [s for s in per_task_stats if s["bucket"] == "selected_high_var"]
    qualifying.sort(key=lambda x: (x["nonzero_std_group_rate"], x["mean_group_std"], x["overall_std"]), reverse=True)
    if args.max_tasks > 0:
        qualifying = qualifying[: args.max_tasks]

    selected_set = {s["task_id"] for s in qualifying}
    # Preserve deterministic pool ordering in split file
    selected_ids = [tid for tid in pool_ids if tid in selected_set]

    total_groups = sum(s["n_groups"] for s in per_task_stats)
    total_zero_groups = sum(s["n_groups"] - s["nonzero_std_groups"] for s in per_task_stats)
    sel_groups = sum(s["n_groups"] for s in qualifying)
    sel_zero_groups = sum(s["n_groups"] - s["nonzero_std_groups"] for s in qualifying)

    summary = {
        "traces_path": str(args.traces),
        "total_trace_lines": total_lines,
        "candidate_pool_size": len(pool_ids),
        "observed_tasks": len(per_task_stats),
        "missing_tasks_count": len(missing_from_traces),
        "selected_tasks_count": len(selected_ids),
        "bucket_counts": dict(buckets),
        "candidate_frac_zero_std_groups": round(total_zero_groups / total_groups, 4) if total_groups else None,
        "selected_frac_zero_std_groups": round(sel_zero_groups / sel_groups, 4) if sel_groups else None,
        "thresholds": {
            "std_eps": args.std_eps,
            "min_nonzero_groups": args.min_nonzero_groups,
            "min_mean_group_std": args.min_mean_group_std,
            "min_overall_std": args.min_overall_std,
            "min_max_reward": args.min_max_reward,
            "max_tasks": args.max_tasks,
        },
    }

    save_split_pool(args.out_split, template, fmt, args.split_key, selected_ids, summary)
    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(
        json.dumps(
            {
                "summary": summary,
                "missing_tasks": missing_from_traces,
                "selected_tasks": qualifying,
                "all_tasks_sorted": sorted(per_task_stats, key=lambda x: x["mean_group_std"], reverse=True),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("=== Frozen-SFT High-Variance Mining Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if missing_from_traces:
        print(f"[WARN] {len(missing_from_traces)} pool tasks missing in traces! Check rollout_trace_max_samples.")


if __name__ == "__main__":
    main()
