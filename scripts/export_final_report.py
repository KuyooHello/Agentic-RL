import ast
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

GROUPS = ["G1", "G2", "G3", "G3b", "G4a", "G4b", "G5"]
SPLITS = [
    ("rl_train", "v6_rl_train"),
    ("dev", "v381_dev"),
    ("iid_test", "v381_iid"),
    ("ood_test", "v381_ood"),
]

# 按前缀精确识别组别（先匹配长前缀 g3b/g4a/g4b，避免被 g3/g4 截胡）
GROUP_PATTERNS = [
    ("G3b", re.compile(r"(?:^|_)g3b(?:_|$)", re.I)),
    ("G4a", re.compile(r"(?:^|_)g4a(?:_|$)", re.I)),
    ("G4b", re.compile(r"(?:^|_)g4b(?:_|$)", re.I)),
    ("G1",  re.compile(r"(?:^|_)g1(?:_|$)", re.I)),
    ("G2",  re.compile(r"(?:^|_)g2(?:_|$)", re.I)),
    ("G3",  re.compile(r"(?:^|_)g3(?:_|$)", re.I)),
    ("G5",  re.compile(r"(?:^|_)g5(?:_|$)", re.I)),
]


def match_group(name: str):
    for g, pat in GROUP_PATTERNS:
        if pat.search(name):
            return g
    return None


def pick_latest(paths):
    if not paths:
        return None
    return max(paths, key=lambda p: p.stat().st_mtime)


def get_num(d: dict, keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return float(d[k])
    return default


def discover_artifacts():
    eval_map = defaultdict(dict)  # group -> split_name -> summary.json Path
    for p in Path("artifacts").glob("eval_*_r3_s45/summary.json"):
        dirname = p.parent.name
        g = match_group(dirname)
        if not g:
            continue
        for sname, skey in SPLITS:
            if f"_{skey}_r3_s45" in dirname:
                prev = eval_map[g].get(sname)
                if prev is None or p.stat().st_mtime > prev.stat().st_mtime:
                    eval_map[g][sname] = p

    trace_map = {}
    for p in Path("outputs").glob("*/rollout_traces.jsonl"):
        g = match_group(p.parent.name)
        if g and g != "G1":
            prev = trace_map.get(g)
            if prev is None or p.stat().st_mtime > prev.stat().st_mtime:
                trace_map[g] = p

    log_map = {}
    for p in Path("logs").glob("*.log"):
        g = match_group(p.stem)
        if g and g != "G1":
            prev = log_map.get(g)
            if prev is None or p.stat().st_mtime > prev.stat().st_mtime:
                log_map[g] = p

    return eval_map, trace_map, log_map


def parse_log_metrics(log_path: Path):
    if not log_path or not log_path.exists():
        return {}
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    steps = []
    for m in re.finditer(r"\{'loss':[^\r\n]+?\}", text):
        raw = m.group(0)
        raw = re.sub(r"\b(nan|inf|-inf)\b", "None", raw, flags=re.I)
        try:
            steps.append(ast.literal_eval(raw))
        except Exception:
            pass

    runtime_sec = None
    m_rt = re.findall(r"'train_runtime':\s*([0-9.]+)", text)
    if m_rt:
        runtime_sec = float(m_rt[-1])
    elif steps:
        st_vals = [float(d["step_time"]) for d in steps if d.get("step_time") is not None]
        if st_vals:
            runtime_sec = sum(st_vals)

    # 统计日志里记录的平均生成长度 -> 估算训练期生成 token（accepted completions）
    mean_lens = []
    for d in steps:
        val = get_num(d, ("completions/mean_length", "completion_length", "avg_completion_length"))
        if val is not None:
            mean_lens.append(val)

    # 检测日志中是否记录了重采样/补采次数
    resamples = []
    for m in re.finditer(r"(?:resamples?|attempts?|dynamic_sampling_attempts?)\s*[=:]\s*([0-9.]+)", text, re.I):
        resamples.append(float(m.group(1)))
    if not resamples:
        for d in steps:
            for k, v in d.items():
                if v is not None and any(w in k.lower() for w in ("resample", "attempt", "discard")):
                    resamples.append(float(v))

    return {
        "steps": len(steps),
        "runtime_min": (runtime_sec / 60.0) if runtime_sec is not None else None,
        "mean_comp_len": (sum(mean_lens) / len(mean_lens)) if mean_lens else None,
        "avg_resamples": (sum(resamples) / len(resamples)) if resamples else None,
    }


def parse_trace_metrics(trace_path: Path):
    if not trace_path or not trace_path.exists():
        return {}
    by_g = defaultdict(list)
    total_gen_tokens = 0
    has_token_field = False
    n_rollouts = 0

    with trace_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            by_g[r["group_index"]].append(r)
            n_rollouts += 1
            tok = get_num(
                r,
                (
                    "completion_tokens",
                    "generated_tokens",
                    "response_tokens",
                    "output_tokens",
                    "num_completion_tokens",
                    "total_tokens",
                    "tokens",
                ),
            )
            if tok is not None:
                has_token_field = True
                total_gen_tokens += tok

    n_groups = len(by_g)
    if n_groups == 0:
        return {}

    zero = sum(1 for recs in by_g.values() if (recs[0].get("group_reward_std") or 0.0) <= 1e-6)
    active = n_groups - zero
    toxic = sum(
        1
        for recs in by_g.values()
        if (recs[0].get("group_reward_std") or 0.0) > 1e-6
        and max(float(r.get("reward", 0.0)) for r in recs) < 0.8
    )
    nz_fams = Counter(
        recs[0]["task_id"].removeprefix("augp1_").split("_")[0]
        for recs in by_g.values()
        if (recs[0].get("group_reward_std") or 0.0) > 1e-6
    )
    inf_active = nz_fams.get("infeasible", 0)

    return {
        "groups": n_groups,
        "rollouts": n_rollouts,
        "active": active,
        "active_rate": active / n_groups,
        "zero": zero,
        "zero_rate": zero / n_groups,
        "toxic": toxic,
        "inf_active": inf_active,
        "inf_share": (inf_active / active) if active > 0 else 0.0,
        "tool_active": active - inf_active,
        "trace_tokens": int(total_gen_tokens) if has_token_field else None,
        "active_fams": dict(nz_fams.most_common()),
    }


def main():
    eval_map, trace_map, log_map = discover_artifacts()
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    out("=== 0. 自动匹配到的实验产物路径核对 ===")
    for g in GROUPS:
        ev = sorted(eval_map[g].keys())
        tr = trace_map[g].parent.name if g in trace_map else "-"
        lg = log_map[g].name if g in log_map else "-"
        out(f"  {g:<3} | eval_splits={ev} | trace={tr} | log={lg}")
    out()

    # ---------- 表 1：RL 训练工程代价与梯度质量 ----------
    out("## 表 1：RL 训练工程代价与梯度质量对比（G2 – G5）")
    out("| 组别 | 有效非零方差组 | 零方差/中性补齐 | 毒梯度数 (`std>0, max<0.8`) | `infeasible` 有效占比 | 非拒绝多轮有效组 | 有效 Rollout 总 Token | GPU 耗时 (min) |")
    out("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for g in GROUPS:
        if g == "G1":
            continue
        tm = parse_trace_metrics(trace_map.get(g))
        lm = parse_log_metrics(log_map.get(g))
        if not tm and not lm:
            out(f"| {g} | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
            continue

        act_str = f"{tm['active']}/{tm['groups']} ({tm['active_rate']:.1%})" if tm else "N/A"
        zero_str = f"{tm['zero']} ({tm['zero_rate']:.1%})" if tm else "N/A"
        tox_str = f"{tm['toxic']}" if tm else "N/A"
        inf_str = f"{tm['inf_active']}/{tm['active']} ({tm['inf_share']:.1%})" if tm else "N/A"
        tool_str = f"{tm['tool_active']}" if tm else "N/A"

        if tm and tm.get("trace_tokens") is not None:
            tok_str = f"{tm['trace_tokens']:,}"
        elif lm and lm.get("mean_comp_len") is not None and lm.get("steps"):
            est = int(round(lm["mean_comp_len"] * 16 * lm["steps"]))
            tok_str = f"~{est:,} (log)"
        else:
            tok_str = "N/A"

        rt_str = f"{lm['runtime_min']:.1f}" if lm and lm.get("runtime_min") is not None else "N/A"
        out(f"| **{g}** | {act_str} | {zero_str} | {tox_str} | {inf_str} | {tool_str} | {tok_str} | {rt_str} |")
    out()

    # 打印 G2 / G3 / G3b 的活跃题族分布，方便直接对比
    out("### 各组有效更新题族分布（`active_nonzero`）")
    for g in ["G2", "G3", "G3b", "G4a", "G4b", "G5"]:
        tm = parse_trace_metrics(trace_map.get(g))
        if tm:
            out(f"- **{g}**: {tm['active_fams']}")
    out()

    # ---------- 表 2：公共严格成功子集（Common Strictly-Succeeded Subset）纯净效率对比 ----------
    # 加载全部 summary_by_task
    loaded = defaultdict(dict)  # group -> split -> summary_by_task
    for g in GROUPS:
        for sname, _ in SPLITS:
            p = eval_map[g].get(sname)
            if p and p.exists():
                loaded[g][sname] = json.loads(p.read_text(encoding="utf-8"))["summary_by_task"]

    avail_groups = [g for g in GROUPS if len(loaded[g]) == len(SPLITS)]
    out(f"## 表 2：公共严格成功子集纯净效率对比（所有 {len(avail_groups)} 组均 3/3 通过的公共题：{', '.join(avail_groups)}）")

    common_by_split = {}
    for sname, _ in SPLITS:
        if not avail_groups:
            common_by_split[sname] = []
            continue
        common_tids = set(loaded[avail_groups[0]][sname].keys())
        for g in avail_groups[1:]:
            common_tids &= set(loaded[g][sname].keys())
        strict_common = sorted(
            tid for tid in common_tids
            if all(float(loaded[g][sname][tid].get("strict_success_rate", 0.0)) >= 1.0 - 1e-6 for g in avail_groups)
        )
        common_by_split[sname] = strict_common

    total_common_n = sum(len(v) for v in common_by_split.values())
    counts_desc = ", ".join(f"{s}={len(common_by_split[s])}" for s, _ in SPLITS)
    out(f"> 公共全对题数：总计 **{total_common_n}** 题（{counts_desc}）。以下仅统计这些题的 `avg_tokens / avg_iters`，彻底剥离提前 `false_finish` 造成的虚假省 Token。\n")

    header = "| 组别 | " + " | ".join(f"{s} (n={len(common_by_split[s])}) tok / iter" for s, _ in SPLITS) + f" | 全部公共题均值 (n={total_common_n}) tok / iter |"
    sep = "| :--- | " + " | ".join([":---:"] * (len(SPLITS) + 1)) + " |"
    out(header)
    out(sep)

    tok_keys = ("avg_tokens", "mean_tokens", "tokens", "total_tokens")
    iter_keys = ("avg_iters", "mean_iters", "avg_turns", "mean_turns", "iters", "turns")

    for g in avail_groups:
        row = [f"**{g}**"]
        all_toks, all_iters = [], []
        for sname, _ in SPLITS:
            tids = common_by_split[sname]
            if not tids:
                row.append("N/A")
                continue
            toks = [get_num(loaded[g][sname][t], tok_keys) for t in tids]
            iters = [get_num(loaded[g][sname][t], iter_keys) for t in tids]
            toks = [x for x in toks if x is not None]
            iters = [x for x in iters if x is not None]
            all_toks.extend(toks)
            all_iters.extend(iters)
            t_s = f"{sum(toks)/len(toks):.1f}" if toks else "N/A"
            i_s = f"{sum(iters)/len(iters):.2f}" if iters else "N/A"
            row.append(f"{t_s} / {i_s}")
        at_s = f"{sum(all_toks)/len(all_toks):.1f}" if all_toks else "N/A"
        ai_s = f"{sum(all_iters)/len(all_iters):.2f}" if all_iters else "N/A"
        row.append(f"**{at_s} / {ai_s}**")
        out("| " + " | ".join(row) + " |")
    out()

    # ---------- 表 3：G2 与 G3b（及全组）相对 G1 (SFT) 的逐题 Diff ----------
    out("## 表 3：各组相对 G1 (SFT) 的逐题变化（重点核对 G2 / G3b）")
    if "G1" in loaded:
        for g in ["G2", "G3", "G3b", "G4a", "G4b", "G5"]:
            if g not in loaded or not loaded[g]:
                continue
            out(f"\n### G1 (SFT) vs {g}")
            for sname, _ in SPLITS:
                if sname not in loaded["G1"] or sname not in loaded[g]:
                    continue
                g1_d = loaded["G1"][sname]
                gx_d = loaded[g][sname]
                diffs = [
                    (
                        tid,
                        g1_d[tid]["strict_success_rate"],
                        gx_d[tid]["strict_success_rate"],
                        g1_d[tid]["tool_accuracy"],
                        gx_d[tid]["tool_accuracy"],
                    )
                    for tid in sorted(g1_d)
                    if tid in gx_d
                    and (
                        abs(g1_d[tid]["strict_success_rate"] - gx_d[tid]["strict_success_rate"]) > 1e-6
                        or abs(g1_d[tid]["tool_accuracy"] - gx_d[tid]["tool_accuracy"]) > 1e-6
                    )
                ]
                out(f"- `[{sname}]` changed={len(diffs)}")
                for tid, s1, s2, t1, t2 in diffs:
                    out(f"  - `{tid}` | ssr: {s1:.2f}->{s2:.2f} | tool_acc: {t1:.2f}->{t2:.2f}")

    report_path = Path("artifacts/final_ablation_tables.md")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[Saved] 完整表格已写入: {report_path}")


if __name__ == "__main__":
    main()
