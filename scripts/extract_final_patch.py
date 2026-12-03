import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

GROUPS = ["G1", "G2", "G3", "G3b", "G4a", "G4b", "G5"]
GROUP_PATTERNS = [
    ("G3b", re.compile(r"(?:^|_)g3b(?:_|$)", re.I)),
    ("G4b", re.compile(r"(?:^|_)g4b(?:_|$)", re.I)),
    ("G4a", re.compile(r"(?:^|_)g4a(?:_|$)|g4_dapo_highvar_dyn|(?:^|_)g4_(?:dapo|highvar|naive)", re.I)),
    ("G1",  re.compile(r"(?:^|_)g1(?:_|$)", re.I)),
    ("G2",  re.compile(r"(?:^|_)g2(?:_|$)", re.I)),
    ("G3",  re.compile(r"(?:^|_)g3(?:_|$)", re.I)),
    ("G5",  re.compile(r"(?:^|_)g5(?:_|$)", re.I)),
]
SPLITS = [
    ("rl_train", "v6_rl_train"),
    ("dev", "v381_dev"),
    ("iid_test", "v381_iid"),
    ("ood_test", "v381_ood"),
]


def match_group(name: str):
    if "clipped256_bak" in name or "v8_frozen_probe" in name:
        return None
    for g, pat in GROUP_PATTERNS:
        if pat.search(name):
            return g
    return None


def load_tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("outputs/sft/final", local_files_only=True)
    except Exception:
        return None


def count_tokens(text: str, tok):
    if not text:
        return 0
    return len(tok.encode(text, add_special_tokens=False)) if tok else max(1, len(text) // 4)


def extract_assistant_text(r: dict) -> str:
    parts = []
    for k in ("raw_assistant_turns", "raw_completion"):
        v = r.get(k)
        if isinstance(v, list) and v:
            for item in v:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and isinstance(item.get("content"), str):
                    if item.get("role", "assistant") in ("assistant", "model"):
                        parts.append(item["content"])
            if parts:
                return "\n".join(parts)
    return ""


def parse_log_metrics(lp: Path):
    if not lp or not lp.exists():
        return None, None, None
    txt = lp.read_text(encoding="utf-8", errors="ignore")
    num_toks = [float(x) for x in re.findall(r"['\"]num_tokens['\"]\s*:\s*(?:np\.\w+\()?([0-9.eE+-]+)", txt)]
    comp_lens = [float(x) for x in re.findall(r"['\"]completions/mean_length['\"]\s*:\s*(?:np\.\w+\()?([0-9.eE+-]+)", txt)]
    rt = re.findall(r"['\"]train_runtime['\"]\s*:\s*(?:np\.\w+\()?([0-9.eE+-]+)", txt)
    step_ts = [float(x) for x in re.findall(r"['\"]step_time['\"]\s*:\s*(?:np\.\w+\()?([0-9.eE+-]+)", txt)]
    max_nt = int(round(max(num_toks))) if num_toks else None
    est_ct = int(round(sum(comp_lens) * 16)) if comp_lens else None
    rt_min = float(rt[-1]) / 60.0 if rt else (sum(step_ts) / 60.0 if step_ts else None)
    return max_nt, est_ct, rt_min


def parse_eval_dir(edir: Path):
    sd = json.loads((edir / "summary.json").read_text(encoding="utf-8"))
    by_task = sd.get("summary_by_task", {})
    by_agent = sd.get("summary_by_agent", {})
    agent_ov = next(iter(by_agent.values())) if isinstance(by_agent, dict) and by_agent else {}

    # 精确计算 pass^3、ssr、tool_acc、false_finish、avg_tokens、avg_iters、arg/ref/term
    pass3 = sum(1 for v in by_task.values() if float(v.get("strict_success_rate", 0)) >= 1.0 - 1e-6) / max(1, len(by_task))
    tot_n = sum(int(v.get("count", 1)) for v in by_task.values())
    ssr = sum(float(v.get("strict_success_rate", 0)) * int(v.get("count", 1)) for v in by_task.values()) / max(1, tot_n)
    ta = sum(float(v.get("tool_accuracy", 0)) * int(v.get("count", 1)) for v in by_task.values()) / max(1, tot_n)

    ff_vals, tok_vals, it_vals = [], [], []
    arg_vals, ref_vals, term_vals = [], [], []
    csv_path = edir / "raw_data.csv"
    if csv_path.exists():
        with csv_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ff_vals.append(1.0 if str(row.get("false_finish", "")).lower() in ("true", "1", "1.0") else 0.0)
                if row.get("tokens"):
                    tok_vals.append(float(row["tokens"]))
                if row.get("iterations"):
                    it_vals.append(float(row["iterations"]))
                if str(row.get("arg_applicable", "")).lower() in ("true", "1", "1.0") and row.get("arg_score"):
                    arg_vals.append(float(row["arg_score"]))
                if str(row.get("ref_applicable", "")).lower() in ("true", "1", "1.0") and row.get("ref_score"):
                    ref_vals.append(float(row["ref_score"]))
                if str(row.get("terminal_semantics_applicable", "")).lower() in ("true", "1", "1.0"):
                    term_vals.append(1.0 if str(row.get("terminal_semantics_accurate", "")).lower() in ("true", "1", "1.0") else 0.0)

    return {
        "agent_keys": list(agent_ov.keys()) if isinstance(agent_ov, dict) else [],
        "pass3": pass3,
        "ssr": ssr,
        "tool_acc": ta,
        "false_finish": sum(ff_vals) / len(ff_vals) if ff_vals else 0.0,
        "tokens": sum(tok_vals) / len(tok_vals) if tok_vals else 0.0,
        "iters": sum(it_vals) / len(it_vals) if it_vals else 0.0,
        "arg": sum(arg_vals) / len(arg_vals) if arg_vals else None,
        "ref": sum(ref_vals) / len(ref_vals) if ref_vals else None,
        "term": sum(term_vals) / len(term_vals) if term_vals else None,
        "by_task": by_task,
    }


def extract_turn_actions(r: dict):
    out_turns = []
    src = r.get("raw_assistant_turns") or r.get("raw_completion") or []
    for item in src:
        txt = item if isinstance(item, str) else (item.get("content", "") if isinstance(item, dict) else "")
        if not txt:
            continue
        one_line = " | ".join(l.strip() for l in txt.strip().splitlines() if l.strip())
        out_turns.append(one_line)
    return out_turns


def main():
    tok = load_tokenizer()
    traces, logs, evals = {}, {}, defaultdict(dict)
    for p in sorted(Path("outputs").glob("*/rollout_traces.jsonl")):
        g = match_group(p.parent.name)
        if g and g != "G1":
            traces[g] = p
    for p in sorted(Path("logs").glob("*.log")):
        g = match_group(p.stem)
        if g and g != "G1":
            logs[g] = p
    all_eval_dirs = sorted(p.parent.name for p in Path("artifacts").glob("eval_*_r3_s45/summary.json"))
    for p in Path("artifacts").glob("eval_*_r3_s45/summary.json"):
        dname = p.parent.name
        g = match_group(dname)
        if not g:
            continue
        for sname, skey in SPLITS:
            if f"_{skey}_r3_s45" in dname:
                evals[g][sname] = p.parent

    print("=== 0. 7 组完整命中核验 ===")
    for g in GROUPS:
        print(f"  {g:<3} | trace={traces[g].parent.name if g in traces else '-'} | log={logs[g].name if g in logs else '-'} | evals={sorted(evals[g].keys())}")
    if "G4a" not in evals or len(evals["G4a"]) < 4:
        print("  [check] all eval dirs:", all_eval_dirs)

    print("\n## 一、表 1 完整版（含 G4a + Log 累计 Token 与耗时）")
    print("| 组别 | 有效组 | 毒梯度 | `infeasible` 占比 | 助手生成总 Token (Trace) | 单条均值 | Log `mean_len×960` | Log 累计 `num_tokens` | 耗时(min) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for g in ["G2", "G3", "G3b", "G4a", "G4b", "G5"]:
        tp, lp = traces.get(g), logs.get(g)
        max_nt, est_ct, rt_min = parse_log_metrics(lp)
        by_g = defaultdict(list)
        gtoks = []
        if tp and tp.exists():
            with tp.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        by_g[r["group_index"]].append(r)
                        gtoks.append(count_tokens(extract_assistant_text(r), tok))
        ng = len(by_g)
        zero = sum(1 for recs in by_g.values() if (recs[0].get("group_reward_std") or 0.0) <= 1e-6)
        act = ng - zero
        tox = sum(1 for recs in by_g.values() if (recs[0].get("group_reward_std") or 0.0) > 1e-6 and max(float(r.get("reward", 0.0)) for r in recs) < 0.8)
        inf = sum(1 for recs in by_g.values() if (recs[0].get("group_reward_std") or 0.0) > 1e-6 and recs[0]["task_id"].removeprefix("augp1_").startswith("infeasible"))
        tot_t = sum(gtoks)
        avg_t = tot_t / len(gtoks) if gtoks else 0.0
        print(
            f"| **{g}** | {act}/{ng} ({act/ng:.1%}) | {tox} | {inf}/{act} ({inf/act:.1%}) | "
            f"{tot_t:,} | {avg_t:.1f} | {f'{est_ct:,}' if est_ct else 'N/A'} | "
            f"{f'{max_nt:,}' if max_nt else 'N/A'} | {f'{rt_min:.1f}' if rt_min else 'N/A'} |"
        )

    print("\n## 二、7 组四切分主评测实测表（直接由 summary.json + raw_data.csv 计算）")
    parsed = defaultdict(dict)
    for g in GROUPS:
        for sname, _ in SPLITS:
            if sname in evals[g]:
                parsed[g][sname] = parse_eval_dir(evals[g][sname])

    print("| 组别 | `rl_train` (pass³ / ssr / tool / ff / tok) | `dev` (pass³ / ssr / tool / ff / tok) | `iid_test` (pass³ / ssr / tool / ff / tok) | `ood_test` (pass³ / ssr / tool / ff / tok) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for g in GROUPS:
        cells = [f"**{g}**"]
        for sname, _ in SPLITS:
            m = parsed[g].get(sname)
            if not m:
                cells.append("N/A")
            else:
                cells.append(f"{m['pass3']:.3f} / {m['ssr']:.3f} / {m['tool_acc']:.3f} / {m['false_finish']:.3f} / {m['tokens']:.0f}")
        print("| " + " | ".join(cells) + " |")

    print("\n## 三、细粒度能力分项（`iid_test` & `ood_test`: arg / ref / term_sem / iters）")
    print("| 组别 | `iid_test` (arg / ref / term / iters) | `ood_test` (arg / ref / term / iters) | `iid_test` `ref_ctrl_null_cache` ssr |")
    print("| :--- | :---: | :---: | :---: |")
    for g in GROUPS:
        iid = parsed[g].get("iid_test")
        ood = parsed[g].get("ood_test")
        def fmt(m):
            if not m:
                return "N/A"
            a = f"{m['arg']:.3f}" if m["arg"] is not None else "-"
            r = f"{m['ref']:.3f}" if m["ref"] is not None else "-"
            t = f"{m['term']:.3f}" if m["term"] is not None else "-"
            return f"{a} / {r} / {t} / {m['iters']:.2f}"
        rc = iid["by_task"].get("ref_ctrl_null_cache", {}).get("strict_success_rate") if iid else None
        rc_s = f"{rc:.2f}" if rc is not None else "N/A"
        print(f"| **{g}** | {fmt(iid)} | {fmt(ood)} | {rc_s} |")

    print("\n## 四、7 组公共严格成功子集（含 G4a）纯助手生成 Token 核验")
    avail = [g for g in GROUPS if len(parsed[g]) == len(SPLITS)]
    common = {}
    for sname, _ in SPLITS:
        tids = set(parsed[avail[0]][sname]["by_task"].keys())
        for g in avail[1:]:
            tids &= set(parsed[g][sname]["by_task"].keys())
        common[sname] = sorted(t for t in tids if all(float(parsed[g][sname]["by_task"][t]["strict_success_rate"]) >= 1.0 - 1e-6 for g in avail))
    print(f"7 组公共全对题数: **{sum(len(v) for v in common.values())}** ({', '.join(f'{s}={len(common[s])}' for s, _ in SPLITS)})")
    if "G4a" in avail:
        # 仅额外打印 G4a 相对 G1 的 7 组公共子集均值
        for g in ("G1", "G4a", "G4b", "G5"):
            assts, tots, its = [], [], []
            for sname, _ in SPLITS:
                edir = evals[g][sname]
                by_t_csv = defaultdict(list)
                with (edir / "raw_data.csv").open(encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        by_t_csv[row["task_id"]].append(row)
                by_t_tr = defaultdict(list)
                with (edir / "traces.jsonl").open(encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            o = json.loads(line)
                            by_t_tr[o.get("task_id") or o.get("id")].append(o)
                for tid in common[sname]:
                    tots.append(sum(float(r["tokens"]) for r in by_t_csv[tid]) / len(by_t_csv[tid]))
                    its.append(sum(float(r["iterations"]) for r in by_t_csv[tid]) / len(by_t_csv[tid]))
                    # trace 分词
                    tlist = []
                    for o in by_t_tr[tid]:
                        parts = []
                        for k in ("turns", "steps", "trajectory", "messages", "history"):
                            v = o.get(k)
                            if isinstance(v, list):
                                for it in v:
                                    if isinstance(it, dict) and str(it.get("role", "")).lower() in ("assistant", "model", ""):
                                        for ck in ("thought", "action", "raw_output", "content", "response", "assistant"):
                                            val = it.get(ck)
                                            if isinstance(val, str) and val.strip():
                                                parts.append(val)
                                            elif isinstance(val, dict):
                                                parts.append(json.dumps(val, ensure_ascii=False))
                        tlist.append(count_tokens("\n".join(parts), tok))
                    assts.append(sum(tlist) / len(tlist) if tlist else 0.0)
            print(f"  {g:<3} | total_tok={sum(tots)/len(tots):.1f} | asst_tok={sum(assts)/len(assts):.1f} | iters={sum(its)/len(its):.2f}")

    print("\n## 五、案例 1 完整工具链回放（G4a 首例 + G3 group=15）")
    for g in ("G4a", "G3"):
        tp = traces.get(g)
        if not tp:
            continue
        by_g = defaultdict(list)
        with tp.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    by_g[r["group_index"]].append(r)
        picked = None
        if g == "G3" and 15 in by_g:
            picked = (15, by_g[15])
        else:
            for gid, recs in sorted(by_g.items()):
                std = float(recs[0].get("group_reward_std") or 0.0)
                if std > 1e-6 and max(float(r.get("reward", 0.0)) for r in recs) < 0.8:
                    picked = (gid, recs)
                    break
        if picked:
            gid, recs = picked
            rews = [float(r.get("reward", 0.0)) for r in recs]
            mr = sum(rews) / len(rews)
            sr = math.sqrt(sum((x - mr) ** 2 for x in rews) / len(rews))
            print(f"\n### [{g}] step={recs[0].get('training_step')} | group={gid} | task=`{recs[0].get('task_id')}` | mean={mr:.4f} | std={sr:.4f}")
            for i, r in enumerate(recs):
                rw = float(r.get("reward", 0.0))
                adv = (rw - mr) / (sr + 1e-8)
                turns = extract_turn_actions(r)
                print(f"- **R{i}** | `reward={rw:+.4f}` | `adv={adv:+.3f}` | `anomalies={r.get('active_anomalies')}` | turns={len(turns)}")
                for ti, tline in enumerate(turns[:5], 1):
                    print(f"  - T{ti}: {tline[:220]}")
                print(f"  - breakdown: {r.get('reward_breakdown')}")


if __name__ == "__main__":
    main()
