import ast
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

GROUPS = ["G1", "G2", "G3", "G3b", "G4a", "G4b", "G5"]

# 宽松且精确匹配（兼容 g4a / g4_naive 等常见命名）
GROUP_PATTERNS = [
    ("G3b", re.compile(r"(?:^|_)g3b(?:_|$)", re.I)),
    ("G4a", re.compile(r"(?:^|_)g4a(?:_|$)|(?:^|_)g4_(?:naive|no_?gate|baseline)", re.I)),
    ("G4b", re.compile(r"(?:^|_)g4b(?:_|$)|(?:^|_)g4_(?:gated|anchor|balanced)", re.I)),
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
    for g, pat in GROUP_PATTERNS:
        if pat.search(name):
            return g
    return None


def discover():
    traces, logs, evals = {}, {}, defaultdict(dict)
    all_out_traces = sorted(Path("outputs").glob("*/rollout_traces.jsonl"))
    all_logs = sorted(Path("logs").glob("*.log"))
    for p in all_out_traces:
        g = match_group(p.parent.name)
        if g and g != "G1" and (g not in traces or p.stat().st_mtime > traces[g].stat().st_mtime):
            traces[g] = p
    for p in all_logs:
        g = match_group(p.stem)
        if g and g != "G1" and (g not in logs or p.stat().st_mtime > logs[g].stat().st_mtime):
            logs[g] = p
    for p in Path("artifacts").glob("eval_*_r3_s45/summary.json"):
        dname = p.parent.name
        g = match_group(dname)
        if not g:
            continue
        for sname, skey in SPLITS:
            if f"_{skey}_r3_s45" in dname:
                prev = evals[g].get(sname)
                if prev is None or p.stat().st_mtime > prev.stat().st_mtime:
                    evals[g][sname] = p.parent
    return traces, logs, evals, all_out_traces, all_logs


def load_tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("outputs/sft/final", local_files_only=True)
    except Exception:
        return None


def count_tokens(text: str, tok):
    if not text:
        return 0
    if tok is not None:
        return len(tok.encode(text, add_special_tokens=False))
    return max(1, len(text) // 4)


def extract_assistant_text_from_rollout(r: dict) -> str:
    # 优先使用 raw_assistant_turns / raw_completion
    turns = r.get("raw_assistant_turns")
    if isinstance(turns, list) and turns:
        parts = []
        for t in turns:
            if isinstance(t, str):
                parts.append(t)
            elif isinstance(t, dict):
                for k in ("content", "text", "assistant", "response"):
                    if isinstance(t.get(k), str):
                        parts.append(t[k])
        if parts:
            return "\n".join(parts)

    rc = r.get("raw_completion")
    if isinstance(rc, str):
        return rc
    if isinstance(rc, list):
        parts = []
        for item in rc:
            if isinstance(item, dict) and isinstance(item.get("content"), str):
                if item.get("role", "assistant") in ("assistant", "model"):
                    parts.append(item["content"])
            elif isinstance(item, str):
                parts.append(item)
        if parts:
            return "\n".join(parts)
    return ""


def parse_log_steps(log_path: Path):
    if not log_path or not log_path.exists():
        return None, None, None
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    steps = []
    for line in text.splitlines():
        if "'loss':" not in line or "{" not in line:
            continue
        s = line[line.find("{"):line.rfind("}") + 1]
        # 清洗 np.float64(...) / nan / inf
        s = re.sub(r"np\.\w+\(([^)]+)\)", r"\1", s)
        s = re.sub(r"\b(nan|inf|-inf)\b", "None", s, flags=re.I)
        try:
            d = ast.literal_eval(s)
            if isinstance(d, dict):
                steps.append(d)
        except Exception:
            pass
    if not steps:
        return None, None, None

    # num_tokens 通常是累计训练 token；completions/mean_length 是单步平均生成长度
    num_toks = [float(d["num_tokens"]) for d in steps if isinstance(d.get("num_tokens"), (int, float))]
    comp_lens = [float(d["completions/mean_length"]) for d in steps if isinstance(d.get("completions/mean_length"), (int, float))]
    m_rt = re.findall(r"'train_runtime':\s*([0-9.]+)", text)
    rt_min = float(m_rt[-1]) / 60.0 if m_rt else None
    if rt_min is None:
        sts = [float(d["step_time"]) for d in steps if isinstance(d.get("step_time"), (int, float))]
        if sts:
            rt_min = sum(sts) / 60.0

    max_num_tok = int(round(max(num_toks))) if num_toks else None
    est_comp_tok = int(round(sum(comp_lens) * 16)) if comp_lens else None
    return max_num_tok, est_comp_tok, rt_min


def load_eval_raw_by_task(eval_dir: Path, tok):
    """直接从 raw_data.csv 和 traces.jsonl 精确读取每道题的指标与纯助手生成 token。"""
    csv_path = eval_dir / "raw_data.csv"
    by_task = defaultdict(list)
    if csv_path.exists():
        with csv_path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tid = row.get("task_id") or row.get("id")
                if tid:
                    by_task[tid].append(row)

    # 读取 traces.jsonl 统计纯助手生成 token 与文本
    tr_by_task = defaultdict(list)
    tr_path = eval_dir / "traces.jsonl"
    if tr_path.exists():
        with tr_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                tid = obj.get("task_id") or obj.get("id")
                if tid:
                    tr_by_task[tid].append(obj)

    def extract_eval_asst_text(obj):
        parts = []
        for k in ("turns", "steps", "trajectory", "messages", "history"):
            v = obj.get(k)
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        role = str(item.get("role", "")).lower()
                        if role in ("assistant", "model") or not role:
                            for ck in ("thought", "action", "raw_output", "content", "response", "assistant"):
                                val = item.get(ck)
                                if isinstance(val, str) and val.strip():
                                    parts.append(val)
                                elif isinstance(val, dict):
                                    parts.append(json.dumps(val, ensure_ascii=False))
        return "\n".join(parts)

    asst_tok_by_task = {}
    for tid, objs in tr_by_task.items():
        toks = [count_tokens(extract_eval_asst_text(o), tok) for o in objs]
        asst_tok_by_task[tid] = sum(toks) / len(toks) if toks else 0.0

    return by_task, tr_by_task, asst_tok_by_task


def format_rollout_steps(r: dict):
    """提取 rollout 轨迹里的工具调用序列与 reward_breakdown。"""
    traj = r.get("trajectory") or r.get("raw_assistant_turns") or r.get("raw_completion")
    calls = []
    if isinstance(traj, list):
        for step in traj:
            if isinstance(step, dict):
                if "action" in step:
                    calls.append(str(step["action"]))
                elif "tool" in step or "tool_name" in step:
                    calls.append(f"{step.get('tool') or step.get('tool_name')}({step.get('args', '')})")
                elif isinstance(step.get("content"), str):
                    m = re.findall(r"Action:\s*(\{[^\n]+\}|FINISH)", step["content"])
                    calls.extend(m if m else [step["content"][:100].replace("\n", " ")])
            elif isinstance(step, str):
                m = re.findall(r"Action:\s*(\{[^\n]+\}|FINISH)", step)
                calls.extend(m if m else [step[:100].replace("\n", " ")])
    return calls


def main():
    traces, logs, evals, all_out_traces, all_logs = discover()
    tok = load_tokenizer()
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    out("=== 0. 目录核对（确保 G4a 与全部 7 组完整命中）===")
    out(f"outputs rollout_traces found: {[p.parent.name for p in all_out_traces]}")
    out(f"logs found: {[p.name for p in all_logs]}")
    for g in GROUPS:
        out(f"  {g:<3} | trace={traces[g].parent.name if g in traces else 'MISSING'} | log={logs[g].name if g in logs else 'MISSING'} | evals={sorted(evals[g].keys())}")
    out()

    # 1. 精确训练期 Token 与梯度质量表
    out("## 一、表 1 精确补齐：训练期有效 Rollout 生成 Token & 累计训练 Token")
    out("| 组别 | 有效非零方差组 | 毒梯度 | `infeasible` 占比 | 助手生成总 Token (Trace分词) | 单条均值生成 Token | Log `completions/mean_length`×960 | Log 累计 `num_tokens` | 耗时 (min) |")
    out("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for g in ["G2", "G3", "G3b", "G4a", "G4b", "G5"]:
        tp = traces.get(g)
        lp = logs.get(g)
        max_nt, est_ct, rt_min = parse_log_steps(lp)
        if tp and tp.exists():
            by_g = defaultdict(list)
            gen_toks = []
            with tp.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    by_g[r["group_index"]].append(r)
                    gen_toks.append(count_tokens(extract_assistant_text_from_rollout(r), tok))
            ng = len(by_g)
            zero = sum(1 for recs in by_g.values() if (recs[0].get("group_reward_std") or 0.0) <= 1e-6)
            act = ng - zero
            tox = sum(1 for recs in by_g.values() if (recs[0].get("group_reward_std") or 0.0) > 1e-6 and max(float(r.get("reward", 0.0)) for r in recs) < 0.8)
            inf = sum(1 for recs in by_g.values() if (recs[0].get("group_reward_std") or 0.0) > 1e-6 and recs[0]["task_id"].removeprefix("augp1_").startswith("infeasible"))
            tot_t = sum(gen_toks)
            avg_t = tot_t / len(gen_toks) if gen_toks else 0.0
            out(
                f"| **{g}** | {act}/{ng} ({act/ng:.1%}) | {tox} | {inf}/{act} ({inf/act:.1%}) | "
                f"{tot_t:,} | {avg_t:.1f} | "
                f"{f'{est_ct:,}' if est_ct else 'N/A'} | {f'{max_nt:,}' if max_nt else 'N/A'} | "
                f"{f'{rt_min:.1f}' if rt_min else 'N/A'} |"
            )
        else:
            out(f"| **{g}** | MISSING | - | - | - | - | {f'{est_ct:,}' if est_ct else 'N/A'} | {f'{max_nt:,}' if max_nt else 'N/A'} | {f'{rt_min:.1f}' if rt_min else 'N/A'} |")
    out()

    # 2. 100% 校验的四切分主评测表（直接从 summary.json 读 overall，防止截图错位）
    out("## 二、7 组四切分主评测核验表（直接读取 summary.json 原始值）")
    sample_sum = json.loads((evals["G1"]["iid_test"] / "summary.json").read_text(encoding="utf-8"))
    out(f"summary.json top keys: {list(sample_sum.keys())}")
    sample_task = next(iter(sample_sum["summary_by_task"].values()))
    out(f"summary_by_task item keys: {sorted(sample_task.keys())}")
    out()
    out("| 组别 | `rl_train` (pass³ / ssr / tool / ff) | `dev` (pass³ / ssr / tool / ff) | `iid_test` (pass³ / ssr / tool / ff) | `ood_test` (pass³ / ssr / tool / ff) |")
    out("| :--- | :---: | :---: | :---: | :---: |")
    for g in GROUPS:
        cells = [f"**{g}**"]
        for sname, _ in SPLITS:
            edir = evals[g].get(sname)
            if not edir:
                cells.append("N/A")
                continue
            sd = json.loads((edir / "summary.json").read_text(encoding="utf-8"))
            ov = sd.get("overall") or sd.get("summary") or sd
            p3 = ov.get("pass_3", ov.get("pass3", ov.get("pass_at_3", 0.0)))
            ssr = ov.get("strict_success_rate", ov.get("ssr", 0.0))
            ta = ov.get("tool_accuracy", ov.get("tool_acc", 0.0))
            ff = ov.get("false_finish_rate", ov.get("false_finish", 0.0))
            cells.append(f"{p3:.3f} / {ssr:.3f} / {ta:.3f} / {ff:.3f}")
        out("| " + " | ".join(cells) + " |")
    out()

    # 3. 公共严格成功子集：同时对比 总上下文 Token (raw_data.csv) 与 纯助手生成 Token (traces.jsonl)
    out("## 三、公共严格成功子集纯净效率对比（总上下文 Token vs 纯助手生成 Token）")
    raw_cache = defaultdict(dict)
    asst_cache = defaultdict(dict)
    sum_cache = defaultdict(dict)
    for g in GROUPS:
        for sname, _ in SPLITS:
            edir = evals[g].get(sname)
            if edir:
                sum_cache[g][sname] = json.loads((edir / "summary.json").read_text(encoding="utf-8"))["summary_by_task"]
                rc, _, ac = load_eval_raw_by_task(edir, tok)
                raw_cache[g][sname] = rc
                asst_cache[g][sname] = ac

    avail = [g for g in GROUPS if len(sum_cache[g]) == len(SPLITS)]
    common = {}
    for sname, _ in SPLITS:
        tids = set(sum_cache[avail[0]][sname].keys())
        for g in avail[1:]:
            tids &= set(sum_cache[g][sname].keys())
        common[sname] = sorted(
            t for t in tids if all(float(sum_cache[g][sname][t].get("strict_success_rate", 0)) >= 1.0 - 1e-6 for g in avail)
        )
    tot_n = sum(len(v) for v in common.values())
    out(f"公共全对题数: **{tot_n}** ({', '.join(f'{s}={len(common[s])}' for s, _ in SPLITS)})")
    # 探测 raw_data.csv 的 token/iter 列名
    sample_row = next(iter(next(iter(raw_cache[avail[0]]["iid_test"].values()))))
    out(f"raw_data.csv columns: {list(sample_row.keys())}")
    tok_col = next((c for c in ("total_tokens", "tokens", "prompt_plus_completion_tokens") if c in sample_row), None)
    iter_col = next((c for c in ("iterations", "iters", "turns", "num_turns", "steps") if c in sample_row), None)
    out()
    out(f"| 组别 | 公共子集均值总上下文 Token (`{tok_col}`) | 公共子集均值纯助手生成 Token (Trace分词) | 公共子集均值轮数 (`{iter_col}`) | 相对 G1 纯助手 Token 变化 |")
    out("| :--- | :---: | :---: | :---: | :---: |")

    g1_asst_mean = None
    rows_eff = []
    for g in avail:
        tot_toks, asst_toks, iters = [], [], []
        for sname, _ in SPLITS:
            for tid in common[sname]:
                rlist = raw_cache[g][sname].get(tid, [])
                if rlist and tok_col:
                    tot_toks.append(sum(float(r[tok_col]) for r in rlist) / len(rlist))
                if rlist and iter_col:
                    iters.append(sum(float(r[iter_col]) for r in rlist) / len(rlist))
                asst_toks.append(asst_cache[g][sname].get(tid, 0.0))
        mt = sum(tot_toks) / len(tot_toks) if tot_toks else 0.0
        ma = sum(asst_toks) / len(asst_toks) if asst_toks else 0.0
        mi = sum(iters) / len(iters) if iters else 0.0
        if g == "G1":
            g1_asst_mean = ma
        rows_eff.append((g, mt, ma, mi))
    for g, mt, ma, mi in rows_eff:
        delta = ma - g1_asst_mean if g1_asst_mean else 0.0
        pct = (delta / g1_asst_mean * 100.0) if g1_asst_mean else 0.0
        out(f"| **{g}** | {mt:.1f} | **{ma:.1f}** | {mi:.2f} | {delta:+.1f} ({pct:+.1f}%) |")
    out()

    # 4. 案例 1：毒梯度完整工具链 + reward_breakdown（优先 G4a，再给 G3）
    out("## 四、案例 1（完整版）：毒梯度负分反转实例（含工具链与 reward_breakdown）")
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
        for gid, recs in sorted(by_g.items()):
            std = float(recs[0].get("group_reward_std") or 0.0)
            max_r = max(float(r.get("reward", 0.0)) for r in recs)
            if std > 1e-6 and max_r < 0.8:
                if "analyze" in recs[0].get("task_id", ""):
                    picked = (gid, recs)
                    break
                if picked is None:
                    picked = (gid, recs)
        if picked:
            gid, recs = picked
            rews = [float(r.get("reward", 0.0)) for r in recs]
            mr = sum(rews) / len(rews)
            sr = math.sqrt(sum((x - mr) ** 2 for x in rews) / len(rews))
            out(f"\n### [{g}] step={recs[0].get('training_step')} | group={gid} | task=`{recs[0].get('task_id')}` | mean={mr:.4f} | std={sr:.4f}")
            for i, r in enumerate(recs):
                rw = float(r.get("reward", 0.0))
                adv = (rw - mr) / (sr + 1e-8)
                calls = format_rollout_steps(r)
                rb = r.get("reward_breakdown")
                out(f"- **R{i}** | `reward={rw:+.4f}` | `adv={adv:+.3f}` | `anomalies={r.get('active_anomalies')}`")
                out(f"  - calls: {calls}")
                out(f"  - breakdown: {rb}")
    out()

    # 5. 案例 2：ref_ctrl_null_cache 全 7 组对比（核清每组真实状态）
    out("## 五、案例 2（全 7 组核验）：`ref_ctrl_null_cache`（iid_test）")
    for g in GROUPS:
        edir = evals[g].get("iid_test")
        if not edir:
            continue
        st = sum_cache[g]["iid_test"].get("ref_ctrl_null_cache", {})
        rlist = raw_cache[g]["iid_test"].get("ref_ctrl_null_cache", [])
        tok_v = sum(float(r[tok_col]) for r in rlist) / len(rlist) if rlist and tok_col else 0.0
        it_v = sum(float(r[iter_col]) for r in rlist) / len(rlist) if rlist and iter_col else 0.0
        tr_path = edir / "traces.jsonl"
        first_txt = ""
        if tr_path.exists():
            with tr_path.open(encoding="utf-8") as f:
                for line in f:
                    o = json.loads(line)
                    if (o.get("task_id") or o.get("id")) == "ref_ctrl_null_cache":
                        first_txt = json.dumps(o.get("turns") or o.get("trajectory") or o.get("steps"), ensure_ascii=False)[:260]
                        break
        out(f"- **{g}**: ssr={st.get('strict_success_rate'):.2f}, tool_acc={st.get('tool_accuracy'):.2f}, tok={tok_v:.1f}, iters={it_v:.2f} | sample={first_txt}")
    out()

    # 6. 案例 3：公共全对子集上 G5 相对 G1 纯助手 Token 降幅 Top-3
    out("## 六、案例 3（纯净版）：公共严格成功子集 G1 vs G5 纯助手生成 Token 降幅 Top-3")
    deltas = []
    for sname, _ in SPLITS:
        for tid in common[sname]:
            a1 = asst_cache["G1"][sname].get(tid, 0.0)
            a5 = asst_cache["G5"][sname].get(tid, 0.0)
            deltas.append((a1 - a5, sname, tid, a1, a5))
    deltas.sort(reverse=True)
    for diff, sname, tid, a1, a5 in deltas[:3]:
        out(f"- **[{sname}] `{tid}`**: G1 纯助手 `{a1:.1f}` tok -> G5 `{a5:.1f}` tok (**{diff:+.1f} tok, {-diff/a1*100 if a1 else 0:.1f}%**)")

    out_path = Path("artifacts/final_verified_report_data.md")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[Saved] 核验数据已写入: {out_path}")


if __name__ == "__main__":
    main()
