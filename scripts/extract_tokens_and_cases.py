import ast
import json
import math
import re
from collections import defaultdict
from pathlib import Path

GROUPS = ["G2", "G3", "G3b", "G4a", "G4b", "G5"]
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


def discover():
    traces, logs, evals = {}, {}, defaultdict(dict)
    for p in Path("outputs").glob("*/rollout_traces.jsonl"):
        g = match_group(p.parent.name)
        if g and g != "G1" and (g not in traces or p.stat().st_mtime > traces[g].stat().st_mtime):
            traces[g] = p
    for p in Path("logs").glob("*.log"):
        g = match_group(p.stem)
        if g and g != "G1" and (g not in logs or p.stat().st_mtime > logs[g].stat().st_mtime):
            logs[g] = p
    for p in Path("artifacts").glob("eval_*_r3_s45/summary.json"):
        dname = p.parent.name
        g = match_group(dname)
        if not g:
            continue
        for sname, skey in (("rl_train", "v6_rl_train"), ("dev", "v381_dev"), ("iid_test", "v381_iid"), ("ood_test", "v381_ood")):
            if f"_{skey}_r3_s45" in dname:
                prev = evals[g].get(sname)
                if prev is None or p.stat().st_mtime > prev.stat().st_mtime:
                    evals[g][sname] = p.parent
    return traces, logs, evals


def load_tokenizer():
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("outputs/sft/final", local_files_only=True)
    except Exception:
        return None


def extract_text_from_record(r: dict) -> str:
    for k in ("completion", "response", "generated_text", "output", "assistant_text", "text"):
        v = r.get(k)
        if isinstance(v, str) and v.strip():
            return v
    for k in ("messages", "trajectory", "turns", "steps", "history"):
        v = r.get(k)
        if isinstance(v, list) and v:
            parts = []
            for item in v:
                if isinstance(item, dict):
                    role = str(item.get("role", "")).lower()
                    if role in ("assistant", "model") or not role:
                        for ck in ("content", "assistant", "model_output", "response", "text", "thought", "action"):
                            if isinstance(item.get(ck), str):
                                parts.append(item[ck])
                elif isinstance(item, str):
                    parts.append(item)
            if parts:
                return "\n".join(parts)
    return ""


def get_record_tokens(r: dict, tokenizer):
    # 1. 直接匹配常见整数字段或嵌套 usage
    for k, v in r.items():
        lk = k.lower()
        if isinstance(v, (int, float)) and ("tok" in lk or "len" in lk) and "prompt" not in lk and "max" not in lk:
            return int(v), f"field:{k}"
    if isinstance(r.get("usage"), dict):
        for k in ("completion_tokens", "output_tokens", "total_tokens"):
            if isinstance(r["usage"].get(k), (int, float)):
                return int(r["usage"][k]), f"usage.{k}"
    # 2. 用本地分词器精确统计生成文本
    txt = extract_text_from_record(r)
    if txt:
        if tokenizer is not None:
            return len(tokenizer.encode(txt, add_special_tokens=False)), "tokenizer(text)"
        return max(1, len(txt) // 4), "char_est(text)"
    return None, "missing"


def parse_log_token_stats(log_path: Path):
    if not log_path or not log_path.exists():
        return None, []
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    steps = []
    for m in re.finditer(r"\{'loss':[^\r\n]+?\}", text):
        raw = re.sub(r"\b(nan|inf|-inf)\b", "None", m.group(0), flags=re.I)
        try:
            steps.append(ast.literal_eval(raw))
        except Exception:
            pass
    if not steps:
        return None, []
    sample_keys = sorted(steps[-1].keys())
    for cand in ("completions/mean_length", "completion_length", "mean_completion_length", "avg_completion_tokens", "completion_tokens"):
        vals = [float(d[cand]) for d in steps if isinstance(d.get(cand), (int, float))]
        if vals:
            # 每步 16 条轨迹 (batch_size=16)
            return int(round(sum(vals) * 16)), sample_keys
    return None, sample_keys


def find_eval_task_traces(eval_dir: Path, task_id: str):
    if not eval_dir or not eval_dir.exists():
        return []
    hits = []
    for p in sorted(eval_dir.iterdir()):
        if p.name == "summary.json" or not p.is_file():
            continue
        if p.suffix == ".jsonl":
            with p.open(encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if task_id in line:
                        try:
                            obj = json.loads(line)
                            if obj.get("task_id") == task_id or obj.get("id") == task_id:
                                hits.append((p.name, obj))
                        except Exception:
                            pass
        elif p.suffix == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(data, list):
                    for obj in data:
                        if isinstance(obj, dict) and (obj.get("task_id") == task_id or obj.get("id") == task_id):
                            hits.append((p.name, obj))
                elif isinstance(data, dict):
                    if task_id in data:
                        hits.append((p.name, data[task_id]))
                    for k in ("results", "runs", "records", "episodes", "trajectories"):
                        if isinstance(data.get(k), list):
                            for obj in data[k]:
                                if isinstance(obj, dict) and (obj.get("task_id") == task_id or obj.get("id") == task_id):
                                    hits.append((p.name, obj))
            except Exception:
                pass
    return hits


def brief_traj(obj, limit=500):
    if not isinstance(obj, dict):
        return str(obj)[:limit]
    info = []
    for k in ("strict_success", "success", "tool_accuracy", "false_finish", "iters", "turns", "num_turns", "total_tokens", "tokens", "completion_tokens", "termination_reason", "error"):
        if k in obj and obj[k] is not None:
            info.append(f"{k}={obj[k]}")
    # 提取工具调用链
    calls = []
    for k in ("tool_calls", "actions", "called_tools", "tools_used"):
        if isinstance(obj.get(k), list) and obj[k]:
            calls = obj[k]
            break
    if not calls:
        for k in ("turns", "steps", "trajectory", "messages"):
            if isinstance(obj.get(k), list):
                for item in obj[k]:
                    if isinstance(item, dict):
                        tname = item.get("tool") or item.get("tool_name") or item.get("action")
                        if tname:
                            calls.append(tname)
                        elif item.get("role") == "assistant" and isinstance(item.get("content"), str):
                            m = re.findall(r'"(?:tool|name|action)"\s*:\s*"([^"]+)"|<(?:tool_call|action)>\s*([^\s<]+)', item["content"])
                            for pair in m:
                                calls.append(pair[0] or pair[1])
    txt = extract_text_from_record(obj).replace("\n", " ")
    if len(txt) > limit:
        txt = txt[:limit] + " ...[truncated]"
    parts = []
    if info:
        parts.append(" | ".join(info))
    if calls:
        parts.append(f"tools={calls}")
    if txt:
        parts.append(f"text={txt}")
    return "\n    ".join(parts) if parts else json.dumps(obj, ensure_ascii=False)[:limit]


def main():
    traces, logs, evals = discover()
    tok = load_tokenizer()
    out_lines = []

    def out(s=""):
        print(s)
        out_lines.append(s)

    # 0. 打印一次真实 schema 便于核验
    out("=== 0. Schema 探测 ===")
    sample_trace = next(iter(traces.values()), None)
    if sample_trace:
        first = json.loads(sample_trace.open(encoding="utf-8").readline())
        out(f"rollout_traces keys ({sample_trace.parent.name}): {sorted(first.keys())}")
    sample_log = next(iter(logs.values()), None)
    if sample_log:
        _, lkeys = parse_log_token_stats(sample_log)
        out(f"train log step keys ({sample_log.name}): {lkeys}")
    sample_eval = evals.get("G1", {}).get("iid_test")
    if sample_eval:
        out(f"eval dir files ({sample_eval.name}): {[p.name for p in sorted(sample_eval.iterdir())]}")
    out()

    # 1. 补齐表 1 精确 Token 统计
    out("## 一、表 1 补齐：各组有效 Rollout 生成 Token 统计")
    out("| 组别 | Rollout 条数 | Trace 统计总 Token | 单条均值 Token | 统计来源 | Log 估算总生成 Token |")
    out("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for g in GROUPS:
        tp = traces.get(g)
        lp = logs.get(g)
        total_t, n_r, src_set = 0, 0, set()
        if tp and tp.exists():
            with tp.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    n_r += 1
                    t, src = get_record_tokens(r, tok)
                    src_set.add(src)
                    if t is not None:
                        total_t += t
        log_est, _ = parse_log_token_stats(lp)
        t_str = f"{total_t:,}" if total_t > 0 else "N/A"
        m_str = f"{total_t / n_r:.1f}" if total_t > 0 and n_r > 0 else "N/A"
        s_str = ",".join(sorted(src_set)) if src_set else "N/A"
        l_str = f"{log_est:,}" if log_est is not None else "N/A"
        out(f"| **{g}** | {n_r} | {t_str} | {m_str} | `{s_str}` | {l_str} |")
    out()

    # 2. 案例 1：毒梯度负分反转实例（优先从 G4a 抽 analyze_*，再附 1 条 G3）
    out("## 二、案例 1：毒梯度“全失败但给错解正优势”实例（G4a / G3）")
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
            mean_r = sum(rews) / len(rews)
            std_r = math.sqrt(sum((x - mean_r) ** 2 for x in rews) / len(rews))
            out(f"\n### [{g}] group_index={gid} | task_id=`{recs[0].get('task_id')}` | mean={mean_r:.4f} | std={std_r:.4f}")
            for i, r in enumerate(recs):
                rw = float(r.get("reward", 0.0))
                adv = (rw - mean_r) / (std_r + 1e-8)
                out(f"- **Rollout {i}** | reward=`{rw:+.4f}` | **GRPO Advantage=`{adv:+.3f}`**")
                out(f"    {brief_traj(r, limit=320)}")
    out()

    # 3. 案例 2：拒绝溢出实例（ref_ctrl_null_cache @ iid_test, 对比 G1 vs G3b vs G5）
    out("## 三、案例 2：无 KL 约束下 `infeasible` 拒绝溢出实例（`ref_ctrl_null_cache`）")
    for g in ("G1", "G3b", "G4b", "G5"):
        edir = evals.get(g, {}).get("iid_test")
        if not edir:
            continue
        sdata = json.loads((edir / "summary.json").read_text(encoding="utf-8"))["summary_by_task"].get("ref_ctrl_null_cache", {})
        out(f"\n### [{g}] summary: ssr={sdata.get('strict_success_rate')}, tool_acc={sdata.get('tool_accuracy')}, avg_tokens={sdata.get('avg_tokens')}, avg_iters={sdata.get('avg_iters')}")
        hits = find_eval_task_traces(edir, "ref_ctrl_null_cache")
        if hits:
            fname, obj = hits[0]
            out(f"- trace (`{fname}`):\n    {brief_traj(obj, limit=420)}")
        else:
            out("- (未在评测目录找到逐条轨迹文件，仅记录 summary)")
    out()

    # 4. 案例 3：公共严格成功子集上 G5 相对 G1 降 Token 最多的 Top-3 题
    out("## 四、案例 3：公共严格成功子集纯净效率对比（G1 vs G5，按 Token 降幅 Top-3）")
    deltas = []
    for sname in ("rl_train", "dev", "iid_test", "ood_test"):
        d1 = evals.get("G1", {}).get(sname)
        d5 = evals.get("G5", {}).get(sname)
        if not d1 or not d5:
            continue
        s1 = json.loads((d1 / "summary.json").read_text(encoding="utf-8"))["summary_by_task"]
        s5 = json.loads((d5 / "summary.json").read_text(encoding="utf-8"))["summary_by_task"]
        for tid in sorted(set(s1) & set(s5)):
            if s1[tid].get("strict_success_rate", 0) >= 1.0 - 1e-6 and s5[tid].get("strict_success_rate", 0) >= 1.0 - 1e-6:
                t1 = float(s1[tid].get("avg_tokens", 0))
                t5 = float(s5[tid].get("avg_tokens", 0))
                deltas.append((t1 - t5, sname, tid, t1, t5, s1[tid].get("avg_iters"), s5[tid].get("avg_iters")))
    deltas.sort(reverse=True)
    for diff, sname, tid, t1, t5, it1, it5 in deltas[:3]:
        out(f"\n### [{sname}] `{tid}` | G1={t1:.1f} tok ({it1} iters) -> G5={t5:.1f} tok ({it5} iters) | 净省 **{diff:+.1f} tokens**")
        for g in ("G1", "G5"):
            hits = find_eval_task_traces(evals[g][sname], tid)
            if hits:
                out(f"- **{g}** (`{hits[0][0]}`):\n    {brief_traj(hits[0][1], limit=360)}")

    out_path = Path("artifacts/case_replays.md")
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"\n[Saved] 已保存至 {out_path}")


if __name__ == "__main__":
    main()
