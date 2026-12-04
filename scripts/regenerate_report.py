#!/usr/bin/env python3
"""Rebuild the seven-group report. Standard library only; no model inference.

Evaluation uses recorded trace token_usage, never reconstructed assistant text.
Missing training traces are explicit unless --require-training is requested.
"""
import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

EXPERIMENTS = {
    'G1': ('g1_sft', None),
    'G2': ('g2_outcome_only', 'g2_dapo_outcome_only'),
    'G3': ('g3_dapo_base', 'g3_dapo_baseline'),
    'G3b': ('g3b_dapo_zpd_nodyn', 'g3b_dapo_zpd_nodyn'),
    'G4a': ('g4_dapo_highvar_dyn', 'g4_dapo_highvar_dyn'),
    'G4b': ('g4b_dapo_zpd_bal', 'g4b_dapo_zpd_bal'),
    'G5': ('g5_dapo_gated_eff', 'g5_dapo_gated_eff'),
}
SPLITS = {
    'rl_train': ('v6_rl_train', 31), 'dev': ('v381_dev', 8),
    'iid_test': ('v381_iid', 18), 'ood_test': ('v381_ood', 4),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value), f'Invalid numeric value: {value!r}')
    return value


def read_source(root, relative, sources, jsonl=False):
    path = root / relative
    raw = path.read_bytes()  # Missing required evaluation files must fail.
    sources[relative] = hashlib.sha256(raw).hexdigest()
    text = raw.decode('utf-8')
    return [json.loads(line) for line in text.splitlines() if line.strip()] if jsonl else json.loads(text)


def evaluate(root, tag, split_key, expected_tasks, sources):
    base = f'artifacts/eval_{tag}_{split_key}_r3_s45'
    summary = read_source(root, base + '/summary.json', sources)
    traces = read_source(root, base + '/traces.jsonl', sources, jsonl=True)
    tasks = summary['summary_by_task']
    agent = summary['summary_by_agent']['regex']
    require(len(tasks) == expected_tasks, f'{base}: unexpected task count')
    require(set(summary['summary_by_agent']) == {'regex'}, f'{base}: mixed agents')
    require(agent['count'] == expected_tasks * 3 == summary['sample_count'], f'{base}: sample count')
    require(summary.get('error_count', 0) == 0, f'{base}: evaluation errors')
    for tid, task in tasks.items():
        require(task['count'] == 3, f'{base}/{tid}: expected three trials')
        ssr = number(task['strict_success_rate'])
        require(0 <= ssr <= 1 and math.isclose(ssr * 3, round(ssr * 3), abs_tol=1e-6),
                f'{base}/{tid}: invalid success rate')
    ssr = statistics.mean(t['strict_success_rate'] for t in tasks.values())
    require(math.isclose(ssr, agent['strict_success_rate'], abs_tol=1e-6), f'{base}: SSR mismatch')
    rows = defaultdict(list)
    for row in traces:
        require(row['agent_type'] == 'regex', f'{base}: unexpected trace agent')
        usage = row['token_usage']
        for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            require(number(usage[key]) >= 0 and usage[key] == int(usage[key]), f'{base}: invalid token count')
        require(usage['prompt_tokens'] + usage['completion_tokens'] == usage['total_tokens'],
                f'{base}: token total mismatch')
        require(number(row['iteration_count']) >= 0, f'{base}: invalid iterations')
        rows[row['task_id']].append(row)
    require(set(rows) == set(tasks), f'{base}: trace/summary task mismatch')
    for tid, records in rows.items():
        require(len(records) == 3 and len({r['trial'] for r in records}) == 3,
                f'{base}/{tid}: missing or duplicate trials')
    metrics = {
        'tasks': len(tasks), 'samples': len(traces),
        'pass3_count': sum(t['strict_success_rate'] >= 1 - 1e-9 for t in tasks.values()),
        'strict_success_rate': ssr,
        'tool_accuracy': number(agent['tool_accuracy']),
        'false_finish_rate': number(agent['false_finish_rate']),
        'mean_recorded_completion_tokens': statistics.mean(r['token_usage']['completion_tokens'] for r in traces),
        'mean_recorded_total_tokens': statistics.mean(r['token_usage']['total_tokens'] for r in traces),
    }
    metrics['pass3'] = metrics['pass3_count'] / len(tasks)
    return metrics, tasks, rows


def training(root, tag, sources):
    relative = f'outputs/{tag}/rollout_traces.jsonl'
    if not (root / relative).exists():
        return {'status': 'missing', 'expected_path': relative}
    records = read_source(root, relative, sources, jsonl=True)
    groups = defaultdict(list)
    for record in records:
        groups[(record['training_step'], record['group_index'])].append(record)
    require(len(records) == 960 and len(groups) == 240, f'{relative}: expected 960 rollouts / 240 groups')
    require(len({step for step, _ in groups}) == 60, f'{relative}: expected 60 steps')
    step_counts = defaultdict(int)
    for step, _ in groups:
        step_counts[step] += 1
    require(set(step_counts.values()) == {4}, f'{relative}: expected four groups per step')
    active = low = infeasible = 0
    for key, rows in groups.items():
        require(len(rows) == 4 and len({r['task_id'] for r in rows}) == 1,
                f'{relative}/{key}: invalid rollout group')
        rewards = [number(r['reward']) for r in rows]
        nonzero = statistics.pstdev(rewards) > 1e-6
        for row in rows:
            require((number(row['group_reward_std']) > 1e-6) == nonzero,
                    f'{relative}/{key}: logged/recomputed variance classification mismatch')
        active += nonzero
        low += nonzero and max(rewards) < 0.8
        infeasible += nonzero and rows[0]['task_id'].removeprefix('augp1_').startswith('infeasible')
    return {'status': 'verified', 'groups': len(groups), 'rollouts': len(records),
            'nonzero_groups': active, 'nonzero_rate': active / len(groups),
            'zero_groups': len(groups) - active, 'low_max_reward_groups': low,
            'infeasible_nonzero_groups': infeasible, 'other_nonzero_groups': active - infeasible}


def build(root, require_training=False):
    result = {'schema_version': 1, 'metric_policy': {
        'pass3': 'fraction of tasks with three successes in exactly three trials',
        'completion_tokens': 'sum of recorded trace token_usage.completion_tokens; no text reconstruction',
        'common_subset': 'intersection of tasks successful in all three trials in ALL seven groups, per split',
        'training_group_key': ['training_step', 'group_index'],
        'missing_training': 'unavailable, never zero; training token cost is not inferred',
        'evaluation_seed': 45, 'training_seeds_reported': [42],
    }, 'sources_sha256': {}, 'evaluation': {}, 'training': {}, 'common_task_ids': {}, 'efficiency': {}}
    task_data, trace_data = {}, {}
    for group, (tag, train_tag) in EXPERIMENTS.items():
        result['evaluation'][group], task_data[group], trace_data[group] = {}, {}, {}
        for split, (key, n) in SPLITS.items():
            metrics, tasks, rows = evaluate(root, tag, key, n, result['sources_sha256'])
            result['evaluation'][group][split] = metrics
            task_data[group][split], trace_data[group][split] = tasks, rows
        if train_tag:
            result['training'][group] = training(root, train_tag, result['sources_sha256'])
            require(not require_training or result['training'][group]['status'] == 'verified',
                    f'{group}: training traces unavailable')
    for split in SPLITS:
        expected = set(task_data['G1'][split])
        require(all(set(task_data[g][split]) == expected for g in EXPERIMENTS), f'{split}: task sets differ')
        result['common_task_ids'][split] = sorted(t for t in expected if all(
            task_data[g][split][t]['strict_success_rate'] >= 1 - 1e-9 for g in EXPERIMENTS))
    require(any(result['common_task_ids'].values()), 'Empty common success subset')
    for group in EXPERIMENTS:
        rows = [r for split in SPLITS for tid in result['common_task_ids'][split]
                for r in trace_data[group][split][tid]]
        result['efficiency'][group] = {
            'tasks': len(rows) // 3, 'samples': len(rows),
            'mean_completion_tokens': statistics.mean(r['token_usage']['completion_tokens'] for r in rows),
            'mean_total_tokens': statistics.mean(r['token_usage']['total_tokens'] for r in rows),
            'mean_turns': statistics.mean(r['iteration_count'] for r in rows),
        }
    a, b = (result['efficiency'][g]['mean_completion_tokens'] for g in ('G4b', 'G5'))
    result['g5_vs_g4b_completion_reduction'] = (a - b) / a if a else None
    return result


def render(result):
    lines = ['# Agentic-RL 统一结果报告', '',
        '本报告由同一份 metrics.json 生成。评测生成量使用轨迹记录的 completion_tokens；',
        '不使用重建 thought/action 文本的分词数，不使用字符数估计，不将总上下文 Token 当作生成 Token。', '',
        '## 四切分评测', '', '单元格：pass³ / 严格成功率 / 工具准确率 / 错误结束率。', '',
        '| 组别 | rl_train | dev | iid_test | ood_test |', '| --- | --- | --- | --- | --- |']
    for group, splits in result['evaluation'].items():
        cells = [' / '.join(f'{splits[s][k]:.3f}' for k in ('pass3', 'strict_success_rate', 'tool_accuracy', 'false_finish_rate')) for s in SPLITS]
        lines.append('| ' + ' | '.join([group] + cells) + ' |')
    counts = {s: len(ids) for s, ids in result['common_task_ids'].items()}
    lines += ['', '## 七组共同成功题上的效率', '',
        f'共 {sum(counts.values())} 题，每题三次；切分题数：{counts}。完整题目 ID 见 metrics.json。', '',
        '| 组别 | 平均记录生成 Token | 平均记录总 Token | 平均轮数 |', '| --- | ---: | ---: | ---: |']
    for g, m in result['efficiency'].items():
        lines.append(f"| {g} | {m['mean_completion_tokens']:.4f} | {m['mean_total_tokens']:.4f} | {m['mean_turns']:.2f} |")
    reduction = result['g5_vs_g4b_completion_reduction']
    lines += ['', f'G4b → G5 平均记录生成 Token 降幅：{reduction:.4%}。' if reduction is not None else 'G4b 基线为零，降幅未定义。',
        '这是当前单训练种子、共同成功子集的描述性结果，不能视为显著性结论或总训练成本降幅。', '',
        '## 训练轨迹核验', '',
        '| 组别 | 非零方差组 | 占比 | 低分非零方差组 | 非 infeasible 非零方差组 |', '| --- | ---: | ---: | ---: | ---: |']
    for g, m in result['training'].items():
        if m['status'] == 'missing':
            lines.append(f'| {g} | 原始训练轨迹缺失 | N/A | N/A | N/A |')
        else:
            lines.append(f"| {g} | {m['nonzero_groups']}/{m['groups']} | {m['nonzero_rate']:.1%} | {m['low_max_reward_groups']} | {m['other_nonzero_groups']} |")
    lines += ['', '低分组定义：组内总体标准差 > 1e-6 且最高 reward < 0.8。',
        '训练按 (training_step, group_index) 分组并从 reward 重算标准差；不把低分组直接命名为“毒梯度”。',
        '训练算力、耗时及包含被丢弃候选的总采样 Token 成本未在本报告中估算。', '',
        '## 可复现性', '', '输入文件路径和 SHA-256、完整指标、共同成功题 ID 均保存在 metrics.json。',
        '缺少任何评测组、出现重复 trial、计数或 Token 总和不一致时脚本报错，不发布不完整评测。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out-dir', type=Path, default=Path('artifacts/unified_report'))
    parser.add_argument('--require-training', action='store_true')
    parser.add_argument('--replace-legacy-reports', action='store_true', help='Replace three old Markdown reports with links; preserve raw inputs')
    args = parser.parse_args()
    root = args.root.resolve()
    result = build(root, args.require_training)
    markdown = render(result)
    output = args.out_dir if args.out_dir.is_absolute() else root / args.out_dir
    if args.replace_legacy_reports:
        require(output.resolve() == (root / 'artifacts/unified_report').resolve(),
                '--replace-legacy-reports requires the default output directory')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output / 'report.md').write_text(markdown, encoding='utf-8')
    if args.replace_legacy_reports:
        pointer = '# 报告已统一\n\n请参阅[统一结果报告](unified_report/report.md)和[机器可读指标](unified_report/metrics.json)。\n'
        for name in ('final_ablation_tables.md', 'final_verified_report_data.md', 'ablation_summary.md'):
            (root / 'artifacts' / name).write_text(pointer, encoding='utf-8')
        # Keep the old evaluation JSON location usable, derived from the same source.
        (root / 'artifacts/ablation_summary.json').write_text(json.dumps(result['evaluation'], ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Generated {output / "report.md"}')
    print(f'Generated {output / "metrics.json"}')
    print('Training trace status:', {g: m['status'] for g, m in result['training'].items()})


if __name__ == '__main__':
    main()
