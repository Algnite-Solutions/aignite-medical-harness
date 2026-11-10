"""Independent post-freeze HCC evaluation; never imported by either agent loop."""
from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path

from .data import Dataset, load_dataset
from .hcc_experiment import CONDITIONS, PLATFORMS, load_frozen, read_json, write_json
from .hcc_metrics import all_concordance, uno_censoring_steps
from .hcc_score import score_hcc, valid_risk
from .importers.hcc_source import _sha


def score_subset(dataset, ids, predictions, reference):
    selected = Dataset(dataset.folder, dataset.info, [dataset.episode(e) for e in ids], dataset.targets, dataset.eval_config)
    decisions = {eid: [{'turn_id': 't1', 'decision': {'turn_id': 't1', 'answer': {'risk_730d': predictions[eid]},
                 'citations': [], 'reasoning_summary': ''}}] for eid in ids if valid_risk(predictions.get(eid))}
    brier = score_hcc(selected, decisions)
    endpoints = [dataset.targets[e].turns['t1']['endpoint'] for e in ids]
    metrics = all_concordance(endpoints, [predictions.get(e) for e in ids], reference)
    design = all_concordance(endpoints, [.5] * len(ids), reference)
    for key, value in metrics.items():
        value['potential_comparable_pairs'] = design[key]['comparable_pairs']
    return {'n': len(ids), 'completed': sum(valid_risk(predictions.get(e)) for e in ids),
            **metrics, 'ipcw_brier_730': brier['aggregate']['audit_ipcw_brier'],
            'brier_details': brier, 'endpoint_status': 'audit_pending'}


def usage_totals(statuses):
    total, complete = 0, True
    calls = []
    for status in statuses:
        value = status.get('usage')
        complete = complete and status.get('usage_complete', False)
        if isinstance(value, dict):
            total += value.get('total_tokens', 0) or 0
        elif isinstance(value, list):
            for row in value:
                if isinstance(row, dict):
                    total += row.get('total_tokens', (row.get('input_tokens', 0) or 0) + (row.get('output_tokens', 0) or 0)) or 0
        else:
            complete = False
        if isinstance(status.get('model_calls'), int):
            calls.append(status['model_calls'])
    return {'reported_tokens': total, 'token_usage_complete': complete,
            'reported_model_calls': sum(calls) if calls else None,
            'model_call_count_complete': len(calls) == len(statuses) and all(s.get('platform') != 'codex' for s in statuses),
            'model_call_count_note': 'Codex counts completed response IDs; failed/retried requests may not be exposed.'}


def evaluate(root):
    root = Path(root).resolve()
    manifest = load_frozen(root)
    freeze_path = root / 'predictions-frozen.json'
    if not freeze_path.is_file():
        raise ValueError('all attempts must be terminal and predictions frozen before evaluation')
    frozen = read_json(freeze_path)
    if frozen['experiment_sha256'] != _sha(root / 'experiment.json'):
        raise ValueError('prediction freeze belongs to another experiment')
    for name, sha in frozen['files'].items():
        if _sha(root / name) != sha:
            raise ValueError('prediction changed after freezing: ' + name)
    source = Path(manifest['source'])
    for name, sha in manifest['source_files'].items():
        if _sha(source / name) != sha:
            raise ValueError('scoring source changed: ' + name)
    data_lock = read_json(source / 'data-lock.json')
    if _sha(source / 'research/cohort.jsonl') != data_lock['files']['research/cohort.jsonl']:
        raise ValueError('IPCW reference cohort changed')
    # This is the first pipeline stage that interprets validation outcomes.
    dataset = load_dataset(source, with_targets=True)
    reference = [json.loads(line)['endpoint'] for line in (source / 'research/cohort.jsonl').open()]
    if len(reference) != manifest['research_count']:
        raise ValueError('reference count mismatch')
    ids = manifest['episode_ids']
    platforms = tuple(manifest.get('platforms', PLATFORMS))
    ama_config = manifest.get('ama', {}).get('model', {'model': 'gpt-6.1-sol', 'reasoning_effort': 'high', 'service_tier': 'default'})
    ama_options = ', '.join(f'{key}={ama_config[key]}' for key in
                            ('reasoning_effort', 'service_tier', 'temperature', 'max_tokens', 'max_output_tokens') if key in ama_config)
    model_note = f"AMA使用{ama_config['model']}（{ama_options}），无网页搜索。"
    if 'codex' in platforms:
        model_note += 'Codex使用受管CLI、gpt-6.1-sol/high，允许live公开检索，实际服务等级以可观测记录为准。'
    predictions, statuses, summaries, methods = {}, {}, {}, {}
    for platform, condition in itertools.product(platforms, CONDITIONS):
        label = platform + '/' + condition
        predictions[label], statuses[label], methods[label] = {}, [], {}
        for eid in ids:
            attempt = root / 'attempts' / (platform + '--' + condition + '--' + eid)
            status = read_json(attempt / 'status.json')
            statuses[label].append(status)
            if status['status'] == 'completed':
                binding = read_json(attempt / 'accepted/binding.json')
                for name, sha in binding['files'].items():
                    if _sha(attempt / 'accepted' / name) != sha:
                        raise ValueError('accepted artifact binding drift')
                pred = read_json(attempt / 'accepted/prediction.json')
                decision = read_json(attempt / 'accepted/decision.json')
                if pred['risk_730d'] != decision['answer']['risk_730d'] or pred['episode_id'] != eid or pred['condition'] != condition:
                    raise ValueError('frozen prediction identity mismatch')
                predictions[label][eid] = pred['risk_730d']
                methods[label][eid] = {'prediction': pred,
                    'analysis_manifest': read_json(attempt / 'accepted/analysis_manifest.json'),
                    'literature': read_json(attempt / 'accepted/literature.json')}
        result = score_subset(dataset, ids, predictions[label], reference)
        result.update({'platform': platform, 'condition': condition,
            'elapsed_seconds': sum(x.get('elapsed_seconds', 0) for x in statuses[label]),
            'executions': sum(x.get('executions', 0) for x in statuses[label]),
            'search_events': sum(x.get('search_event_count', 0) for x in statuses[label]),
            'search_available': platform == 'codex', **usage_totals(statuses[label]),
            'excluded': {s['episode_id']: s.get('failure', s['status']) for s in statuses[label] if s['status'] != 'completed'}})
        summaries[label] = result
    history_enabled = manifest.get('historical_comparison', (root / 'history').is_dir())
    history_notes = [
        'Current paper_code fits369 with all85 excluded; historical models could fit453, including other validation patients.',
        'Current24 commands/40 AMA research calls and persistent files vs historical4 commands/12 calls with fresh containers.',
        'Historical scores recomputed with current rules do not remove training-cohort overlap or cohort differences; overlap alone does not establish target-outcome leakage.',
    ] if history_enabled else ['Historical comparison disabled; no historical predictions or scores loaded.']
    if history_enabled:
        original = read_json(root / 'history/original-results-summary.json')['conditions']
        for condition in CONDITIONS:
            label = 'historical/' + condition
            predictions[label] = {}
            methods[label] = {}
            for eid in ids:
                decision = read_json(root / 'history' / condition / eid / 'decision.json')
                risk = (decision.get('answer') or {}).get('risk_730d')
                predictions[label][eid] = risk if valid_risk(risk) else None
                methods[label][eid] = {'reasoning_summary': decision.get('reasoning_summary')}
            summaries[label] = {**score_subset(dataset, ids, predictions[label], reference),
                'platform': 'historical', 'condition': condition, 'original_reported_metrics': original[condition],
                'original_metrics_file': str(root / 'history' / condition / 'original-metrics.json'),
                'elapsed_seconds': original[condition]['total_seconds'],
                'executions': original[condition]['executions'], 'search_available': False, 'search_events': 0,
                'reported_tokens': original[condition]['cost']['reported_tokens'],
                'token_usage_complete': original[condition]['cost']['model_calls_with_missing_token_usage'] == 0,
                'excluded': {e: 'invalid historical prediction' for e in ids if not valid_risk(predictions[label].get(e))}}
    paired = []
    for left, right in itertools.combinations(predictions, 2):
        common = [e for e in ids if valid_risk(predictions[left].get(e)) and valid_risk(predictions[right].get(e))]
        paired.append({'left': left, 'right': right, 'common_ids': common,
            'excluded': {e: {label: summaries[label].get('excluded', {}).get(e) for label in (left, right)
                             if not valid_risk(predictions[label].get(e))} for e in ids if e not in common},
            'left_metrics': score_subset(dataset, common, predictions[left], reference),
            'right_metrics': score_subset(dataset, common, predictions[right], reference)})
    common_all = [e for e in ids if all(valid_risk(p.get(e)) for p in predictions.values())]
    result = {'schema': 'ama-hcc-comparison-v1', 'endpoint_status': 'audit_pending',
              'experiment_sha256': _sha(root / 'experiment.json'), 'prediction_freeze_sha256': _sha(freeze_path),
              'n_planned': len(ids), 'episode_ids': ids, 'research_count': len(reference),
              'platforms': list(platforms), 'model_configuration': {k: manifest.get(k) for k in platforms},
              'historical_comparison': history_enabled,
              'c_index_definition': 'Recurrence event; competing death censored at death. Harrell730 and Uno use events strictly before730. Risk ties <=1e-8 receive half credit.',
              'uno_reference': 'Frozen current research cohort; reverse KM G(t), 1/G(t)^2, tau=730',
              'uno_censoring_steps': uno_censoring_steps(reference),
              'brier_definition': 'Frozen current CIF730 IPCW rules; competing death is outcome0, early censoring contributes0 to numerator and remains in denominator.',
              'summaries': summaries, 'paired': paired, 'common_all_ids': common_all,
              'common_all_metrics': {k: score_subset(dataset, common_all, p, reference) for k, p in predictions.items()},
              'interpretation': ['Small selected cohort, descriptive audit, no clinical validation or causal engine attribution.',
                  model_note,
                  *history_notes,
                  'Missing predictions are not imputed. Full-cohort metrics are undefined if any prediction is missing; paired subsets are exploratory.']}
    report = root / 'evaluation'
    report.mkdir(exist_ok=True)
    write_json(report / 'results.json', result)
    write_json(report / 'methods.json', methods)
    columns = ['group', 'completed', 'n', 'harrell_full', 'harrell_730', 'uno_730', 'ipcw_brier_730',
               'events_full', 'events_730', 'pairs_full', 'pairs_730', 'elapsed_seconds', 'executions', 'search_events',
               'reported_tokens', 'token_usage_complete', 'original_brier']
    rows = []
    for label, row in summaries.items():
        rows.append({'group': label, **{k: row.get(k) for k in columns if k in row},
            **{k: row[k]['value'] for k in ('harrell_full', 'harrell_730', 'uno_730')},
            'events_full': row['harrell_full']['events'], 'events_730': row['harrell_730']['events'],
            'pairs_full': row['harrell_full']['potential_comparable_pairs'], 'pairs_730': row['harrell_730']['potential_comparable_pairs'],
            'original_brier': row.get('original_reported_metrics', {}).get('full_population_brier')})
    with (report / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    with (report / 'patients.csv').open('w', newline='') as stream:
        deltas = [f'{platform}/{condition}-historical' for platform, condition in itertools.product(platforms, CONDITIONS)] if 'historical/target_only' in predictions else []
        writer = csv.DictWriter(stream, fieldnames=['episode_id', 'event', 'time_days', *predictions, *deltas]); writer.writeheader()
        for eid in ids:
            endpoint = dataset.targets[eid].turns['t1']['endpoint']
            row = {'episode_id': eid, 'event': endpoint['event'], 'time_days': endpoint['time_days'],
                   **{k: p.get(eid) for k, p in predictions.items()}}
            for label in deltas:
                current = label.removesuffix('-historical')
                old = predictions['historical/' + current.split('/')[1]].get(eid)
                now = predictions[current].get(eid)
                row[label] = now - old if valid_risk(now) and valid_risk(old) else None
            writer.writerow(row)
    def fmt(value):
        return '—' if value is None else f'{value:.4f}'
    lines = ['# HCC 历史17例复现实验（audit_pending）', '',
             f'计划 {len(ids)} 位患者 × 2组 × {len(platforms)}平台，共 {len(ids)*2*len(platforms)} 次；研究集固定 {len(reference)} 人。', '',
             '| 条件 | 完成 | Harrell完整 | Harrell730 | Uno730 | IPCW Brier730 | 历史原始Brier |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append('| ' + row['group'] + f" | {row['completed']}/{row['n']} | " +
                     ' | '.join(fmt(row[k]) for k in ('harrell_full', 'harrell_730', 'uno_730', 'ipcw_brier_730', 'original_brier')) + ' |')
    patient_note = '逐例风险和相对历史差值见 patients.csv。' if history_enabled else '逐例风险见 patients.csv；本批次未启用历史对照。'
    comparison_note = ('当前paper_code使用369人，历史为每例其余453人；运行预算、可用Python库和文件持久化也有变化。'
                       '历史预测的重新评分不会消除旧训练队列包含其他验证患者的差异。') if history_enabled else ''
    lines += ['', '复发为C-index事件，复发前死亡在死亡时点删失。Uno固定τ=730，删失分布只由当前研究集估计。辅助Brier沿用冻结的竞争风险规则；两种删失权重的定义不同。', '',
              '缺失预测不填补；完整队列分数留空。共同完成患者的逐对比较、患者ID和排除原因见 results.json。' + patient_note + '方法、训练ID与文献用途见 methods.json。', '',
              '| 条件 | 秒数 | 计算命令 | 搜索事件 | 已报告token | token完整 |', '|---|---:|---:|---:|---:|---|']
    for row in rows:
        lines.append(f"| {row['group']} | {row['elapsed_seconds']:.1f} | {row['executions']} | {row['search_events']} | {row['reported_tokens']} | {row['token_usage_complete']} |")
    lines += ['', model_note + comparison_note + '差异不能全部归因于agent实现。', '',
              '当前所有85位验证患者均排除于拟合和删失权重估计之外。研究端点仍为audit_pending，17例结果仅作描述性复现，不作临床有效性或显著性结论。', '']
    (report / 'README.md').write_text('\n'.join(lines))
    return {'report': str(report / 'README.md'), 'groups': len(summaries), 'patients': len(ids)}
