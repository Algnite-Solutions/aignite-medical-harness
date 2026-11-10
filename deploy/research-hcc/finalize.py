"""Post-freeze reporting and record inventory; does not alter predictions or run agents."""
from __future__ import annotations
import argparse, collections, csv, datetime, fcntl, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

def read(p):
    return json.loads(p.read_text())

def write(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def fmt(value):
    return '—' if value is None else f'{value:.4f}'

def failure_kind(status, stderr, *, abstention=None):
    if status['status'] == 'completed':
        return None
    if 'system tunnel is unavailable' in stderr:
        return 'managed_tunnel_unavailable'
    if status.get('timed_out'):
        return 'case_deadline'
    if status['status'] == 'interrupted':
        return 'interrupted'
    if abstention is not None:
        return 'model_abstention'
    failure = status.get('failure', '')
    if any(t in failure for t in ('artifact', 'prediction', 'Decision', 'final risk', 'literature', 'fitting population')):
        return 'output_contract'
    return 'platform_or_model_failure'

def finalize(root):
    frozen = read(root / 'predictions-frozen.json')
    for name, digest in frozen['files'].items():
        if sha(root / name) != digest:
            raise ValueError('Frozen prediction drift: ' + name)
    result = read(root / 'evaluation/results.json')
    if result['prediction_freeze_sha256'] != sha(root / 'predictions-frozen.json'):
        raise ValueError('Evaluation is not bound to this prediction freeze')
    manifest = read(root / 'experiment.json')
    rows = []
    searches = []
    for item in manifest['order']:
        attempt = root / 'attempts' / item['key']
        status = read(attempt / 'status.json')
        stderr_path = attempt / 'stderr.txt'
        stderr = stderr_path.read_text(errors='replace') if stderr_path.exists() else ''
        abstention = None
        if status['status'] != 'completed' and item['platform'] == 'ama':
            for path in sorted(attempt.glob('native/*/decisions.jsonl')):
                for line in path.read_text().splitlines():
                    decision = json.loads(line).get('decision')
                    if isinstance(decision, dict) and 'answer' in decision and decision['answer'] is None:
                        abstention = {'reasoning_summary': decision.get('reasoning_summary'),
                                      'source': str(path.relative_to(root)), 'sha256': sha(path)}
        row = {k: status.get(k) for k in ('episode_id','platform','condition','status','failure','elapsed_seconds',
                    'timed_out','returncode','executions','successful_executions','model_calls','model_calls_status',
                    'search_event_count','search_count','native_command_requests','usage_complete')}
        row['failure_category'] = failure_kind(status, stderr, abstention=abstention)
        row['abstention'] = abstention
        row['status_sha256'] = sha(attempt / 'status.json')
        row['stderr_sha256'] = sha(stderr_path) if stderr_path.exists() else None
        row['over_command_budget'] = (status.get('executions') or 0) > 24
        row['over_case_budget'] = (status.get('elapsed_seconds') or 0) > 900
        rows.append(row)
        # CLI display events may shorten queries. Preserve exact native web calls
        # alongside display summaries, including their original source timestamps.
        if item['platform'] == 'codex':
            records = []
            for path in sorted(attempt.glob('native-session-*.jsonl')):
                for line in path.read_text().splitlines():
                    entry = json.loads(line)
                    payload = entry.get('payload', {})
                    source = payload.get('input', '') or payload.get('arguments', '')
                    name = payload.get('name', '')
                    if entry.get('type') == 'response_item' and (
                        'web__run' in source or name in ('web.run', 'web__run')):
                        records.append({'timestamp': entry.get('timestamp'), 'source': str(path.relative_to(root)),
                                        'payload': payload})
            searches.append({'episode_id':item['episode_id'], 'condition':item['condition'],
                             'display_summary':read(attempt/'search-summary.json') if (attempt/'search-summary.json').exists() else None,
                             'native_web_calls':records})
    report = root / 'evaluation'
    write(report / 'operations.json', {'schema':'hcc-postfreeze-operations-v1',
        'experiment_sha256':sha(root/'experiment.json'), 'prediction_freeze_sha256':sha(root/'predictions-frozen.json'),
        'results_sha256':sha(report/'results.json'), 'attempts':rows,
        'failure_category_note':'Categories describe observed execution or output-contract failures; original status and stderr are retained unchanged.'})
    write(report / 'search-provenance.json', searches)
    pair_columns = ['left','right','common_n','group','harrell_full','harrell_730','uno_730','ipcw_brier_730','events_full','events_730','pairs_full','pairs_730']
    with (report/'paired-summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=pair_columns);writer.writeheader()
        for pair in result['paired']:
            for side in ('left','right'):
                score=pair[side+'_metrics']
                writer.writerow({'left':pair['left'],'right':pair['right'],'common_n':len(pair['common_ids']),
                    'group':pair[side],**{k:score[k]['value'] for k in ('harrell_full','harrell_730','uno_730')},
                    'ipcw_brier_730':score['ipcw_brier_730'],'events_full':score['harrell_full']['events'],
                    'events_730':score['harrell_730']['events'],'pairs_full':score['harrell_full']['comparable_pairs'],
                    'pairs_730':score['harrell_730']['comparable_pairs']})
    counts=collections.Counter(r['status'] for r in rows)
    lines=['# 运行审计与共同完成患者比较（audit_pending）','',
        f"{len(rows)}个组合均已结束；完成 {counts['completed']}，失败 {counts['failed']}，中断 {counts['interrupted']}。每个组合只尝试一次。",'',
        f"下表使用全部{len(result['summaries'])}组均有预测的共同患者，便于描述性比较；该子集由完成情况决定，不能替代完整{result['n_planned']}例的完成率。完整队列结果见 README.md，所有逐对共同集见 paired-summary.csv，ID与排除原因见 results.json。",'',
        '| 条件 | 共同人数 | Harrell完整 | Harrell730 | Uno730 | IPCW Brier730 |',
        '|---|---:|---:|---:|---:|---:|']
    for label, score in result['common_all_metrics'].items():
        values=[score[k]['value'] for k in ('harrell_full','harrell_730','uno_730')]+[score['ipcw_brier_730']]
        lines.append('| '+label+f" | {score['n']} | "+' | '.join(fmt(v) for v in values)+' |')
    lines+=['','## 失败类型','', '| 平台与条件 | 原因类别 | 次数 |','|---|---|---:|']
    for (platform,condition,kind),n in sorted(collections.Counter((r['platform'],r['condition'],r['failure_category']) for r in rows if r['failure_category']).items()):
        lines.append(f'| {platform}/{condition} | {kind} | {n} |')
    if any(r['failure_category']=='managed_tunnel_unavailable' for r in rows):
        lines+=['','managed_tunnel_unavailable 表示受管入口在该次启动时不可用，未能进入模型实验；入口随后恢复。该失败保留，没有重试。']
    if any(r['failure_category']=='model_abstention' for r in rows):
        lines+=['','model_abstention 表示模型明确返回空答案，未提交数值预测；这与提交格式错误不同。原始弃权理由、来源和哈希见 operations.json，不将已执行计算视为有效预测。']
    search_note = ('Codex完整原生网页调用与展示层搜索摘要另存 search-provenance.json。展示层事件可能缩写查询；完整查询以原生轨迹为准。'
                   if searches else '本批次仅运行AMA，无网页搜索。')
    lines+=['','output_contract 表示已运行但输出未通过预先冻结的一致性或记录要求；case_deadline 表示达到单例时限。详细原始原因与日志哈希见 operations.json。',
        '',f"命令超限标记：{sum(r['over_command_budget'] for r in rows)}；总耗时超过900秒标记：{sum(r['over_case_budget'] for r in rows)}。",'',
        search_note + '模型、搜索能力、研究集与历史队列、运行预算变化均须纳入解释。','',
        '本审计仅由冻结后的输出派生，不改变预测、原始失败记录或评分规则。病例级原始文件留在本NAS数据目录。','']
    (report/'operations.md').write_text('\n'.join(lines))
    (root/'verification').mkdir(exist_ok=True)
    archived_script = root/'verification/finalize.py'
    if Path(__file__).resolve() != archived_script.resolve():
        shutil.copyfile(__file__,archived_script)
    inventory={}
    skipped=0
    for p in sorted(root.rglob('*')):
        if p.name.startswith('._'):
            skipped+=1;continue
        if p.name in ('archive-manifest.json','archive-manifest.sha256'):
            continue
        rel=str(p.relative_to(root))
        if p.is_symlink():
            inventory[rel]={'symlink':os.readlink(p)}
        elif p.is_file():
            inventory[rel]={'bytes':p.stat().st_size,'sha256':sha(p)}
    write(root/'archive-manifest.json',{'schema':'hcc-record-inventory-v1','created_at':datetime.datetime.now(datetime.UTC).isoformat(),
        'appledouble_metadata_files_omitted':skipped,'files':inventory})
    (root/'archive-manifest.sha256').write_text(sha(root/'archive-manifest.json')+'  archive-manifest.json\n')
    print(json.dumps({'report':str(report/'README.md'),'operations':str(report/'operations.md'),
                      'terminal':len(rows),'counts':dict(counts),'archived_files':len(inventory)},ensure_ascii=False),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--experiment',type=Path,required=True)
    ap.add_argument('--watch',action='store_true');ap.add_argument('--evaluate',action='store_true')
    a=ap.parse_args();root=a.experiment.resolve()
    if a.watch:
        while True:
            with (root/'batch.lock').open('a+') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:
                    fcntl.flock(f,fcntl.LOCK_UN)
                    if (root/'predictions-frozen.json').exists():break
                    raise RuntimeError('Batch stopped before prediction freeze; inspect and resume only unstarted cases')
            time.sleep(10)
    if not (root/'predictions-frozen.json').exists():raise ValueError('Predictions not frozen')
    if a.evaluate:
        subprocess.run([sys.executable,'-m','ama.hcc_experiment','evaluate','--experiment',str(root)],check=True)
    finalize(root)

if __name__=='__main__':main()
