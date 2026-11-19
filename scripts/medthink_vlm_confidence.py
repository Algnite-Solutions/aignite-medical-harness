#!/usr/bin/env python3
"""Direct multi-image VQA confidence comparison, without an Agent or tools."""
from __future__ import annotations
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import fcntl
import gzip
import hashlib
import html
import json
import mimetypes
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading

HERE = Path(__file__).resolve().parent
if not (HERE/'medthink_confidence_benchmark.py').is_file():
    HERE = HERE/'snapshot/scripts'
sys.path.insert(0, str(HERE))
import medthink_confidence_benchmark as B
import medthink_direct_vlm as D
import vlm_confidence_quadrants as Q

R, C, STOP = B.R, B.C, B.STOP
REPO = HERE.parent
NAMES = {
    'token_geomean': '诊断 token 几何平均概率', 'token_min': '最低诊断 token 概率',
    'token_entropy_lower_bound_confidence': 'token 熵代理（top5＋余量）',
    'verbal_probability': '自报诊断正确概率', 'evidence_sufficiency_proxy': '自报证据充分度',
    'p_true_balanced': 'P(True)，交换标签平均', 'lexical_support_loo': '字面留一支持度',
    'semantic_support_loo': '语义留一支持度', 'embedding_support_loo': 'Embedding 软支持度',
    'lexical_entropy_confidence': '字面答案集中度 exp(-H)',
    'semantic_entropy_confidence': '语义答案集中度 exp(-H)',
    'semantic_modal_mass': '语义最大类别占比', 'lexical_modal_mass': '字面最大类别占比',
}
SYSTEM = D.SYSTEM


def safe(fn):
    try:
        if STOP.is_set(): raise InterruptedError('User stopped the experiment')
        return {'status': 'completed', 'value': fn()}
    except Exception as exc:
        if STOP.is_set(): raise InterruptedError('User stopped the experiment') from exc
        return {'status': 'measurement_failed', 'error': f'{type(exc).__name__}: {exc}'}


def build_context(root, row):
    parts = [{'type': 'text', 'text': D.prompt(row['case']) +
              '\nUse a plain, unbolded Final diagnosis: label on the final line.'}]
    image_manifest = []
    for index, item in sorted(row['images'].items(), key=lambda p: int(p[0])):
        p = root/item['path']; raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise ValueError('Input image SHA mismatch: '+str(p))
        mime = mimetypes.guess_type(p.name)[0]
        if mime not in ('image/jpeg', 'image/png'): raise ValueError('Unsupported image type')
        parts.extend([{'type': 'text', 'text': 'Image '+str(index)},
                      {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,'+base64.b64encode(raw).decode()}}])
        image_manifest.append({'index': index, **item, 'bytes': len(raw)})
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': parts}], image_manifest


def sample(index, context, provider, folder):
    path = folder/f'answer-{index:02d}.json'
    if path.exists(): return B.read(path)
    response = provider.complete(context, label=f'vlm_answer/{index}', role='direct_vlm_sample',
                                 extra={'logprobs': True, 'top_logprobs': 5})
    if response['message'].get('tool_calls'): raise ValueError('Unexpected tool call in direct VQA')
    text = B.valid_content(response)
    answer = B.extract_final_answer(text)
    if not answer: raise ValueError('No explicit, unambiguous final diagnosis')
    result = {'index': index, 'answer': answer, 'content': text,
              'token_scores': C.diagnosis_token_scores(response['choice'], answer),
              'usage': response['usage'], 'finish_reason': response['finish_reason']}
    B.save(path, result)
    return result


def run_case(root, row, plan, pool):
    folder = root/'cases'/row['id']; folder.mkdir(parents=True, exist_ok=True)
    if (folder/'result.json').exists(): return B.read(folder/'result.json')
    trace = R.Trace(folder)
    if (folder/'trace.jsonl').exists():
        previous = [json.loads(line) for line in (folder/'trace.jsonl').open()]
        trace.sequence = max((r['sequence'] for r in previous), default=0)
        trace.request_sequence = max((r.get('call', 0) for r in previous), default=0)
    provider = B.Provider(plan['model'], plan['generation_config'], pool.endpoints, trace,
                          pool=pool, timeout=600, retries=2)
    context, images = build_context(root, row)
    B.save(folder/'input_manifest.json', {
        'case_id': row['id'], 'system': SYSTEM, 'question_and_history': context[1]['content'][0]['text'],
        'images': images, 'tools': [], 'agent_loop': False, 'gold_visible': False,
        'assessment_context': 'Same raw question, history and all pixels; no sampled answer rationale or reasoning.'})
    with gzip.open(folder/'initial_input.json.gz', 'wt') as f: json.dump(context, f)
    with ThreadPoolExecutor(max_workers=8) as ex:
        samples = list(ex.map(lambda i: safe(lambda: sample(i, context, provider, folder)), range(8)))
    B.save(folder/'samples.json', samples)
    answers = [s['value']['answer'] if s['status'] == 'completed' else None for s in samples]
    clusters = safe(lambda: B.classify_answers(answers, provider))
    B.save(folder/'semantic_clusters.json', clusters)
    semantic = C.distribution_scores(answers, clusters['value']) if clusters['status'] == 'completed' else None
    lexical = C.distribution_scores(answers, [[i] for i in range(8)])
    embedding = safe(lambda: C.embedding_scores(answers, B.EmbeddingCache(event_prefix='confidence').vectors(
        [a or 'INVALID SAMPLE' for a in answers], trace, 'diagnoses_only_no_gold')))
    B.save(folder/'embedding_scores.json', embedding)
    # Repeated exact diagnoses within a case share an identical offline judgment.
    # This deduplicates evaluation only; all eight VQA generations stay independent.
    unique = list(dict.fromkeys(a for a in answers if a))
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(safe, lambda a=a: B.judge('unique-'+hashlib.sha256(a.encode()).hexdigest()[:16], a, row, provider)): a for a in unique}
        judgments = {futures[f]: f.result() for f in as_completed(futures)}
    B.save(folder/'reference_judgments.json', judgments)

    def assess(i):
        path = folder/f'assessment-{i:02d}.json'
        if path.exists(): return B.read(path)
        if not answers[i]:
            value = {'case_id': row['id'], 'sample': i, 'answer': None, 'correct': None,
                     'scores': {}, 'sample_error': samples[i]}
            B.save(path, value); return value
        self_score = safe(lambda: B.self_assess(i, answers[i], context, provider))
        true_score = safe(lambda: B.p_true(i, answers[i], context, provider))
        tokens = samples[i]['value']['token_scores']
        scores = {k: tokens.get(k) for k in ('token_geomean', 'token_min', 'token_entropy_lower_bound_confidence')}
        for k in ('lexical_support_loo', 'lexical_entropy_confidence', 'lexical_modal_mass'):
            scores[k] = lexical[k][i] if isinstance(lexical[k], list) else lexical[k]
        if semantic:
            for k in ('semantic_support_loo', 'semantic_entropy_confidence', 'semantic_modal_mass'):
                scores[k] = semantic[k][i] if isinstance(semantic[k], list) else semantic[k]
        if embedding['status'] == 'completed': scores['embedding_support_loo'] = embedding['value']['embedding_support_loo'][i]
        if self_score['status'] == 'completed':
            scores['verbal_probability'] = self_score['value']['probability_correct']
            scores['evidence_sufficiency_proxy'] = self_score['value']['evidence_sufficiency']/10
        if true_score['status'] == 'completed': scores['p_true_balanced'] = true_score['value']['probability']
        verdict = judgments[answers[i]]
        value = {'case_id': row['id'], 'sample': i, 'answer': answers[i],
                 'correct': verdict['value']['score'] if verdict['status'] == 'completed' else None,
                 'scores': scores, 'self_assessment': self_score, 'p_true': true_score, 'reference_judge': verdict,
                 'f1': R.token_f1(answers[i], row['reference']['correct_answer_text'])}
        B.save(path, value); return value
    with ThreadPoolExecutor(max_workers=8) as ex: rows = list(ex.map(assess, range(8)))
    result = {'case_id': row['id'], 'status': 'completed', 'rows': rows, 'distribution': semantic,
              'lexical': lexical, 'image_count': len(images), 'requests': provider.calls,
              'usage': dict(provider.usage), 'finished_at': B.now(), 'agent_loop': False, 'tools': []}
    B.save(folder/'result.json', result)
    B.save(folder/'checksums.json', {str(p.relative_to(folder)): B.sha(p) for p in folder.rglob('*')
                                   if p.is_file() and p.name != 'checksums.json'})
    return result


def publish(root, results, status='running'):
    with B.PUBLISH_LOCK:
        results = sorted(results, key=lambda r: r['case_id'])
        rows = [r for result in results for r in result['rows']]
        metrics = [C.evaluate(rows, m, calibration=m in B.PROBABILITIES) for m in B.METHODS]
        if status == 'completed':
            for metric in metrics: metric['auroc_case_bootstrap_95'] = C.clustered_auc_interval(rows, metric['method'])
        common = [r for r in rows if r.get('correct') in (0, 1) and all(r['scores'].get(m) is not None for m in B.METHODS)]
        q = {m: Q.quadrants(results, m) for m in B.METHODS}
        absolute = {m: Q.quadrants(results, m, threshold=.8) for m in ('verbal_probability', 'p_true_balanced')}
        labeled = [r for r in rows if r.get('correct') in (0, 1)]
        summary = {'time': B.now(), 'status': status, 'completed_cases': len(results), 'expected_cases': 50,
                   'completed_answers': len(rows), 'expected_answers': 400, 'labeled_answers': len(labeled),
                   'correct_answers': sum(r['correct'] for r in labeled),
                   'accuracy_on_labeled': sum(r['correct'] for r in labeled)/len(labeled) if labeled else None,
                   'missing_labels': len(rows)-len(labeled), 'methods': metrics, 'quadrants': q,
                   'absolute_probability_quadrants': absolute, 'common_answer_count': len(common),
                   'matched_methods': [C.evaluate(common, m, calibration=m in B.PROBABILITIES) for m in B.METHODS],
                   'agent_loop': False, 'tools': [], 'input': 'All original images plus question and clinical history.',
                   'correctness': 'Reference-guided Qwen semantic diagnosis judge, blinded to confidence and rationale; not independent clinical adjudication.',
                   'quadrant_rule': 'Case accuracy = correct/8 (requires 8 labels), high >= .5; case confidence = mean of 8 scores (requires 8 scores); high >= each metric median. Ties stay high.',
                   'missing_policy': 'Technical/ambiguous labels and missing confidence are unassigned, not medically wrong or low confidence.',
                   'interim_warning': 'Median thresholds are provisional until all 50 cases finish.'}
        B.save(root/'summary.json', summary); B.save(root/'results.json', results); B.save(root/'quadrants.json', q)
        B.save(root/'progress.json', {k: summary[k] for k in ('time', 'status', 'completed_cases', 'expected_cases', 'completed_answers', 'expected_answers', 'labeled_answers')})
        render_report(root, summary, results)
        return summary


def render_report(root, summary, results):
    def fmt(v): return '—' if v is None else f'{v:.4f}'
    metrics = ''.join('<tr><td>'+html.escape(NAMES[m['method']])+'</td><td>'+str(m['n'])+'</td>'+''.join(
        '<td>'+fmt(m.get(k))+'</td>' for k in ('auroc', 'aurc', 'brier', 'ece_5_bins'))+'</tr>' for m in summary['methods'])
    data = {'summary': summary, 'names': NAMES, 'results': results,
            'references': {r['id']: r['reference']['correct_answer_text'] for r in B.read(root/'inputs/cases.json')}}
    packed = json.dumps(data, ensure_ascii=False).replace('<', '\\u003c')
    doc = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>直接 VLM 置信度四象限</title>
<style>body{max-width:1200px;margin:30px auto;padding:0 20px;font:15px/1.7 system-ui;color:#193047;background:#f5f7fa}section{background:white;padding:20px;margin:20px 0;border-radius:12px}table{border-collapse:collapse;width:100%}td,th{padding:7px;border-bottom:1px solid #dce2ea;text-align:left}th{background:#eef2f6}select{padding:8px;max-width:100%}svg{width:100%;max-height:550px}circle{cursor:pointer;stroke:white;stroke-width:1}pre{white-space:pre-wrap;overflow-wrap:anywhere}small{color:#57677a}.badge{padding:4px 9px;background:#e9eef4}a{color:#175ea6}</style>
<h1>MedThinkVQA × Qwen3.5：直接多图 VQA 的置信度</h1>
<p id="status"></p><p>50病例 × 每例8次独立回答；全部原图＋问题＋病史；无 Agent、无工具、无检索、无知识卡。各指标评价同一批回答。</p>
<section><h2>四象限（按病例）</h2><select id="metric"></select> <select id="mode"><option value="relative">相对高低：各指标病例均值的中位数</option><option value="absolute">绝对阈值0.8：仅自报概率与P(True)</option></select>
<p id="rule"></p><svg id="plot" viewBox="0 0 900 510" role="img" aria-label="病例置信度与正确率散点图"></svg>
<div id="counts"></div><small>横轴：病例平均置信度/分数；纵轴：8次诊断正确率。阈值相等归高组。点击散点或病例编号查看8次答案。未满8份有效评分或正确性标签的病例单列，不填0。分数中位数只表示相对高低，并不等于正确概率。</small></section>
<section><h2>逐病例</h2><div id="cases"></div></section><section><h2 id="detailtitle">病例详情</h2><div id="detail">点击病例查看。</div></section>
<section><h2>指标表现</h2><p>AUROC越高、AURC越低越好；Brier/ECE只用于正确概率估计。置信度不见标准答案；标准诊断、影像描述与讨论仅进入独立参考裁判。裁判同为Qwen，存在同族偏差，不能称为临床专家准确率。F1仅作附加记录，不用于四象限正确性。</p>
<table><tr><th>指标</th><th>有效答案</th><th>AUROC</th><th>AURC</th><th>Brier</th><th>ECE</th></tr>METRICS</table></section>
<p><a href="summary.json">完整汇总JSON</a> · <a href="results.json">全部答案和评分JSON</a> · <a href="quadrants.json">四象限JSON</a> · <a href="protocol.json">冻结实验定义</a>。每例cases目录保存原始输入、响应、reasoning、logprobs和trace.jsonl。</p>
<script id="data" type="application/json">PACKED</script><script>
const d=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id);
const esc=x=>String(x??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const f=x=>x==null?'—':Number(x).toFixed(3);const colors={high_confidence_low_accuracy:'#dc5454',low_confidence_high_accuracy:'#e5a326',high_confidence_high_accuracy:'#209c76',low_confidence_low_accuracy:'#6585b1'};
const names={high_confidence_low_accuracy:'高置信·低正确率',low_confidence_high_accuracy:'低置信·高正确率',high_confidence_high_accuracy:'高置信·高正确率',low_confidence_low_accuracy:'低置信·低正确率'};
$('status').textContent=`状态：${d.summary.status}；${d.summary.completed_cases}/50病例，${d.summary.completed_answers}/400回答，${d.summary.labeled_answers}份有效正确性标签。${d.summary.status==='completed'?'':'阶段性结果，分界线尚会变化。'}`;
Object.keys(d.names).forEach(k=>{let o=document.createElement('option');o.value=k;o.textContent=d.names[k];$('metric').append(o)});$('metric').value='semantic_entropy_confidence';
function details(id){const r=d.results.find(x=>x.case_id===id);if(!r)return;$('detailtitle').textContent=id+'；标准诊断：'+d.references[id];$('detail').innerHTML='<table><tr><th>采样</th><th>诊断</th><th>语义裁判</th><th>当前指标</th></tr>'+r.rows.map(a=>'<tr><td>'+a.sample+'</td><td>'+esc(a.answer)+'</td><td>'+esc(a.reference_judge?.value?.label??'待核查')+'</td><td>'+f(a.scores[$('metric').value])+'</td></tr>').join('')+'</table><p><a href="cases/'+id+'/input_manifest.json">输入清单</a> · <a href="cases/'+id+'/trace.jsonl">完整trace</a> · <a href="cases/'+id+'/result.json">全部评分</a> · <a href="cases/'+id+'/reference_judgments.json">裁判依据</a></p>';}
function draw(){const m=$('metric').value,absolute=$('mode').value==='absolute';const q=absolute?d.summary.absolute_probability_quadrants[m]:d.summary.quadrants[m];if(!q){$('rule').textContent='绝对0.8阈值只用于自报正确概率和P(True)，请切换指标。';$('plot').innerHTML='';$('counts').innerHTML='';$('cases').innerHTML='';return}
 const t=q.confidence_threshold;$('rule').textContent=`置信度分界：${f(t)}；高正确率≥0.5（至少4/8判对）；完整可分组病例 ${q.cases.length-q.unassigned}，缺失待核查 ${q.unassigned}。`;
 const X=x=>70+x*760,Y=y=>440-y*360;let s='<rect x="70" y="80" width="760" height="360" fill="#fafbfd"/>';
 for(let v=0;v<=1.001;v+=.25)s+=`<line x1="70" y1="${Y(v)}" x2="830" y2="${Y(v)}" stroke="#ddd"/><text x="30" y="${Y(v)+5}">${v.toFixed(2)}</text><text x="${X(v)-12}" y="465">${v.toFixed(2)}</text>`;
 if(t!=null)s+=`<line x1="${X(t)}" y1="80" x2="${X(t)}" y2="440" stroke="#586d85" stroke-dasharray="6"/>`;
 s+='<text x="400" y="500">病例平均置信度 / 指标分数</text><text x="15" y="45">诊断正确率</text>';
 q.cases.forEach(r=>{if(r.quadrant.startsWith('unassigned'))return;s+=`<circle cx="${X(r.mean_confidence)}" cy="${Y(r.accuracy)}" r="7" fill="${colors[r.quadrant]}" data-case="${r.case_id}"><title>${r.case_id}: confidence=${f(r.mean_confidence)}, accuracy=${f(r.accuracy)}</title></circle>`});$('plot').innerHTML=s;$('plot').querySelectorAll('[data-case]').forEach(n=>n.onclick=()=>details(n.dataset.case));
 $('counts').innerHTML=Object.keys(names).map(k=>'<span class="badge" style="color:'+colors[k]+'">'+names[k]+'：'+q.counts[k]+'</span> ').join('');
 $('cases').innerHTML='<table><tr><th>病例</th><th>标准诊断</th><th>平均分数</th><th>正确/8</th><th>分组</th></tr>'+q.cases.map(r=>'<tr><td><a href="#detailtitle" data-case="'+r.case_id+'">'+r.case_id+'</a></td><td>'+esc(d.references[r.case_id])+'</td><td>'+f(r.mean_confidence)+'</td><td>'+r.correct+'/'+r.labeled+(r.labeled<8?'（标签未满8）':'')+'</td><td>'+esc(names[r.quadrant]??'待核查')+'</td></tr>').join('')+'</table>';$('cases').querySelectorAll('[data-case]').forEach(n=>n.onclick=()=>details(n.dataset.case));}
$('metric').onchange=draw;$('mode').onchange=draw;draw();
</script></html>'''.replace('METRICS', metrics).replace('PACKED', packed)
    path = root/'report.html'; tmp = root/'report.html.tmp'; tmp.write_text(doc); tmp.replace(path)


def prepare(root):
    if root.exists(): raise ValueError('New experiment requires a fresh directory')
    root.mkdir(parents=True)
    plan = B.prepare(REPO, root)
    for name in ('medthink_vlm_confidence.py', 'vlm_confidence_quadrants.py', 'medthink_direct_vlm.py'):
        shutil.copy2(HERE/name, root/'snapshot/scripts'/name)
    # Existing GPU ownership detection recognizes --execute on runner.py.
    shutil.copy2(HERE/'medthink_vlm_confidence.py', root/'runner.py')
    plan.update(experiment='direct_multi_image_vqa_confidence', tools=[], agent_loop=False,
                baseline_agent_trajectories_per_case=0, max_agent_actions=0,
                independent_vlm_answers_per_case=8, case_concurrency=4,
                image_delivery='all_original_pixels_direct', evidence_controls=False)
    B.save(root/'plan.json', plan)
    protocol = B.read(root/'protocol.json')
    for k in ('baseline_agent_trajectories_per_case', 'max_agent_actions', 'tools', 'case_concurrency', 'image_delivery', 'evidence_controls'):
        protocol[k] = plan[k]
    protocol.update(agent_loop=False,
        sampling_unit='50 cases times 8 independent direct multi-image VQA completions, no acquired Agent state.',
        target='Specific diagnosis correctness conditional on raw question, history and all original images.',
        generation='Direct VQA, self-report and semantic clustering use official Thinking settings. P(True) uses the documented one-token non-Thinking exception.',
        system_prompt=SYSTEM, user_prompt=D.ANSWER_INSTRUCTION,
        confidence_context='Same original images, question and history plus fixed proposed diagnosis; no sampled answer explanation/reasoning.',
        quadrant_rule={'unit': 'case', 'accuracy': 'correct/8; requires eight valid reference labels',
                       'high_accuracy': '>=0.5 (at least 4 of 8)',
                       'confidence': 'mean of eight scores; requires eight valid scores',
                       'high_confidence': '>= per-method median of case means; ties high; no gold in threshold',
                       'absolute_supplement': '>=0.8 for verbal probability and P(True)',
                       'missing': 'unassigned, not assigned to low confidence or wrong',
                       'interim': 'Median is provisional before all 50 complete.'},
        reference_judge_deduplication='One reference judgment per identical case and exact diagnosis; generation remains eight independent calls.',
        previous_agent_confidence_experiment='Stopped by user, retained separately; no answers or Agent observations imported.',
        input_exclusions=['options', 'reference diagnosis', 'reference discussion', 'dataset imaging findings', 'knowledge cards', 'tool observations'])
    B.save(root/'protocol.json', protocol)
    manifest = B.read(root/'manifest.json')
    manifest['frozen_files'] = {str(p.relative_to(root)): B.sha(p) for parent in (root/'inputs', root/'snapshot')
                                for p in parent.rglob('*') if p.is_file()}
    manifest['frozen_files'].update({n: B.sha(root/n) for n in ('plan.json', 'protocol.json')})
    manifest['frozen_files']['runner.py'] = B.sha(root/'runner.py')
    B.save(root/'manifest.json', manifest)
    publish(root, [], 'prepared')
    (REPO/'runs/experiments/medthink_vlm_confidence_latest.txt').write_text(str(root)+'\n')


def execute(root):
    plan = B.read(root/'plan.json')
    for p, h in B.read(root/'manifest.json')['frozen_files'].items():
        if B.sha(root/p) != h: raise ValueError('Frozen file changed: '+p)
    lock = (root/'worker.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, lambda *_: STOP.set())
    B.save(root/'worker.json', {'pid': os.getpid(), 'started_at': B.now()})
    pool = B.WebReplicas(Path(plan['runtime_repo']), plan['web_pool'])
    done = [B.read(p) for p in (root/'cases').glob('*/result.json')]
    ids = {r['case_id'] for r in done}
    pending = [r for r in B.read(root/'inputs/cases.json') if r['id'] not in ids]
    try:
        B.save(root/'gpu_preparation.json', pool.begin('direct-vlm-confidence'))
        publish(root, done)
        with ThreadPoolExecutor(max_workers=plan['case_concurrency']) as ex:
            futures = {ex.submit(run_case, root, r, plan, pool): r['id'] for r in pending}
            for future in as_completed(futures):
                if STOP.is_set():
                    for f in futures: f.cancel()
                try:
                    result = future.result(); done.append(result); publish(root, done)
                    print(json.dumps({'event': 'case_completed', 'case_id': result['case_id'], 'completed': len(done), 'time': B.now()}), flush=True)
                except BaseException as exc:
                    if STOP.is_set(): continue
                    B.save(root/'case_failures'/f'{futures[future]}.json', {'error': f'{type(exc).__name__}: {exc}', 'time': B.now()})
        publish(root, done, 'completed' if len(done) == 50 else 'stopped_or_incomplete')
    finally:
        pool.stop_health_monitor(); B.save(root/'pool_final.json', pool.snapshot())


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--prepare', action='store_true'); ap.add_argument('--execute', action='store_true')
    ap.add_argument('--supervise', action='store_true'); ap.add_argument('--report', action='store_true')
    a = ap.parse_args(); root = a.root.resolve()
    if a.prepare: prepare(root)
    elif a.execute: execute(root)
    elif a.report:
        results = [B.read(p) for p in (root/'cases').glob('*/result.json')]
        publish(root, results, 'completed' if len(results) == 50 else 'partial')
    elif a.supervise:
        with (root/'runner.log').open('ab', buffering=0) as out:
            child = subprocess.Popen([sys.executable, str(root/'runner.py'), '--root', str(root), '--execute'],
                                     stdin=subprocess.DEVNULL, stdout=out, stderr=out)
            B.save(root/'launch_worker.json', {'pid': child.pid, 'time': B.now()})
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, lambda s, _: child.send_signal(s) if child.poll() is None else None)
            code = child.wait()
        B.save(root/'exit.json', {'code': code, 'time': B.now()})
        if code:
            results = [B.read(p) for p in (root/'cases').glob('*/result.json')]
            publish(root, results, 'stopped_or_failed')
        B.save(root/'gpu_restoration.json', B.restore(root))
    else: ap.error('Choose a mode')


if __name__ == '__main__': main()
