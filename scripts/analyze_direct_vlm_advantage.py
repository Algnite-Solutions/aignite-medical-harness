"""Read-only analysis of the saved500-case comparison and evidence bottlenecks."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_evidence_aggregation import compare
from build_direct_agent_case_study import REVIEWS


def run(repo, out):
    repo, out = Path(repo).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    sources = {}
    def load(path):
        path = Path(path)
        raw = path.read_bytes()
        sources[str(path)] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    root = repo / 'runs/experiments'
    parent = root / 'medthink500_expert_confidence_pass1_20261103_165622'
    control = root / 'medthink500_direct_and_hidden_confidence_20261103_174756'
    fusion = root / 'medthink500_evidence_aggregation_v2_20261103_1856'
    groups = {'with_confidence': []}
    for row in load(parent / 'results.json'):
        repair = control / 'parent_judge_repairs' / row['case_id'] / 'judgment.json'
        groups['with_confidence'].append({**row, 'judge': load(repair) if repair.exists() else row['judge']})
    rows = load(control / 'results.json')
    groups['direct_vlm'] = [r for r in rows if r['arm'] == 'direct_vlm']
    groups['hidden_confidence'] = [r for r in rows if r['arm'] == 'agent_no_confidence']
    groups['ds_fusion'] = load(fusion / 'results.json')
    cases = {r['case_id']: r for r in load(parent / 'cases.json')}
    maps = {name: {r['case_id']: r for r in values} for name, values in groups.items()}
    assert all(len(r) == 500 and set(r) == set(cases) for r in maps.values())
    assert all(len({m[k]['reference'] for m in maps.values()}) == 1 for k in cases)
    comparisons = {name: compare(maps['direct_vlm'], group, seed=20261104)
                   for name, group in maps.items() if name != 'direct_vlm'}
    ranked = sorted(comparisons, key=lambda k: comparisons[k]['exact_mcnemar_two_sided_p'])
    previous = 0.
    for i, key in enumerate(ranked):
        previous = max(previous, min(1., (len(ranked) - i) * comparisons[key]['exact_mcnemar_two_sided_p']))
        comparisons[key]['holm_p_three_comparisons'] = previous
    summaries = {}
    details = {}
    for name, rows in groups.items():
        metrics = []
        for row in rows:
            n = len(cases[row['case_id']]['images'])
            seen = set(row.get('images_read', []))
            assert seen <= {f'image-{i+1}' for i in range(n)}
            metrics.append({'case_id': row['case_id'], 'correct': row['judge']['score'],
                'judge_status': row['judge']['status'], 'image_count': n,
                'images_read': n if name == 'direct_vlm' else len(seen),
                'coverage': 1. if name == 'direct_vlm' else len(seen) / n,
                'main_responses': row.get('main_responses', 0),
                'tool_errors': row.get('tool_errors', 0),
                'main_truncations': row.get('main_truncations', 0),
                'tool_calls': row.get('tool_call_count', 0), 'failure': row.get('failure')})
        details[name] = metrics
        summaries[name] = {'cases': len(rows), 'correct': sum(r['judge']['score'] for r in rows),
            'pass_at_1': statistics.mean(r['judge']['score'] for r in rows),
            'mean_f1': statistics.mean(r['f1'] for r in rows),
            'median_image_coverage': statistics.median(r['coverage'] for r in metrics),
            'mean_image_coverage': statistics.mean(r['coverage'] for r in metrics),
            'cases_not_all_images_read': sum(r['coverage'] < 1 for r in metrics),
            'main_length_truncations': sum(r['main_truncations'] for r in metrics),
            'cases_at32_main_responses': sum(r['main_responses'] >= 32 for r in metrics),
            'tool_calls': sum(r['tool_calls'] for r in metrics),
            'tool_errors': sum(r['tool_errors'] for r in metrics),
            'judge_status': dict(Counter(r['judge']['status'] for r in rows))}
    direct_only = [key for key in cases if maps['direct_vlm'][key]['judge']['score'] == 1
                   and maps['with_confidence'][key]['judge']['score'] == 0]
    direct_only_metrics = [r for r in details['with_confidence'] if r['case_id'] in direct_only]
    selected = {int(k.rsplit('-', 1)[1]): REVIEWS[int(k.rsplit('-', 1)[1])]
                for k in direct_only if int(k.rsplit('-', 1)[1]) in REVIEWS}
    confidence = []
    for row in groups['with_confidence']:
        path = Path(row['run_dir']) / 'trace.jsonl'
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        values = []
        for line in path.read_text().splitlines():
            e = json.loads(line)
            if e.get('kind') != 'tool_result' or not e.get('name', '').endswith('_expert_with_confidence'):
                continue
            c = (e.get('metadata') or {}).get('confidence')
            if type(c) in (int, float) and 0 <= c <= 1:
                values.append(c)
        confidence.append({'case_id': row['case_id'], 'final_correct': row['judge']['score'],
            'number_of_scored_observations': len(values), 'max_tool_confidence': max(values) if values else None,
            'mean_tool_confidence': statistics.mean(values) if values else None})
    high = [r for r in confidence if r['max_tool_confidence'] is not None and r['max_tool_confidence'] >= .9]
    observation_association = {'cases_with_at_least_one_tool_score_at_least_0_9': len(high),
        'final_correct_in_those_cases': sum(r['final_correct'] for r in high),
        'final_accuracy_in_those_cases': statistics.mean(r['final_correct'] for r in high) if high else None,
        'warning': 'These scores target individual tool answers, not the final diagnosis. This association is not a tool-answer calibration test and is confounded by number/type of queried observations.'}
    findings = {'direct_only_cases': len(direct_only), 'direct_only_cases_with_unread_images': sum(r['coverage'] < 1 for r in direct_only_metrics),
        'direct_only_median_image_coverage': statistics.median(r['coverage'] for r in direct_only_metrics),
        'prior_detailed_case_reviews_used': len(selected), 'prior_reviews_are_selected_examples_not_prevalence_estimates': True,
        'confidence_to_final_outcome_association': observation_association}
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'groups': summaries, 'paired_comparisons': comparisons,
        'findings': findings, 'source_case_ids': sorted(cases), 'network_calls': 0, 'model_calls': 0,
        'raw_judgments_preserved': True, 'source_sha256_unchanged': True,
        'limitations': ['Same Qwen judge; strict diagnosis specificity and occasional conflicting equivalence labels.',
            'Same-case independent stochastic trajectories, not identical random seeds or a single-component causal experiment.',
            'All500 test cases previously inspected; this is exploratory analysis, not untouched validation.',
            'The direct model sees all original images; the Agent acquires single-image text summaries. Information access differs.']}
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in sources.items())
    for name, value in [('summary.json', result), ('coverage_per_case.json', details),
                        ('tool_confidence_to_final_outcome.json', confidence), ('source_checksums.json', sources)]:
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    esc = lambda x: html.escape(str(x))
    names = {'direct_vlm': '直接VLM', 'with_confidence': '带置信度Agent', 'hidden_confidence': '隐藏置信度Agent', 'ds_fusion': 'D-S融合Agent'}
    table = ''.join(f'<tr><td>{names[k]}</td><td>{v["correct"]}/500</td><td>{v["pass_at_1"]:.1%}</td><td>{v["mean_f1"]:.4f}</td><td>{v["median_image_coverage"]:.1%}</td><td>{v["cases_not_all_images_read"]}</td></tr>'
                    for k, v in summaries.items())
    paired = ''.join(f'<tr><td>{names[k]}</td><td>{v["wins"]}/{v["losses"]}</td><td>{v["pass_at_1_difference"]:+.1%}</td><td>{v["exact_mcnemar_two_sided_p"]:.4f}</td><td>{v["holm_p_three_comparisons"]:.4f}</td></tr>' for k, v in comparisons.items())
    cards = ''
    for n in (40, 90, 92, 200, 225, 260, 104):
        review = selected.get(n)
        if not review:
            continue
        key = f'medthink-test-{n:06d}'
        cards += f'<details><summary>病例{n:03d}：{esc(review["title"])}</summary><p>标准答案：{esc(cases[key]["reference"]["correct_answer_text"])}</p><p>直接VLM：{esc(maps["direct_vlm"][key]["prediction"])}</p><p>Agent：{esc(maps["with_confidence"][key]["prediction"])}</p><p>{esc(review["chain"])}</p><p>{esc(review["interpretation"])}</p><p class="note">{esc(review["limit"])}</p></details>'
    a = summaries['with_confidence']
    text = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>为什么直接VLM数值最高</title>
<style>body{{max-width:1150px;margin:36px auto;padding:0 24px;font:16px/1.8 system-ui;color:#26364e}}table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{border:1px solid #d6deea;padding:10px;text-align:left}}details{{padding:16px;background:#f1f5fb;margin:12px 0}}summary{{cursor:pointer;font-weight:600}}.note{{background:#fff1cc;padding:15px}}code{{overflow-wrap:anywhere}}</style>
<h1>为什么直接VLM的数值最高</h1><p class="note">当前证据首先支持信息流与证据使用存在瓶颈。它不支持“Agent架构必然更差”或“置信度一定没有用”。没有重跑任何已有诊断，也没有改原始裁判。</p>
<h2>同样500例的实际对照</h2><table><tr><th>方法</th><th>正确</th><th>pass@1</th><th>F1</th><th>图片覆盖中位数</th><th>未读全病例</th></tr>{table}</table>
<p>直接VLM一次看到全部原图和病史；Agent只收到图片ID，通过单图视觉工具获得文字，再由另一次模型调用整合。相同底座不代表相同信息：Agent多了一次有损转述，并自主决定哪些图片不读。所有工具仍使用同一个Qwen，未引入外部的新证据。</p>
<h2>数值优势与统计限度</h2><table><tr><th>直接VLM相对</th><th>仅直接对／仅对照对</th><th>正确率差</th><th>原始McNemar p</th><th>三项Holm校正p</th></tr>{paired}</table><p>直接VLM数值最高，但三项比较校正后均未达到0.05。500例已经被查看，同Qwen裁判也有噪声；这些是探索性差异，不能声称已经证明普遍优势。</p>
<h2>最主要的机制</h2><ol>
<li><b>证据不完整与有损转述。</b>直接组对、带置信度组错的{len(direct_only)}例中，{findings['direct_only_cases_with_unread_images']}例Agent未读完全部图；图片覆盖中位数{findings['direct_only_median_image_coverage']:.1%}。这揭示可疑通道损失，但并不单独证明多看图就会修复。病例200看完全部图片仍答错。</li>
<li><b>工具的回答目标过窄。</b>原500例工具只接收到局部query与单张图，完整病史和安全子模态没有自动传给视觉专家；它容易围绕主Agent最初的假设回答，随后错误解释被反复强化。</li>
<li><b>置信度对应的事件与最终诊断不一致。</b>头学习的是“这次工具回答是否正确”的估计；它没有直接看到原图，也不是整例诊断正确概率。正确地说“这张胸部CT不能评价颅内病变”，或者“未见骨折”，可以有高分，却未必能区分最终病因。跨领域、自由问答和多图诊断也超出了原单图任务的校准范围。</li>
<li><b>证据已出现，主Agent仍可能取舍错误。</b>时序、解剖定位、示意图和正确候选都可能在最后整合时丢失。D-S把单条回答分数转成诊断证据质量是一项额外假设；同图去重也不能使不同图片／同一模型的错误变得独立。严谨的公式不能自动修复错误输入。</li>
<li><b>裁判并非无噪声。</b>病例104的两组核心疾病表述相同却被判成相反标签；另有并列备选和诊断具体程度边界。不能把所有表面胜负都当成视觉能力差异。</li></ol>
<p>本组主Agent长度截断为{a['main_length_truncations']}次，达到32次主响应的病例为{a['cases_at32_main_responses']}例；{a['tool_calls']}次工具调用中记录{a['tool_errors']}次错误。因此，目前不能把总体差距主要解释成温度、生成长度或工具全面不可用。</p>
<p>至少出现一次工具分数≥0.9的病例有{len(high)}例，其中最终诊断正确{observation_association['final_correct_in_those_cases']}例。这里比较的是两个不同目标，不能据此计算工具回答自身的校准误差，也不能把这些高分理解为整例诊断已有90%把握。</p>
<h2>可复核案例</h2><p>以下是既有轨迹的选定问题示例，结合原始答案／工具文本和数据集来源信息作事后分析。来源图注未进入生成输入；示例不用于估计总体错误类型比例。</p>{cards}
<h2>后续改进应检验什么</h2><p>先让相同视觉工具保留原始病史、安全子模态及联合视图，再把评分目标对齐到“完整病例的候选诊断”，同时保留不带分数和均匀选择的同预算对照。应比较同一候选池内的加权／均匀选择，区别额外采样收益和置信度收益。跨模态分数仍需单独验证；不堆叠病例规则，也不预设新方法必然提升。</p>
<p>新的完整诊断MBR实验此前被实例释放打断，目前不足以给出完整成绩。已完成的开发100例中，同一批直接VLM为31%，联合读图无置信度Agent为28–29%（一例待判）；这属于另一批病例，不能与本表500例横向计算提升。独立200例验证仍未使用。</p>
<p><a href="summary.json">完整统计</a> · <a href="coverage_per_case.json">逐例图片覆盖</a> · <a href="tool_confidence_to_final_outcome.json">工具分数与最终结局</a> · <a href="source_checksums.json">来源校验</a></p></html>'''
    (out / 'index.html').write_text(text)
    return {'summary': summaries, 'findings': findings, 'paired': {k: {f: v[f] for f in ('wins', 'losses', 'holm_p_three_comparisons')} for k, v in comparisons.items()}}


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--repo', type=Path, default=Path.cwd())
    a = p.parse_args()
    print(json.dumps(run(a.repo, a.out), ensure_ascii=False))
