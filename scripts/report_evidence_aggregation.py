"""Read-only matched comparisons. Never selects/re-generates model answers."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import html
import json
import math
from pathlib import Path
import random
from datetime import datetime,timezone


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact_mcnemar(wins,losses):
    n=wins+losses
    if not n:return 1.
    # Integer arithmetic avoids binomial underflow; two-sided exact sign/McNemar.
    return min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/(2**n))


def compare(a,b,seed=20261103):
    keys=sorted(set(a)&set(b));pairs=[(a[k],b[k]) for k in keys]
    wins=sum(x['judge']['score']>y['judge']['score'] for x,y in pairs)
    losses=sum(x['judge']['score']<y['judge']['score'] for x,y in pairs)
    delta=[x['judge']['score']-y['judge']['score'] for x,y in pairs]
    fdelta=[x['f1']-y['f1'] for x,y in pairs]
    rng=random.Random(seed);n=len(pairs)
    distributions=[[],[]]
    if n:
        for _ in range(10000):
            indices=[rng.randrange(n) for _ in range(n)]
            distributions[0].append(sum(delta[i] for i in indices)/n)
            distributions[1].append(sum(fdelta[i] for i in indices)/n)
    for values in distributions:values.sort()
    ci=lambda v:[v[249],v[9749]] if v else None
    return {'matched_cases':n,'wins':wins,'losses':losses,'ties':n-wins-losses,
            'pass_at_1_difference':sum(delta)/n if n else None,
            'mean_f1_difference':sum(fdelta)/n if n else None,
            'pass_difference_case_bootstrap_95ci':ci(distributions[0]),
            'f1_difference_case_bootstrap_95ci':ci(distributions[1]),
            'exact_mcnemar_two_sided_p':exact_mcnemar(wins,losses),'case_ids':keys}


def build(root,controls,parent,out):
    root,controls,parent,out=map(lambda p:Path(p).resolve(),(root,controls,parent,out));out.mkdir(parents=True,exist_ok=True)
    sources={};groups={}
    def load(path):
        sources[str(path)]=sha(path)
        return read(path)
    if (root/'results.json').exists():groups['融合Agent']={r['case_id']:r for r in load(root/'results.json')}
    else:groups['融合Agent']={}
    for arm,name in [('direct_vlm','直接VLM'),('agent_no_confidence','隐藏置信度Agent')]:
        groups[name]={r['case_id']:r for r in load(controls/'results.json') if r['arm']==arm}
    original=load(parent/'results.json');effective=[]
    for row in original:
        repair=controls/'parent_judge_repairs'/row['case_id']/'judgment.json'
        effective.append({**row,'judge':load(repair) if repair.exists() else row['judge']})
    groups['原带置信度Agent']={r['case_id']:r for r in effective}
    common=set.intersection(*(set(rows) for rows in groups.values()))
    summary={}
    for name,rows in groups.items():
        aligned=[rows[key] for key in sorted(common)];n=len(aligned)
        summary[name]={'total_completed':len(rows),'matched_cases':n,
            'correct':sum(r['judge']['score'] for r in aligned),
            'pass_at_1':sum(r['judge']['score'] for r in aligned)/n if n else None,
            'mean_f1':sum(r['f1'] for r in aligned)/n if n else None,
            'judge_status':dict(Counter(r['judge']['status'] for r in aligned)),
            'generation_failures':sum(bool(r.get('failure')) for r in aligned)}
    comparisons={name:compare(groups['融合Agent'],groups[name]) for name in ('直接VLM','隐藏置信度Agent')}
    ordered=sorted(comparisons,key=lambda name:comparisons[name]['exact_mcnemar_two_sided_p'])
    largest=0.
    for i,name in enumerate(ordered):
        largest=max(largest,min(1.,(2-i)*comparisons[name]['exact_mcnemar_two_sided_p']))
        comparisons[name]['holm_adjusted_p']=largest
    complete=len(common)==500
    significant=complete and all(c['pass_at_1_difference']>0 and c['holm_adjusted_p']<.05 for c in comparisons.values())
    result={'created_at':datetime.now(timezone.utc).isoformat(),'matched_case_count':len(common),
        'all_500_complete':complete,'summary':summary,'comparisons':comparisons,
        'both_baselines_significantly_exceeded':significant,
        'inference_limit':'Exploratory comparisons on previously inspected test data; paired tests do not remove test-set tuning, shared-model judge errors, or single-sample stochasticity.',
        'sources':sources}
    (out/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    escaped=html.escape
    table=''.join('<tr><td>'+escaped(name)+'</td><td>'+str(v['total_completed'])+'</td><td>'+str(v['matched_cases'])+'</td><td>'+str(v['correct'])+'</td><td>'+ (f"{v['pass_at_1']:.2%}" if v['pass_at_1'] is not None else '—')+'</td><td>'+(f"{v['mean_f1']:.4f}" if v['mean_f1'] is not None else '—')+'</td></tr>' for name,v in summary.items())
    paired=''.join('<tr><td>'+escaped(name)+'</td><td>'+str(c['matched_cases'])+'</td><td>'+str(c['wins'])+' / '+str(c['losses'])+'</td><td>'+ (f"{c['pass_at_1_difference']:+.2%}" if c['pass_at_1_difference'] is not None else '—')+'</td><td>'+str(c['pass_difference_case_bootstrap_95ci'])+'</td><td>'+f"{c['holm_adjusted_p']:.4g}"+'</td></tr>' for name,c in comparisons.items())
    status='两项对照均通过显著性检验（仍为探索性结果）' if significant else ('本版尚未同时显著超过两项对照' if complete else '运行中；阶段性分数不能作为最终显著性结论')
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>证据融合 Agent 对照实验</title>
<style>body{{max-width:1180px;margin:40px auto;padding:0 24px;font:16px/1.7 system-ui;color:#233146;background:#f7f9fc}}table{{border-collapse:collapse;background:white;width:100%;margin:24px 0}}td,th{{border:1px solid #d9e0eb;padding:12px;text-align:left}}section{{background:white;padding:22px;border-radius:14px;margin:20px 0}}.notice{{background:#fff0cc;padding:16px;border-radius:10px}}code{{overflow-wrap:anywhere}}</style>
<h1>证据融合 Agent：同病例对照</h1><p>更新时间：{escaped(result['created_at'])}；已配对 {len(common)} / 500 例。</p>
<p class="notice">{status}。所有失败按既定规则计0，并保留原始轨迹；不筛选展示性病例作为总体结果。</p>
<section><h2>实验方法</h2><p>同一 Qwen3.5-9B、相同问题／病史和原图目录、Thinking 与采样参数、每例1条轨迹。主 Agent 不直接看原图，通过8个领域专家读图。新增 EvidenceAggregator 接收主 Agent 的诊断假设及真实证据ID，分数由会话记录读取，CPU 服务执行 D-S 融合。主 Agent 自主决定后续行动。</p>
<p>每条证据采用 m(S)=c、m(Ω)=1−c 的实验性映射；同一图片的重复调用先去重、再平均，避免独立乘积造成虚假确定性。不同图片按合取规则合成，冲突质量为 K；非空集合除以1−K。候选池额外保留“其它诊断”。完全冲突不做除零归一化；无效映射不参与评分且明确提示。</p>
<p>融合支持度不是已经校准的疾病后验概率。BERT分数的原训练任务与自由诊断不同；语义映射和不同图片间的独立性都是待验证假设。状态仅供建议，没有强制终止或自动换工具。</p></section>
<section><h2>完整同子集对照</h2><table><tr><th>方法</th><th>该组完成</th><th>共同病例</th><th>正确</th><th>pass@1</th><th>词元F1</th></tr>{table}</table></section>
<section><h2>配对统计</h2><table><tr><th>融合Agent 相对</th><th>配对数</th><th>胜／负</th><th>正确率差</th><th>病例bootstrap 95%区间</th><th>Holm校正p</th></tr>{paired}</table><p>主判据：两项配对正确率差均为正，且精确McNemar双侧检验经两项Holm校正均p&lt;0.05。F1另作辅助指标。仅在全部500例完成后做本版最终判断；中途观察不作提前成功宣告。</p></section>
<section><h2>证据与限制</h2><p>病例是用户指定的原test前500例，已经用于探索及病例分析，因此不能称为未接触过的确认性验证集。后续调参使用官方train中另划的开发集，冻结版本后在独立验证集对照。当前裁判也是Qwen3.5-9B，未由医学专家独立复核。原数据与历史结果不覆盖。</p><p>原始实验：<code>{escaped(str(root))}</code></p><p><a href="comparison.json">完整配对统计及来源SHA</a></p></section></html>'''
    (out/'index.html').write_text(body)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--experiment',type=Path,required=True);p.add_argument('--controls',type=Path,required=True);p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();r=build(a.experiment,a.controls,a.parent,a.out)
    print(json.dumps({k:r[k] for k in ('created_at','matched_case_count','all_500_complete','summary','both_baselines_significantly_exceeded')},ensure_ascii=False))
