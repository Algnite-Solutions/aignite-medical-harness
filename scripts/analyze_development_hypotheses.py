"""Development-only scorer diagnostics, not counterfactual Agent performance."""
import argparse
from collections import Counter
import hashlib
import html
import importlib.util
import json
import math
from pathlib import Path


def read(p):return json.loads(Path(p).read_text())


def analyze(audit,rescoring=None):
    audit=Path(audit).resolve();manifest=read(audit/'manifest.json');experiment=Path(manifest['experiment'])
    progress=read(audit/'progress.json')
    if progress['status']!='completed' or progress['completed']!=progress['expected']:
        raise ValueError('Finish all candidate judgments before choosing development parameters')
    inputs=Path(rescoring).resolve() if rescoring else audit
    labels={r['id']:r for r in read(inputs/'results.json')};states=read(inputs/'states.json')
    if rescoring:
        original_labels={r['id']:r for r in read(audit/'results.json')};original_states=read(audit/'states.json')
        assert set(labels)==set(original_labels) and set(states)==set(original_states)
        assert all(all(labels[k][f]==original_labels[k][f] for f in ('id','case_id','candidate')) for k in labels)
        assert all(states[k]['frames']==original_states[k]['frames'] and states[k]['actual_prediction']==original_states[k]['actual_prediction'] for k in states)
    source=experiment/'snapshot/server/reliability_likelihood.py'
    spec=importlib.util.spec_from_file_location('frozen_likelihood',source);engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
    raw_frames={}
    for p in (experiment/'arms/reliability_agent/cases').glob('*/records/*/trace.jsonl'):
        for line in p.read_text().splitlines():
            e=json.loads(line)
            if e['kind']=='tool_result' and e.get('name')=='EvidenceAggregator':
                r=e.get('metadata',{}).get('response')
                if r and r.get('status')=='ASSESSMENT_READY':raw_frames[r['aggregation_id']]=r
    def score(frame,hypothesis):
        job=frame['candidate_jobs'].get(hypothesis)
        return labels[job]['judge']['score'] if job else 0
    def uncertain(frame):
        return [job for job in frame['candidate_jobs'].values() if labels[job]['judge']['status']!='judged' or labels[job]['judge'].get('label')=='needs_review']
    def infer(frame,scale=1.,gamma=.5,blind=False):
        r=raw_frames[frame['aggregation_id']];sources=r['projected_sources']
        if blind:sources=[{**s,'confidence':1.} for s in sources]
        return engine.update(r['prior_projection']['distribution'],sources,reliability_scale=scale,correlation_power=gamma)
    grids=[{'name':f'alpha={a:g}, gamma={g:g}','scale':a,'gamma':g,'blind':False}
           for a in (0.,.1,.25,.5,.75,1.) for g in (0.,.5,1.)]
    grids.append({'name':'confidence-blind update','scale':1.,'gamma':.5,'blind':True})
    totals={cfg['name']:0 for cfg in grids};case_rows=[];counts=Counter();max_reproduction_error=0
    for case_id,state in states.items():
        frames=state['frames'];actual=state['actual_judge']['score']
        counts['actual_agent_correct']+=actual
        if not frames:
            counts['no_valid_decision_frame']+=1;case_rows.append({'case_id':case_id,'actual_score':actual,'category':'no_valid_decision_frame'});continue
        frame=frames[-1];default=infer(frame)
        max_reproduction_error=max(max_reproduction_error,max(abs(default['posterior'][h]-frame['posterior'][h]) for h in default['posterior']))
        any_correct=any(score(f,h) for f in frames for h in f['candidate_jobs'])
        final_correct=any(score(frame,h) for h in frame['candidate_jobs'])
        upper=any_correct or any(uncertain(f) for f in frames)
        prior_top=max(frame['prior'],key=frame['prior'].get);current=default['ranking'][0]
        counts['any_frame_candidate_coverage_lower']+=bool(any_correct)
        counts['any_frame_candidate_coverage_upper']+=bool(upper);counts['final_frame_candidate_coverage_lower']+=bool(final_correct)
        counts['prior_only_top_correct']+=score(frame,prior_top);counts['default_update_top_correct']+=score(frame,current)
        if actual:category='actual_agent_correct'
        elif score(frame,current):category='correct_tool_top_but_wrong_final'
        elif score(frame,prior_top):category='correct_prior_overturned_by_update'
        elif final_correct:category='correct_candidate_misranked'
        elif any_correct:category='correct_candidate_dropped_before_final_frame'
        else:category='no_confirmed_correct_candidate'
        counts['category/'+category]+=1
        row={'case_id':case_id,'actual_score':actual,'actual_prediction':state['actual_prediction'],
             'category':category,'prior_top':prior_top,'posterior_top':current,
             'any_correct_candidate':bool(any_correct),'final_correct_candidate':bool(final_correct),
             'final_labels':frame['labels'],'prior':frame['prior'],'posterior':frame['posterior'],
             'hypothesis_judgments':{h:labels[job]['judge'] for h,job in frame['candidate_jobs'].items()},'grid_predictions':{}}
        for cfg in grids:
            result=infer(frame,cfg['scale'],cfg['gamma'],cfg['blind']);top=result['ranking'][0];value=score(frame,top)
            totals[cfg['name']]+=value;row['grid_predictions'][cfg['name']]={'hypothesis':top,'score':value}
        case_rows.append(row)
    if max_reproduction_error>1e-10:raise ValueError('Frozen scorer did not reproduce stored full-precision scores')
    n=len(states);ranking=sorted([{'name':name,'correct':number,'cases':n,'one_step_accuracy':number/n} for name,number in totals.items()],key=lambda r:-r['correct'])
    result={'cases':n,'counts':dict(counts),'scorer_reproduction_max_error':max_reproduction_error,
            'grid_ranking':ranking,'interpretation':'These are one-step hypothetical scorer choices on fixed saved observations and candidate pools. They are NOT new Agent trajectories or measured gains in Agent pass@1. Development tuning only; validation remains untouched.',
            'judge_uncertainty':'Coverage lower bound requires a judged-correct named candidate; upper bound also permits unresolved/failed judgments. Same-model judge limitations remain.'}
    out=inputs/'analysis';out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));(out/'cases.json').write_text(json.dumps(case_rows,ensure_ascii=False,indent=2))
    rows=''.join(f'<tr><td>{html.escape(r["name"])}</td><td>{r["correct"]}/{n}</td><td>{r["one_step_accuracy"]:.1%}</td></tr>' for r in ranking)
    categories=''.join(f'<tr><td>{html.escape(k)}</td><td>{v}</td></tr>' for k,v in counts.items())
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>开发集：候选覆盖与排序</title><style>body{{max-width:1080px;margin:40px auto;padding:0 24px;font:16px/1.7 system-ui;color:#203147}}table{{border-collapse:collapse;width:100%;margin:24px 0}}td,th{{border:1px solid #ccd7e4;padding:9px}}.notice{{background:#fff1cf;padding:16px}}</style><h1>开发集候选覆盖与排序诊断</h1><p class="notice">仅分析已保存的{n}例开发轨迹。下表是固定观察／候选下的单步选择，不能当成重跑Agent后的pass@1提升，也不是独立验证结果。</p><h2>候选与结局</h2><table><tr><th>诊断项</th><th>病例数</th></tr>{categories}</table><h2>单步参数敏感性</h2><p>alpha调节原始置信度的证据权重；gamma控制相关来源的折扣。alpha=0是只用临床先验的负对照，不是置信度方法的证据。参数只可在开发集选择，之后须重跑实际Agent，再锁定独立验证。</p><table><tr><th>方法</th><th>选对候选</th><th>单步比例</th></tr>{rows}</table><p>原算法复现最大误差：{max_reproduction_error:.3g}。候选正确性沿用冻结诊断等价裁判；不确定判决另列界限。</p><p><a href="summary.json">完整汇总</a> · <a href="cases.json">全部病例与候选判决</a></p></html>'''
    (out/'index.html').write_text(page)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);p.add_argument('--rescoring',type=Path);a=p.parse_args();r=analyze(a.audit,a.rescoring)
    print(json.dumps({'cases':r['cases'],'counts':r['counts'],'best_one_step_configs':r['grid_ranking'][:4]},ensure_ascii=False))
