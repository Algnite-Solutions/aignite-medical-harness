"""Package completed target-card experiment only; no model or network calls."""
import argparse,hashlib,html,json,time
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path

def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def analyze(root):
    rows=json.loads((root/'results.json').read_text());inputs=json.loads((root/'inputs/cases.json').read_text())
    assert len(rows)==47 and len({r['case_id'] for r in rows})==47
    source=Path(json.loads((root/'plan.json').read_text())['card_source'])
    review={r['case_id']:r for r in json.loads((source/'per_case_review.json').read_text())}
    groups=defaultdict(list);percase=[];tool_totals=Counter();labels=Counter()
    for row in sorted(rows,key=lambda r:r['case_id']):
        cid=row['case_id'];data=inputs[cid];counts=Counter();errors=0
        trace=root/'cases'/cid/'trace.jsonl'
        if trace.exists():
            for line in trace.open():
                event=json.loads(line)
                if event['kind']=='tool_result':
                    counts[event['name']]+=1;errors+=event.get('status')=='error'
        core=review[cid]['core_recognition'];groups[core].append(row)
        labels[row['judge'].get('label') or row['judge']['status']]+=1
        tool_totals.update(counts)
        item={k:row.get(k) for k in ['case_id','prediction','reference','stop','steps','score','f1','judge']}
        item.update(core_recognition=core,tool_calls=dict(counts),tool_errors=errors,
                    original_full_correct_at_8=data['baseline']['full_tools']['correct'],
                    original_without_correct_at_8=data['baseline']['without_pubmed']['correct'],
                    card=data['card'],source_result=str(root/'cases'/cid/'result.json'))
        percase.append(item)
    summary={'created_at':datetime.now(timezone.utc).isoformat(),'cases':47,'qwen_accepted':sum(r['score'] for r in rows),
        'qwen_acceptance_rate':sum(r['score'] for r in rows)/47,
        'judged':sum(r['judge']['status']=='judged' for r in rows),
        'generation_failures':sum(r['stop']!='final_answer' for r in rows),
        'judge_failures':sum(r['judge']['status']=='judge_failed' for r in rows),'judge_labels':dict(labels),
        'mean_f1':sum(r['f1'] for r in rows)/47,'tools':dict(tool_totals),
        'accepted_with_image_tool':sum(r['score'] and r['tool_calls'].get('analyze_images',0)>0 for r in percase),
        'accepted_without_image_tool':sum(r['score'] and not r['tool_calls'].get('analyze_images',0) for r in percase),
        'by_core_recognition':{k:{'n':len(v),'accepted':sum(r['score'] for r in v)} for k,v in groups.items()},
        'baseline_descriptive':{g:{'cases':47,'historical_avg_at_8_acceptance':sum(inputs[r['case_id']]['baseline'][g]['correct']/8 for r in rows)/47,
           'zero_accepted_cases':sum(inputs[r['case_id']]['baseline'][g]['zero_accepted'] for r in rows),
           'newly_accepted_among_zero_cases':sum(r['score'] and inputs[r['case_id']]['baseline'][g]['zero_accepted'] for r in rows)}
            for g in ['full_tools','without_pubmed']},
        'gold_name_provided':True,'own_knowledge_cards_uncorrected':True,'new_model_calls_by_analysis':0,
        'limitation':'Target disease name is provided. Historical baselines use different tool sets and eight repetitions, so comparisons are descriptive, not causal or label-blind generalization evidence.'}
    out=root/'analysis';out.mkdir(exist_ok=True);save(out/'summary.json',summary);save(out/'per_case.json',percase)
    save(out/'review_erratum.json',{'case_id':'medthink-test-000001','original_review_error':'The earlier review described the supplied model response as correctly naming ARSB; its actual content instead says iduronate-2-sulfatase.',
      'clarification':'Basic MPS VI name association was recognized, but the enzyme claim was incorrect. Raw card retained unchanged in this experiment.',
      'sources':['https://www.medlineplus.gov/genetics/condition/mucopolysaccharidosis-type-vi/','https://medlineplus.gov/genetics/condition/mucopolysaccharidosis-type-ii/']})
    esc=lambda s:html.escape(str(s or ''))
    table=''
    for r in percase:
        data=inputs[r['case_id']]
        baseline='\n'.join(f"{g}: "+' | '.join(f"{v['repeat']}: {v['prediction']}" for v in data['baseline'][g]['outputs']) for g in ['full_tools','without_pubmed'])
        table+=f'<tr><td>{esc(r["case_id"].split("-")[-1])}</td><td>{esc(r["reference"])}</td><td>{esc(r["prediction"] or r["stop"])}</td><td>{r["score"]}<br>{esc(r["judge"].get("label") or r["judge"]["status"])}</td><td><details><summary>卡片、旧诊断及裁判</summary><pre>{esc(r["card"]["content"])}</pre><p>{esc(r["judge"].get("explanation"))}</p><pre>{esc(baseline)}</pre><p>工具：{esc(r["tool_calls"])}</p><a href="{(root/"cases"/r["case_id"]/"initial_input.json").as_uri()}">实际输入</a> · <a href="{(root/"cases"/r["case_id"]/"trace.jsonl").as_uri()}">完整轨迹</a></details></td></tr>'
    text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>47例目标病知识卡实验</title><style>body{{font:15px/1.8 system-ui;max-width:1240px;margin:36px auto;padding:0 22px;color:#1d3040}}table{{width:100%;border-collapse:collapse}}td,th{{padding:10px;border:1px solid #ddd;vertical-align:top}}th{{background:#eef4fa}}pre{{white-space:pre-wrap;max-width:650px;background:#f5f7f9;padding:10px}}.box{{background:#eef5ff;padding:18px;margin:18px 0}}summary{{cursor:pointer}}</style><h1>目标病自身知识卡 → 普通Agent诊断</h1><div class="box"><strong>47例中Qwen判对 {summary['qwen_accepted']} 例（{summary['qwen_acceptance_rate']:.1%}）。</strong>生成失败{summary['generation_failures']}例，裁判失败{summary['judge_failures']}例，固定分母47。裁判是同模型，非医生金标准。</div><p>每例只给目标疾病卡片，保留原始病名和模型此前的220词内独立知识回答，不用Wiki纠错；首个user消息在病例与图片ID之后拼接卡片。图片通过工具读取，仅PubMed和图片分析，普通Agent、无search、每例1次、Thinking开启、六模型共享池。</p><p><strong>这是有目标病名提示的实验。</strong>答对说明在该提示下能够给出合格诊断；不能据此单独证明知识卡内容的作用、纯影像匹配能力或盲诊断提升。历史基线工具配置及重复数不同，只作描述性参照。需要区分病名提示和知识内容时，再做相同配置的“仅病名／无卡／卡片”对照。</p><p>基本知识已识别、部分理解和混淆三类分别为：{esc(summary['by_core_recognition'])}。判对且调用过读图工具{summary['accepted_with_image_tool']}例；判对但未调用读图工具{summary['accepted_without_image_tool']}例。调用过不等于观察必然准确。</p><p>事实核查补记：旧知识核查对第1例酶缺陷的文字说明有误，模型原卡实际混淆了酶，原卡在本实验中保持不变。详见<a href="{(out/'review_erratum.json').as_uri()}">勘误与NIH来源</a>。</p><table><tr><th>病例</th><th>标准诊断</th><th>本轮实际诊断</th><th>裁判</th><th>完整对照</th></tr>{table}</table><p><a href="{(out/'summary.json').as_uri()}">汇总JSON</a> · <a href="{(out/'per_case.json').as_uri()}">逐例JSON</a> · <a href="{(root/'plan.json').as_uri()}">冻结配置</a></p></html>'''
    (out/'report.html').write_text(text)
    save(out/'checksums.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='checksums.json'})
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);parser.add_argument('--watch',action='store_true');args=parser.parse_args()
    if args.watch:
        for _ in range(360):
            if (args.root/'summary.json').exists() and json.loads((args.root/'summary.json').read_text()).get('completed')==47:break
            if (args.root/'exit.json').exists():raise RuntimeError('Generation stopped before all cases finished')
            time.sleep(10)
        else:raise RuntimeError('Timed out waiting; raw experiment preserved')
    analyze(args.root)
if __name__=='__main__':main()
