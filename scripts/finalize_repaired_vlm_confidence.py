#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""File-only corrected analysis, versioned report, and final GPU handoff."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(path)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |'for r in rows])+'\n'
def pct(x):return f'{100*x:.2f}%'


def main(source,root,repo):
    while not(root/'exit.json').exists():
        if(root/'error.json').exists():raise RuntimeError(read(root/'error.json'))
        time.sleep(10)
    assert read(root/'exit.json')['code']==0
    analysis=root/'analysis';analysis.mkdir(exist_ok=True)
    plan=read(source/'analysis/plan.json');plan.update(scope='Corrected diagnoses and missing labels; original VQA responses preserved',source_experiment=str(source))
    save(analysis/'plan.json',plan)
    for name in ['finalize_full_vlm_confidence.py','analyze_vlm_confidence_correlations.py']:shutil.copy2(source/'analysis'/name,analysis/name)
    cmd=[plan['plot_python'],str(analysis/'finalize_full_vlm_confidence.py'),'--root',str(root),'--analysis',str(analysis)]
    save(root/'postprocess_status.json',{'status':'computing_correlations_and_figures','no_diagnosis_generation':True})
    with(root/'analysis.log').open('ab')as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    old,new=read(source/'summary.json'),read(root/'summary.json');original,results=read(source/'results.json'),read(root/'results.json')
    old_corr={r['method']:r for r in read(source/'analysis/all720/correlations/correlations.json')}
    corr=read(root/'analysis/all720/correlations/correlations.json');methods={r['method']:r for r in new['methods']};old_methods={r['method']:r for r in old['methods']}
    sel={r['method']:r for r in read(root/'analysis/all720/selection.json')};newsel={r['method']:r for r in read(root/'analysis/new670/selection.json')}
    repaired=[a for c in results for a in c['rows']if a.get('diagnosis_recovery')]
    valid=sum(bool(a.get('answer'))for c in results for a in c['rows'])
    unresolved=[{'case_id':c['case_id'],'sample':a['sample'],'answer':a.get('answer'),
                 'sample_error':a.get('sample_error'),'judge':a.get('reference_judge')}for c in results for a in c['rows']if a.get('correct')is None]
    save(root/'remaining_missing.json',unresolved)
    oldrows={(c['case_id'],a['sample']):a for c in original for a in c['rows']}
    changed_labels=sum(oldrows[(c['case_id'],a['sample'])].get('correct')is None and type(a.get('correct'))is int for c in results for a in c['rows'])
    comparison={'original':{k:old[k]for k in ['labeled_answers','correct_answers','accuracy_on_labeled','missing_labels']},
                'repaired':{k:new[k]for k in ['labeled_answers','correct_answers','accuracy_on_labeled','missing_labels']},
                'recovered_diagnoses':len(repaired),'newly_labeled_answers':changed_labels,'vqa_generation_calls':0}
    save(root/'before_after.json',comparison)
    original_report=(source/'reports/MedThinkVQA_Qwen3.5_置信度实验报告_20261028.md').read_text(encoding='utf-8')
    definitions=original_report.split('## 3. 13项指标的计算原理',1)[1].split('## 4. 评估方法',1)[0]
    report=['# MedThinkVQA × Qwen3.5-9B：置信度实验修订报告\n\n日期：2026年10月28日。此版本只恢复原始最终正文中的明确诊断并补充评分；未重新生成任何已有VQA诊断。原结果、原图、原始响应及第一版统计和图表均独立保留。\n',
            '## 1. 修复范围与结果\n',
            table(['项目','原版','修订版'],[
                ['病例 / 回答槽','720 / 5760','720 / 5760'],
                ['有可提取诊断的回答','5560',valid],
                ['有效正确性标签',old['labeled_answers'],new['labeled_answers']],
                ['参考判对数',old['correct_answers'],new['correct_answers']],
                ['有效标签上的回答级判对率',pct(old['accuracy_on_labeled']),pct(new['accuracy_on_labeled'])],
                ['缺失标签',old['missing_labels'],new['missing_labels']]]),
            f"\n本次恢复{len(repaired)}条诊断，新增{changed_labels}条有效正确性标签。数值变化来自诊断提取及评测补全，不代表模型重新生成后能力提高。分母仍按有效标签统计，缺失没有补0。\n",
            '修复流程：\n\n1. 在原始最终正文中读取明确的Final diagnosis、Most Likely Diagnosis、开头诊断断言和结构化诊断字段，记录原文跨度、响应路径与SHA。处理Markdown和后端遗留的reasoning结束标签；不从reasoning_content推断答案，不选择鉴别列表中的一个，不删除诊断中的亚型或不确定限定。\n2. 保留原先成功提取的全部诊断和有效正确性标签；对于新恢复诊断，只补算缺失的置信度与正确性。该病例的字面/语义/embedding分布需随着答案池补全而重算；原语义聚类失败的病例也单独补测。\n3. 只对原先缺失或新增诊断的参考判分补判，相同病例和完全相同诊断共享判分。参考裁判标准与原版一致，输出预算由8192提高到32768；仍无法解析时最多再用65536补判一次。needs_review仍保留为缺失，不强行判对或判错。\n4. 每个新评分请求均存有原始请求、响应、reasoning和trace；请求层禁止direct_vlm_sample及Agent生成角色。\n',
            '## 2. 实验原理与13项指标\n\n沿用原版：MedThinkVQA test的720例，每例原始问题、病史和全部原图，8次已保存的直接VLM回答。无Agent、无PubMed、无工具循环、无depth搜索。置信度测量不读取标准诊断；标准答案仅提供给独立参考判分步骤。\n\n生成模型与评分模型均为Qwen3.5-9B，所以正确性仍是同模型家族的参考辅助判分，不是临床专家标注。\n',
            definitions,
            '\n恢复诊断的token指标从原始响应的既有logprobs按明确原文跨度对齐，排除纯Markdown格式token；不能对齐时标记缺失，不请求模型重新生成概率。原先成功计算的token指标保持不变。\n',
            '## 3. 修订后的完整指标结果\n\nAUROC使用回答级有效分数与标签；相关系数先在病例内对有效分数取均值、对有效标签计算判对率。它们衡量的层级不同。相关图为含截距OLS与按病例bootstrap的95%拟合均值带；蓝圆为8分数+8标签齐全，橙三角为部分缺失。\n']
    rows=[]
    for c in corr:
        m=c['method'];r=methods[m];ci=r['auroc_case_bootstrap_95']
        rows.append([f"[{c['name']}]({root}/analysis/all720/correlations/plots/{m}.png)",r['n'],f"{old_methods[m]['auroc']:.3f} → {r['auroc']:.3f}",
                     f"[{ci['low']:.3f}, {ci['high']:.3f}]",c['n_cases'],f"{old_corr[m]['pearson_r']:.3f} → {c['pearson_r']:.3f}",f"{c['spearman_rho']:.3f}",pct(c['r_squared'])])
    report.append(table(['指标','有效回答N','AUROC 原→新','新AUROC 95%区间','病例N','Pearson 原→新','新Spearman','新R²'],rows))
    report.append(f'\n![修订版13项散点图与回归线]({root}/analysis/all720/correlations/overview.png)\n')
    report.append('\n相关性变化同时受新增诊断和新增标签影响；不应把前后不同有效集合的差异解释为同一批完整样本上的严格方法胜负。统计显著也不等于效应足够强，更不构成因果证据。\n\n## 4. 概率校准\n')
    calibration=[]
    for m in ['verbal_probability','p_true_balanced']:
        r=methods[m];mean=(r['mean_score_correct']*r['correct']+r['mean_score_incorrect']*(r['n']-r['correct']))/r['n']
        calibration.append([next(c['name']for c in corr if c['method']==m),r['n'],pct(mean),pct(r['accuracy']),f"{r['brier']:.4f}",f"{r['ece_5_bins']:.4f}"])
    report.append(table(['指标','有效N','平均置信度','同集合判对率','Brier↓','ECE↓'],calibration))
    report.append('\nBrier是平均概率平方误差，ECE为5个等宽概率区间的加权校准差。未经校准的token概率、证据充分度和embedding相似度不能直接当成正确概率。\n\n## 5. 候选选择与随机对照\n\n同一病例至少2个候选同时有分数与标签才纳入；选择最高分，并列时按均匀选择取期望。随机参照始终使用同一有效池，按病例等权计算收益及10000次bootstrap区间。由于缺失，有效池可能少于8。选择收益区间未作多重比较校正。\n')
    selected=[]
    for c in corr:
        m=c['method'];s=sel[m]
        if s['case_constant_not_eligible_for_answer_ranking']:continue
        lo,hi=s['gain_case_bootstrap_95']
        selected.append([c['name'],s['n_cases'],pct(s['random_accuracy']),pct(s['selected_accuracy']),f"{100*s['gain']:+.2f}",f"[{100*lo:+.2f},{100*hi:+.2f}]",f"{100*newsel[m]['gain']:+.2f}"])
    report.append(table(['指标','病例N','同池随机','最高分选择','增益/百分点','95%区间/百分点','新增670例增益/百分点'],selected))
    report.append('\n后4个答案池级指标在同病例内为常数，不适用于直接8选1；其零选择收益不能用来证明状态指标无效。Oracle仅表示当前有效池存在一个判对答案时总能选中的离线上界，并非可部署方法。\n\n## 6. 四象限\n\n按各自病例分布的中位数分高低；同分不强拆，缺失不填0。高正确率只是相对中位数以上，不是临床可靠性阈值。\n')
    report.append(table(['指标','高置信/低正确','低置信/高正确','高置信/高正确','低置信/低正确','未分组'],[
        [c['name']]+[new['quadrants'][c['method']]['counts'][k]for k in ['high_confidence_low_accuracy','low_confidence_high_accuracy','high_confidence_high_accuracy','low_confidence_low_accuracy']]+[new['quadrants'][c['method']]['unassigned']]for c in corr]))
    report.append(f'\n## 7. 尚存缺失与局限\n\n当前仍有{new["missing_labels"]}条缺少有效正确性标签，逐条记录见[remaining_missing.json]({root}/remaining_missing.json)。主要区分没有可恢复最终正文、冲突诊断、补判后仍需复核/失败；这些均没有强行计为错误。\n\n- 原始诊断生成完全复用，原有成功判分保留；新判分更大预算及再次采样仍可能带来裁判随机性。\n- Qwen同时生成、聚类、自评和参考判分，存在共享模型偏差。\n- 缺失不一定随机；回答级AUROC、病例级相关和候选选择使用的有效集合不同，需要结合覆盖率解读。\n- 本次没有检索或证据干预，也没有不同search depth的对照；不能据此作因果归因或宣称Agent搜索已经有效。\n- 相似度核0.8仍为启发式；通用embedding并不等同于医学诊断等价。\n\n## 8. 可复核文件\n\n')
    for label,p in [('修订版全部图表',root/'analysis/all720/correlations/report.html'),('新增670例图表',root/'analysis/new670/correlations/report.html'),
                    ('修订后逐例结果',root/'results.json'),('修订后汇总',root/'summary.json'),('前后对照',root/'before_after.json'),
                    ('恢复诊断的原文证据',root/'parser_audit.json'),('不可改写原始文件的SHA清单',root/'original_checksums.json'),
                    ('无诊断重生成的校验',root/'validation.json'),('原版实验',source),('原版散点图',source/'analysis/all720/correlations/report.html')]:report.append(f'- [{label}]({p})\n')
    text='\n'.join(report);target=root/'reports/MedThinkVQA_Qwen3.5_置信度实验报告_修订版_20261028.md';target.parent.mkdir(exist_ok=True);target.write_text(text,encoding='utf-8')
    desktop=Path('/Users/rongcanpei/Desktop')/target.name;desktop.write_text(text,encoding='utf-8')
    save(root/'report_manifest.json',{'report':str(target),'desktop':str(desktop),'sha256':sha(target),'original_report_preserved':True,'time':datetime.now(timezone.utc).isoformat()})
    # Retry safe occupancy after all GPU scoring and CPU plotting have finished.
    sys.path.insert(0,str(repo/'src'));from ama.web_gpu import handoff
    spec=importlib.util.spec_from_file_location('restore_check',repo/'scripts/restore_gpus_after_experiment.py');M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
    hosts=list(dict.fromkeys(r['host']for r in read(root/'plan.json')['web_pool']['replicas']))
    checks=[]
    for attempt in range(3):
        local=M.check_local(repo,hosts,[7860,7861])
        if local['status']!='idle':checks.append({'local':local});break
        with ThreadPoolExecutor(max_workers=len(hosts))as executor:values=list(executor.map(lambda h:handoff(repo,'restore',host=h),hosts))
        checks.append(dict(zip(hosts,values)))
        if all(v['status']in['occupancy_started','occupancy_already_running']for v in values):break
        time.sleep(15)
    save(root/'final_gpu_restoration.json',checks)
    original_checks=read(root/'original_checksums.json');assert all(sha(Path(p))==h for p,h in original_checks.items())
    save(root/'postprocess_status.json',{'status':'completed','time':datetime.now(timezone.utc).isoformat(),'report':str(desktop),'original_files_unchanged':True})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--repo',type=Path,required=True);a=parser.parse_args()
    try:main(a.source.resolve(),a.root.resolve(),a.repo.resolve())
    except Exception as exc:save(a.root/'postprocess_status.json',{'status':'failed','error':repr(exc)});raise
