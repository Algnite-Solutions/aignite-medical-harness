"""Read-only Chinese progress report for completed and development-only studies."""
from pathlib import Path
import argparse
import hashlib
import html
import json

def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2))
def esc(v):return html.escape(str(v))

def build(repo,out,probe=None,grounded=None):
    repo,out=Path(repo),Path(out);out.mkdir(parents=True,exist_ok=True)
    dev=repo/'runs/experiments/medthink_development100_reliability_v1_1_20261103_1938'
    dst=repo/'runs/experiments/medthink500_evidence_aggregation_v2_20261103_1856'
    comparison=read(dst/'analysis/comparison.json');development=read(dev/'progress.json')
    audit=dev/'analysis/hypothesis_audit_v1'
    canonical_audit=audit/'rescoring/shared_judgments_v2/analysis'
    analysis=canonical_audit if (canonical_audit/'summary.json').exists() else audit/'analysis'
    diagnostics=read(analysis/'summary.json');counts=diagnostics['counts']
    coverage=counts['any_frame_candidate_coverage_lower'];upper=counts['any_frame_candidate_coverage_upper']
    prior=counts['prior_only_top_correct'];updated=counts['default_update_top_correct']
    best=max(r['correct'] for r in diagnostics['grid_ranking'])
    write(out/'test500_comparison.json',comparison);write(out/'development100.json',development)
    write(out/'candidate_diagnostics.json',diagnostics)
    table500=''.join(f'<tr><td>{esc(k)}</td><td>{v["correct"]}/500</td><td>{v["pass_at_1"]:.1%}</td><td>{v["mean_f1"]:.4f}</td></tr>' for k,v in comparison['summary'].items())
    names={'direct_vlm':'直接 VLM','agent_no_confidence':'隐藏置信度 Agent','reliability_agent':'可靠性混合 Agent'}
    tabledev=''.join(f'<tr><td>{names[k]}</td><td>{v["correct"]}/100</td><td>{v["pass_at_1"]:.1%}</td><td>{v["mean_f1_completed_subset"]:.4f}</td></tr>' for k,v in development['groups'].items())
    source_cases={r['case_id']:r for r in read(dev/'cases.json')}
    rows={r['case_id']:r for r in read(analysis/'cases.json')}
    reviewed=['medthink-train-005202','medthink-train-003662','medthink-train-019217','medthink-train-001616','medthink-train-001873','medthink-train-006024']
    links=[];source_shas={}
    for key in reviewed:
        case=source_cases[key];r=rows[key];details=[]
        trace=next((dev/'arms/reliability_agent/cases'/key/'records').glob('*/trace.jsonl'))
        source_shas[str(trace)]=hashlib.sha256(trace.read_bytes()).hexdigest()
        records={}
        for line in trace.read_text().splitlines():
            e=json.loads(line)
            if e['kind']=='tool_result' and e.get('name')=='EvidenceAggregator':
                for record in e.get('metadata',{}).get('request',{}).get('trusted_evidence',[]):records[record['evidence_id']]=record
        for record in records.values():
            details.append(f'<details><summary>{esc(record["evidence_id"])} · {esc(record["expert"])} · confidence={record.get("confidence")}</summary><p><b>问题：</b>{esc(record.get("query"))}</p><p><b>答案：</b>{esc(record.get("answer"))}</p><pre>{esc(record.get("analysis"))}</pre></details>')
        page=f'<h1>{esc(key)}</h1><p class="warn">以下标准答案仅用于事后分析，从未输入诊断生成请求。</p><p>标准：{esc(case["reference"]["correct_answer_text"])}</p><p>Agent最终：{esc(r.get("actual_prediction"))}</p><p>原始临床病史：{esc(case["case"]["clinical_history"])}</p><h2>末次候选池</h2><pre>{esc(json.dumps(r.get("final_labels"),ensure_ascii=False,indent=2))}</pre><h2>已有视觉工具原文</h2>'+''.join(details)
        (out/(key+'.html')).write_text(wrapper(key,page))
        links.append(f'<li><a href="{key}.html">{key}</a>：标准 {esc(case["reference"]["correct_answer_text"])}</li>')
    write(out/'review_source_checksums.json',source_shas)
    probe_section='<p>尚未开始。</p>'
    if probe:
        p=read(Path(probe)/'progress.json');write(out/'decision_probe_progress.json',p)
        groups=p.get('groups',{})
        tbl=''.join(f'<tr><td>{esc(k)}</td><td>{v["completed"]}/100</td><td>{v["correct"]}</td></tr>' for k,v in groups.items())
        probe_section=f'<p>当前状态：{esc(p["status"])}；完成 {p["completed"]}/{p["expected"]} 个病例×方法结果。</p><table><tr><th>条件</th><th>完成</th><th>当前正确数</th></tr>{tbl}</table><p class="warn">这是固定已有观察的开发集决策试验，不是新 Agent 的 pass@1，不作独立验证结论。两组完成病例不同，未完成时不能直接比较正确数。</p>'
    grounded_section=''
    if grounded:
        p=read(Path(grounded)/'progress.json');write(out/'grounded_probe_progress.json',p)
        tbl=''.join(f'<tr><td>{esc(k)}</td><td>{v["completed"]}/100</td><td>{v["correct"]}</td></tr>' for k,v in p.get('groups',{}).items())
        grounded_section=f'<h2>五、联合原图复核的开发探测</h2><p>当前状态：{esc(p["status"])}，完成{p["completed"]}/{p["expected"]}。</p><p>两条件的每一次复核都保留全部原始图片和相同临床输入；置信度只控制对工具文字报告的采样，不丢弃低置信度对应的图片。一份共同提议独立查看原图，不读工具报告；另三份分别使用confidence采样报告或blind全部报告。对比仍为决策模块的开发诊断，尚未接入新Agent完整流程。</p><table><tr><th>条件</th><th>完成</th><th>当前正确数</th></tr>{tbl}</table>'
    shared_section=''
    shared=repo/'runs/analyses/development100_shared_adjudication_20261103/summary.json'
    if shared.exists():
        s=read(shared);write(out/'shared_judgments.json',s)
        labels={'direct_vlm':'直接VLM','agent_no_confidence':'原隐藏置信度Agent','reliability_agent':'可靠性混合Agent'}
        tbl=''
        for k,v in s['methods'].items():
            name=labels.get(k)
            if name is None:
                name=('联合原图复核探测' if 'grounded' in k else '文字报告探测')+' / '+k.rsplit('/',1)[-1]
            tbl+=f'<tr><td>{esc(name)}</td><td>{v["correct"]}/{v["cases"]}</td><td>{v["mean_f1"]:.4f}</td></tr>'
        shared_section=f'<h2>六、统一相同诊断的裁判口径</h2><p>上面开发表保留各次原始裁判。为排除同病例、同一诊断却被不同次裁判判成不同标签的噪声，另做统一重评分：一致的已有判决复用；冲突或缺失的诊断对只补一次共同裁判，全部700份原始结果SHA不变。</p><table><tr><th>方法</th><th>统一判决正确数</th><th>F1</th></tr>{tbl}</table><p>文字／联合原图探测是固定旧观察的决策模块试验，增加了计算量，不能当成完整Agent的pass@1。统一判决后仍未优于直接VLM。<a href="shared_judgments.json">完整统一裁判统计</a></p>'
    joint_section=''
    master=repo/'runs/experiments/medthink_development100_answer_mbr_v1_20261103_2130'
    pointer=master/'rescoring/latest.txt'
    if pointer.exists():
        rescoring=Path(pointer.read_text().strip());s=read(rescoring/'summary.json')
        write(out/'joint_agent_extraction_audit.json',s)
        write(out/'joint_agent_extraction_changes.json',read(rescoring/'changes.json'))
        tbl='';labels={'direct_vlm':'相同直接VLM（复用原诊断）','agent_no_confidence':'联合读图、隐藏置信度Agent','answer_mbr_agent':'答案置信度MBR Agent'}
        for key,v in s['methods'].items():
            if v['full_cohort_pass_at_1'] is not None:value=f'{v["full_cohort_pass_at_1"]:.1%}'
            elif v['full_cohort_score_bounds_pending_judgment']:
                low,high=v['full_cohort_score_bounds_pending_judgment'];value=f'{low:.1%}–{high:.1%}（待补判）'
            else:value='尚未完成，不报告'
            score=f'{v["mean_f1_full_cohort"]:.4f}' if v['mean_f1_full_cohort'] is not None else '—'
            tbl+=f'<tr><td>{labels[key]}</td><td>{v["normal_outputs"]}/100</td><td>{v["pending_judgments"]}</td><td>{value}</td><td>{score}</td></tr>'
        joint_section=f'<h2>七、共享联合读图能力的真实Agent对照</h2><p>两Agent使用字节一致的8个视觉工具代码、同一冻结BERT／预测头和相同全部原图上下文。主Agent仍不接收像素。MBR组额外增加第9个工具：独立产生4份完整病例诊断，分别用对应真实CoT计算置信度，再按诊断语义等价组做置信度加权的最小风险选择；同一轨迹的重复调用复用这4份复核，不无限重抽。服务同时保存均匀权重的选择结果作算法消融。</p><p class="warn">两台机器的本地SSH代理失效，ssctl提示登录态过期。MBR组在13份正常最终正文之后中断，另有27份未完成轨迹、60例尚未调用模型；待恢复后先核查远端缓存，正常答案不重跑。不能把网络中断记成算法性能，也不能宣称GPU占卡已恢复。</p><table><tr><th>方法</th><th>正常正文</th><th>待补判</th><th>完整100例pass@1</th><th>完整100例F1</th></tr>{tbl}</table><p>三个组均离线使用同一v5解析器检查显式最终诊断；没有新增诊断或裁判请求。上表范围只表示未决裁判可能判0或1的计数范围，不是统计置信区间。新增复核增加了算力，不能将全部收益归因于置信度。200例验证结果仍未查看；验证前还须完成与原领域头训练图像的独立重叠审计。<a href="joint_agent_extraction_audit.json">离线解析汇总</a> · <a href="joint_agent_extraction_changes.json">显式诊断恢复记录</a></p>'
    body=f'''<h1>置信度证据融合：完整结果与开发诊断</h1>
<p class="warn">已完成版本尚未建立优于对照的证据。最新MBR真实Agent试验因连接中断未完成；200例独立验证集尚未使用，不能宣称目标已经达到。</p>
<h2>一、原 test 前500例，各1条完整轨迹</h2>
<p>Qwen3.5-9B，Thinking开启，相同原图／问题／病史。主Agent只收图片ID及安全模态标签，通过8个视觉专家读图。原confidence组的19次裁判失败已独立补判，原始诊断不重跑；其余失败按既定规则计0。</p>
<table><tr><th>方法</th><th>正确</th><th>pass@1</th><th>词元F1</th></tr>{table500}</table>
<p>D-S版本采用 m(S)=c、m(Ω)=1−c；同一图片的重复观察先去重／平均，不当作独立来源相乘。主Agent映射备选诊断与支持／反驳证据，服务执行融合。这个映射只是待检验的建模假设；工具答案的正确概率不等于某疾病的后验概率。</p>
<p>500例结果没有改善：融合22例正确，直接VLM37例。此test已多次查看，仅作为探索性结果。<a href="test500_comparison.json">完整配对统计和来源SHA</a></p>
<h2>二、与test隔离的100例开发对照</h2>
<p>从官方TRAIN按冻结种子选取100开发＋200验证；与全部720例TEST按标题和原图字节SHA隔离。未保证所有重缩放近重复或未标记患者均已排除。两Agent的视觉请求均自动带相同原始临床输入与安全模态标签，BERT头不变。</p>
<table><tr><th>方法</th><th>正确</th><th>pass@1</th><th>词元F1</th></tr>{tabledev}</table>
<p>可靠性混合版本先测临床输入下的闭集分布q₀，再测假定每条观察准确时的分布qᵢ；用 1−cᵢ+cᵢqᵢ/q₀ 调节证据更新，同图去重并对相关信息折扣。分数依然不是已校准的疾病概率。该版本23%，仍低于直接VLM29%及隐藏置信度Agent24%。</p>
<h2>三、候选池与排序：为什么只调权重不够</h2>
<p>只对已有轨迹提出的463个不同诊断新增等价裁判，没有重跑原答案，并与共同裁判口径统一。100例中有{coverage}例候选池包含裁判确认的正确诊断，含未知判决的覆盖上界为{upper}例。末次先验首选正确{prior}例，原更新后首选{updated}例；在固定已存观察／候选上调少量全局参数，最高{best}例。</p>
<p>这说明当前瓶颈首先是候选覆盖和图像证据质量，单纯重排无法产生缺失诊断。但这个“覆盖”依赖同一个Qwen等价裁判，不是经临床专家证实的绝对上限。另有42次参数对象缺字段错误，需要简化工具接口。</p>
<p>下列病例用于分析遗漏、部位／病因特异性及裁判边界，不代表总体分布：</p><ul>{''.join(links)}</ul>
<p>例如创伤后肾动脉假性动脉瘤案例，候选“肾动脉假性动脉瘤”的病因特异性被裁判判为不足，应列为裁判敏感性问题；不能把所有未获分候选都解释为模型完全不认识疾病。</p>
<h2>四、正在检验的决策修改</h2>
<p>固定相同原始观察，每条件4份独立诊断提议。一份始终使用全部证据；confidence条件其余3份按c作为实验性保留概率抽取观察，同一原图共享随机数，避免重复观察被当作独立来源。blind对照4份均保留全部观察；使用共同seed和相同采样／Thinking设置，共享相同全证据提议。只将诊断按等价语义分组，选择最大组；并列优先全证据提议。不把c直接解释成疾病概率。</p>
{probe_section}{grounded_section}{shared_section}{joint_section}
<h2>证据与限制</h2><p>全部原始请求、模型实际reasoning、正文、工具结果、失败和修订均隔离保存。裁判为同一Qwen3.5-9B，可能存在判断偏差；F1同时附上。候选参数、工具过程或计算预算改变后的收益须经过新的端到端对照，不能用离线重排代替。只有开发结果值得进一步验证时才锁定版本并开启200例验证。</p>
<p><a href="development100.json">开发汇总</a> · <a href="candidate_diagnostics.json">候选诊断统计</a> · <a href="review_source_checksums.json">病例分析原始SHA</a></p>'''
    (out/'index.html').write_text(wrapper('置信度证据融合实验',body))
    return out/'index.html'

def wrapper(title,body):
    return f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{esc(title)}</title><style>body{{max-width:1120px;margin:36px auto;padding:0 24px;font:16px/1.8 system-ui;color:#233146;background:#f5f8fc}}h1,h2{{line-height:1.4}}table{{border-collapse:collapse;width:100%;background:white;margin:22px 0}}td,th{{border:1px solid #ced8e5;padding:10px;text-align:left}}.warn{{background:#fff0cd;padding:15px;border-radius:9px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf2f9;padding:14px}}details{{background:white;border:1px solid #d9e2ee;margin:14px 0;padding:14px}}a{{color:#185aa6}}</style>{body}</html>'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path.cwd());p.add_argument('--out',type=Path,required=True);p.add_argument('--probe',type=Path);p.add_argument('--grounded',type=Path);a=p.parse_args();print(build(a.repo,a.out,a.probe,a.grounded))
