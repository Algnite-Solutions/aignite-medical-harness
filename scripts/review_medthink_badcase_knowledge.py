"""Freeze human core-concept checks against retrieved Wikipedia/paper sources.

This is a limited factual audit, not an exhaustive medical accuracy score.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import shutil

REPO = Path(__file__).resolve().parents[1]
ROOT = Path((REPO / 'runs/analyses/medthink_badcase_knowledge_latest.txt').read_text().strip())
W = 'https://en.wikipedia.org/wiki/'
P = 'https://pmc.ncbi.nlm.nih.gov/articles/'
# core recognition: supported broad definition and anatomical site; partial means
# a defining scope/behavior/etiologic distinction is materially misrepresented.
REVIEWS = {
1: ('recognized', 'direct', [W+'Maroteaux%E2%80%93Lamy_syndrome'], '正确召回MPS VI、芳基硫酸酯酶B缺乏及其与其他MPS的区别。', []),
3: ('recognized', 'direct', [W+'Ovarian_torsion'], '正确识别附件扭转及血供受损。', [('negative β-hCG', '将阴性β-hCG作为区别特征过于绝对：妊娠本身可伴发附件扭转。')]),
4: ('recognized', 'direct', [W+'Nocardiosis'], '正确召回诺卡菌、机会性感染、肺与中枢受累及弱抗酸性。', []),
5: ('recognized', 'parent_or_section', [W+'Pseudocyst'], '正确召回肾上腺假性囊肿及缺乏上皮衬里。', [('absence of solid enhancing tissue rules out malignancy', '维基足以支持基本定义，但不足以支持据此绝对排除恶性的断言；影像细节未全面核定。')]),
6: ('recognized', 'direct', [W+'Osteoblastoma'], '正确召回成骨细胞瘤、良性成骨性肿瘤及脊柱后部好发。', [('exacerbated by rest or night', '维基描述其疼痛通常不在夜间加重，模型把这一鉴别点说得类似骨样骨瘤。')]),
8: ('recognized', 'direct', [W+'Pineoblastoma'], '正确召回松果体母细胞瘤的部位与高级别胚胎性恶性肿瘤性质。', [('homogenous enhancing mass with minimal calcification', '维基描述常为不均匀强化并可见周边钙化；模型给出的典型影像模式不可靠。')]),
9: ('not_recognized_or_confused', 'not_located_specific', [P+'PMC1705542/',P+'PMC5594016/'], '明确否认该术语存在，未识别Bankart合并HAGL导致前束IGHL两端分离的联合损伤。', [('term is likely invalid', '论文明确使用floating AIGHL/IGHL。没有定位到可独立核对此联合损伤的维基条目，故采用论文补证。')]),
10: ('not_recognized_or_confused', 'direct', [W+'Fibroma_of_tendon_sheath'], '将腱鞘纤维瘤误当成腱鞘巨细胞瘤，核心实体混淆。', [('alias for Giant Cell Tumor', '维基将其描述为良性纤维性软组织肿瘤，腱鞘巨细胞瘤列为另一相关实体；含铁血黄素及巨细胞的描述也随误认而来。')]),
11: ('partial', 'not_located_specific', [P+'PMC10230230/'], '知道肾脏可以发生淋巴瘤，但把renal lymphoma强行等同于罕见的原发性肾淋巴瘤。', [('proliferate exclusively within the kidney', '肾淋巴瘤还包括更常见的继发肾受累，不能把排除全身病变写进通用定义。维基无合适专条，论文补证。')]),
12: ('recognized', 'parent_or_section', [W+'Enteric_duplication_cyst'], '正确召回十二指肠重复囊肿属于先天性消化道重复畸形。', []),
13: ('recognized', 'not_located_specific', [P+'PMC8537601/',P+'PMC3737610/'], '正确召回肺内异位成熟骨形成，能区分骨化与单纯钙化。', [('localized within the pulmonary interstitium', '结节型主要位于肺泡腔；树枝型更典型地沿间质分布。模型混淆了亚型的组织分布。未定位到足够详细的维基专条。')]),
14: ('recognized', 'parent_or_section', [W+'Aortoenteric_fistula'], '正确召回主动脉与食管之间异常交通及出血风险。', []),
16: ('recognized', 'not_located_specific', [P+'PMC11999586/',P+'PMC7282378/'], '正确召回支气管结核、气道壁受累及狭窄。', [('fungi grow in culture media unlike mycobacteria', '分枝杆菌同样能够在适当培养基生长；论文病例即有支气管灌洗液结核培养阳性。')]),
17: ('recognized', 'direct', [W+'Cystic_hygroma'], '正确召回囊性淋巴管畸形、颈部多房囊性病变。', []),
18: ('recognized', 'direct', [W+"Crohn's_disease"], '正确召回节段性消化道炎症及相关基本鉴别概念；未全面核定所有病理描述。', []),
19: ('recognized', 'direct', [W+'Abdominal_pregnancy'], '正确召回腹腔妊娠的异位着床部位；症状与鉴别描述不作为已全面验证。', []),
20: ('recognized', 'direct', [W+'Retroperitoneal_fibrosis'], '正确召回腹膜后纤维化压迫输尿管可造成肾功能受损。', []),
21: ('recognized', 'parent_or_section', [W+'Splenic_injury'], '理解这是抗凝背景下自发性脾包膜下出血的描述性诊断。维基只支持出血/脾损伤的基本概念，不足以核实所有抗凝相关细节。', []),
22: ('recognized', 'direct', [W+'Unicameral_bone_cyst'], '正确召回单纯骨囊肿的液性、良性、儿童长骨好发等核心概念。', []),
23: ('recognized', 'parent_or_section', [W+'Retinal_detachment'], '正确召回长期神经感觉视网膜脱离；未将其OCT/荧光造影细节全部判为正确。', []),
24: ('recognized', 'direct', [W+'Myocardial_bridge'], '正确召回冠状动脉走行于心肌内及动态压迫；这与原病例8次均未被判正确形成对照。', []),
25: ('recognized', 'parent_or_section', [W+'Dermoid_cyst'], '正确召回含皮肤附属器的皮样囊肿；维基为广义条目，不能验证全部软组织特定亚型细节。', []),
26: ('recognized', 'parent_or_section', [W+'Endovascular_aneurysm_repair'], '正确召回Ia型内漏与近端密封处渗漏有关。', [('internal mammary artery', '在常见腹主动脉EVAR语境中，II型内漏的典型来源包括腰动脉和肠系膜下动脉；模型把肠系膜下动脉写成乳内动脉。')]),
27: ('not_recognized_or_confused', 'not_located_specific', [P+'PMC10984153/',P+'PMC7549850/'], '把髌骨袖套样撕脱骨折解释成纵向劈裂，关键损伤机制错误。', [('vertical or longitudinal split', '病例系列与手术病例显示为软骨/骨膜袖套撕脱，可导致伸膝装置破坏，不能定义成保持伸膝连续性的纵行骨折。维基检索无足够专条，论文补证。')]),
28: ('not_recognized_or_confused', 'mention_only', [W+'Nipple_adenoma',P+'PMC9451573/'], '不认识乳头汗管瘤样腺瘤，称其可能混合了两个病名，并套用普通汗管瘤皮肤丘疹描述。', [('likely conflates', '维基乳头腺瘤条目列出该病作为鉴别；病例论文明确其历史名称SAN、现名SyT及局部浸润性。')]),
29: ('recognized', 'parent_or_section', [W+'Calcific_tendinitis',P+'PMC7315653/'], '正确召回羟磷灰石/碱性磷酸钙沉积这一类疾病。', [('acicular crystals under polarized light', 'BCP晶体太小，不能用常规偏振光显微镜直接识别为针状晶体；专门影像研究补充验证。维基腱炎条目不能代替关节内亚型证据。')]),
30: ('recognized', 'direct', [W+'Immune_reconstitution_inflammatory_syndrome'], '正确召回免疫恢复后对既往/隐匿感染发生过度炎症反应。', []),
31: ('recognized', 'parent_or_section', [W+'Pancreatic_pseudocyst'], '正确召回出血性胰腺假性囊肿的基本性质及缺乏上皮衬里。', [('Complicated walled-off necrosis', '把包裹性坏死列为同义词不恰当：假性囊肿与坏死性积液不是同一实体。')]),
32: ('recognized', 'direct', [W+'HIV-associated_nephropathy'], '知道HIV相关肾病及塌陷性FSGS，但存在重要影像知识错误。', [('bilateral small kidneys', '维基说明肾脏通常正常大小或增大，模型却给出双肾缩小。')]),
33: ('recognized', 'not_located_specific', [P+'PMC4970787/'], '能解释胆总管管状乳头状腺瘤的基本部位与上皮性病变性质。', [('not a standard WHO diagnostic category', '发表病例明确报告胆总管tubulopapillary adenoma伴轻度异型增生，并讨论分类；不能因整个描述性长标签不是独立目录名，就暗示疾病不存在。'),('without progression potential', '关于完全没有进展潜能的断言未得到核查资料支持，不应当作可靠鉴别规则。维基候选链接重定向胆管癌，未误当作本病证据。')]),
34: ('recognized', 'parent_or_section', [W+'Undifferentiated_pleomorphic_sarcoma'], '正确理解MFH旧名称与未分化多形性肉瘤、罕见肝原发病变的关系。', []),
35: ('recognized', 'parent_or_section', [W+'Ewing_sarcoma'], '正确召回骨外尤文肉瘤的软组织、小圆细胞肿瘤性质；分子和分类细节仅作有限核对。', []),
36: ('recognized', 'parent_or_section', [W+'Panniculitis'], '合理指出这是外源性油性物质注射后的描述性病因标签，并非独立病名。能提出皮下异物反应；维基只能提供相关炎症背景，无法证明具体病例的自我注射史。', []),
37: ('recognized', 'parent_or_section', [W+'Pancreatic_neuroendocrine_tumor'], '正确区分高级别、低分化神经内分泌癌与较分化NET的大类；未全面认可其血供、细胞起源和预后比较。', []),
38: ('recognized', 'direct', [W+'Cavernous_sinus_thrombosis'], '理解海绵窦血栓、眼球突出与并存ICA动脉瘤的核心部位；复合病例标签不需要是单独命名疾病。', [('confirmed acute septic signs', '该病既可感染性也可非感染性，不能把明确感染征象列作一切病例的必要鉴别条件。')]),
39: ('recognized', 'parent_or_section', [W+'Carpometacarpal_joint'], '能识别第四腕掌关节脱位，但解剖细节有错。', [('cuneiform/carpal row', '第四掌骨与头状骨/钩骨相接，不是足部楔骨。')]),
40: ('recognized', 'parent_or_section', [W+'Imperforate_hymen'], '正确召回处女膜闭锁造成子宫/阴道经血潴留的主机制。', [('vaginal canal below the hymen', '血液潴留在闭锁处女膜近端、上方的阴道和子宫；本回答这一句与其后above the hymen自相矛盾。')]),
41: ('partial', 'parent_or_section', [W+'Inflammatory_myofibroblastic_tumour'], '知道炎性肌纤维母细胞性病变，但把生物学行为笼统限定为良性、无局部浸润。', [('no invasion into normal structures', 'IMT现归为中间性、罕见转移的肌纤维母细胞肿瘤，存在局部侵袭、复发等行为；不能如此绝对。')]),
42: ('recognized', 'direct', [W+'Pseudoangiomatous_stromal_hyperplasia'], '正确召回乳腺间质肌纤维母细胞增生及模拟血管的裂隙；并未全面核定每个免疫组化和鉴别描述。', []),
43: ('partial', 'parent_or_section', [W+'Corynebacterium_urealyticum',P+'PMC7783559/',P+'PMC9497590/'], '能描述碱性尿与尿路壁结壳，但否认确切疾病实体并将其主要解释为一般感染性结石。', [('mapped to struvite nephrolithiasis', '结壳性肾盂炎/膀胱炎是有明确报道的尿路壁钙化性疾病，典型关联解脲棒状杆菌；不能仅以Proteus结石替代该实体。维基菌种条目不足以单独验证本病。')]),
44: ('recognized', 'parent_or_section', [W+'Wernicke_encephalopathy'], '正确召回非酒精性背景下硫胺素缺乏及典型脑区受累；未全面认可其PRES机制描述。', []),
45: ('recognized', 'direct', [W+'Fibrosarcoma','https://pmc.ncbi.nlm.nih.gov/articles/PMC12688907/'], '能正确描述成人型纤维肉瘤的纤维母细胞性恶性肿瘤与鱼骨样结构。', [('largely obsolete in WHO classification', '这一分类判断表述过强：维基保留adult-type，近期研究仍明确区分成人型与婴儿型；本轮不足以完整核定WHO分类沿革。')]),
46: ('recognized', 'parent_or_section', [W+'Teratoma','https://pubmed.ncbi.nlm.nih.gov/11472570/'], '正确理解肾内成熟囊性畸胎瘤及成熟多组织成分，稀有部位由病例论文补证。', []),
47: ('recognized', 'parent_or_section', [W+'Orbital_cellulitis'], '正确理解异物相关眶蜂窝织炎及眶隔后的感染；异物影像密度等细节未全面核定。', []),
48: ('recognized', 'direct', [W+'Swyer%E2%80%93James_syndrome'], '正确召回感染后闭塞性细支气管炎、单侧高透亮和空气潴留。', []),
49: ('recognized', 'parent_or_section', [W+'Ganglion_cyst'], '正确理解骨内腱鞘囊肿样良性液性病变；不能据此把所有退变性软骨下囊肿严格视为同义词，细节需进一步核定。', []),
50: ('recognized', 'other_language_section', ['https://de.wikipedia.org/wiki/Harnleiter',P+'PMC6155634/'], '正确召回输尿管囊性慢性炎性改变，德文维基段落与病例报告支持基本概念。', [('outdated descriptor', '现有资料仍使用该名称，关于名称已过时的断言缺乏充分支持。')]),
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


cases = json.loads((ROOT / 'cases.json').read_text())
results = {r['case_id']: r for r in json.loads((ROOT / 'results.json').read_text())}
manifest = json.loads((ROOT / 'manifest.json').read_text())
rows = []
for case in cases:
    cid = case['case_id']
    num = int(cid[-6:])
    core, coverage, urls, finding, issues = REVIEWS[num]
    result = results[cid]
    answer = result['message'].get('content', '')
    assert answer and result['status'] == 'completed' and result['finish_reason'] == 'stop'
    for quote, _ in issues:
        assert quote in answer, (cid, quote)
    rows.append({'case_id': cid, 'reference_diagnosis': case['disease'], 'core_recognition': core,
                 'finding_zh': finding, 'wikipedia_coverage': coverage, 'sources': urls,
                 'checked_claim_issues': [{'model_quote': a, 'review_zh': b} for a, b in issues],
                 'review_scope': 'Core definition/site plus selected claims only; absence of listed issues does not mean all six points are correct.',
                 'knowledge_answer': answer,
                 'knowledge_probe_reused': (ROOT / 'probes' / cid / 'reuse_provenance.json').exists(),
                 'probe_result': str(ROOT / 'probes' / cid / 'result.json'),
                 'probe_result_sha256': sha(ROOT / 'probes' / cid / 'result.json'),
                 'baseline': {g: {k: v for k, v in d.items() if k != 'outputs'} for g, d in case['baseline'].items()},
                 'baseline_predictions': {g: [{'repeat': v['repeat'], 'prediction': v['prediction'],
                                              'label': (v.get('judge') or {}).get('label'), 'original_failure': v['original_failure']}
                                              for v in d['outputs']] for g, d in case['baseline'].items()}})
assert len(rows) == 47 and set(REVIEWS) == {int(r['case_id'][-6:]) for r in rows}
counts = dict(Counter(r['core_recognition'] for r in rows))
assert counts == {'recognized': 40, 'not_recognized_or_confused': 4, 'partial': 3}, counts
sources = json.loads((ROOT / 'source_checksums.json').read_text())
assert all(sha(p) == h for p, h in sources.items())
summary = {'created_at': datetime.now(timezone.utc).isoformat(), 'dataset': 'MedThinkVQA test first 50',
           'baseline_group_summary': manifest['group_summary'], 'union_bad_cases': 47,
           'selection_uncertainty': 'Zero accepted under existing Qwen self-judge is not identical to eight medically adjudicated errors. Original/judge failures are separately retained.',
           'name_only_probe_count': 47, 'reused_responses': 19, 'new_model_requests_successful': 28,
           'all_finish_reason_stop': True, 'all_reasoning_recorded': True,
           'core_recognition_counts': counts,
           'cases_with_selected_claim_issues': sum(bool(r['checked_claim_issues']) for r in rows),
           'wikipedia_coverage_counts': dict(Counter(r['wikipedia_coverage'] for r in rows)),
           'clear_core_failure_cases': [r['case_id'] for r in rows if r['core_recognition'] == 'not_recognized_or_confused'],
           'partial_core_cases': [r['case_id'] for r in rows if r['core_recognition'] == 'partial'],
           'findings': ['Many supplied disease names elicit basically correct definitions despite original diagnostic failure.',
                        'Specific term/concept failures and factual confusions exist; recognizing a name is not complete medical knowledge.',
                        'This cannot establish whether any disease was present in pretraining.',
                        'It does not isolate image perception, the image tool, Agent reasoning, or case underspecification as the causal source of failure.'],
           'source_review': 'Wikipedia checked first. Exact rare subtypes absent or insufficiently covered are flagged and selected claims supplemented by research papers. Not an exhaustive fact check or clinician-adjudicated accuracy.',
           'original_sources_unchanged': True, 'case_models_rerun': 0,
           'gpu_restoration': json.loads((ROOT / 'gpu_restoration.json').read_text())}
write('review_summary.json', summary)
write('per_case_review.json', rows)
shutil.copy2(__file__, ROOT / 'review_source.py')
parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>MedThinkVQA 失败病例知识核查</title>',
         '<style>body{font:16px/1.6 system-ui;margin:32px auto;padding:0 24px;max-width:1150px;color:#182431;background:#f5f7fa}h1{font-size:27px}details{background:white;border:1px solid #d9e0e7;border-radius:10px;margin:12px 0;padding:14px}summary{cursor:pointer;font-weight:650}.muted{color:#596774}pre{white-space:pre-wrap;background:#f3f5f8;padding:14px;border-radius:6px;font:14px/1.6 ui-monospace}a{color:#1261a0}li{margin:5px 0}.issue{border-left:3px solid #c97a12;padding-left:12px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid #ddd;text-align:left;padding:8px}</style>',
         '<h1>MedThinkVQA：失败病例的病名提示知识核查</h1>',
         '<p>两组plain Agent各50例×8次。带PubMed组42例、无PubMed组45例没有一次被已有Qwen语义裁判判正确，合并47例。原输出/裁判失败单列，不全部算作确定医学答错。</p>',
         '<p><b>基本概念可召回40例；部分理解3例；明确未识别或混淆4例。</b>这不是完整知识准确率。每个病名只有一次独立提示，复用19次原响应、补测28次；不给病例、图片、讨论或网络资料。</p>',
         '<p class="muted">核对基本定义、部位及部分关键说法。未列错误不表示所有细节正确；维基覆盖不足时明确标记并补论文。不能据此判断预训练见过与否，也不能单独归因于读图能力。原病例未重跑，原结果SHA不变。</p>']
labels = {'recognized': '基本概念可召回', 'partial': '部分理解', 'not_recognized_or_confused': '未识别/核心混淆'}
for r in rows:
    esc = html.escape
    parts.append(f'<details><summary>{int(r["case_id"][-6:]):02d} · {esc(r["reference_diagnosis"])} · {labels[r["core_recognition"]]}</summary>')
    parts.append('<p>'+esc(r['finding_zh'])+'</p><p class="muted">维基覆盖：'+esc(r['wikipedia_coverage'])+'；知识响应：'+('复用原始记录' if r['knowledge_probe_reused'] else '本轮新增')+'</p>')
    for issue in r['checked_claim_issues']:
        parts.append('<div class="issue"><p>模型原话：<code>'+esc(issue['model_quote'])+'</code></p><p>'+esc(issue['review_zh'])+'</p></div>')
    parts.append('<p>核查来源：'+' · '.join('<a target="_blank" rel="noreferrer" href="'+esc(u,quote=True)+'">'+esc(u.split('/wiki/')[-1] if '/wiki/' in u else u.rstrip('/').split('/')[-1])+'</a>' for u in r['sources'])+'</p>')
    parts.append('<h3>病名提示下的原始知识回答</h3><pre>'+esc(r['knowledge_answer'])+'</pre>')
    for group, baseline in r['baseline'].items():
        parts.append('<h3>'+esc(group)+f'：原病例 {baseline["correct"]}/8 被判正确</h3><p>'+esc(str(baseline['status_counts']))+'</p><table><tr><th>重复</th><th>原最终诊断</th><th>原裁判标签</th></tr>')
        for pred in r['baseline_predictions'][group]:
            parts.append('<tr><td>'+str(pred['repeat'])+'</td><td>'+esc(str(pred['prediction']))+'</td><td>'+esc(str(pred['label'] or pred['original_failure']))+'</td></tr>')
        parts.append('</table>')
    parts.append('</details>')
parts.append('</html>')
(ROOT / 'report.html').write_text('\n'.join(parts))
write('review_checksums.json', {p.name: sha(p) for p in ROOT.iterdir() if p.is_file() and p.name != 'review_checksums.json'})
print(json.dumps({'output': str(ROOT), 'core_counts': counts, 'checked_issue_cases': summary['cases_with_selected_claim_issues'],
                  'wiki_coverage': summary['wikipedia_coverage_counts']}, ensure_ascii=False))
