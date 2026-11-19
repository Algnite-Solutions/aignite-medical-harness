"""CPU-only, source-linked Chinese case review; no model calls and no result rewrites."""
from pathlib import Path
from html import escape
from collections import Counter
import argparse
import hashlib
import json
import re
import shutil

REVIEWS={
6:dict(title='成骨细胞瘤：病灶与术后状态被串成坏死进展',tags=['读图错误','时序混淆','证据未读全'],key_images=[4,5,6],
 finding='直接VLM给出Osteoblastoma。带分数组8次工具调用读取8/10张图，最终为舟状骨缺血性坏死伴不愈合；隐藏组也给出AVN。',
 chain='来源图注把image-5描述为骨样组织、成骨细胞及巨细胞；病理工具却解释为AVN/缺血损伤，分数0.207。image-4来源为腕部摄取，工具却描述为减低摄取（0.508）。来源明确image-6为植骨整合，Agent却把它当作不愈合进展；image-9也被解释为坏死改变。',
 interpretation='多次错误文字观察被组织成一个貌似连贯的病程。夜间痛和病理基质这些诊断信息没有被正确整合；这里既有视觉工具误读，也有缺少逐图治疗前后信息的问题。',
 limit='输入仅提供整体纵向信息，未提供带日期的逐图手术前后标签；不能事后假定模型知道来源图注。隐藏组同样错误，不能归咎于分数本身。'),
40:dict(title='处女膜闭锁：两张超声后过早锁定卵巢肿瘤',tags=['关键图片未读','解剖定位错误','过早停止'],key_images=[4,6],
 finding='直接组与隐藏组均给出处女膜闭锁伴积血。带分数组只读2/7张图，最终诊断卵巢性索间质肿瘤。',
 chain='image-1工具只描述15.4×7.3 cm囊性结构（0.601）。第二问聚焦“肿块内部血流”，image-4工具把周围彩色信号解释为实性成分内血流，进而判断卵巢肿块（0.613）。来源记录无中央血流，且双侧卵巢单独正常；未读image-6在原图直接标出RO、V、B的分离关系。',
 interpretation='解剖定位没有验证，早期图像假设又被后续定向查询放大。直接组实际提到了image-6的卵巢分离关系，形成了不同的证据链。',
 limit='这两次分数只有约0.60，不能描述成“极高置信度把Agent骗了”。隐藏组是另一条独立随机轨迹，不能证明删分数必然修复此例。'),
56:dict(title='支气管类癌：高分阴性CT压过低分支气管镜异常',tags=['低分关键异常被弱化','查询目标偏窄','时序信息','裁判待复核'],key_images=[2,3],review='需复核直接组唯一诊断承诺',
 finding='直接最终答案含“Typical Bronchial Carcinoid Tumor (or Benign Endobronchial Lesion)”，并列备选不满足严格唯一承诺，故本例诊断胜负需复核；中间证据取舍仍十分清楚。',
 chain='三次CT相关回答说无明显复发/肿块，分数0.872–0.911；支气管镜两次都描述明确腔内结节，但仅0.180与0.259。主Agent明确写出因支气管镜分数低、CT分数高而倾向无活动病变。来源image-2确有结节，image-3则是术后随访无复发。',
 interpretation='不同问题、模态与时间点的分数被拿来衡量同一疾病结论。“无淋巴瘤复发”也不能排除另一个支气管肿瘤。它是分数使用机制的清楚反例，不依赖直接组最终是否按严格口径判对。',
 limit='内镜头来源为消化道分类，当前支气管镜是迁移场景，且有模态提示冲突。不能把这些分数当成经过验证、跨模态可比较的概率。'),
72:dict(title='小肠扭转：局部描述被带向切口疝',tags=['关键图片未读','读图错误'],key_images=[1,7],
 finding='直接组给出Small Bowel Volvulus；两条Agent轨迹分别落在巨大切口疝伴梗阻、术后粘连/疝相关梗阻。',
 chain='带分数组读取3/8张图。工具先把腹部异常描述为巨大切口疝（0.585），另一次又说图像确认腹壁缺损（0.723），随后用第三张图排查肿瘤等原因，并未覆盖其余5张图。',
 interpretation='后续步骤主要强化最初的错误形态解释；原题目标的扭转机制没有进入最终诊断。',
 limit='现有记录不能单独分离“没看全”和“工具看错”的贡献；增加读图数量是否足够修复，需要另做控制。'),
73:dict(title='腓骨肌腱断裂：直接答案的具体程度需统一判分',tags=['关键图片未读','非特异性阴性结果','裁判待复核'],key_images=[2,3],review='需复核目标诊断的具体程度',
 finding='直接最终只写Peroneal Tendon Rupture；参考还包括腓骨短肌腱完全断裂和第四腓骨肌腱。是否达到所需具体程度应统一规则，不能无条件计作严格正确。',
 chain='带分数组只读3/9张图。X光“无急性骨折”分数0.971，这个阴性观察本身不解决肌腱断裂问题；两次MRI描述约0.764，最终变成二级踝外侧韧带扭伤伴腓骨肌腱受累。',
 interpretation='高置信的骨折排除不能替代对肌腱结构的诊断；还有6张图未读。',
 limit='本例优先作为评分口径和证据充分性问题，不作为无争议的直接组优势例。'),
89:dict(title='肺淀粉样变：未检查可提供病理证据的图片',tags=['关键图片未读','过早停止'],key_images=[1,3],
 finding='直接组与隐藏组都给出肺淀粉样变；带分数组只看1/3张图就输出转移性恶性肿瘤。',
 chain='唯一工具读取CT/PET组合图，描述多发高代谢结节，分数仅0.409。来源image-3包含H&E、Congo red及偏振光图，原资料通过这些病理结果确认淀粉样变，但该图未被调用。',
 interpretation='影像可疑性被直接升级成病因诊断，停止时并未覆盖可用的另一类证据。',
 limit='不能把PET可疑结节一概视作错误观察；错误在于诊断升级及未获取可用病理信息。'),
90:dict(title='播散性包虫病：缺失囊性证据，分器官描述未整合',tags=['关键图片未读','问题适用性','跨器官整合'],key_images=[5,10,12],
 finding='直接组给出播散性包虫病；两个Agent均倾向细菌性脑脓肿伴肺部脓毒栓塞。带分数组读取8/12张图。',
 chain='两次以脑部问题查询胸部CT，工具正确提示“这是胸部CT，不能评价颅内病变”，却得到0.970/0.962的高分。这些高分只说明回答适用性，不支持某种脑病因。原资料image-5的胸部超声确认肺结节为囊性，该图未读；脑、肺、肝的描述也没有组合成同一病因。',
 interpretation='工具回答是否正确，与它能否区分当前候选病因是两个量。发热和血象信息推动了感染框架，跨器官囊性证据没有被充分利用。',
 limit='本例不支持把所有高分直接加到最终诊断上；也不能仅凭一条轨迹认定是哪一处整合错误具有因果作用。'),
92:dict(title='精囊囊肿：工具已报出正确候选，主Agent仍选择另一诊断',tags=['正确候选未采用','解剖定位冲突','原图文字提示'],key_images=[5,6],
 finding='直接组给出Seminal Vesicle Cyst；两条Agent轨迹均选Prostatic Utricle Cyst。带分数组读5/6张图。',
 chain='image-5工具基于“中线/前列腺尖部”解释为前列腺小囊囊肿（0.764）；image-6工具却已经读出“SVC, likely Seminal Vesicle Cyst”（0.754）。主Agent列出了这两个候选，却仍将前者作为最终诊断。来源定位在右精囊。',
 interpretation='并非工具从未提供正确病名，而是冲突解剖描述未被解决。直接VLM还明确利用了原图中的SVC缩写。',
 limit='像素内已有诊断缩写，属于数据集图像提示；图注没有被传入模型。这例不能用来单独证明纯影像诊断能力更强，也不能把0.01的分差当成原因。'),
104:dict(title='睾丸纤维化：判分不一致，不能作为优势例',tags=['裁判不一致'],key_images=[2,3],review='不计作有效的直接组优势证据',
 finding='直接组答Testicular Leprosy；Agent答Testicular leprosy causing azoospermia and infertility；参考是Testicular fibrosis。两组核心疾病表述相同。',
 chain='直接裁判把“病因与纤维化表现”视作等价；Agent裁判则明确说“感染病因与病理后遗改变不等价”。病史本就提供麻风病史、不育与无精症，额外措辞不能解释这次相反评分。',
 interpretation='这是裁判口径不一致制造的表面胜负。无论最终采用哪种医学等价标准，两组都应按同一标准重新核对。',
 limit='报告不修改原始判分，也不把这例纳入解释直接组优势的主要证据。'),
186:dict(title='肺泡蛋白沉积症：证据低分、PAS图未读，最终弃答',tags=['关键图片未读','跨模态整合','弃答'],key_images=[2,13,15,16],
 finding='直接组给出Pulmonary Alveolar Proteinosis；带分数组在10次工具调用后输出Insufficient evidence；隐藏组为肺朗格汉斯细胞组织细胞增生症。',
 chain='16张图读取10张。胸片/CT描述0.70–0.97，病理image-13和16分别0.228、0.246；来源记录蛋白样嗜酸性物质，且image-15的PAS染色未被读取。部分查询转向有无结节、肿块或肺隔离症。',
 interpretation='单图描述没有形成CT分布加蛋白样物质的联合证据链。低分来源可能包含关键区分信息，不能只按高分描述数量做融合。',
 limit='来源本身说部分经支气管活检组织不足。最终是弃答，不应与自信错误确诊混为一谈；直接组正确也不能证明所有其病理解释正确。'),
200:dict(title='半月线疝：全部图片看过，仍受错误CT文字与常见病先验影响',tags=['读图错误','信息压缩','原图文字提示'],key_images=[1,3,4],
 finding='直接组为Spigelian hernia；两个Agent都给出急性阑尾炎。带分数组已读取全部6张图，因此不能解释为单纯漏图。',
 chain='image-3工具将箭头附近描述为肠壁增厚/局灶炎症（0.844）；来源图注则指出箭头为正常阑尾，CT显示腹壁疝。image-4工具识别出Spigelian fascia及相关疝概念（0.812），但最终将后三张示意图统称为无诊断价值。',
 interpretation='典型右下腹痛病史与错误文字观察相互强化；直接组把腹壁示意图与CT联合用于提出半月线疝。',
 limit='直接组也把image-3箭头解释为腹壁缺损，而来源写正常阑尾，并加了疑似嵌顿/绞窄。因此它是“最终诊断对”，并不等于其推理全部忠实。'),
214:dict(title='半侧巨脑：局部皮层异常取代整体解剖诊断',tags=['关键图片未读','局部与整体诊断'],key_images=[1,4,7],
 finding='直接组、隐藏组均为Hemimegalencephaly；带分数组只给多小脑回伴钙化、偏向先天CMV病因。',
 chain='10张图读取5张。工具报告钙化（0.811）、多小脑回（0.704）、不对称结构（0.848），但存在侧别误描述。来源的核心是左半球整体增大、形态异常与皮层改变，并非只有钙化或局部脑回异常。',
 interpretation='可识别的局部征象没有被组织成整体综合诊断，最终又添加了未经确认的病因推测。',
 limit='局部征象并非全错；需要区分正确观察、错误侧别与过度病因推断。隐藏组成功不是置信度负作用的单例因果证明。'),
225:dict(title='移植肾动脉狭窄：95.1%错误排除＋术后通畅倒推术前无狭窄',tags=['高分错误观察','关键图片未读','时序混淆'],key_images=[2,3,4,6],
 finding='直接组识别移植肾动脉狭窄；带分数组为急性排斥，隐藏组为他克莫司相关血管收缩。',
 chain='工具把image-2读成RI>0.8（0.514），来源却为低RI 0.5、tardus-parvus。未读image-3包含>200 cm/s峰速。image-4初始DSA实际有重度吻合口狭窄，工具以0.951说没有狭窄。后续支架通畅（image-6，0.904）则是术后结果，被主Agent用于排除血管性病因。',
 interpretation='错误观察与治疗前后混淆共同改变诊断；再严谨的分数融合也不能自动修复反向读图和缺失的时间语义。',
 limit='逐图时点没有从来源图注提供给模型。直接组也添加了无明确来源支持的interposition graft措辞；它的正确诊断不意味着全部解释可信。'),
252:dict(title='脂肪瘤引导点肠套叠：病因信息在文字转述中丢失',tags=['读图错误','关键图片未读','病因具体程度'],key_images=[7,9,10],
 finding='直接组给出脂肪瘤相关肠套叠；带分数组却具体到Meckel憩室；隐藏组只给未定引导点的小肠套叠。',
 chain='12张图读取7张。来源image-7/9描述脂肪密度肿块，但工具主要转述为肠壁增厚/梗阻。image-10被解释成“盲端管状外突，证实Meckel憩室”（0.500），来源则是手术复位及脂肪瘤引导点。',
 interpretation='部分综合征被识别，关键病因密度/形态信息没有保留，最终被另一病因替代。',
 limit='隐藏组保留了更保守的引导点未定表述，但按当前具体诊断口径仍计0；不能把所有0分都当作同样严重的错误。'),
260:dict(title='CTEPH：正确识别PE，但只看1/6张图就终止',tags=['过早停止','诊断具体程度','关键图片未读'],key_images=[1,2,5],
 finding='直接组与隐藏组均为CTEPH；带分数组只读image-1，最终给Pulmonary embolism。',
 chain='唯一工具准确描述肺动脉充盈缺损，分数0.643。主Agent自己承认单张图无法可靠区分急性与慢性，却没有调用其余5个已释放ID。来源image-2的webs、image-5马赛克灌注及侧支图像可用于慢性病变的整合。',
 interpretation='一个观察正确，并不意味着足以回答最终诊断。此例最直接暴露的是停止决策与证据覆盖，而非工具分数特别高。',
 limit='当前工具score目标是该次回答正确性，不是整例CTEPH已经证据充分的概率。直接组个别图像编号解释也与图注不同。'),
266:dict(title='MELAS：谱学与纵向皮层改变未组合到正确综合征',tags=['关键图片未读','读图错误','纵向整合'],key_images=[2,4,7],
 finding='直接组和隐藏组均为MELAS；带分数组转向Leigh综合征。',
 chain='7张图读取4张。image-4工具说无明确弥散受限（0.782），来源记录皮层DWI及ADC改变。谱学、皮层/皮层旁分布、两年后萎缩的比较图没有形成一致的综合诊断，image-7纵向对比未读。',
 interpretation='同属线粒体疾病的知识能被提及，但输入证据没有可靠地对应到具体综合征。',
 limit='这支持“证据—诊断映射”是一个可能瓶颈，不能据此证明模型对所有相关医学知识都已掌握。'),
277:dict(title='手部静脉曲张：查询先列过用病，MR静脉成像被当作腱鞘炎',tags=['定向查询','子模态信息未转交','关键图片未读'],key_images=[1,2,3],
 finding='直接组为手部静脉曲张；带分数组只看1/3张图，给慢性过用腱鞘炎；隐藏组也给类风湿伴腱鞘炎。',
 chain='主Agent问题先列tenosynovitis、腕管、de Quervain及过用相关病变。工具把亮的条状结构描述为腱鞘液体/炎症，分数0.804。来源图注说明为非增强MR静脉成像及静脉曲张。直接组在实际解释中明确利用MR Angiography/Venography标签并结合MIP。',
 interpretation='图像标签虽在主Agent目录中，但当前图像服务请求只带query、图ID和像素，不自动转交安全子模态。错误查询框架、子模态传递损失和漏图共同存在。',
 limit='隐藏分数组仍错，不能只用“分数太高”解释；这也不是BERT是否在CPU运行的问题。')
}

CSS='''body{margin:0;background:#f3f6fa;color:#17243b;font:15px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}main{max-width:1240px;margin:auto;padding:32px 26px}h1{font-size:29px;line-height:1.3}h2{font-size:21px;margin-top:30px}a{color:#1b5db8}header,.card,details{background:white;border:1px solid #dbe3ee;border-radius:12px;padding:18px 22px;margin:14px 0}.muted{color:#63718a;font-size:13px}.badge{display:inline-block;padding:3px 9px;border-radius:6px;background:#eaf1fc;margin:3px;font-size:12px}.warn{background:#fff3df;border-left:4px solid #d39023}.good{color:#137759}.bad{color:#b64141}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}.metric{font-size:27px;font-weight:700}.answer{white-space:pre-wrap;font-size:14px}.tools .card{border-left:4px solid #7b9fc8}table{width:100%;border-collapse:collapse;background:white}th,td{padding:11px 13px;text-align:left;border-bottom:1px solid #e4eaf3;vertical-align:top}th{background:#eaf0f8}.scroll{overflow-x:auto}.gallery img{display:block;max-width:100%;max-height:390px;margin:auto;background:#111}.gallery figure{margin:0;background:white;border:1px solid #dbe3ee;border-radius:8px;padding:12px}figcaption{font-size:12px;line-height:1.5;margin-top:8px}.source{background:#f4f7fc;border-left:3px solid #8aa7d0;padding:10px 13px;white-space:pre-wrap}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;word-break:break-word;font-size:13px}nav{display:flex;gap:12px;align-items:center;flex-wrap:wrap}select{padding:7px;border:1px solid #c8d5e6;border-radius:6px;max-width:90%}.note{padding:14px 18px;border-radius:8px;background:#eaf1fc}.finding{border-left:4px solid #1f6dba;padding-left:15px}.imgtag{font-size:12px;font-weight:600}.read{color:#146d56}.unread{color:#ab6c19}button{padding:6px 10px}@media print{body{background:white}main{padding:0}details{break-inside:avoid}nav{display:none}}'''

def e(s):return escape(str(s or ''),quote=True)
def document(title,body):return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+e(title)+'</title><style>'+CSS+'</style><main>'+body+'</main></html>'
def name(x):return f'case-{x["case_number"]:03d}.html'
def pct(value):return f'{value*100:.1f}%'

def build(root):
    root=Path(root).resolve();data=json.loads((root/'cases.json').read_text());manifest=json.loads((root/'manifest.json').read_text())
    assert len(data)==17 and {x['case_number'] for x in data}==set(REVIEWS)
    # Every source SHA is rechecked; the report never edits a source experiment.
    checks=json.loads((root/'source_checksums.json').read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==d for p,d in checks.items())
    reviews=[]
    for x in data:
        n=x['case_number'];review=REVIEWS[n];reviews.append({'case_id':x['case_id'],**review})
        folder=root/'assets'/f'case-{n:03d}';folder.mkdir(parents=True,exist_ok=True)
        for im in x['images']:
            target=folder/Path(im['path']).name
            if not target.exists():shutil.copy2(im['path'],target)
            assert hashlib.sha256(target.read_bytes()).hexdigest()==im['sha256']
            im['asset']=str(target.relative_to(root))
    (root/'review.json').write_text(json.dumps(reviews,ensure_ascii=False,indent=2)+'\n')
    selection=('固定快照：三组共同完成344例时自动筛出的17个候选。筛选条件为直接VLM裁判判1，带置信度Agent的有效裁判判0。'
        '本报告只复核这一子集，不代表总体效果；所有结论来自已保存记录，新增模型调用为0。')
    caveat=('图注、标准影像描述和参考讨论仅在本报告中用于事后核对，未送入生成模型。原图像素中的文字标注可能被模型看到。'
        '工具分数是单次回答正确性的估计，当前自由问答是未经验证的迁移；不是整例最终诊断已获充分支持的概率。')
    for index,x in enumerate(data):
        n=x['case_number'];review=REVIEWS[n]
        options=''.join(f'<option value="{name(v)}" {"selected" if v is x else ""}>{v["case_number"]:03d} · {e(REVIEWS[v["case_number"]]["title"])}</option>' for v in data)
        nav=f'<nav><a href="index.html">← 总览</a><select aria-label="选择病例" onchange="location.href=this.value">{options}</select>'
        if index:nav+=f'<a href="{name(data[index-1])}">上一例</a>'
        if index+1<len(data):nav+=f'<a href="{name(data[index+1])}">下一例</a>'
        nav+='</nav>'
        body=nav+f'<header><div class="muted">MedThinkVQA · 病例 {n:03d} · 已有轨迹复核</div><h1>{e(review["title"])}</h1>'
        body+=''.join(f'<span class="badge">{e(tag)}</span>' for tag in review['tags'])
        body+=f'<p>{e(review["finding"])}</p><p class="muted">Agent看过 {len(x["agent"]["images_read"])}/{len(x["images"])} 张图；工具调用 {len(x["agent_tool_steps"])} 次；主模型响应 {x["agent"]["main_responses"]}/32 次。</p></header>'
        if review.get('review'):body+=f'<div class="card warn"><strong>判分复核：</strong>{e(review["review"])}</div>'
        body+='<div class="grid">'
        for label,text in [('参考诊断',x['reference']['correct_answer_text']),('直接VLM',x['direct']['prediction']),('带置信度Agent',x['agent']['prediction']),('隐藏置信度Agent',x['hidden']['prediction'])]:
            body+=f'<div class="card"><strong>{label}</strong><p>{e(text)}</p></div>'
        body+='</div><section class="card"><h2>病例输入中的临床病史</h2><p>'+e(x['case']['clinical_history'])+'</p></section>'
        body+='<section class="card finding"><h2>错误发生在哪里</h2><p>'+e(review['chain'])+'</p><h2>基于记录的解释</h2><p>'+e(review['interpretation'])+'</p><h2>结论边界</h2><p>'+e(review['limit'])+'</p></section>'
        body+='<h2>关键原图与来源标注</h2><p class="muted">下方图注只用于本次事后核对，未作为Agent或直接VLM的文字输入。</p><div class="grid gallery">'
        ids={f'image-{i}' for i in review['key_images']};read=set(x['agent']['images_read'])
        def figure(im):
            return f'<figure id="img-{e(im["evidence_id"])}"><div class="imgtag {"read" if im["evidence_id"] in read else "unread"}">{e(im["evidence_id"])} · {"Agent已读" if im["evidence_id"] in read else "Agent未读"}</div><a href="{e(im["asset"])}"><img loading="lazy" src="{e(im["asset"])}" alt="病例{n:03d} {e(im["evidence_id"])}原图"></a><figcaption>{e(im["caption"])}</figcaption></figure>'
        body+=''.join(figure(im) for im in x['images'] if im['evidence_id'] in ids)+'</div>'
        body+='<h2>带置信度Agent的实际工具链</h2><div class="tools">'
        for j,t in enumerate(x['agent_tool_steps'],1):
            body+=f'<details><summary>调用 #{j} · Agent第{t["step"]}步 · {e(t["name"])} · {e(", ".join(t["requested_image_ids"] or []))} · confidence={t["confidence"]:.3f}</summary>'
            body+='<p><strong>实际query</strong></p><pre>'+e(t['query'])+'</pre><p><strong>返回answer</strong></p><pre>'+e(t['answer'])+'</pre><p><strong>返回analysis</strong></p><pre>'+e(t['analysis'])+'</pre>'
            body+='<p class="muted">对应来源标注：</p>'
            for im in x['images']:
                if im['evidence_id'] in (t['requested_image_ids'] or []):body+='<div class="source">'+e(im['caption'])+'</div>'
            body+='</details>'
        body+='</div><details><summary>展开其余原图</summary><div class="grid gallery">'+''.join(figure(im) for im in x['images'] if im['evidence_id'] not in ids)+'</div></details>'
        for label,text in [('直接VLM完整最终回答',x['direct_answer']),('带置信度Agent完整最终回答',x['agent']['answer']),('隐藏置信度Agent完整最终回答',x['hidden']['answer'])]:
            body+='<details><summary>'+label+'</summary><pre>'+e(text)+'</pre></details>'
        body+='<details><summary>实际用于筛选的裁判说明（含独立补判，尚不代表人工医学复核）</summary>'
        for label,v in [('直接',x['direct']['judge']),('带置信度（有效判决）',x.get('agent_effective_judge',x['agent']['judge'])),('隐藏置信度',x['hidden']['judge'])]:
            body+='<strong>'+label+'</strong><pre>'+e(json.dumps(v,ensure_ascii=False,indent=2))+'</pre>'
        if x.get('agent_judge_repair_path'):
            body+='<strong>带置信度组未补判前的原始记录（原样保留）</strong><pre>'+e(json.dumps(x['agent']['judge'],ensure_ascii=False,indent=2))+'</pre>'
        body+='</details><details><summary>来源的完整影像描述与讨论（仅事后核对）</summary><pre>'+e(x['case']['imaging_findings'])+'</pre><pre>'+e(x['reference']['discussion'])+'</pre></details>'
        body+='<p class="muted">'+e(caveat)+'</p>'+nav
        (root/name(x)).write_text(document(review['title'],body))
    body='<header><div class="muted">MedThinkVQA · Qwen3.5-9B · 三组已有结果</div><h1>直接VLM答对、Agent答错：分歧病例复核</h1><p>'+e(selection)+'</p><p class="muted">'+e(caveat)+'</p></header>'
    metrics=[('自动筛选候选','17'),('图片未读全','14 / 17'),('隐藏组也答对','5 / 17'),('判分需复核','3')]
    body+='<div class="grid">'+''.join(f'<div class="card"><div class="metric">{v}</div>{label}</div>' for label,v in metrics)+'</div>'
    body+='<div class="card warn"><strong>不能直接把17例全部当作优势证据。</strong>104号两组核心答案相同但裁判口径相反；056号含or并列答案；073号只给宽泛肌腱断裂。后两例具体判分需要复核。原实验分数和裁判记录均未改写。</div>'
    body+='<section class="card"><h2>从轨迹中能确认的发现</h2><ul><li>17例共133张可用原图，带置信度Agent累计只读取79张；14例未读全。最大主模型响应为11次，未触及32次预算。</li><li>这17例的81次工具调用均正常返回，错误不是由工具网络故障或主模型长度截断统一造成的。</li><li>至少存在三种不同问题：关键图片未获取；工具把关键发现读反或省略；主Agent把局部回答、不同时间点与最终诊断混为一谈。</li><li>056号记录明确展示了高分阴性CT压过低分支气管镜异常；但它的直接组最终判分本身需复核。</li><li>040、089、214、260、266隐藏分数组也答对；其余隐藏组仍错。独立随机轨迹不能证明单个分数导致诊断变化。</li><li>092号原图包含SVC缩写，200号有Spigelian fascia示意图。直接组确实利用了原图标签，所以部分优势包含文献图像提示。</li><li>直接VLM即使最终诊断正确，也可能有不忠实依据：200号箭头指向解释不符来源，225号额外graft措辞无明确支持。</li></ul></section>'
    body+='<section class="card"><h2>先看这六例</h2><div class="grid">'
    for n in [40,225,260,200,92,277]:
        body+=f'<div><a href="case-{n:03d}.html"><strong>{n:03d} · {e(REVIEWS[n]["title"])}</strong></a><p>{e(REVIEWS[n]["finding"])}</p></div>'
    body+='</div></section><h2>全部17个候选</h2><div class="scroll"><table><thead><tr><th>病例</th><th>参考</th><th>直接VLM</th><th>带置信度Agent</th><th>隐藏组</th><th>已读图片</th><th>复核</th></tr></thead><tbody>'
    for x in data:
        n=x['case_number'];review=REVIEWS[n]
        body+=f'<tr><td><a href="{name(x)}">{n:03d}</a></td><td>{e(x["reference"]["correct_answer_text"])}</td><td>{e(x["direct"]["prediction"])}</td><td>{e(x["agent"]["prediction"])}</td><td class="{"good" if x["hidden"]["judge"]["score"] else "bad"}">{"判对" if x["hidden"]["judge"]["score"] else "未判对"}</td><td>{len(x["agent"]["images_read"])}/{len(x["images"])}</td><td>{e(review.get("review","核心诊断与参考匹配；仍需区分依据质量"))}</td></tr>'
    body+='</tbody></table></div><section class="card"><h2>下一步最有区分力的控制</h2><ol><li>将安全的模态／子模态转交视觉工具，避免主Agent目录信息在工具边界消失；不引入图注、标题或诊断。</li><li>比较同一组完整观察下的直接整合和Agent整合，区分漏图、文字压缩与决策本身的影响。</li><li>分开评价工具观察正确性、该观察对诊断的区分力、整例证据充分度；现有单一confidence不能同时代表三者。</li><li>统一复核近义、病因与病理表现、诊断具体程度和并列备选的裁判标准。</li></ol><p>这些是建议的后续对照；本报告没有调用模型验证，也没有修改正在运行的实验。</p></section>'
    body+='<p><a href="review.json">结构化中文分析</a> · <a href="manifest.json">固定筛选定义</a> · <a href="source_checksums.json">来源校验</a> · <a href="cases.json">保存的原始证据汇集JSON</a></p>'
    (root/'index.html').write_text(document('直接VLM与Agent分歧病例复核',body))
    # Local-link integrity and asset provenance checks; report works without the source folders.
    broken=[];external=[]
    for page in root.glob('*.html'):
        for url in re.findall(r'(?:href|src)="([^"]+)"',page.read_text()):
            if url.startswith(('http:','https:','file:','/')):external.append((page.name,url))
            elif not (page.parent/url.split('#')[0]).exists():broken.append((page.name,url))
    assert not broken and not external,(broken,external)
    audit={'cases':len(data),'assets':sum(len(x['images']) for x in data),'review_flags':[n for n,v in REVIEWS.items() if v.get('review')],
           'all_html_resource_links_relative':True,'broken_links':broken,'source_checksums_unchanged':True,
           'new_model_calls':0,'max_main_calls':max(x['agent']['main_responses'] for x in data),
           'read_images':sum(len(x['agent']['images_read']) for x in data),'available_images':sum(len(x['images']) for x in data)}
    (root/'delivery_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({'index':str(root/'index.html'),**audit},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);build(p.parse_args().out)
