#!/usr/bin/env python3
"""Render an actual SLAKE training row as a self-contained offline HTML file."""
import argparse
import base64
import hashlib
import html
import json
from pathlib import Path


TEMPLATE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SLAKE · 训练集第 __NUMBER__ 条</title>
<style>
:root{color-scheme:light;--ink:#152b31;--muted:#617077;--line:#dce3e3;--green:#176b55;--paper:#f4f6f4}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.7 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1320px;margin:auto;padding:36px 32px 56px}.eyebrow{font-size:12px;letter-spacing:.14em;font-weight:700;color:var(--green)}
header{display:flex;justify-content:space-between;align-items:end;gap:20px;margin-bottom:26px}h1{font-size:34px;letter-spacing:-1px;line-height:1.25;margin:9px 0}p{margin:10px 0}.sub{color:var(--muted);margin:0}
.pill{font-size:12px;display:inline-block;padding:5px 12px;border-radius:30px;border:1px solid #a9c9bd;color:var(--green);background:#edf6f0;white-space:nowrap}
.layout{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(340px,1fr);gap:22px;align-items:start}.card{background:white;border:1px solid var(--line);border-radius:15px;overflow:hidden}
.cardhead{padding:15px 20px;border-bottom:1px solid var(--line);display:flex;justify-content:space-between;align-items:center;gap:10px}.cardhead strong{font-size:14px}.small{font-size:12px;color:var(--muted)}
.image-stage{background:#111719;min-height:420px;display:flex;align-items:center;justify-content:center;padding:16px}.image-stage img{display:block;max-width:100%;max-height:660px;object-fit:contain;cursor:zoom-in}
.caption{padding:12px 20px;font-size:12px;color:var(--muted);overflow-wrap:anywhere}.body{padding:22px}.label{font-size:11px;letter-spacing:.12em;color:var(--green);font-weight:750}.question{font-size:25px;line-height:1.45;letter-spacing:-.4px;margin:10px 0 24px}
.answer{padding:17px 18px;background:#eef5f0;border-radius:10px;border:1px solid #d5e6db;margin-bottom:20px}.answer strong{display:block;font-size:27px;margin:5px 0}.answer p{font-size:12px;margin:0;color:#526a5c}
dl{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:0}dt{font-size:12px;color:var(--muted)}dd{margin:2px 0 0;font-weight:650;overflow-wrap:anywhere}
.note{font-size:13px;color:var(--muted);border-top:1px solid var(--line);margin-top:21px;padding-top:15px}
.section{margin-top:22px;padding:22px}.section h2{font-size:18px;margin:0 0 12px}.row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
pre{background:#f4f6f7;border:1px solid #e4e9ea;padding:17px;border-radius:9px;white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.8 ui-monospace,SFMono-Regular,Consolas,monospace;max-width:100%}
button{cursor:pointer;border:1px solid #cad6d3;border-radius:7px;background:white;color:var(--green);padding:7px 12px;font:inherit;font-size:12px}button:hover{background:#edf5f1}button:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid #82b9a3;outline-offset:3px}
.steps{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:14px}.step{background:#f5f7f6;padding:15px;border-radius:9px}.step b{font-size:12px;color:var(--green)}.step p{font-size:13px;margin:6px 0 0}
details{margin-top:18px}summary{cursor:pointer;font-weight:650}footer{font-size:12px;color:var(--muted);margin-top:24px;overflow-wrap:anywhere}a{color:var(--green)}
dialog{border:0;padding:0;border-radius:12px;max-width:96vw;max-height:95vh;background:#101719;color:white}dialog::backdrop{background:#071015dd}.dialogbar{display:flex;justify-content:space-between;padding:12px 18px;align-items:center}dialog img{display:block;max-width:92vw;max-height:82vh;object-fit:contain;margin:auto}.image-link{display:block;width:100%;padding:0;border:0;border-radius:0;background:transparent}.image-link:hover{background:transparent}
@media(max-width:800px){main{padding:24px 16px}header{align-items:start;flex-direction:column;gap:12px}h1{font-size:28px}.layout{grid-template-columns:minmax(0,1fr)}.image-stage{min-height:260px}.image-stage img{max-height:520px}.question{font-size:23px}.steps{grid-template-columns:1fr 1fr}.body,.section{padding:19px}}
@media(max-width:420px){.steps{grid-template-columns:1fr}dl{gap:12px}.cardhead{padding:13px 16px}main{padding:20px 12px}}
</style></head><body><main>
<header><div><div class="eyebrow">SINGLE-IMAGE MEDICAL QA · DATA PREVIEW</div><h1>SLAKE · 训练集第 __NUMBER__ 条</h1><p class="sub">一张原图、一个问题及对应标准答案。</p></div><span class="pill">English · Visual QA · Train</span></header>
<div class="layout">
<section class="card"><div class="cardhead"><strong>原始医学图像</strong><span class="small">__MODALITY__ · 点击放大</span></div>
<div class="image-stage"><button class="image-link" id="open-image" aria-label="放大原始图片"><img id="case-image" src="__IMAGE__" alt="SLAKE 原始图片 __IMG_NAME__"></button></div><div class="caption">__IMG_NAME__ · __WIDTH__ × __HEIGHT__ px · 原文件内嵌，未裁剪或缩放重存</div></section>
<section class="card"><div class="body"><div class="label">QUESTION · 实际问题</div><p class="question" id="question">__QUESTION__</p>
<div class="answer"><div class="label">REFERENCE ANSWER · 标准答案</div><strong id="reference">__ANSWER__</strong><p>用于判分；不进入模型的答题输入。</p></div>
<dl><div><dt>筛选后位置（从1计数）</dt><dd>第 __NUMBER__ 条 / __FILTERED_TOTAL__</dd></div><div><dt>原始 JSON 位置（从1计数）</dt><dd>第 __RAW_NUMBER__ 条</dd></div><div><dt>原始 qid</dt><dd>__QID__（从0计数的标识）</dd></div><div><dt>图像 ID</dt><dd>__IMG_ID__</dd></div><div><dt>问题类别</dt><dd>__CATEGORY__</dd></div><div><dt>回答类型</dt><dd>__ANSWER_TYPE__</dd></div><div><dt>解剖部位标签</dt><dd>__LOCATION__</dd></div><div><dt>输入图片数</dt><dd>1</dd></div></dl>
<p class="note">编号口径：当前训练方案使用英文、<code>base_type=vqa</code> 的子集。本条在原始训练集、英文训练集和英文视觉QA训练集中恰好都是第 __NUMBER__ 条。问题与答案均直接来自数据集，未调用模型生成。</p></div></section>
</div>
<section class="card section"><div class="row"><h2>模型会收到什么</h2><button id="copy-prompt">复制输入示意</button></div><p class="small">以下为输入格式示意，尚不是已启动训练的实际请求。只包含单图与问题，标准答案和组正确率 N 均不可见。</p><pre id="prompt">__PROMPT__</pre>
<div class="steps"><div class="step"><b>01 · 输入</b><p>同一原图与同一问题。</p></div><div class="step"><b>02 · 采样</b><p>组内8次回答，各自输出一个 confidence。</p></div><div class="step"><b>03 · 判分</b><p>标准答案核对回答，计算该组正确率 N。</p></div><div class="step"><b>04 · 奖励</b><p>Rᵢ = −(confidenceᵢ − N)²。</p></div></div>
<p class="small">本页没有模拟采样结果、模型置信度或 reward；这里只展示真实数据样本。</p>
<details><summary>查看原始 JSON 记录</summary><pre id="raw-record">__RAW_JSON__</pre></details>
</section>
<footer>来源：<a href="https://huggingface.co/datasets/BoKelvin/SLAKE">作者发布的 SLAKE 数据集</a> · revision <code>__REVISION__</code><br>原始 train.json SHA-256：<code>__SOURCE_HASH__</code><br>图片 SHA-256：<code>__IMAGE_HASH__</code><br>此HTML包含原图，可离线打开或单独复制。</footer>
</main><dialog id="image-dialog"><div class="dialogbar"><span>原图 · __WIDTH__ × __HEIGHT__ px</span><button id="close-image">关闭 / Esc</button></div><img src="__IMAGE__" alt="放大的 SLAKE 原始图片"></dialog>
<script>
const dialog=document.getElementById('image-dialog');
document.getElementById('open-image').addEventListener('click',()=>dialog.showModal());
document.getElementById('close-image').addEventListener('click',()=>dialog.close());
dialog.addEventListener('click',e=>{if(e.target===dialog)dialog.close()});
document.getElementById('copy-prompt').addEventListener('click',async e=>{const button=e.currentTarget;const value=document.getElementById('prompt').textContent;try{await navigator.clipboard.writeText(value);button.textContent='已复制'}catch{const range=document.createRange();range.selectNodeContents(document.getElementById('prompt'));const sel=window.getSelection();sel.removeAllRanges();sel.addRange(range);button.textContent='已选中，请复制'}});
</script></body></html>'''


def build(dataset, number, output):
    from PIL import Image
    source = dataset / 'train.json'
    data = json.loads(source.read_text())
    chosen = [(i + 1, row) for i, row in enumerate(data)
              if row.get('q_lang') == 'en' and row.get('base_type') == 'vqa']
    raw_number, row = chosen[number - 1]
    image_path = dataset / 'images' / row['img_name']
    raw = image_path.read_bytes()
    with Image.open(image_path) as image:
        width, height = image.size
        image.verify()
    prompt = ('[Image: ' + row['img_name'] + ']\n\n' + row['question'] + '\n\n'
              'Answer the question in English. Report one confidence value between 0 and 1 '
              'estimating your probability of answering this question correctly.\n'
              'Return JSON with exactly two fields: "answer" and "confidence".')
    metadata = {'dataset': 'BoKelvin/SLAKE', 'revision': 'a9083ce6c34ac3ffb17671a605962924d8a8f9e9',
                'split': 'train', 'selection': 'q_lang=en and base_type=vqa',
                'one_based_index': number, 'raw_one_based_index': raw_number,
                'filtered_total': len(chosen), 'row': row,
                'image_dimensions': [width, height],
                'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'image_sha256': hashlib.sha256(raw).hexdigest(),
                'prompt_is_proposed_example': True, 'no_model_calls': True}
    values = {'NUMBER': number, 'MODALITY': row['modality'],
              'IMAGE': 'data:image/jpeg;base64,' + base64.b64encode(raw).decode(),
              'IMG_NAME': row['img_name'], 'WIDTH': width, 'HEIGHT': height,
              'QUESTION': row['question'], 'ANSWER': row['answer'],
              'FILTERED_TOTAL': len(chosen), 'RAW_NUMBER': raw_number, 'QID': row['qid'],
              'IMG_ID': row['img_id'], 'CATEGORY': row['content_type'],
              'ANSWER_TYPE': row['answer_type'], 'LOCATION': row['location'],
              'PROMPT': prompt, 'RAW_JSON': json.dumps(row, ensure_ascii=False, indent=2),
              'REVISION': metadata['revision'], 'SOURCE_HASH': metadata['source_sha256'],
              'IMAGE_HASH': metadata['image_sha256']}
    page = TEMPLATE
    for key, value in values.items():
        page = page.replace('__' + key + '__', html.escape(str(value), quote=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding='utf-8')
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--number', type=int, default=189)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    args = parser.parse_args()
    metadata = build(args.dataset, args.number, args.output)
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'html': str(args.output), 'audit': str(args.audit),
                      'question': metadata['row']['question'], 'answer': metadata['row']['answer']}, ensure_ascii=False))
