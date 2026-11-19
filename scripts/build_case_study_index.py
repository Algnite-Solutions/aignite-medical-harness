"""Build a portable offline navigator beside existing, unchanged Search archives."""
from pathlib import Path
from datetime import datetime
import argparse
import base64
import gzip
import hashlib
import html
import json
import re


METHODS = [
    {'id': 'plain', 'name': '普通 Agent', 'description': '无搜索基线'},
    {'id': 'semantic_concentration', 'name': '语义 Consistency', 'description': '语义答案集中度'},
    {'id': 'evidence_sufficiency', 'name': '证据充分度', 'description': '模型自评分'},
    {'id': 'oracle_similarity', 'name': 'Oracle', 'description': '标准诊断相似度选路'},
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def catalog(folder):
    cases = []
    sources = {}
    for case_dir in sorted(folder.glob('case_[0-9][0-9][0-9]')):
        source = case_dir / 'results.json'
        if not source.is_file():
            continue
        data = json.loads(source.read_text())
        rows = []
        reference = None
        for result in sorted(data['all_seven_results'], key=lambda r: r['condition']['name']):
            name = result['condition']['name']
            if not re.fullmatch(r'0[0-6]_[a-z]+_d[012]', name):
                raise ValueError('Unexpected archive name: ' + name)
            archive = case_dir / (name + '.html')
            text = archive.read_text()
            match = re.search(r'const packed = "([A-Za-z0-9+/=]+)";', text)
            if not match:
                raise ValueError('Archive has no embedded original data: ' + str(archive))
            bundle = json.loads(gzip.decompress(base64.b64decode(match[1])))
            report = bundle['report']
            if report['id'] != result['run_id'] or report['prediction'] != result['prediction']:
                raise ValueError('Archive/result mismatch: ' + str(archive))
            expected = next(e['sha256'] for e in data['exports'] if e['run_id'] == report['id'])
            actual = digest(archive)
            if actual != expected:
                raise ValueError('Archive checksum mismatch: ' + str(archive))
            sources[str(archive.relative_to(folder))] = actual
            reference = report['reference']['correct_answer_text']
            started = datetime.fromisoformat(report['created_at'])
            ended = datetime.fromisoformat(report['finished_at'])
            row = {
                'key': name,
                'file': str(archive.relative_to(folder)),
                'case': case_dir.name,
                'method': 'plain' if result['condition']['depth'] == 0 else result['condition']['metric'],
                'depth': result['condition']['depth'],
                'prediction': result['prediction'],
                'f1': result['f1'],
                'judge': result['judge'],
                'run_id': report['id'],
                'steps': report.get('steps'),
                'requests': report.get('model_requests'),
                'minutes': round((ended - started).total_seconds() / 60, 1),
                'status': report['status'],
            }
            rows.append(row)
        if len(rows) != 7 or len({r['key'] for r in rows}) != 7:
            raise ValueError('Every case must have seven distinct saved conditions')
        cases.append({'id': case_dir.name, 'number': int(case_dir.name.split('_')[1]),
                      'reference': reference, 'depth2_improvement': bool(data['depth2_improvement']), 'records': rows})
        sources[str(source.relative_to(folder))] = digest(source)
    if not cases:
        raise ValueError('No completed case-study folders found')
    return {'cases': cases, 'methods': METHODS, 'archive_count': sum(len(c['records']) for c in cases)}, sources


PAGE = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MedThinkVQA · Case Study 导航</title>
<style>
:root{color-scheme:light;--ink:#16243a;--muted:#69778a;--border:#dce4ee;--blue:#315cda;--bg:#f2f5fa;--good:#19714c;--bad:#a64a45}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}button,select,a{ -webkit-tap-highlight-color:transparent}button,select{font:inherit}button,a,select{touch-action:manipulation}button{cursor:pointer}button:focus-visible,a:focus-visible,select:focus-visible{outline:3px solid #94adff;outline-offset:3px}button:disabled{cursor:not-allowed;opacity:.35}
header{padding:20px 28px;background:#132439;color:white;display:flex;justify-content:space-between;align-items:center;gap:20px}.eyebrow{font-size:11px;letter-spacing:.15em;color:#a9bdd8}h1{margin:3px 0;font-size:23px;font-weight:650;letter-spacing:-.02em}header p{margin:3px 0;color:#b8c8dc;font-size:13px}.count{background:#ffffff12;border:1px solid #ffffff25;border-radius:25px;padding:7px 15px;white-space:nowrap}
.shell{display:grid;grid-template-columns:225px minmax(0,1fr);gap:20px;padding:20px;max-width:1920px;margin:auto}.sidebar{align-self:start}.section-title{margin:0 0 10px;font-size:12px;font-weight:650;letter-spacing:.08em;color:var(--muted)}.case-card{display:block;width:100%;text-align:left;background:white;border:1px solid var(--border);border-radius:12px;padding:15px;margin-bottom:10px;color:var(--ink)}.case-card.selected{border-color:var(--blue);box-shadow:0 0 0 1px var(--blue);background:#f8faff}.case-card strong{display:block;font-size:17px}.case-card .disease{display:block;margin:6px 0 9px;overflow-wrap:anywhere}.case-note{font-size:12px;color:var(--muted)}.case-card.selected .case-note{color:var(--blue)}.side-note{padding:12px 3px;font-size:12px;color:var(--muted);line-height:1.8}.side-note p{margin:0 0 10px}
main{min-width:0}.panel{background:white;border:1px solid var(--border);border-radius:13px}.toolbar{display:flex;align-items:end;gap:14px;flex-wrap:wrap;padding:16px 18px}.field{display:flex;flex-direction:column;gap:5px}.field label,.field .label{color:var(--muted);font-size:12px}.field select{height:38px;border:1px solid #cdd7e4;border-radius:7px;background:white;padding:0 30px 0 11px;color:var(--ink);min-width:160px}.depth-buttons{display:flex;gap:5px;height:38px}.depth-buttons button{padding:6px 14px;background:white;border:1px solid #cdd7e4;border-radius:7px;color:var(--ink)}.depth-buttons button.selected{background:var(--blue);border-color:var(--blue);color:white}.nav-buttons{display:flex;align-items:center;gap:8px;margin-left:auto;height:38px}.neutral{border:1px solid #cdd7e4;background:white;border-radius:7px;color:var(--ink);padding:7px 11px}.position{color:var(--muted);font-size:12px;min-width:42px;text-align:center}
.comparison{padding:0 18px 16px}.comparison details>summary{cursor:pointer;color:var(--muted);font-size:12px;margin:0 0 9px}.table-scroll{overflow-x:auto}table{width:100%;border-collapse:separate;border-spacing:0;table-layout:fixed;min-width:610px}th{font-size:12px;font-weight:550;color:var(--muted);text-align:left;padding:7px 9px}th:first-child{width:150px}td{padding:3px 4px;vertical-align:top}.method-cell{padding:10px 9px;font-size:13px}.method-cell small{display:block;color:var(--muted);font-size:11px}.record-cell{width:100%;display:flex;align-items:center;gap:8px;text-align:left;min-height:48px;background:#f8fafc;border:1px solid #e3e9f2;border-radius:7px;padding:7px 9px;color:var(--ink)}.record-cell.selected{border-color:var(--blue);box-shadow:inset 0 0 0 1px var(--blue);background:#f0f4ff}.record-caption{font-size:11px;color:var(--muted)}.empty{display:block;padding:10px;color:#a2acb9}.badge{display:inline-block;border-radius:5px;padding:2px 7px;font-size:11px;font-weight:600;white-space:nowrap}.badge.good{color:var(--good);background:#e7f4ed}.badge.bad{color:var(--bad);background:#fbecea}.badge.review{color:#8d6724;background:#fff4d9}
.current{margin-top:14px;padding:15px 18px;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:15px}.current h2{font-size:16px;margin:0 0 8px}.diagnosis{margin:0;font-size:15px;overflow-wrap:anywhere}.reference{margin:6px 0 0;font-size:12px;color:var(--muted)}.metrics{display:flex;align-items:center;gap:20px}.stat strong{display:block;font-size:19px;font-variant-numeric:tabular-nums}.stat span{font-size:11px;color:var(--muted)}
.viewer{margin-top:14px;overflow:hidden}.viewer-bar{padding:11px 16px;border-bottom:1px solid var(--border);display:flex;align-items:center;gap:14px;flex-wrap:wrap}.viewer-title{font-weight:600}.viewer-bar a{color:var(--blue);text-decoration:none;font-size:12px}.viewer-actions{display:flex;gap:14px;align-items:center;margin-left:auto}.viewer-actions button{font-size:12px}.frame-holder{position:relative;background:white}iframe{display:block;border:0;width:100%;height:calc(100vh - 150px);min-height:700px;background:white}.loading{position:absolute;inset:0;display:grid;place-items:start center;padding-top:90px;background:#f8fafceF;z-index:2;color:var(--muted);pointer-events:none}.loading[hidden]{display:none}footer{font-size:11px;color:var(--muted);padding:13px 3px}.viewer-expanded header,.viewer-expanded .sidebar,.viewer-expanded .toolbar-panel,.viewer-expanded .current,.viewer-expanded footer{display:none}.viewer-expanded .shell{display:block;padding:0;max-width:none}.viewer-expanded .viewer{margin:0;border:0;border-radius:0}.viewer-expanded iframe{height:calc(100vh - 52px);min-height:0}.fallback{padding:25px;line-height:1.9}
@media(max-width:1100px){.shell{grid-template-columns:180px minmax(0,1fr);gap:12px;padding:12px}.toolbar{gap:10px}.metrics{gap:12px}.current{grid-template-columns:1fr}.nav-buttons{margin-left:0}}@media(max-width:760px){header{padding:15px 18px;align-items:start}h1{font-size:20px}.count{font-size:12px;padding:5px 10px}.shell{display:block}.sidebar{display:flex;gap:10px;flex-wrap:wrap}.sidebar>.section-title,.side-note{display:none}.case-card{flex:1;min-width:145px;padding:10px 12px}.case-card strong{font-size:15px}.case-card .disease{font-size:12px;margin:3px 0}.case-note{font-size:11px}.field select{min-width:135px;max-width:100%}.toolbar{padding:13px}.comparison{padding:0 10px 10px}.current{padding:13px}.metrics{justify-content:flex-start}.viewer-actions{gap:9px}iframe{min-height:650px}.viewer-bar{padding:10px}}
</style></head><body>
<header><div><div class="eyebrow">MEDTHINKVQA · SEARCH</div><h1>Case Study 导航</h1><p>切换病例、metric 和 depth，查看已保存的完整实验轨迹。</p></div><div class="count" id="archive-count"></div></header>
<div class="shell"><aside class="sidebar" id="sidebar"><h2 class="section-title">病例</h2><div class="side-note" id="side-note"><p>每例保存7组：普通Agent d0，以及3种metric各自的d1、d2。</p><p>这是离线记录导航。切换选项只切换已保存结果，不会运行模型。</p><p>匹配标签来自Qwen诊断裁判，词元F1另列。</p></div></aside>
<main><section class="panel toolbar-panel"><div class="toolbar">
<div class="field"><label for="case-select">病例</label><select id="case-select"></select></div>
<div class="field"><label for="method-select">Metric / 方法</label><select id="method-select"></select></div>
<div class="field"><span class="label" id="depth-label">搜索深度</span><div class="depth-buttons" role="group" aria-labelledby="depth-label"><button type="button" data-depth="0">d0</button><button type="button" data-depth="1">d1</button><button type="button" data-depth="2">d2</button></div></div>
<div class="nav-buttons"><button class="neutral" id="previous" type="button" title="上一份已保存记录">← 上一份</button><span class="position" id="position"></span><button class="neutral" id="next" type="button" title="下一份已保存记录">下一份 →</button></div>
</div><div class="comparison"><details open><summary>7组结果总览 · 点击任意单元格切换</summary><div class="table-scroll" id="comparison"></div></details></div></section>
<section class="panel current" aria-live="polite"><div><h2><span id="current-title"></span> <span id="current-verdict" class="badge"></span></h2><p class="diagnosis" id="prediction"></p><p class="reference" id="reference"></p></div><div class="metrics"><div class="stat"><strong id="f1"></strong><span>诊断词元 F1</span></div><div class="stat"><strong id="steps"></strong><span>提交步骤</span></div><div class="stat"><strong id="requests"></strong><span>模型请求</span></div></div></section>
<section class="panel viewer"><div class="viewer-bar"><span class="viewer-title">完整实验记录</span><span class="record-caption" id="run-id"></span><div class="viewer-actions"><a id="open-record" target="_blank" rel="noopener">新窗口打开 ↗</a><a id="open-json" target="_blank" rel="noopener">本例结果 JSON</a><button class="neutral" id="expand" type="button" aria-pressed="false">放大阅读</button></div></div><div class="frame-holder"><div class="loading" id="loading" role="status" hidden>正在打开轨迹记录…</div><iframe id="record-frame" title="已保存的Search实验完整轨迹"></iframe></div></section>
<footer>原始__ARCHIVE_COUNT__份实验HTML保持原样。可在记录内展开候选、每个step、工具结果、评分采样及原始请求。</footer></main></div>
<noscript><div class="fallback">本页需要JavaScript进行切换。也可直接打开 __FALLBACK_LINKS__。</div></noscript>
<script>
const CASE_STUDIES = __CATALOG__;
const ALL_RECORDS = CASE_STUDIES.cases.flatMap(c => c.records);
function findCase(id) { return CASE_STUDIES.cases.find(c => c.id === id) || CASE_STUDIES.cases[0]; }
function resolveSelection(caseId, method, depth) {
  const c = findCase(caseId), options = c.records.filter(r => r.method === method);
  return options.find(r => r.depth === Number(depth)) || options[0] || c.records[0];
}
function selectionFromHash(hash) {
  const params = new URLSearchParams(hash.replace(/^#/, ''));
  return resolveSelection(params.get('case'), params.get('metric') || 'plain', params.get('depth') || 0);
}
function adjacentRecord(record, delta) {
  const index = ALL_RECORDS.findIndex(r => r.case === record.case && r.key === record.key);
  return ALL_RECORDS[(index + delta + ALL_RECORDS.length) % ALL_RECORDS.length];
}
function verdict(record) {
  const j = record.judge;
  if (j.status !== 'judged') return {text:'运行未完成', kind:'review'};
  if (j.label === 'needs_review') return {text:'待核对', kind:'review'};
  return j.score === 1 ? {text:'诊断匹配', kind:'good'} : {text:'不匹配', kind:'bad'};
}
if (typeof document !== 'undefined') {
  const $ = id => document.getElementById(id);
  let current = selectionFromHash(location.hash), rememberedDepth = current.depth || 1;
  $('archive-count').textContent = `${CASE_STUDIES.cases.length} 个病例 · ${ALL_RECORDS.length} 份记录`;
  for (const c of CASE_STUDIES.cases) {
    const option = document.createElement('option'); option.value = c.id; option.textContent = `病例 ${String(c.number).padStart(3,'0')}`; $('case-select').append(option);
    const card = document.createElement('button'); card.type='button'; card.className='case-card'; card.dataset.case=c.id;
    const title=document.createElement('strong');title.textContent=option.textContent;
    const diagnosis=document.createElement('span');diagnosis.className='disease';diagnosis.textContent=c.reference;
    const note=document.createElement('span');note.className='case-note';note.textContent=c.depth2_improvement?'含 d1 → d2 改善对照':'含搜索改善及回退对照';
    card.append(title,diagnosis,note);card.addEventListener('click',()=>select(resolveSelection(c.id,current.method,current.depth)));
    $('sidebar').insertBefore(card,$('side-note'));
  }
  for (const m of CASE_STUDIES.methods) {
    const option=document.createElement('option');option.value=m.id;option.textContent=m.name;$('method-select').append(option);
  }
  function updateTable(c) {
    const table=document.createElement('table'),head=document.createElement('thead'),headRow=document.createElement('tr');
    for(const title of ['方法','d0 · 无搜索','d1','d2']){const th=document.createElement('th');th.textContent=title;headRow.append(th)}
    head.append(headRow);table.append(head);const body=document.createElement('tbody');
    for(const m of CASE_STUDIES.methods){const tr=document.createElement('tr'),name=document.createElement('td');name.className='method-cell';
      const label=document.createElement('span');label.textContent=m.name;const sub=document.createElement('small');sub.textContent=m.description;name.append(label,sub);tr.append(name);
      for(const d of [0,1,2]){const td=document.createElement('td'),r=c.records.find(x=>x.method===m.id&&x.depth===d);
        if(r){const button=document.createElement('button');button.type='button';button.className='record-cell'+(r.key===current.key?' selected':'');button.setAttribute('aria-pressed',String(r.key===current.key));
          const v=verdict(r),badge=document.createElement('span');badge.className='badge '+v.kind;badge.textContent=v.text;
          const caption=document.createElement('span');caption.className='record-caption';caption.textContent=`${r.steps??'—'} 步 · F1 ${Number(r.f1).toFixed(3)}`;
          button.title=r.prediction||'未生成最终诊断';button.append(badge,caption);button.addEventListener('click',()=>select(r));td.append(button);
        }else{const empty=document.createElement('span');empty.className='empty';empty.textContent='—';td.append(empty)}tr.append(td)}body.append(tr)}
    table.append(body);$('comparison').replaceChildren(table);
  }
  function select(record, push=true) {
    current=record;if(record.depth)rememberedDepth=record.depth;
    const c=findCase(record.case),m=CASE_STUDIES.methods.find(m=>m.id===record.method),v=verdict(record);
    $('case-select').value=c.id;$('method-select').value=record.method;
    document.querySelectorAll('.case-card').forEach(e=>e.classList.toggle('selected',e.dataset.case===c.id));
    document.querySelectorAll('[data-depth]').forEach(button=>{const d=Number(button.dataset.depth);button.disabled=!c.records.some(r=>r.method===record.method&&r.depth===d);button.classList.toggle('selected',d===record.depth);button.setAttribute('aria-pressed',String(d===record.depth));button.title=button.disabled?'此方法未保存该深度的实验':''});
    $('current-title').textContent=`病例 ${String(c.number).padStart(3,'0')} · ${m.name} · d${record.depth}`;
    $('current-verdict').textContent='Qwen裁判：'+v.text;$('current-verdict').className='badge '+v.kind;
    $('prediction').textContent=record.prediction||'未生成最终诊断';$('reference').textContent='参考诊断：'+c.reference;
    $('f1').textContent=Number(record.f1).toFixed(3);$('steps').textContent=record.steps??'—';$('requests').textContent=record.requests??'—';
    $('run-id').textContent=record.run_id;$('position').textContent=`${ALL_RECORDS.findIndex(r=>r.case===record.case&&r.key===record.key)+1} / ${ALL_RECORDS.length}`;
    $('open-record').href=record.file;$('open-json').href=c.id+'/results.json';
    updateTable(c);
    const frame=$('record-frame');if(frame.dataset.record!==record.file){$('loading').hidden=false;frame.dataset.record=record.file;frame.src=record.file}
    const hash=new URLSearchParams({case:c.id,metric:record.method,depth:String(record.depth)}).toString();
    if(push&&location.hash!=='#'+hash)location.hash=hash;
    document.title=`病例 ${String(c.number).padStart(3,'0')} · ${m.name} d${record.depth} | Case Study`;
  }
  $('record-frame').addEventListener('load',()=>{$('loading').hidden=true});
  $('case-select').addEventListener('change',()=>select(resolveSelection($('case-select').value,current.method,current.depth)));
  $('method-select').addEventListener('change',()=>select(resolveSelection(current.case,$('method-select').value,$('method-select').value==='plain'?0:rememberedDepth)));
  document.querySelectorAll('[data-depth]').forEach(button=>button.addEventListener('click',()=>select(resolveSelection(current.case,current.method,button.dataset.depth))));
  $('previous').addEventListener('click',()=>select(adjacentRecord(current,-1)));$('next').addEventListener('click',()=>select(adjacentRecord(current,1)));
  window.addEventListener('hashchange',()=>{const record=selectionFromHash(location.hash);if(record.case!==current.case||record.key!==current.key)select(record,false)});
  $('expand').addEventListener('click',()=>{const expanded=document.body.classList.toggle('viewer-expanded');$('expand').textContent=expanded?'返回导航':'放大阅读';$('expand').setAttribute('aria-pressed',String(expanded))});
  window.addEventListener('keydown',event=>{if(event.altKey||event.ctrlKey||event.metaKey||['INPUT','TEXTAREA','SELECT','BUTTON'].includes(document.activeElement?.tagName))return;if(event.key==='ArrowLeft'||event.key==='ArrowRight'){event.preventDefault();select(adjacentRecord(current,event.key==='ArrowLeft'?-1:1))}if(event.key==='Escape'&&document.body.classList.contains('viewer-expanded'))$('expand').click()});
  select(current,false);
}
</script></body></html>'''


def build(folder):
    data, sources = catalog(folder)
    encoded = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    fallback = ' 或 '.join(
        f'<a href="{html.escape(c["records"][0]["file"], quote=True)}">病例{c["number"]:03d}基线</a>'
        for c in data['cases']
    )
    page = (PAGE.replace('__ARCHIVE_COUNT__', str(data['archive_count']))
            .replace('__FALLBACK_LINKS__', fallback).replace('__CATALOG__', encoded))
    output = folder / 'index.html'
    output.write_text(page)
    if not all(digest(folder / relative) == expected for relative, expected in sources.items()):
        raise ValueError('An original archive or result changed during index creation')
    manifest = {'created_at': datetime.now().astimezone().isoformat(), 'case_count': len(data['cases']),
                'archive_count': data['archive_count'], 'index_sha256': digest(output),
                'original_files_unchanged': True, 'original_sources_sha256': sources,
                'local_relative_links_only': True, 'starts_no_models': True}
    (folder / 'index_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    readme = folder / 'README.txt'
    original = readme.read_text() if readme.exists() else ''
    if 'index.html' not in original:
        readme.write_text('浏览入口：双击 index.html，可切换病例、metric、depth，或点击对照表直接跳转。\n'
                          '切换只浏览已有离线记录，不会发起新实验。支持前后切换和新窗口打开。\n\n' + original)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    result = build(args.folder.resolve())
    print(json.dumps({k: v for k, v in result.items() if k != 'original_sources_sha256'}, ensure_ascii=False, indent=2))
