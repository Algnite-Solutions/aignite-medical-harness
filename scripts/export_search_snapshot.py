"""Self-contained read-only replay of a real /search run with its original UI."""
from pathlib import Path
import base64, copy, gzip, hashlib, json, re, urllib.request

REPO = Path(__file__).resolve().parents[1]

def get(path, base='http://127.0.0.1:7860'):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(base + path, timeout=30) as response:
        return json.load(response)

def export_snapshot(run_dir, destination, verdict, study_note, *, api_base='http://127.0.0.1:7860'):
    run_dir, destination = Path(run_dir), Path(destination)
    report = json.loads((run_dir / 'report.json').read_text())
    if report['status'] not in {'completed', 'failed', 'cancelled', 'interrupted'}:
        raise ValueError('Only finished runs can be exported')
    events = [json.loads(s) for s in (run_dir / 'events.jsonl').read_text().splitlines() if s.strip()]
    details = {}
    for line in (run_dir / 'trace.jsonl').open():
        event = json.loads(line)
        if event['kind'] == 'model_request':
            with gzip.open(run_dir / event['request_path'], 'rt') as stream:
                event['request'] = json.load(stream)
        details[str(event['sequence'])] = event
    config = get('/api/search/config', api_base)
    config['defaults'] = copy.deepcopy(report['config'])
    case = get('/api/medthink/cases/' + report['case_id'], api_base)
    initial = json.loads((run_dir / 'initial_input.json').read_text())
    images = {}
    for picture, saved in zip(case['images'], initial['images']):
        path = run_dir / saved['path']; raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != saved['sha256']:
            raise ValueError('Source image changed')
        mime = 'image/png' if raw.startswith(b'\x89PNG') else 'image/jpeg'
        data = 'data:' + mime + ';base64,' + base64.b64encode(raw).decode()
        images[picture['url']] = data; picture['url'] = data
    listing = get('/api/medthink/cases', api_base)
    outcome = json.loads((run_dir / 'result.json').read_text())
    retrieval = run_dir / 'retrieval_events.jsonl'
    retrieval_events = [json.loads(s) for s in retrieval.read_text().splitlines() if s.strip()] if retrieval.exists() else []
    source_files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    [run_dir / name for name in ['report.json', 'events.jsonl', 'trace.jsonl', 'initial_input.json', 'result.json', 'retrieval_events.jsonl']] if p.exists()}
    bundle = {'archive_version': 1, 'report': report, 'result': outcome,
              'retrieval_events': retrieval_events, 'source_files_sha256': source_files,
              'events': events, 'details': details, 'initial': initial,
              'config': config, 'case': case, 'cases': listing, 'images': images,
              'health': get('/api/health', api_base), 'verdict': verdict, 'study_note': study_note,
              'source_api_base': api_base}
    packed = base64.b64encode(gzip.compress(json.dumps(bundle, ensure_ascii=False).encode(), compresslevel=6)).decode()
    static = REPO / 'src/ama/web_static'
    page = (static / 'search.html').read_text()
    page = page.replace('<link rel="stylesheet" href="/styles.css"><link rel="stylesheet" href="/search.css">',
                        '<style>' + (static / 'styles.css').read_text() + '\n' + (static / 'search.css').read_text() + '</style>')
    page = page.replace('<script src="/search.js" defer></script>', '')
    source = (static / 'search.js').read_text()
    original = 'const chosen = history.active || (history.runs.some(r => r.id === remembered) ? remembered : null);'
    assert source.count(original) == 1
    source = source.replace(original, 'const chosen = window.__ARCHIVE_RUN_ID;')
    bootstrap = r'''
const packed = "PACKED_DATA";
const bytes = Uint8Array.from(atob(packed), c => c.charCodeAt(0));
const raw = await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text();
const D = JSON.parse(raw); window.__ARCHIVE_RUN_ID = D.report.id; window.__SEARCH_ARCHIVE = D;
window.fetch = async (input, options={}) => {
  const u = new URL(typeof input === 'string' ? input : input.url, 'http://archive.local');
  const path = u.pathname; let result;
  if (options.method && options.method !== 'GET') return new Response(JSON.stringify({error:'这是只读离线快照，不能启动或修改实验。'}),{status:403});
  if (path === '/api/search/config') result=D.config;
  else if (path === '/api/medthink/cases') result=D.cases;
  else if (path === '/api/medthink/cases/'+D.report.case_id) result=D.case;
  else if (path === '/api/health') result=D.health;
  else if (path === '/api/search/runs') result={runs:[D.report],active:null};
  else if (path === '/api/search/runs/'+D.report.id+'/input') result=D.initial;
  else if (path.startsWith('/api/search/runs/'+D.report.id+'/events/')) result=D.details[path.split('/').at(-1)];
  else if (path === '/api/search/runs/'+D.report.id) {
    const after=Number(u.searchParams.get('after')||0), limit=Number(u.searchParams.get('limit')||200);
    const events=D.events.filter(e=>e.sequence>after).slice(0,limit);
    result={report:D.report,events,total_events:D.events.length,last_sequence:events.at(-1)?.sequence||after,has_more:(events.at(-1)?.sequence||after)<D.events.length};
  } else return new Response(JSON.stringify({error:'此离线文件仅包含当前病例与运行记录。'}),{status:404});
  return new Response(JSON.stringify(result),{headers:{'Content-Type':'application/json'}});
};
const label=document.createElement('div');label.id='archive-banner';label.style='padding:10px 24px;background:#fff4d5;color:#614b16;font:13px/1.7 system-ui;border-bottom:1px solid #e9d79e';
label.textContent='离线只读快照 · '+D.report.id+' · '+D.study_note.split('；').at(-1)+' · 最终诊断裁判：'+(D.verdict.label||D.verdict.status)+'. 所有原始输出保持原样。';
document.body.prepend(label);
const exporter=URL.createObjectURL(new Blob([raw],{type:'application/json'}));
new MutationObserver(()=>{const e=document.getElementById('export');if(e&&e.href!==exporter){e.href=exporter;e.download=D.report.id+'.json';e.textContent='导出快照完整数据 ↓';}
for(const id of ['case-select','case-search','previous-case','next-case','metric','depth','candidates','rollouts','eval-samples','semantic-similarity-floor','max-steps','max-inflight','max-api-calls','model','system','question','instruction','start','stop']){const x=document.getElementById(id);if(x&&!x.disabled)x.disabled=true;}
document.querySelectorAll('#tools input,[data-depth]').forEach(x=>{if(!x.disabled)x.disabled=true;});}).observe(document.body,{subtree:true,childList:true,attributes:true,attributeFilter:['href','disabled']});
'''.replace('PACKED_DATA', packed)
    # The renderer remains the production renderer; only its API transport and initial run are replaced.
    scripts = '<script>document.addEventListener("DOMContentLoaded", async()=>{\n' + bootstrap + '\n' + source + '\n});</script>'
    page = page.replace('</body>', scripts + '</body>')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(page)
    return {'html': str(destination), 'run_id': report['id'], 'events': len(events),
            'sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
            'source_trace_sha256': hashlib.sha256((run_dir / 'trace.jsonl').read_bytes()).hexdigest(),
            'self_contained': True, 'read_only': True}
