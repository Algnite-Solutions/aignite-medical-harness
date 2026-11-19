"""Offline integrity checks for the seven-condition, selected Search UI archives."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(root, node=None):
    root = Path(root)
    plan = json.loads((root / 'plan.json').read_text())
    records = json.loads((root / 'case_results.json').read_text())
    verified = []
    for case in records:
        if not case['selected']:
            continue
        assert len(case['records']) == 7
        rows = {r['condition']['name']: r for r in case['records']}
        assert set(rows) == {c['name'] for c in plan['conditions']}
        inputs = []
        for export in case['exports']:
            html_path = Path(export['html'])
            text = html_path.read_text()
            packed = re.search(r'const packed = "([A-Za-z0-9+/=]+)";', text).group(1)
            bundle = json.loads(gzip.decompress(base64.b64decode(packed)))
            report = bundle['report']
            source = Path(report['run_dir'])
            assert report == json.loads((source / 'report.json').read_text())
            assert bundle['result'] == json.loads((source / 'result.json').read_text())
            for name, expected in bundle['source_files_sha256'].items():
                assert digest(source / name) == expected
            assert report['id'] == export['run_id']
            assert digest(html_path) == export['sha256']
            assert digest(source / 'trace.jsonl') == export['source_trace_sha256']
            assert bundle['initial'] == json.loads((source / 'initial_input.json').read_text())
            raw_events = [json.loads(line) for line in (source / 'trace.jsonl').read_text().splitlines()]
            assert len(raw_events) == len(bundle['details'])
            for event in raw_events:
                saved = bundle['details'][str(event['sequence'])]
                original = dict(saved)
                if event['kind'] == 'model_request':
                    request = original.pop('request')
                    with gzip.open(source / event['request_path'], 'rt') as stream:
                        assert request == json.load(stream)
                assert original == event
            assert len(bundle['images']) == len(bundle['initial']['images'])
            for actual, image in zip(bundle['case']['images'], bundle['initial']['images']):
                data = base64.b64decode(actual['url'].split(',', 1)[1])
                assert hashlib.sha256(data).hexdigest() == image['sha256']
            assert not re.findall(r'<(?:script|link|img)[^>]+(?:src|href)="([^"]+)"', text)
            scripts = re.findall(r'<script[^>]*>([\s\S]*?)</script>', text)
            assert len(scripts) == 1
            if node:
                with tempfile.NamedTemporaryFile(suffix='.js', mode='w') as stream:
                    stream.write(scripts[0]); stream.flush()
                    result = subprocess.run([node, '--check', stream.name], capture_output=True, text=True)
                    assert result.returncode == 0, result.stderr
            assert report['config']['candidates'] == report['config']['eval_samples'] == 8
            assert report['config']['tools'] == ['pubmed_search', 'analyze_images']
            assert report['generation_config']['chat_template_kwargs']['enable_thinking']
            assert report['image_delivery'] == 'tool_only'
            assert report['reference_visibility'] == 'evaluator_only'
            inputs.append(bundle['initial'])
        # All conditions see exactly the same case, tools and agent input.
        for initial in inputs[1:]:
            for key in ['history', 'tools', 'generation_config', 'images', 'image_delivery']:
                assert initial[key] == inputs[0][key], key
        verified.append({'case_id': case['case_id'], 'html_count': len(case['exports']),
                         'all_source_records_identical': True,
                         'same_agent_inputs': True, 'inline_js_syntax_validated': bool(node)})
    result = {'selected_cases': verified, 'selected_case_count': len(verified),
              'html_count': sum(v['html_count'] for v in verified),
              'attempted_cases': len(records), 'original_records_preserved': True,
              'selection_is_outcome_based': True,
              'not_an_aggregate_performance_estimate': True,
              'file_browser_preview': 'Not performed: browser URL policy blocks file://; no workaround attempted.'}
    (root / 'archive_validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--node')
    args = parser.parse_args()
    print(json.dumps(validate(args.root, args.node), ensure_ascii=False, indent=2))
