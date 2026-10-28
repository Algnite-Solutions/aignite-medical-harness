"""Two provider lanes: official Qwen and official DeepSeek, fixed 8-case avg@8."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ama.cli import _load_dotenv
from ama.recorder import write_json
from medical_search_avg8 import ROOT, balanced_cohort, aggregate

MODELS = ('qwen36-dashscope', 'deepseek-v4.1-flash-1017')


def process_alive(pid):
    result = subprocess.run(['ps', '-p', str(pid), '-o', 'stat='], capture_output=True, text=True)
    return result.returncode == 0 and result.stdout.strip() and not result.stdout.strip().startswith('Z')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--env-file', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reuse-deepseek', type=Path)
    parser.add_argument('--reuse-qwen', type=Path)
    parser.add_argument('--seed-deepseek', type=Path)
    parser.add_argument('--wait-deepseek-pid', type=int)
    parser.add_argument('--wait-qwen-pid', type=int)
    parser.add_argument('--resume-supervisor-update', action='store_true')
    args = parser.parse_args()
    _load_dotenv(args.env_file)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    dataset = args.dataset.resolve()
    ids = balanced_cohort(dataset)
    source = json.loads((ROOT / 'ama.json').read_text())['models']
    configs = {m: dict(source[m], temperature=1.0, max_tokens=8192) for m in MODELS}
    for model, key in zip(MODELS, ('QWEN_API_KEY', 'DEEPSEEK_API_KEY')):
        if configs[model]['api_key_env'] != key or not os.environ.get(key):
            raise ValueError(f'{model} requires {key}')
    files = [Path(__file__).resolve(), ROOT/'scripts/medical_search_avg8.py',
             ROOT/'scripts/medical_search_pilot.py', ROOT/'examples/medical_text_tools.py',
             dataset/'episodes.jsonl', dataset/'targets.jsonl', dataset/'instructions.txt',
             *sorted((ROOT/'src/ama').glob('*.py')), ROOT/'src/ama/guidelines.json']
    manifest = {'models': list(MODELS), 'model_configs': configs, 'episode_ids': ids,
                'dataset': str(dataset), 'temperature': 1.0, 'repetitions': 8,
                'expected_runs': 256, 'max_calls': 8, 'reserve_final_call': True,
                'reuse_deepseek': str(args.reuse_deepseek.resolve()) if args.reuse_deepseek else None,
                'reuse_qwen': str(args.reuse_qwen.resolve()) if args.reuse_qwen else None,
                'seed_deepseek': str(args.seed_deepseek.resolve()) if args.seed_deepseek else None,
                'mixed_provider_results_authorized': True,
                'request_interval_seconds_per_lane': 12,
                'source_hashes': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    mp = out/'experiment.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        previous = json.loads(mp.read_text())
        changed = {k for k in set(previous['source_hashes']) | set(manifest['source_hashes'])
                   if previous['source_hashes'].get(k) != manifest['source_hashes'].get(k)}
        if (not args.resume_supervisor_update or changed != {str(Path(__file__).resolve())}
                or {k:v for k,v in previous.items() if k != 'source_hashes'} !=
                   {k:v for k,v in manifest.items() if k != 'source_hashes'}):
            raise ValueError('Protocol/source changed; choose a fresh output directory')
        with (out/'supervisor-updates.jsonl').open('a') as stream:
            stream.write(json.dumps({'previous_manifest': previous,
                                    'reason': 'Continue remaining samples after recorded HTTP429 failures; no resampling'}) + '\n')
    write_json(mp, manifest)
    write_json(out/'models.json', {'models': configs})
    if args.reuse_qwen:
        dest = out/'qwen36-dashscope'
        if not dest.exists():
            dest.symlink_to(args.reuse_qwen.resolve(), target_is_directory=True)
    if args.reuse_deepseek:
        dest = out/'deepseek-v4.1-flash-1017'
        if not dest.exists():
            dest.symlink_to(args.reuse_deepseek.resolve(), target_is_directory=True)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(ROOT/'src') + os.pathsep + env.get('PYTHONPATH', '')
    states = {m: 'waiting' for m in MODELS}

    def lane(model):
        wait_pid = args.wait_deepseek_pid if model == 'deepseek-v4.1-flash-1017' else args.wait_qwen_pid
        if wait_pid:
            while process_alive(wait_pid):
                time.sleep(5)  # Original in-flight repetition finishes before taking ownership.
        states[model] = 'running'
        consecutive_rate_failures = 0
        try:
            for rep in range(1, 9):
                folder = out/model/f'rep-{rep:02}'
                folder.mkdir(parents=True, exist_ok=True)
                if model == 'deepseek-v4.1-flash-1017' and args.seed_deepseek:
                    previous = args.seed_deepseek/f'rep-{rep:02}'/'progress.json'
                    if previous.exists() and not (folder/'progress.json').exists():
                        # Raw run paths retain their original provider/config provenance.
                        write_json(folder/'progress.json', json.loads(previous.read_text()))
                command = [sys.executable, str(ROOT/'scripts/medical_search_pilot.py'),
                           '--dataset', str(dataset), '--out', str(folder), '--model', model,
                           '--config', str(out/'models.json'), '--tools', str(ROOT/'examples/medical_text_tools.py'),
                           '--reserve-final-call', '--keep-failed-attempts', '--request-interval', '12']
                for case in ids:
                    command += ['--episode', case]
                while True:
                    progress_path = folder/'progress.json'
                    before = json.loads(progress_path.read_text()) if progress_path.exists() else {}
                    with (folder/'console.log').open('a') as log:
                        result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    if not result.returncode:
                        break
                    after = json.loads(progress_path.read_text()) if progress_path.exists() else {}
                    new = [row for key, row in after.items() if key not in before]
                    errors = [row for row in new if row['termination'] == 'api_error']
                    if not new or not errors or any('HTTP 429' not in (r.get('error') or '') for r in errors):
                        raise RuntimeError(f'{model} rep-{rep:02} exited {result.returncode}; see console.log')
                    consecutive_rate_failures = 1 if any(r['termination'] == 'completed' for r in new) else consecutive_rate_failures + 1
                    if consecutive_rate_failures >= 3:
                        raise RuntimeError('Three consecutive samples failed with HTTP429; provider needs review')
                    # Preserve failed sample IDs, continue only remaining cases after cooldown.
                    with (out/(model+'-recovery.jsonl')).open('a') as log:
                        log.write(json.dumps({'event': 'continue_after_recorded_429', 'repetition': rep,
                                              'recorded_samples': len(after), 'cooldown_seconds': 60})+'\n')
                    states[model] = 'cooldown_after_429'
                    time.sleep(60)
                    states[model] = 'running'
            states[model] = 'completed'
        except Exception as exc:
            states[model] = 'stopped: ' + str(exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(lane, m) for m in MODELS]
        while True:
            write_json(out/'summary.json', aggregate(out, manifest))
            done = all(f.done() for f in futures)
            write_json(out/'status.json', {'state': 'completed' if done and all(v == 'completed' for v in states.values())
                                          else 'stopped' if done else 'running',
                                          'pid': os.getpid(), 'heartbeat_unix': time.time(), 'lanes': dict(states)})
            if done:
                for future in futures:
                    future.result()
                break
            time.sleep(5)


if __name__ == '__main__':
    main()
