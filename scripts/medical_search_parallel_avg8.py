"""Two provider lanes: official Qwen and MEDAI DeepSeek, fixed 8-case avg@8."""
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

MODELS = ('qwen36-dashscope', 'deepseek-v4-flash')


def process_alive(pid):
    result = subprocess.run(['ps', '-p', str(pid), '-o', 'stat='], capture_output=True, text=True)
    return result.returncode == 0 and result.stdout.strip() and not result.stdout.strip().startswith('Z')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--env-file', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reuse-deepseek', type=Path)
    parser.add_argument('--wait-deepseek-pid', type=int)
    args = parser.parse_args()
    _load_dotenv(args.env_file)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    dataset = args.dataset.resolve()
    ids = balanced_cohort(dataset)
    source = json.loads((ROOT / 'ama.json').read_text())['models']
    configs = {m: dict(source[m], temperature=1.0, max_tokens=8192) for m in MODELS}
    for model, key in zip(MODELS, ('QWEN_API_KEY', 'MEDAI_API_KEY')):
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
                'request_interval_seconds_per_lane': 12,
                'source_hashes': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    mp = out/'experiment.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise ValueError('Protocol/source changed; choose a fresh output directory')
    write_json(mp, manifest)
    write_json(out/'models.json', {'models': configs})
    if args.reuse_deepseek:
        dest = out/'deepseek-v4-flash'
        if not dest.exists():
            dest.symlink_to(args.reuse_deepseek.resolve(), target_is_directory=True)
    env = dict(os.environ)
    env['PYTHONPATH'] = str(ROOT/'src') + os.pathsep + env.get('PYTHONPATH', '')
    states = {m: 'waiting' for m in MODELS}

    def lane(model):
        if model == 'deepseek-v4-flash' and args.wait_deepseek_pid:
            while process_alive(args.wait_deepseek_pid):
                time.sleep(5)  # Original in-flight repetition finishes before taking ownership.
        states[model] = 'running'
        try:
            for rep in range(1, 9):
                folder = out/model/f'rep-{rep:02}'
                folder.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, str(ROOT/'scripts/medical_search_pilot.py'),
                           '--dataset', str(dataset), '--out', str(folder), '--model', model,
                           '--config', str(out/'models.json'), '--tools', str(ROOT/'examples/medical_text_tools.py'),
                           '--reserve-final-call', '--keep-failed-attempts', '--request-interval', '12']
                for case in ids:
                    command += ['--episode', case]
                with (folder/'console.log').open('a') as log:
                    result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f'{model} rep-{rep:02} exited {result.returncode}; see console.log')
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
                                          'pid': os.getpid(), 'lanes': dict(states)})
            if done:
                for future in futures:
                    future.result()
                break
            time.sleep(5)


if __name__ == '__main__':
    main()
