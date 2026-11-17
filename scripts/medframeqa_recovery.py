"""Resume existing onboarding batches with bounded, audited transport recovery.

Returned answers are final. Only terminal failures without an assistant response
can be retried. Uses the original native runner and merge/eval, never re-scores
or rewrites previous model responses. The retry amendment is separate from the
original frozen generation settings.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import re
import shutil
import time

from ama.cli import _load_dotenv
from ama.regression.inputs import digest as _sha_file
from ama.model import Model
from ama.recovery_run import retry_after_seconds
from ama.regression.inputs import BASE_FILES
from ama.runner import execute
from scripts.medframeqa_onboarding import read, run_model


def write_atomic(path, value):
    path = Path(path)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    pending.replace(path)


def response_received(native):
    """A Responses terminal result is returned output even without final text."""
    native = Path(native)
    histories = read(native / 'messages.json')
    if any(message['role'] == 'assistant' for messages in histories.values() for message in messages):
        return True
    events = [json.loads(line) for line in (native / 'diagnostics.jsonl').read_text().splitlines() if line.strip()]
    return any((event.get('response_metadata') or {}).get('status') in {'completed', 'incomplete', 'failed'}
               for event in events if event.get('kind') == 'model_call')


def inspect_failure(native):
    """Return a retry delay hint only for no-response transport/server errors."""
    native = Path(native)
    manifest = read(native / 'manifest.json')
    rows = [json.loads(line) for line in (native / 'decisions.jsonl').read_text().splitlines() if line.strip()]
    if manifest['termination'] == 'running' or len(rows) != 1:
        raise ValueError('uncertain or malformed prior run; no replay')
    row = rows[0]
    if response_received(native):
        return False, 0
    if row['termination'] != 'api_error' or row.get('decision') is not None:
        return False, 0
    calls = [json.loads(line) for line in (native / 'diagnostics.jsonl').read_text().splitlines()
             if line.strip()]
    calls = [event for event in calls if event.get('kind') == 'model_call']
    call = calls[-1] if calls else {}
    if 'retryable' in call:
        retryable = call['retryable'] is True
    else:
        error = row.get('error') or ''
        http = re.search(r'HTTP (\d+)', error)
        retryable = (int(http[1]) in {408, 409, 429} or 500 <= int(http[1]) <= 599) if http else (
            error.startswith(('model connection failed: ', 'Responses connection failed: ')))
    delay = max((retry_after_seconds((event.get('rate_limit_headers') or {}).get('retry-after'))
                 for event in calls), default=0)
    return retryable, delay


def recover_blocked(root, alias, config, *, max_attempts=6, cooldown=5):
    """Retry the failed case under the same per-model lock; preserve all attempts."""
    out = root / 'runs' / alias
    with (out / 'process.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = out / 'batch.json'
        batch = read(record)
        if batch['status'] != 'blocked':
            return True
        eid, current = list(batch['runs'].items())[-1]
        possible, provider_delay = inspect_failure(current)
        # Invalid returned output is final. A non-retryable API error requires
        # inspection (e.g. authentication); do not spend the cohort on bad auth.
        row = json.loads((Path(current) / 'decisions.jsonl').read_text().strip())
        if not possible:
            if row['termination'] == 'api_error' and not response_received(current):
                return False
            batch['status'] = 'returned_output_frozen'
            write_atomic(record, batch)
            return True
        prior = batch.setdefault('transport_attempts', {}).setdefault(eid, [current])
        if prior[-1] != current:
            raise ValueError('attempt ledger differs from selected run')
        runtime = out / 'runtime'
        if any((runtime / name).exists() for name in ('targets.jsonl', 'eval.json')):
            raise ValueError('scoring references present in inference projection')
        prepared = root / 'processed/ama-evaluation/medframeqa/full/inputs'
        for name in BASE_FILES:
            if _sha_file(runtime / name) != _sha_file(prepared / name):
                raise ValueError('runtime input drift')
        for name, sha in read(root / 'cohort.json')['source_identity'].items():
            if name.startswith('artifacts/') and _sha_file(runtime / name) != sha:
                raise ValueError('runtime image drift')
        model = Model.from_config(alias, config, timeout=batch['settings']['timeout'])
        if model.config != batch['settings']['model_config']:
            raise ValueError('model configuration drift')
        while len(prior) < max_attempts:
            attempt = len(prior) + 1
            wait = max(provider_delay, min(60, cooldown * 2 ** (attempt - 2)))
            event_path = out / 'recovery-attempts.jsonl'
            event = {'episode_id': eid, 'attempt': attempt, 'previous': current,
                     'status': 'scheduled', 'wait_seconds': wait, 'at_unix': time.time()}
            with event_path.open('a') as stream:
                stream.write(json.dumps(event) + '\n')
            print(f'{alias}: transport retry {attempt}/{max_attempts}, wait={wait}s', flush=True)
            time.sleep(wait)
            attempt_root = out / 'recovery-v1' / eid / f'attempt-{attempt:02d}'
            if attempt_root.exists():
                raise ValueError('uncertain unrecorded recovery attempt; no replay')
            native = execute(runtime, model, episode_ids=[eid], runs_root=attempt_root, max_calls=1)
            current = str(native)
            prior.append(current)
            batch['runs'][eid] = current
            batch['status'] = 'blocked'
            write_atomic(record, batch)
            possible, provider_delay = inspect_failure(native)
            row = json.loads((native / 'decisions.jsonl').read_text().strip())
            with event_path.open('a') as stream:
                stream.write(json.dumps({**event, 'status': 'returned', 'native_run': current,
                                         'termination': row['termination'], 'error': row.get('error')}) + '\n')
            if not possible:
                if row['termination'] == 'api_error' and not response_received(current):
                    return False
                batch['status'] = 'transport_recovered'
                write_atomic(record, batch)
                return True
        # An unavailable case remains in the final denominator. Continue other
        # distinct questions rather than dropping it or blocking the whole batch.
        batch.setdefault('transport_exhausted', []).append(eid)
        batch['status'] = 'transport_exhausted_continue'
        write_atomic(record, batch)
        print(f'{alias}: transport attempts exhausted for {eid}; retained, continue cohort', flush=True)
        return True


def finish_model(root, alias, config, *, max_attempts=6, cooldown=5):
    if not alias or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._' for c in alias):
        raise ValueError('unsafe alias')
    root = root.resolve()
    out = root / 'runs' / alias
    batch = read(out / 'batch.json')
    policy = {'schema': 'ama-medframeqa-recovery-amendment-v1',
        'authorization': 'User requested automatic retry and completion of remaining cases',
        'max_attempts_per_case_including_prior': max_attempts, 'cooldown_seconds': cooldown,
        'max_local_backoff_seconds': 60, 'honor_retry_after': True,
        'retry_only_no_response_transport': True, 'returned_answers_are_final': True,
        'continue_other_cases_after_exhaustion': True,
        'generation_settings_unchanged': batch['settings'],
        'controller_sha256': _sha_file(Path(__file__))}
    policy_path = out / 'recovery-policy-v1.json'
    if policy_path.exists():
        if read(policy_path) != policy:
            raise ValueError('recovery policy drift')
    else:
        shutil.copyfile(out / 'batch.json', out / 'before-recovery-v1.batch.json')
        write_atomic(policy_path, policy)
    # Validate frozen inputs/code/settings via the original path before allowing
    # recovery. Its blocked guard runs after those settings checks and before calls.
    while True:
        try:
            result = run_model(root, alias, config, timeout=batch['settings']['timeout'])
        except ValueError as exc:
            if str(exc) != 'prior API/pilot failure requires inspection; no automatic retry':
                raise
            result = {'status': 'blocked'}
        if result['status'] == 'completed':
            write_atomic(out / 'recovery-result.json', result)
            return result
        if not recover_blocked(root, alias, config, max_attempts=max_attempts, cooldown=cooldown):
            result = {'model': alias, 'status': 'blocked_nonretryable_api_error'}
            write_atomic(out / 'recovery-result.json', result)
            return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--env-file', type=Path, default=Path('.env'))
    p.add_argument('--model', action='append', required=True)
    p.add_argument('--max-attempts', type=int, default=6)
    p.add_argument('--cooldown', type=float, default=5)
    args = p.parse_args()
    if not 1 <= args.max_attempts <= 10 or args.cooldown <= 0 or len(args.model) != len(set(args.model)):
        p.error('require 1–10 attempts, positive cooldown and distinct models')
    _load_dotenv(args.env_file)
    with ThreadPoolExecutor(max_workers=min(4, len(args.model))) as pool:
        results = list(pool.map(lambda alias: finish_model(args.root, alias, args.config,
            max_attempts=args.max_attempts, cooldown=args.cooldown), args.model))
    write_atomic(args.root / 'recovery-status.json', results)


if __name__ == '__main__': main()
