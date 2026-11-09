"""Audited HCC source alignment and endpoint interpretation; no runtime code."""
import csv
import hashlib
import json
import math
import shutil
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

SEQUENCES = ('DWI', 'T1-ART', 'T1-DL', 'T1-NC', 'T1-PV', 'T2')
MATCH_FIELDS = ('pathology', 'Age', 'Gender', 'HBV', 'Cirrhosis', 'AFP', 'Tumor_size', 'T', 'MVI', 'Grade')
NUMERIC_MATCH = {'Age', 'AFP', 'Tumor_size'}
INITIAL = ('Gender', 'Age', 'height', 'weight', 'BMI', 'smoke', 'alcohol', 'HBV',
           'hypertension', 'diabetes', 'Cirrhosis', 'child_pugh_grade')
LABS = ('AFP', 'AST', 'ALP', 'GGT', 'ALB', 'BIL', 'PT', 'PLT', 'INR')
MISSING = {'', 'na', 'n/a', 'nan', 'none', 'null', 'unknown', 'missing'}
EVENT_COL = '复发事件：原位复发、肝内转移、肝外转移、死亡'


def _json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def _jsonl(path, rows):
    Path(path).write_text(''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n'
                                  for row in rows), encoding='utf-8')


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def clean(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value.lower() in MISSING:
            return None
        return value
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def number(value):
    value = clean(value)
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def match_key(row):
    key = []
    for name in MATCH_FIELDS:
        value = clean(row.get(name))
        if name in NUMERIC_MATCH and value is not None:
            try:
                value = format(Decimal(str(value)).normalize(), 'f')
            except InvalidOperation as exc:
                raise ValueError(f'invalid match field {name}') from exc
        key.append(str(value).casefold() if value is not None else None)
    return tuple(key)


def align_rows(clinical, baseline):
    """Reject duplicate or ambiguous exact clinical tuples; never zip by row order."""
    index = defaultdict(list)
    for row in baseline:
        if row.get('pathology') == 'HCC':
            index[match_key(row)].append(row['patient_id'])
    seen = set()
    matched = []
    for row in clinical:
        if clean(row.get('pathology')) != 'HCC':
            continue
        key = match_key(row)
        candidates = index.get(key, [])
        if len(candidates) != 1 or candidates[0] in seen:
            raise ValueError('missing, duplicate or ambiguous exact clinical match')
        seen.add(candidates[0])
        matched.append((row, candidates[0]))
    if len(seen) != sum(row.get('pathology') == 'HCC' for row in baseline):
        raise ValueError('baseline HCC cohort does not match clinical cohort')
    return matched


def audit_endpoint(row, horizon=730):
    """Event/time interpretation for audit; uncertain records are quarantined."""
    r, o = number(row.get('RFS_time')), number(row.get('OS_time'))
    rs, os_ = number(row.get('RFS_status')), number(row.get('OS_status'))
    remark = clean(row.get(EVENT_COL))
    if r is None or o is None or r <= 0 or o <= 0 or rs not in (0, 1) or os_ not in (0, 1):
        return {'valid': False, 'reason': 'missing_or_invalid_time_or_status'}
    if r > o:
        return {'valid': False, 'reason': 'rfs_time_after_os_time'}
    if rs == 1:
        if remark and any(word in remark for word in ('复发', '转移')):
            kind = 'recurrence'
        elif remark == '死亡' and os_ == 1 and r == o:
            kind = 'competing_death'
        else:
            return {'valid': False, 'reason': 'unresolved_rfs_event'}
    elif os_ == 1 and r == o:
        if remark not in (None, '死亡'):
            return {'valid': False, 'reason': 'discordant_death_remark'}
        kind = 'competing_death'
    elif remark is not None:
        return {'valid': False, 'reason': 'event_remark_without_rfs_status'}
    else:
        kind = 'censored'
    if kind == 'recurrence' and os_ == 1 and o < r:
        return {'valid': False, 'reason': 'recurrence_after_death'}
    # An OS event later than the recurrence-free last follow-up cannot establish
    # recurrence status after that last follow-up.
    return {'valid': True, 'event': kind, 'time_days': r,
            'known_730d': kind != 'censored' and r <= horizon or r >= horizon,
            'outcome_730d': int(kind == 'recurrence' and r <= horizon) if r >= horizon or kind != 'censored' else None}


def _clinical_rows(path):
    from openpyxl import load_workbook
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        it = book.active.values
        next(it)
        fields = list(next(it))
        if fields[0] != 'ID' or len(fields) != len(set(fields)):
            raise ValueError('unexpected clinical header')
        return [dict(zip(fields, row)) for row in it if any(v is not None for v in row)]
    finally:
        book.close()


def _features(folder):
    result = defaultdict(dict)
    hashes = {}
    for sequence in SEQUENCES:
        path = Path(folder) / 'features' / f'tumor_{sequence.replace("-", "_")}_rad_features.csv'
        hashes[sequence] = _sha(path)
        with path.open(newline='', encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                pid = row.pop('patient_id')
                if sequence in result[pid]:
                    raise ValueError('duplicate feature patient and sequence')
                result[pid][sequence] = {name: number(value) for name, value in row.items()}
    return result, hashes


def _remove_output_tree(root):
    """Clean an incomplete output, including SMB's automatic sidecar removals."""
    def onerror(function, path, exc_info):
        if not (Path(path).name.startswith('._') and isinstance(exc_info[1], FileNotFoundError)):
            raise exc_info[1]
    shutil.rmtree(root, onerror=onerror)
