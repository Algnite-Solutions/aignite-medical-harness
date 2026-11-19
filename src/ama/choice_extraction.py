"""Explicit multiple-choice commitments from final content only; no gold lookup."""
from dataclasses import dataclass
import json
import re

VERSION = 'explicit_choice_v1'


@dataclass(frozen=True)
class ChoiceExtraction:
    answer: str
    method: str
    start: int
    end: int
    raw_span: str


def _letter(value, allowed):
    value = re.sub(r'\*\*|__|`', '', value).strip()
    m = re.match(r'(?:(?:option|choice|answer)\s*[:：]?\s*)?[\[(]?([A-Z])[\])]?(.*)$', value, re.I)
    if not m or m[1].upper() not in allowed:
        return None
    tail = m[2].strip()
    # A leading article in a disease sentence is not an option label.
    if tail and tail[0] not in '.:：;—–-(':
        return None
    # Reject multi-choice commitments; qualifiers after a clear label are retained as evidence.
    if re.match(r'^[\s,|/]*(?:or|and)?[\s,|/]*[A-Z](?=$|[^a-zA-Z])', m[2], re.I):
        return None
    return m[1].upper()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result and result[key] != value:
            raise ValueError('Conflicting JSON fields')
        result[key] = value
    return result


def recover_choice(content, allowed='ABCDE'):
    if not isinstance(content, str) or not content.strip():
        return None
    text = re.sub(r'<think>.*?</think>', lambda m: ' ' * len(m[0]), content, flags=re.S | re.I)
    if '</think>' in text and '<think>' not in text:
        end = text.rfind('</think>') + len('</think>')
        text = ' ' * end + text[end:]
    if re.search(r'</?think\b|<tool_call\b', text, re.I):
        return None
    pattern = re.compile(r'^\s*(?:#{1,6}\s*)?(?:\*\*|__)?'
        r'(Final\s+(?:option|choice|answer|diagnosis)|Answer|Option|Choice)'
        r'(?:\*\*|__)?\s*[:：]?(?:\*\*|__)?\s*(.*?)\s*$', re.I)
    lines = list(re.finditer(r'[^\n]+', text))
    finals, ordinary = [], []
    for index, line in enumerate(lines):
        m = pattern.fullmatch(line[0])
        if not m:
            continue
        if ':' not in line[0] and '：' not in line[0] and m[2].strip():
            continue
        value, start = m[2], line.start() + m.start(2)
        if not re.sub(r'\*\*|__', '', value).strip():
            if index + 1 >= len(lines):
                continue
            value, start = lines[index + 1][0], lines[index + 1].start()
        letter = _letter(value, allowed)
        if letter:
            item = ChoiceExtraction(letter, 'explicit_choice_field', start, start + len(value), value)
            (finals if m[1].lower().startswith('final') else ordinary).append(item)
    values = finals or ordinary
    if values:
        return values[-1] if len({x.answer for x in values}) == 1 else None
    raw = re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip(), flags=re.I)
    try:
        obj = json.loads(raw, object_pairs_hook=_unique)
        if isinstance(obj, dict):
            candidates = [_letter(v, allowed) for k, v in obj.items()
                if re.sub(r'[^a-z]', '', k.lower()) in {'answer', 'option', 'choice', 'finaloption', 'finalchoice', 'finalanswer'}
                and isinstance(v, str)]
            candidates = [x for x in candidates if x]
            if candidates and len(set(candidates)) == 1:
                return ChoiceExtraction(candidates[0], 'explicit_choice_json', -1, -1, raw)
    except (TypeError, ValueError):
        pass
    assertions = []
    for m in re.finditer(r'\b(?:the\s+)?(?:correct|best)\s+(?:answer|option|choice)\s+is\s+(.*?)(?:\n|$)', text, re.I):
        label = _letter(m[1], allowed)
        if label:
            assertions.append(ChoiceExtraction(label, 'explicit_choice_assertion', m.start(1), m.end(1), m[1]))
    if assertions:
        return assertions[-1] if len({x.answer for x in assertions}) == 1 else None
    label = _letter(raw, allowed) if re.fullmatch(r'[\s*`_\[(]*[A-Z][\s*`_\])\.]*', raw, re.I) else None
    return ChoiceExtraction(label, 'standalone_choice', text.find(raw), text.find(raw) + len(raw), raw) if label else None
