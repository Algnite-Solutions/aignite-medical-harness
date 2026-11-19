"""Recover explicitly committed diagnoses from final content, without a gold answer."""
from dataclasses import dataclass
import json
import re

VERSION = 'explicit_diagnosis_v5'


@dataclass(frozen=True)
class DiagnosisExtraction:
    answer: str
    method: str
    start: int
    end: int
    raw_span: str


def _plain(value):
    value = re.sub(r'\*\*|__|`', '', value).strip()
    value = re.sub(r'^\s*(?:[-*>]+\s*|#{1,6}\s*)', '', value)
    return value.strip().rstrip('.').strip()


def _key(value):
    return re.sub(r'[^a-z0-9]+', ' ', value.casefold()).strip()


def _claim(value, offset):
    """Remove an explicit grammatical lead-in, preserving diagnostic qualifiers."""
    match = re.match(r'\s*(?:The\s+)?(?:most\s+likely\s+)?diagnosis\s+is\s+(?:an?\s+)?', value, re.I)
    if match:
        offset += match.end()
        value = value[match.end():]
    return value, offset


def _compatible(a, b):
    if _key(a) == _key(b):
        return True
    # A repeated final field may omit a following explanatory causal clause.
    for short, long in [(a, b), (b, a)]:
        if long.casefold().startswith(short.casefold()):
            tail = long[len(short):]
            if tail.startswith(',') or re.match(r'\s+(?:causing|resulting|due\s+to)\b', tail, re.I):
                return True
    return False


def recover_diagnosis(content):
    """Only explicit final/diagnosis fields or an opening 'most likely' claim.

    Never read reasoning_content, choose among differentials, strip 'or'/subtypes,
    or infer a diagnosis from clinical observations. Ambiguous conflicts stay missing.
    """
    if not isinstance(content, str) or not content.strip():
        return None
    text = re.sub(r'<think>.*?</think>', lambda m: ' ' * len(m[0]), content, flags=re.S | re.I)
    # Some backends put an unpaired closing reasoning tag in content. Only the
    # body after that boundary is a final answer; never inspect its prefix.
    closings = list(re.finditer(r'</think\s*>', text, re.I))
    if closings and not re.search(r'<think\b', text, re.I):
        boundary = closings[-1].end()
        text = ' ' * boundary + text[boundary:]
    if re.search(r'</?think\b|<tool_call\b', text, re.I):
        return None
    fields, inline_final, block_final = [], [], []
    lines = list(re.finditer(r'[^\n]+', text))
    pattern = re.compile(r'^\s*(?:#{1,6}\s*|>\s*)?(?:\*\*|__)?'
                         r'(Final\s+diagnosis|Final\s+answer|Most\s+likely\s+diagnosis|Primary\s+diagnosis|Diagnosis)'
                         r'(?:\*\*|__)?\s*:?(?:\*\*|__)?\s*(.*)$', re.I)
    for index, line in enumerate(lines):
        match = pattern.fullmatch(line[0])
        if not match:
            continue
        label, value = match[1], match[2]
        # A label without ':' is only accepted as a standalone heading.
        if ':' not in line[0] and value.strip():
            continue
        start = line.start() + match.start(2)
        block = not _plain(value)
        if block:
            if index + 1 >= len(lines):
                continue
            following = lines[index + 1]
            if pattern.fullmatch(following[0]):
                continue
            value, start = following[0], following.start()
        value, start = _claim(value, start)
        answer = _plain(value)
        if not answer or re.search(r'<[^>]+>|\b(?:my choice|your diagnosis|your answer)\b', answer, re.I):
            continue
        if len(answer) > 800 or answer.endswith(':'):
            continue
        extraction = DiagnosisExtraction(answer, 'explicit_' + _key(label).replace(' ', '_'),
                                         start, start + len(value), content[start:start + len(value)])
        # A long narrative below a heading is not itself a diagnostic field.
        if block and len(answer) > 200:
            continue
        fields.append(extraction)
        if _key(label) in {'final diagnosis', 'final answer'}:
            (block_final if block else inline_final).append(extraction)
    if fields:
        # An inline final field remains more explicit than narrative under a
        # heading. A final heading nevertheless outranks provisional/other
        # diagnostic headings; disagreements at the same level remain invalid.
        fields = inline_final or block_final or fields
        if any(not _compatible(a.answer, b.answer) for i, a in enumerate(fields) for b in fields[i+1:]):
            return None
        return fields[-1]
    # Free prose is not searched: only an explicit diagnostic assertion in the
    # opening paragraph, before evidence or differential sections, is eligible.
    start = len(text) - len(text.lstrip())
    paragraph = re.split(r'\n\s*\n', text[start:], maxsplit=1)[0]
    claim = re.search(r'\b(?:the\s+)?most\s+likely\s+diagnosis'
                      r'(?:\s+based\s+on[^.\n]{0,180}?)?\s+is\s+(?:an?\s+)?', paragraph, re.I)
    if claim and claim.start() < 600:
        value = paragraph[claim.end():].strip()
        value_start = start + claim.end() + len(paragraph[claim.end():]) - len(paragraph[claim.end():].lstrip())
        answer = _plain(value)
        if answer and len(answer) <= 800:
            return DiagnosisExtraction(answer, 'opening_explicit_diagnostic_assertion',
                                       value_start, value_start + len(value), content[value_start:value_start+len(value)])
    conclusion = re.search(r'\bthe\s+findings\s+are\s+(?:most\s+)?consistent\s+with\s+', paragraph, re.I)
    if conclusion and conclusion.start() < 600:
        value = paragraph[conclusion.end():].strip()
        value_start = start + conclusion.end() + len(paragraph[conclusion.end():]) - len(paragraph[conclusion.end():].lstrip())
        if value and len(value) <= 800:
            return DiagnosisExtraction(_plain(value), 'opening_explicit_evidence_conclusion',
                                       value_start, value_start + len(value), content[value_start:value_start+len(value)])
    # Structured diagnoses outside the older parser's narrow JSON schema.
    try:
        obj = json.loads(re.sub(r'^```(?:json)?\s*|\s*```$', '', text.strip(), flags=re.I))
        if isinstance(obj, dict):
            values = [v for k, v in obj.items() if _key(k) in {'answer', 'diagnosis', 'final diagnosis', 'final answer'}
                      and isinstance(v, str) and _plain(v)]
            if values and len({_key(v) for v in values}) == 1:
                # JSON escaping can prevent a raw contiguous span; leave token
                # alignment unavailable rather than fabricate token probabilities.
                return DiagnosisExtraction(_plain(values[0]), 'explicit_json_diagnosis', -1, -1, values[0])
    except (ValueError, TypeError):
        pass
    return None
