"""Answer-based experimental metrics. Pure functions; no model or embedding calls."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
import re
import unicodedata

METRICS = ('answer_concentration', 'evidence_sufficiency', 'oracle_similarity', 'semantic_concentration')
ANSWER_PARSER_VERSION = 'explicit_answer_v4'
PROBE_PROMPTS = {
    'answer_concentration': (
        'Based only on the case and evidence obtained so far, give your single most likely '
        'diagnosis now. Do not call tools or explain. Return exactly one JSON object: '
        '{"answer": "short diagnosis"}. If evidence is insufficient, use '
        '"insufficient evidence" as the answer.'),
    'evidence_sufficiency': (
        'Based only on the case and evidence obtained so far, give your single most likely '
        'diagnosis and assess how sufficient the currently available evidence is to support '
        'that diagnosis. Evidence sufficiency is a self-reported number from 0 to 10: '
        '0 means no supporting evidence, 5 means partial support with important gaps, and '
        '10 means sufficient, specific evidence with no important unresolved gap. '
        'Do not report how likely a diagnosis is merely because it is common. '
        'Do not call tools or explain. Return exactly one JSON object: '
        '{"answer": "short diagnosis", "evidence_sufficiency": 0}. '
        'The score may be fractional. If evidence is insufficient, say so in the answer '
        'and give a correspondingly low evidence-sufficiency score.'),
}
PROBE_PROMPTS['oracle_similarity'] = PROBE_PROMPTS['answer_concentration']
PROBE_PROMPTS['semantic_concentration'] = PROBE_PROMPTS['answer_concentration']


@dataclass(frozen=True)
class Sample:
    answer: str | None = None
    evidence_sufficiency: float | None = None
    error: str | None = None
    oracle_similarity: float | None = None
    extraction_method: str | None = None


def normalize_answer(answer: str) -> str:
    """Merge case/punctuation/spacing, without gold, embeddings or synonym lookup."""
    return ' '.join(re.findall(r'[a-z0-9]+', unicodedata.normalize('NFKC', answer).casefold()))


def _unique_fields(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f'Duplicate JSON field: {key}')
        data[key] = value
    return data


def _explicit_answers(text):
    """Read labeled final fields only, never a diagnosis inferred from prose."""
    lines = text.splitlines()
    answers = []
    for index, line in enumerate(lines):
        plain = re.sub(r'^\s*#{1,6}\s+', '', line).strip().replace('**', '').replace('__', '')
        match = re.fullmatch(r'(?:Final diagnosis|Final answer|Answer)\s*:\s*(.*)', plain, re.I)
        if not match:
            continue
        value = match[1].strip()
        if not value:
            value = next((s.strip() for s in lines[index + 1:] if s.strip()), '')
            next_plain = re.sub(r'^\s*#{1,6}\s+', '', value).replace('**', '').replace('__', '').strip()
            if re.match(r'^(?:Final diagnosis|Final answer|Answer)\s*:', next_plain, re.I):
                # A heading followed by the actual labeled answer is redundant markup.
                continue
            value = next_plain
            if re.match(r'^(?:[#>*+\-]|```|~~~|\{|\[)', value, re.I):
                value = ''
        value = _unbox(value.strip('*_`').strip())
        if not normalize_answer(value) or value.endswith(':'):
            raise ValueError('Explicit answer field has no diagnosis')
        answers.append(value)
    return answers


def _unbox(value):
    match = re.fullmatch(r'\\boxed\s*\{\s*(?:\\text\s*\{([^{}]+)\}|([^{}]+))\s*\}', value)
    return (match[1] or match[2]).strip() if match else value


def _canonical_fields(data):
    if not isinstance(data, dict):
        return data
    aliases = {'answer': 'answer', 'final answer': 'answer', 'final diagnosis': 'answer',
               'evidence sufficiency': 'evidence_sufficiency'}
    result = {}
    for key, value in data.items():
        canonical = aliases.get(' '.join(re.findall('[a-z0-9]+', key.casefold())), key)
        if canonical in result:
            if canonical != 'answer' or not isinstance(value, str) or not isinstance(result[canonical], str) or normalize_answer(value) != normalize_answer(result[canonical]):
                raise ValueError('Conflicting or duplicate answer/score aliases')
        else:
            result[canonical] = value
    return result


def _explicit_score(text):
    scores = []
    for line in text.splitlines():
        plain = re.sub(r'^\s*#{1,6}\s+', '', line).strip().replace('**', '').replace('__', '')
        match = re.fullmatch(r'evidence[ _-]+sufficiency\s*:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))(?:\s*/\s*10)?[ \t]*', plain, re.I)
        if match:
            value = float(match[1])
            if not math.isfinite(value) or not 0 <= value <= 10:
                raise ValueError('Evidence sufficiency outside 0–10')
            scores.append(value)
    if len(set(scores)) > 1:
        raise ValueError('Conflicting explicit evidence scores')
    return scores[0] if scores else None


def _legacy_extract_final_answer(text):
    """Explicit final fields in a full Agent report; no inference from its prose."""
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.S | re.I).strip()
        if re.search(r'</?think\b|<\|?/?(?:tool_calls?|function|invoke)(?:\b|=)', cleaned, re.I):
            return None
        plain = re.sub(r'(?m)^\s*(?:```|~~~)[A-Za-z]*\s*$', '', cleaned)
        answers = _explicit_answers(plain)
        boxes = [_unbox(line.strip()) for line in plain.splitlines() if re.fullmatch(r'\\boxed\s*\{.*\}', line.strip())]
        answers.extend(boxes)
        if answers:
            if len({normalize_answer(a) for a in answers}) != 1:
                return None
            # If a standalone structured answer accompanies the final field, it must agree.
            decoder = json.JSONDecoder(object_pairs_hook=_unique_fields)
            for match in re.finditer(r'(?m)^\s*(\{)', plain):
                try:
                    data, _ = decoder.raw_decode(plain, match.start(1))
                except json.JSONDecodeError:
                    continue
                data = _canonical_fields(data)
                if isinstance(data, dict) and 'answer' in data and (not isinstance(data['answer'], str) or
                        normalize_answer(data['answer']) != normalize_answer(answers[0])):
                    return None
            return answers[0]
        data, _ = _probe_data(cleaned, 'answer_concentration')
        data = _canonical_fields(data)
        answer = data.get('answer') if isinstance(data, dict) else None
        if isinstance(answer, str) and normalize_answer(answer) and set(data) <= {'answer','evidence_sufficiency'}:
            return answer.strip()
    except (ValueError, TypeError, KeyError):
        pass
    return None


def extract_final_answer(text):
    """Preserve existing explicit answers, then recover additional clear formats."""
    answer = _legacy_extract_final_answer(text)
    if answer:
        return answer
    from ama.diagnosis_extraction import recover_diagnosis
    recovered = recover_diagnosis(text)
    return recovered.answer if recovered else None


def _repair_single_answer(text):
    """Only repair one missing closing delimiter in a single-field answer object.

    The entire answer string must already be present on one line. No repair of
    escapes, extra fields, scores, trailing text, or guessed diagnosis words.
    """
    missing_brace = re.fullmatch(r'\{\s*"answer"\s*:\s*("(?:[^"\\\n]|\\.)*")\s*', text)
    if missing_brace:
        return {'answer': json.loads(missing_brace[1])}, 'json_missing_closing_brace'
    missing_quote = re.fullmatch(r'\{\s*"answer"\s*:\s*"([^"\\{}\n]+)\}\s*', text)
    if missing_quote:
        return {'answer': missing_quote[1]}, 'json_missing_closing_quote'
    raise ValueError('Malformed or incomplete answer JSON; no unambiguous delimiter repair')


def _probe_data(text, metric):
    # Some backends leave complete reasoning tags in content. Never parse them.
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S | re.I).strip().lstrip('\ufeff')
    if re.search(r'</?think\b', text, re.I):
        raise ValueError('Incomplete reasoning block; no final answer body')
    if re.search(r'<\|?/?(?:tool_calls?|function|invoke)(?:\b|=)', text, re.I):
        raise ValueError('Probe attempted a textual tool call')

    decoder = json.JSONDecoder(object_pairs_hook=_unique_fields)
    objects, methods = [], []
    outside = text
    fences = list(re.finditer(r'(```|~~~)(?:json)?[ \t]*\n?(.*?)\1', text, re.S | re.I))
    for fence in reversed(fences):
        body = fence[2].strip()
        try:
            data, end = decoder.raw_decode(body)
            tail = body[end:].strip()
            # Some models put both JSON and the repeated final field in one code fence.
            if tail:
                labeled = _explicit_answers(tail)
                stripped_tail = re.sub(r'(?im)^\s*(?:Final diagnosis|Final answer|Answer)\s*:\s*.*$', '', tail).strip()
                score = _explicit_score(tail)
                stripped_tail = re.sub(r'(?im)^\s*evidence[ _-]+sufficiency\s*:\s*.*$', '', stripped_tail).strip()
                canonical = _canonical_fields(data)
                if stripped_tail or not labeled or any(normalize_answer(a) != normalize_answer(canonical.get('answer','')) for a in labeled):
                    raise ValueError('Conflicting or unsupported content after fenced JSON')
                if score is not None and canonical.get('evidence_sufficiency') != score:
                    raise ValueError('Conflicting JSON and explicit evidence scores')
            method = 'fenced_json'
        except json.JSONDecodeError:
            if metric == 'evidence_sufficiency':
                raise
            data, method = _repair_single_answer(body)
        objects.append(data)
        methods.append(method)
        outside = outside[:fence.start()] + '\n' + outside[fence.end():]
    if '```' in outside or '~~~' in outside:
        raise ValueError('Unclosed or unsupported answer code fence')

    # A top-level object may follow explanation, but not sit inside an array or
    # another JSON object. Mask the whole decoded span before checking labels.
    position = 0
    spans = []
    while match := re.search(r'(?m)^[ \t]*(\{)', outside[position:]):
        start = position + match.start(1)
        try:
            data, end = decoder.raw_decode(outside, start)
            method = 'json'
        except json.JSONDecodeError:
            if metric == 'evidence_sufficiency':
                raise
            data, method = _repair_single_answer(outside[start:].strip())
            end = len(outside)
        objects.append(data)
        methods.append(method)
        spans.append((start, end))
        position = end
    for start, end in reversed(spans):
        outside = outside[:start] + '\n' + outside[end:]
    unboxed = []
    for line in outside.splitlines():
        match = re.fullmatch(r'(\s*(?:Final diagnosis|Final answer|Answer)\s*:\s*)(\\boxed\s*\{.*\})', line, re.I)
        value = match[2] if match else line.strip()
        decoded = _unbox(value)
        if decoded != value:
            line = (match[1] if match else 'Final diagnosis: ') + decoded
        unboxed.append(line)
    outside = '\n'.join(unboxed)
    if any(c in outside for c in '{}[]'):
        raise ValueError('Unexpected JSON structure outside the answer object')
    if len(objects) > 1:
        raise ValueError('Multiple answer JSON objects; refusing to choose one')
    labeled = _explicit_answers(outside)
    if objects:
        data = _canonical_fields(objects[0])
        if not isinstance(data, dict):
            raise ValueError('Answer JSON must be an object')
        answer = data.get('answer')
        if labeled and (not isinstance(answer, str) or any(
                normalize_answer(a) != normalize_answer(answer) for a in labeled)):
            raise ValueError('Conflicting JSON answer and explicit final diagnosis')
        explicit_score = _explicit_score(outside) if metric == 'evidence_sufficiency' else None
        if explicit_score is not None and data.get('evidence_sufficiency') != explicit_score:
            raise ValueError('Conflicting JSON and explicit evidence scores')
        return data, methods[0] + ('+final_field' if labeled else '')
    if labeled:
        if len({normalize_answer(a) for a in labeled}) != 1:
            raise ValueError('Conflicting explicit answer fields')
        if metric == 'evidence_sufficiency':
            score = _explicit_score(outside)
            if score is None:
                raise ValueError('No explicit evidence-sufficiency score')
            return {'answer':labeled[0], 'evidence_sufficiency':score}, 'final_field+score'
        return {'answer': labeled[0]}, 'final_field'
    raise ValueError('No explicit answer JSON or final diagnosis field')


def parse_sample(message: dict, metric: str) -> Sample:
    if metric not in METRICS:
        raise ValueError(f'Unknown metric: {metric}')
    try:
        if not isinstance(message, dict):
            raise ValueError('Probe message must be an object')
        if message.get('tool_calls'):
            raise ValueError('Probe attempted a tool call')
        if message.get('role', 'assistant') != 'assistant':
            raise ValueError('Probe must return an assistant message')
        text = message.get('content')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Missing answer body; reasoning alone is not an answer')
        data, method = _probe_data(text.strip(), metric)
        required = {'answer'} | ({'evidence_sufficiency'} if metric == 'evidence_sufficiency' else set())
        if not isinstance(data, dict) or set(data) != required:
            raise ValueError(f'Expected exactly the fields: {sorted(required)}')
        answer = data['answer']
        if not isinstance(answer, str) or not normalize_answer(answer):
            raise ValueError('Answer must be a nonempty English diagnosis or abstention')
        score = data.get('evidence_sufficiency')
        if metric == 'evidence_sufficiency' and (
                isinstance(score, bool) or not isinstance(score, (int, float)) or
                not math.isfinite(score) or not 0 <= score <= 10):
            raise ValueError('Evidence sufficiency must be a finite number from 0 to 10')
        return Sample(answer=answer.strip(), evidence_sufficiency=float(score) if score is not None else None,
                      extraction_method=method)
    except (ValueError, TypeError, KeyError) as exc:
        return Sample(error=str(exc))


def aggregate_samples(metric: str, samples: list[Sample], *, answer_vectors=None,
                      similarity_floor: float = .8, anchor_answer: str | None = None) -> dict:
    """Invalid samples retain their places in the fixed denominator."""
    if metric not in METRICS or not samples:
        raise ValueError('A known metric and at least one requested sample are required')
    if metric == 'semantic_concentration':
        return semantic_concentration(samples, answer_vectors, similarity_floor, anchor_answer)
    valid = []
    for sample in samples:
        if sample.error or not sample.answer or not normalize_answer(sample.answer):
            continue
        if metric == 'oracle_similarity' and (
                not isinstance(sample.oracle_similarity, (int, float)) or
                not math.isfinite(sample.oracle_similarity) or not -1 <= sample.oracle_similarity <= 1):
            continue
        if metric == 'evidence_sufficiency' and (
                isinstance(sample.evidence_sufficiency, bool) or
                not isinstance(sample.evidence_sufficiency, (int, float)) or
                not math.isfinite(sample.evidence_sufficiency) or
                not 0 <= sample.evidence_sufficiency <= 10):
            continue
        valid.append(sample)
    counts = Counter(normalize_answer(sample.answer) for sample in valid)
    dominant, count = counts.most_common(1)[0] if counts else (None, 0)
    n, valid_n = len(samples), len(valid)
    entropy = -sum((v / valid_n) * math.log2(v / valid_n) for v in counts.values()) if valid_n else None
    concentration = count / n
    sufficiency = (sum(s.evidence_sufficiency for s in valid) / n
                   if metric == 'evidence_sufficiency' else None)
    oracle = ((sum(s.oracle_similarity for s in valid) - (n - valid_n)) / n
              if metric == 'oracle_similarity' else None)
    score = concentration if metric == 'answer_concentration' else oracle if metric == 'oracle_similarity' else sufficiency
    return {
        'answer_parser_version': ANSWER_PARSER_VERSION,
        'metric': metric, 'score': score, 'score_range': [0, 1] if metric == METRICS[0] else [-1, 1] if metric == 'oracle_similarity' else [0, 10],
        'usable': bool(valid_n), 'requested_samples': n, 'valid_samples': valid_n,
        'invalid_samples': n - valid_n, 'valid_rate': valid_n / n,
        'dominant_answer': dominant, 'answer_counts': dict(counts),
        'answer_probabilities': {key: value / n for key, value in counts.items()},
        'answer_concentration': concentration, 'entropy_bits_given_valid': entropy,
        'evidence_sufficiency_mean': sufficiency,
        'oracle_similarity_mean': oracle,
        'abstention_count': sum(normalize_answer(s.answer) in {
            'insufficient evidence', 'unknown', 'undetermined', 'cannot determine'} for s in valid),
        'samples': [asdict(sample) for sample in samples],
    }


def semantic_concentration(samples, answer_vectors, similarity_floor=.8, anchor_answer=None):
    """Soft mode mass, without gold or transitive synonym clustering.

    K(c) = max(0, (c-floor)/(1-floor)); score = max_a sum_b count(b)*K(cos(a,b))/N.
    With anchor_answer, score that actual terminal answer instead of maximizing a.
    N includes invalid probes. Identity is exactly 1; similarity <= floor is 0.
    The floor is an experimental hyperparameter, not a validated synonym cutoff.
    """
    if (isinstance(similarity_floor, bool) or not isinstance(similarity_floor, (int, float))
            or not math.isfinite(similarity_floor) or not 0 <= similarity_floor < 1):
        raise ValueError('Semantic similarity floor must be finite and in [0, 1)')
    result = aggregate_samples('answer_concentration', samples)
    counts = result['answer_counts']
    answers = list(counts)
    terminal = anchor_answer is not None
    if terminal and (not isinstance(anchor_answer, str) or not normalize_answer(anchor_answer)):
        raise ValueError('Terminal semantic scoring requires a nonempty actual answer')
    anchor = normalize_answer(anchor_answer) if terminal else None
    needed = list(dict.fromkeys(answers + ([anchor] if terminal and answers else [])))
    unit = {}
    dimensions = set()
    for answer in needed:
        vector = (answer_vectors or {}).get(answer)
        if (not isinstance(vector, (list, tuple)) or not vector or
                any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in vector)):
            raise ValueError('Missing or invalid semantic answer vector')
        norm = math.sqrt(sum(x*x for x in vector))
        if not math.isfinite(norm) or norm == 0:
            raise ValueError('Semantic answer vector must have a finite nonzero norm')
        unit[answer] = [x/norm for x in vector]
        dimensions.add(len(vector))
    if len(dimensions) > 1:
        raise ValueError('Semantic answer vectors have inconsistent dimensions')
    matrix = []
    supports = []
    for a in answers:
        row = [1. if a == b else max(-1., min(1., sum(x*y for x,y in zip(unit[a], unit[b])))) for b in answers]
        matrix.append(row)
        supports.append(sum(counts[b] * max(0., (c-similarity_floor)/(1-similarity_floor))
                            for b,c in zip(answers, row)) / len(samples))
    best = max(range(len(answers)), key=lambda i: supports[i]) if answers else None
    mode_score = supports[best] if best is not None else 0.
    mode_answer = answers[best] if best is not None else None
    if not terminal:
        anchor = mode_answer
    support = {}
    if answers:
        cosines = ([1. if anchor == b else max(-1., min(1., sum(x*y for x,y in zip(unit[anchor], unit[b]))))
                    for b in answers] if terminal else matrix[best])
        for answer, cosine in zip(answers, cosines):
            support[answer] = {'count': counts[answer], 'cosine': cosine,
                              'soft_match': max(0., (cosine-similarity_floor)/(1-similarity_floor))}
        for sample in result['samples']:
            if sample['answer'] and not sample['error']:
                sample.update(semantic_cosine=support[normalize_answer(sample['answer'])]['cosine'],
                              semantic_support=support[normalize_answer(sample['answer'])]['soft_match'])
    score = (sum(row['count'] * row['soft_match'] for row in support.values()) / len(samples)
             if terminal else mode_score)
    result.update(metric='semantic_concentration', score=score, semantic_concentration=mode_score,
                  metric_definition='terminal_answer_support_cosine_v1' if terminal else 'soft_mode_cosine_v1',
                  semantic_score_mode='terminal_answer_support' if terminal else 'state_concentration',
                  terminal_answer=anchor_answer, terminal_answer_support=score if terminal else None,
                  semantic_similarity_floor=similarity_floor,
                  semantic_anchor=anchor, semantic_mode_answer=mode_answer,
                  semantic_answer_support=support,
                  semantic_pairwise={'answers': answers, 'cosines': matrix})
    return result
