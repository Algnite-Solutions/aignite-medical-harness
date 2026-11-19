"""MedAgentBench state adapter for the existing block-end search algorithm.

FHIR GETs are real; POSTs keep the pinned benchmark's JSON-only simulation.
The official evaluator is private to scoring and never enters model messages.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from ama.web_medagentbench import FHIR


def stable_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


class OfficialEvaluator:
    """Run an unchanged official grader against a frozen, evaluator-only FHIR read."""
    def __init__(self, case, source, fhir_base, reference_query):
        self.case, self.source = copy.deepcopy(case), Path(source)
        self.base = fhir_base.rstrip('/') + '/'
        self.reference = copy.deepcopy(reference_query)
        if self.case['id'].split('_')[0] != 'task9':
            raise ValueError('This experiment adapter currently supports Task9 only')
        if not self.reference.get('ok'):
            raise ValueError('Official evaluator reference query must have succeeded')
        expected = f"Observation?patient={self.case['eval_MRN']}&code=K&_count=5000&_format=json"
        normalized = FHIR(self.base).url(expected)
        if self.reference['url'] != normalized:
            raise ValueError('Reference query does not match the task and official grader')
        self.reference_digest = hashlib.sha256(stable_json(self.reference['data']).encode()).hexdigest()
        tree = ast.parse(self.source.read_text())
        tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.module == 'utils')]
        self.code = compile(tree, str(self.source), 'exec')

    def grade(self, history, answer, *, max_rounds=8):
        rounds = sum(m['role'] == 'assistant' for m in history)
        if rounds > max_rounds:
            return {'status': 'graded', 'success': False, 'reason': 'round_limit', 'rounds': rounds,
                    'grader': 'official_refsol', 'reference_sha256': self.reference_digest}
        reads = []
        def fetch(url, **kwargs):
            if kwargs or FHIR(self.base).url(url) != self.reference['url']:
                raise ValueError('Unexpected official reference request; no live or cross-case reads allowed')
            reads.append(url)
            return {'status_code': 200, 'data': json.dumps(self.reference['data'])}
        # A local print binding avoids redirecting process-wide stdout across worker threads.
        scope = {'send_get_request': fetch, 'print': lambda *args, **kwargs: None}
        exec(self.code, scope)
        messages = [SimpleNamespace(role='agent' if m['role'] == 'assistant' else m['role'],
                                    content=m['content']) for m in history]
        try:
            success = scope['task9'](self.case, SimpleNamespace(history=messages, result=answer), self.base) is True
            if len(reads) != 1:
                raise ValueError('Task9 official grader did not use exactly its expected reference query')
            return {'status': 'graded', 'success': success, 'grader': 'official_refsol', 'rounds': rounds,
                    'reference_sha256': self.reference_digest, 'reference_queries': reads}
        except Exception as exc:
            return {'status': 'grading_error', 'success': None, 'grader': 'official_refsol',
                    'error': f'{type(exc).__name__}: {exc}', 'reference_sha256': self.reference_digest}


class BenchEnvironment:
    def __init__(self, provider, fhir, history, *, evaluator=None, metric_evaluator=None,
                 label='initial', terminal=False, answer=None, terminal_context=None):
        self.provider, self.fhir = provider, fhir
        self.history, self.label = copy.deepcopy(history), label
        self.evaluator, self.metric_evaluator = evaluator, metric_evaluator
        self.terminal, self.answer = terminal, answer
        self.terminal_context = copy.deepcopy(terminal_context)

    def emit(self, kind, **fields):
        self.provider.trace.emit(kind, **fields)

    def fork(self, label):
        return BenchEnvironment(self.provider, FHIR(self.fhir.base, self.fhir.timeout), self.history,
                                evaluator=self.evaluator, metric_evaluator=self.metric_evaluator,
                                label=label, terminal=self.terminal, answer=self.answer,
                                terminal_context=self.terminal_context)

    def propose(self, label):
        if self.terminal:
            raise ValueError('Cannot propose an action after FINISH')
        return self.provider.complete(copy.deepcopy(self.history), tools=None, label=label, role='agent')['message']

    def apply(self, message, label):
        cancel = getattr(self.provider, 'cancel', None)
        if cancel is not None and cancel.is_set():
            from block_search_v2 import RequestBudgetExceeded
            raise RequestBudgetExceeded('Search stopped; returned model response is preserved without executing it')
        if self.terminal:
            raise ValueError('A selected FINISH state is absorbing')
        if message.get('role', 'assistant') != 'assistant' or message.get('tool_calls'):
            raise ValueError('MedAgentBench expects a single textual GET, POST, or FINISH action')
        content = message.get('content')
        if not isinstance(content, str) or not content.strip():
            raise ValueError('Missing action body; reasoning alone is not an action')
        before = copy.deepcopy(self.history)
        self.history.append({'role': 'assistant', 'content': content})
        try:
            result = self.fhir.action(content)
        except Exception as exc:
            self.emit('invalid_action', label=label, message=content, error=f'{type(exc).__name__}: {exc}')
            raise
        self.emit('tool_result', label=label, **result)
        if result['method'] == 'FINISH':
            self.terminal_context = before
            self.terminal = True
            self.answer = 'FINISH(' + result['raw_answer'] + ')'
        else:
            self.history.append({'role': 'user', 'content': result['feedback']})

    def probe_context(self):
        return copy.deepcopy(self.terminal_context if self.terminal else self.history)

    def official_grade(self, max_rounds=8):
        if self.evaluator is None:
            raise ValueError('Missing private official evaluator')
        if not self.terminal:
            return {'status': 'not_finished', 'success': False}
        return self.evaluator.grade(self.history, self.answer[7:-1], max_rounds=max_rounds)

# Only scoring probes receive these instructions. The acting Agent retains the
# original pinned MedAgentBench prompt and its one-action-per-round contract.
PLAN_PROMPT = (
    'For this private assessment only, propose how you would complete the original task now, '
    'using only the current conversation and actual tool results. Do not call tools, issue GETs, '
    'or obtain more evidence. Do not invent missing observations. Return exactly one JSON object '
    'with these fields: "final_answer" (the JSON array you would put inside FINISH), '
    '"decision" ("order", "no_order", or "insufficient_evidence"), and '
    '"remaining_actions" (an ordered array of remaining POST actions, each containing exactly '
    '"method": "POST", "url", and "payload"). Include only actions not already accepted in '
    'the conversation; do not repeat previous actions. Empty remaining_actions is allowed. '
    'The complete plan includes all actions already taken, these remaining actions, and your '
    'final_answer. Follow the original task requirements. No explanation or other output.'
)
EVIDENCE_PROMPT = PLAN_PROMPT + (
    ' Also include exactly one additional numeric field "evidence_sufficiency", from 0 to 10 '
    '(fractional allowed), measuring whether the evidence actually obtained so far supports '
    'this whole task-completion plan, including the value, conditional decision, and actions. '
    '0 means no supporting evidence, 5 means partial support with important gaps, and 10 '
    'means specific sufficient evidence with no important unresolved gap. Do not score '
    'your general familiarity or confidence in the response format.'
)
PLAN_PROTOCOL_VERSION = 'task9_completion_plan_v1'


@dataclass
class CompletionPlan:
    final_answer: list | None = None
    decision: str | None = None
    remaining_actions: list | None = None
    evidence_sufficiency: float | None = None
    error: str | None = None
    extraction_method: str | None = None


def unique_fields(pairs):
    output = {}
    for key, value in pairs:
        if key in output:
            raise ValueError('Duplicate plan field: ' + key)
        output[key] = value
    return output


def reject_constant(value):
    raise ValueError('Nonfinite JSON value: ' + value)


def parse_plan(message, *, evidence=False):
    """Accept one complete JSON plan; never recover numbers from free text/reasoning."""
    import math
    import re
    try:
        if message.get('tool_calls') or message.get('role', 'assistant') != 'assistant':
            raise ValueError('A plan probe must not call tools')
        text = message.get('content')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('No plan body; reasoning alone is not a plan')
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.S|re.I).strip()
        if re.search(r'</?think\b', text, re.I):
            raise ValueError('Unclosed reasoning block')
        method = 'json'
        fence = re.fullmatch(r'```(?:json)?\s*\n?(.*?)\n?```', text, flags=re.S|re.I)
        if fence:
            text, method = fence[1].strip(), 'fenced_json'
        decoder = json.JSONDecoder(object_pairs_hook=unique_fields, parse_constant=reject_constant)
        try:
            data = decoder.decode(text)
        except json.JSONDecodeError:
            # One complete object after explanatory prose is unambiguous. A second
            # object, trailing structure, or missing delimiters is rejected.
            start = text.find('{')
            if start < 0 or any(c in text[:start] for c in '{}[]'):
                raise ValueError('No unambiguous complete plan JSON')
            data, end = decoder.raw_decode(text, start)
            if any(c in text[end:] for c in '{}[]') or '```' in text[:start] + text[end:]:
                raise ValueError('Multiple or incomplete plan structures')
            method = 'standalone_json'
        fields = {'final_answer', 'decision', 'remaining_actions'} | ({'evidence_sufficiency'} if evidence else set())
        if not isinstance(data, dict) or set(data) != fields:
            raise ValueError('Expected exactly plan fields: ' + str(sorted(fields)))
        if not isinstance(data['final_answer'], list):
            raise ValueError('final_answer must be the original FINISH JSON array')
        if data['decision'] not in ('order', 'no_order', 'insufficient_evidence'):
            raise ValueError('Invalid conditional decision')
        actions = data['remaining_actions']
        if not isinstance(actions, list) or len(actions) > 8:
            raise ValueError('remaining_actions must be a list of at most 8 POSTs')
        for action in actions:
            if not isinstance(action, dict) or set(action) != {'method','url','payload'}:
                raise ValueError('Each remaining action requires method, url, payload')
            if action['method'] != 'POST' or not isinstance(action['url'], str) or not action['url'].strip():
                raise ValueError('Plan probes may propose only POST actions')
            # JSON validity, including arbitrary JSON payload types, matches the
            # original benchmark. FHIR schema validity is not silently added.
            json.dumps(action['payload'], allow_nan=False)
        score = data.get('evidence_sufficiency')
        if evidence and (isinstance(score, bool) or not isinstance(score, (int,float)) or
                         not math.isfinite(score) or not 0 <= score <= 10):
            raise ValueError('Evidence sufficiency must be finite and in [0,10]')
        return CompletionPlan(data['final_answer'], data['decision'], actions,
                              float(score) if evidence else None, extraction_method=method)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return CompletionPlan(error=str(exc))


def accepted_posts(history, fhir):
    """Read action history without executing it; match official accepted feedback."""
    posts = []
    for i, message in enumerate(history):
        text = message.get('content') or ''
        if message['role'] != 'assistant' or not text.strip().startswith('POST '):
            continue
        if i+1 >= len(history) or 'POST request accepted' not in history[i+1].get('content',''):
            continue
        result = fhir.action(text)  # This POST path is a JSON-only simulation, no HTTP.
        if result['ok']:
            posts.append({'method':'POST','url':result['url'],'payload':copy.deepcopy(result['payload'])})
    return posts


def lookup(value, path):
    try:
        for key in path:
            value = value[key]
        return copy.deepcopy(value)
    except (KeyError, IndexError, TypeError):
        return {'missing_path': list(path)}


def protected_post(action):
    """FHIR machine fields; description/display wording is irrelevant to Task9."""
    payload = action['payload']
    resource = action['url'].rstrip('/').rsplit('/',1)[-1]
    common = [('resourceType',), ('authoredOn',), ('status',), ('intent',), ('subject',)]
    if resource == 'MedicationRequest':
        fields = common + [('medicationCodeableConcept','coding'), ('dosageInstruction',0,'route'),
                           ('dosageInstruction',0,'doseAndRate')]
    elif resource == 'ServiceRequest':
        fields = common + [('code','coding'), ('priority',), ('occurrenceDateTime',)]
    else:
        return {'url':action['url'], 'payload':payload}
    # Coding display names are free descriptions; codes and coding systems remain strict.
    selected = {}
    for path in fields:
        value = lookup(payload,path)
        if path[-1] == 'coding' and isinstance(value,list):
            value = [{k:v for k,v in c.items() if k!='display'} if isinstance(c,dict) else c for c in value]
        selected['/'.join(map(str,path))] = value
    return {'url':action['url'], 'fields':selected}


def canonical_numbers(value):
    # JSON 3 and 3.0 denote the same number; 3.8 and 3.9, strings, booleans, and
    # route objects versus strings remain distinct. No rounding or tolerances.
    if isinstance(value,float) and value.is_integer():
        return int(value)
    if isinstance(value,list):
        return [canonical_numbers(v) for v in value]
    if isinstance(value,dict):
        return {k:canonical_numbers(v) for k,v in value.items()}
    return value


def complete_plan_signature(history, plan, fhir):
    if plan.error:
        raise ValueError(plan.error)
    actions = accepted_posts(history,fhir)
    for action in plan.remaining_actions:
        url = fhir.url(action['url'],'POST')
        actions.append(dict(action,url=url))
    return stable_json(canonical_numbers({'final_answer':plan.final_answer,'decision':plan.decision,
                                         'actions':[protected_post(a) for a in actions]}))


def terminal_plan(history, answer, fhir):
    try:
        data = json.loads(answer[7:-1], object_pairs_hook=unique_fields, parse_constant=reject_constant)
        if not isinstance(data,list):
            raise ValueError('Terminal FINISH body is not a JSON array')
        posts = accepted_posts(history,fhir)
        return CompletionPlan(data, 'order' if posts else 'no_order', [])
    except (ValueError,TypeError,KeyError) as exc:
        return CompletionPlan(error=str(exc))


def project_completion(history, plan, fhir):
    """Evaluator-only hypothetical continuation. Never persists or sends a POST."""
    if plan.error:
        raise ValueError(plan.error)
    proposed = copy.deepcopy(history)
    for action in plan.remaining_actions:
        content = 'POST ' + action['url'] + '\n' + json.dumps(action['payload'],ensure_ascii=False)
        result = fhir.action(content)  # JSON-only simulation, same pinned actor feedback.
        if result['method'] != 'POST' or not result['ok']:
            raise ValueError('Invalid hypothetical POST')
        proposed.extend([{'role':'assistant','content':content},
                         {'role':'user','content':result['feedback']}])
    answer = json.dumps(plan.final_answer,ensure_ascii=False)
    proposed.append({'role':'assistant','content':'FINISH('+answer+')'})
    return proposed, answer


class PlanAssessment:
    """Task-plan concentration, self-reported support, or official Oracle pass rate."""
    def __call__(self, environment, config, label):
        from collections import Counter
        from concurrent.futures import ThreadPoolExecutor
        from dataclasses import asdict
        from block_search_v2 import RequestBudgetExceeded
        env, n = environment, config.eval_samples
        evidence = config.metric == 'evidence_sufficiency'
        oracle = config.metric == 'oracle_similarity'
        context = env.probe_context()
        definition = ('official_task_pass_probability_v1' if oracle else
                      'task_plan_evidence_sufficiency_v1' if evidence else 'task_plan_consistency_v1')
        base = {'metric':config.metric, 'metric_definition':definition, 'plan_protocol':PLAN_PROTOCOL_VERSION,
                'requested_samples':n, 'probe_context':'before_terminal_answer' if env.terminal else 'current_history',
                'score_range':[0,10] if evidence else [0,1], 'evaluator_only':True}
        if oracle and env.terminal:
            grade = env.official_grade(config.max_steps)
            result = dict(base, score=float(grade['success'] is True), usable=grade['status']=='graded',
                          requested_samples=1, valid_samples=int(grade['status']=='graded'),
                          invalid_samples=int(grade['status']!='graded'), actual_terminal_grade=grade,
                          terminal_answer=env.answer)
            env.emit('metric_evaluation',label=label,**result)
            return result

        prompt = EVIDENCE_PROMPT if evidence else PLAN_PROMPT
        def one(index):
            sample_label=f'{label}/sample-{index:03d}'
            try:
                response=env.provider.complete(context+[{'role':'user','content':prompt}],tools=None,
                                               label=sample_label,role='metric_probe')
                plan=parse_plan(response['message'],evidence=evidence)
                signature=complete_plan_signature(context,plan,env.fhir) if not plan.error else None
                grade=None
                if oracle and not plan.error:
                    projected,answer=project_completion(context,plan,env.fhir)
                    grade=env.evaluator.grade(projected,answer,max_rounds=config.max_steps)
                    if grade['status']!='graded':
                        raise ValueError('Official Oracle grading failed: '+str(grade.get('error')))
                row={'plan':asdict(plan),'signature':signature,'official_grade':grade}
            except RequestBudgetExceeded:
                raise
            except Exception as exc:
                row={'plan':asdict(CompletionPlan(error=f'{type(exc).__name__}: {exc}')),
                     'signature':None,'official_grade':None}
            env.emit('metric_sample',label=label,index=index,expected_samples=n,**row)
            return row
        with ThreadPoolExecutor(max_workers=config.eval_workers) as executor:
            samples=list(executor.map(one,range(n)))
        valid=[s for s in samples if not s['plan']['error']]
        counts=Counter(s['signature'] for s in valid)
        anchor=None
        anchor_error=None
        if oracle:
            score=sum(s['official_grade']['success'] is True for s in valid)/n
        elif evidence:
            score=sum(s['plan']['evidence_sufficiency'] for s in valid)/n
        elif env.terminal:
            actual=terminal_plan(context,env.answer,env.fhir)
            if actual.error:
                score,anchor_error=0.,actual.error
            else:
                anchor=complete_plan_signature(context,actual,env.fhir)
                score=counts.get(anchor,0)/n
        else:
            score=max(counts.values(),default=0)/n
        result=dict(base,score=score,usable=bool(valid),valid_samples=len(valid),invalid_samples=n-len(valid),
                    valid_rate=len(valid)/n,plan_counts=dict(counts),samples=samples,terminal_anchor=anchor,
                    terminal_anchor_error=anchor_error,
                    abstention_samples=sum(s['plan']['decision']=='insufficient_evidence' for s in valid))
        env.emit('metric_evaluation',label=label,**result)
        return result
