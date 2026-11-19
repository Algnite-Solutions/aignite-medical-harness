"""Gold-free confidence estimators and small-sample evaluation, without model calls."""
from collections import Counter, defaultdict
import math
import re
import unicodedata
import numpy as np


def normalized(text):
    return ' '.join(re.findall(r'[a-z0-9]+', unicodedata.normalize('NFKC', text or '').casefold()))


def validate_clusters(clusters, size):
    if not isinstance(clusters, list) or any(not isinstance(c, list) or not c for c in clusters):
        raise ValueError('Nonempty semantic groups required')
    flat = [i for c in clusters for i in c]
    if any(type(i) is not int for i in flat) or sorted(flat) != list(range(size)):
        raise ValueError('Every answer index must occur exactly once')
    return clusters


def distribution_scores(answers, clusters, expected=8):
    """Fixed eight-slot cohort; failed samples remain singleton uncertainty events.

    Answer-specific support excludes the answer itself. Entropies describe a state,
    not the probability that a particular sampled diagnosis is medically correct.
    """
    if len(answers) != expected:
        raise ValueError('Keep the planned sampling denominator')
    validate_clusters(clusters, expected)
    exact = Counter(normalized(a) for a in answers if a)
    classes = {i: c for c in clusters for i in c}
    counts = [len(c) for c in clusters]
    probs = [n / expected for n in counts]
    entropy = -sum(p * math.log(p) for p in probs)
    exact_counts = list(exact.values()) + [1] * sum(not a for a in answers)
    lexical_entropy = -sum((n/expected)*math.log(n/expected) for n in exact_counts)
    return {
        'semantic_entropy_nats': entropy,
        'lexical_entropy_nats': lexical_entropy,
        'semantic_entropy_confidence': math.exp(-entropy),
        'lexical_entropy_confidence': math.exp(-lexical_entropy),
        'semantic_modal_mass': max(counts) / expected,
        'lexical_modal_mass': max(exact.values(), default=0) / expected,
        'semantic_support_loo': [(len(classes[i])-1)/(expected-1) if a else None for i,a in enumerate(answers)],
        'lexical_support_loo': [(exact[normalized(a)]-1)/(expected-1) if a else None for a in answers],
    }


def embedding_scores(answers, vectors, floor=.8):
    if len(answers) != len(vectors):
        raise ValueError('Vector alignment mismatch')
    valid = [i for i,a in enumerate(answers) if a]
    scores, cosines = [None]*len(answers), [None]*len(answers)
    for i in valid:
        a = np.asarray(vectors[i], dtype=float)
        if not np.isfinite(a).all() or np.linalg.norm(a) == 0:
            raise ValueError('Invalid embedding')
        sims = []
        for j in valid:
            if i == j: continue
            b = np.asarray(vectors[j], dtype=float)
            sims.append(float(np.dot(a,b) / (np.linalg.norm(a)*np.linalg.norm(b))))
        # Missing answers contribute no support, with a fixed leave-one-out denominator.
        scores[i] = sum(max(0., min(1., (s-floor)/(1-floor))) for s in sims)/(len(answers)-1)
        cosines[i] = sum(sims)/(len(answers)-1)
    return {'embedding_support_loo': scores, 'mean_cosine_loo': cosines}


def diagnosis_token_scores(choice, diagnosis):
    """Align a final field to returned output tokens; never score the thinking text.

    Reconstruction may include the hidden-to-user reasoning. Require the explicit
    final field and an exact diagnosis match, or return an observable missing value.
    """
    rows = (choice.get('logprobs') or {}).get('content') or []
    text = ''.join(r.get('token','') for r in rows)
    matches = list(re.finditer(r'Final diagnosis:\s*', text, re.I))
    if not matches or not diagnosis:
        return {'available': False, 'reason': 'final_field_or_logprobs_missing'}
    start = matches[-1].end()
    # Leading whitespace belongs to the first lexical token, not to the diagnosis.
    if not text[start:].startswith(diagnosis):
        return {'available': False, 'reason': 'diagnosis_token_alignment_failed'}
    end, position, selected = start + len(diagnosis), 0, []
    for row in rows:
        stop = position + len(row.get('token',''))
        if stop > start and position < end:
            selected.append(row)
        position = stop
    if not selected or any(not math.isfinite(r.get('logprob',float('nan'))) for r in selected):
        return {'available': False, 'reason': 'invalid_answer_logprobs'}
    logp = [min(0., r['logprob']) for r in selected]
    entropies, masses = [], []
    for row in selected:
        top = row.get('top_logprobs') or []
        if not top: continue
        ps = [math.exp(min(0.,x['logprob'])) for x in top]
        mass = sum(ps)
        if mass > 1.+1e-4: continue
        rest = max(0.,1.-mass)
        entropies.append(-sum(p*math.log(p) for p in ps if p) - (rest*math.log(rest) if rest else 0.))
        masses.append(mass)
    return {'available': True, 'answer_token_count':len(selected),
            'token_geomean': math.exp(sum(logp)/len(logp)),
            'token_min': math.exp(min(logp)),
            'token_entropy_lower_bound_confidence': math.exp(-sum(entropies)/len(entropies)) if entropies else None,
            'topk_mass_mean':sum(masses)/len(masses) if masses else None,
            'answer_span':[start,end]}


def binary_probability(choice, true_label):
    """A/B renormalized likelihood; absence from top-k is missing, never zero."""
    rows = (choice.get('logprobs') or {}).get('content') or []
    if not rows: return {'available':False,'reason':'no_binary_logprobs'}
    masses = {'A':0.,'B':0.}
    found = set()
    for row in rows[0].get('top_logprobs') or []:
        label=row.get('token','').strip()
        if label in masses:
            masses[label]+=math.exp(min(0.,row['logprob'])); found.add(label)
    if found != {'A','B'} or not sum(masses.values()):
        return {'available':False,'reason':'one_label_outside_topk','label_masses':masses}
    return {'available':True,'probability':masses[true_label]/sum(masses.values()),
            'label_mass':sum(masses.values()),'label_masses':masses}


def auc(labels, scores):
    pos, neg = sum(labels),len(labels)-sum(labels)
    if not pos or not neg: return None
    order=sorted(range(len(scores)),key=lambda i:scores[i])
    total=0.; begin=0
    while begin<len(order):
        end=begin+1
        while end<len(order) and scores[order[end]]==scores[order[begin]]:end+=1
        rank=(begin+1+end)/2
        total+=sum(labels[order[i]] for i in range(begin,end))*rank
        begin=end
    return (total-pos*(pos+1)/2)/(pos*neg)


def evaluate(rows, name, *, calibration=False):
    valid=[r for r in rows if r.get('correct') in (0,1) and r.get('scores',{}).get(name) is not None]
    if not valid:return {'method':name,'n':0,'auroc':None}
    scores=[float(r['scores'][name]) for r in valid]; labels=[r['correct'] for r in valid]
    if any(not math.isfinite(v) or not 0<=v<=1 for v in scores):raise ValueError('Scores must be finite and bounded')
    order=sorted(range(len(scores)),key=lambda i:-scores[i])
    # Average over random tie-breaking within identical score groups.
    errors=0.; risks=[]; begin=0; tie_groups=[]
    while begin<len(order):
        end=begin+1
        while end<len(order) and scores[order[end]]==scores[order[begin]]:end+=1
        error_rate=sum(1-labels[order[i]] for i in range(begin,end))/(end-begin)
        tie_groups.append((begin,end,error_rate))
        for n in range(begin,end): risks.append((errors+(n-begin+1)*error_rate)/(n+1))
        errors+=(end-begin)*error_rate; begin=end
    bins=[]; ece=0.
    for j in range(5):
        ix=[i for i,s in enumerate(scores) if j/5<=s<(j+1)/5 or j==4 and s==1]
        if not ix:continue
        conf=sum(scores[i] for i in ix)/len(ix); acc=sum(labels[i] for i in ix)/len(ix)
        bins.append({'low':j/5,'high':(j+1)/5,'n':len(ix),'confidence':conf,'accuracy':acc})
        ece+=len(ix)/len(valid)*abs(conf-acc)
    coverage={str(c):1-risks[max(0,math.ceil(len(valid)*c)-1)] for c in [.25,.5,.75,1.]}
    return {'method':name,'n':len(valid),'cases':len({r['case_id'] for r in valid}),
            'correct':sum(labels),'accuracy':sum(labels)/len(labels),'auroc':auc(labels,scores),
            'aurc':sum(risks)/len(risks),'accuracy_at_coverage':coverage,
            'mean_score_correct':float(np.mean([s for s,y in zip(scores,labels) if y])) if any(labels) else None,
            'mean_score_incorrect':float(np.mean([s for s,y in zip(scores,labels) if not y])) if not all(labels) else None,
            'brier':sum((s-y)**2 for s,y in zip(scores,labels))/len(labels) if calibration else None,
            'ece_5_bins':ece if calibration else None,'reliability_bins':bins,
            'calibration_interpretation':'uncalibrated candidate correctness probability' if calibration else 'ranking proxy; not intrinsically a correctness probability'}


def clustered_auc_interval(rows, name, repetitions=1000, seed=20261027):
    """Resample patients as blocks; repeated answers are not independent patients."""
    cases=defaultdict(list)
    for r in rows:
        if r.get('correct') in (0,1) and r.get('scores',{}).get(name) is not None:
            cases[r['case_id']].append(r)
    if len(cases)<2:return {'low':None,'high':None,'valid_resamples':0}
    groups=list(cases.values());rng=np.random.default_rng(seed);values=[]
    for _ in range(repetitions):
        sample=[r for i in rng.integers(0,len(groups),len(groups))for r in groups[i]]
        value=auc([r['correct']for r in sample],[r['scores'][name]for r in sample])
        if value is not None:values.append(value)
    if not values:return {'low':None,'high':None,'valid_resamples':0}
    low,high=np.quantile(values,[.025,.975])
    return {'low':float(low),'high':float(high),'valid_resamples':len(values),
            'requested_resamples':repetitions,'unit':'case','seed':seed}
