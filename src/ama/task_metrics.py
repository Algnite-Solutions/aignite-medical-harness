"""Dataset-independent end metrics selected by the scorer ID in eval.json."""
import re
import unicodedata
from collections import Counter


def normalize_answer(value):
    if not isinstance(value, str):
        return ""
    folded = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", folded).split())


def _normalize_open_answer(value):
    if not isinstance(value, str):
        return ""
    folded = unicodedata.normalize("NFKC", value).casefold().replace("−", "-")
    folded = folded.replace("<=", "≤").replace(">=", "≥").replace("!=", "≠")
    folded = re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", " ", folded)
    # Join ranges first so the separator stays distinct from a unary sign.
    folded = re.sub(r"(?<=\d)\s*[-–]\s*(?=[+-]?\d)", "-", folded)
    folded = re.sub(r"(?<=\w)\s+([+±-])(?![\w+±-]|\s*\d)", r"\1", folded)
    folded = re.sub(r"(?<!\w)([+±-])\s+(?=\d)", r"\1", folded)
    folded = re.sub(r"([<>=≤≥≠])\s+(?=[+±-]?\d)", r"\1", folded)
    folded = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", folded)
    return " ".join(re.sub(r"[^\w\s.+<>=≤≥≠±-]", " ", folded).split())


def exact_match(prediction: str, reference: str) -> int:
    """Compare normalized text. Two empty strings do not count as a hit."""
    return int(bool(prediction) and prediction == reference)


def token_f1(prediction: str, reference: str) -> float:
    """Token overlap for already normalized answers, including repeated words."""
    pred, gold = Counter(prediction.split()), Counter(reference.split())
    if not pred or not gold:
        return 0.0
    overlap = sum((pred & gold).values())
    return 2 * overlap / (sum(pred.values()) + sum(gold.values()))


def match_choice(label, gold, options):
    valid = isinstance(label, str) and label in options
    return valid, valid and label == gold


def _turns(dataset, decisions):
    """Match each prediction to one expected turn and keep missing predictions."""
    from .scorer import expected_rows

    if decisions.keys() - {episode.id for episode in dataset.episodes}:
        raise ValueError("unknown prediction episode")
    for episode in dataset.episodes:
        expected = {turn.id for turn in episode.turns}
        seen = set()
        for row in decisions.get(episode.id, []):
            turn = row.get("turn_id")
            if not isinstance(turn, str) or turn not in expected or turn in seen:
                raise ValueError(f"duplicate or unknown prediction turn: {episode.id}")
            seen.add(turn)
        target = dataset.targets.get(episode.id)
        for row in expected_rows(episode, decisions):
            turn = row["turn_id"]
            if target is None or turn not in target.turns:
                raise ValueError(f"missing target: {episode.id}/{turn}")
            decision = row["decision"]
            answer = decision.get("answer") if isinstance(decision, dict) else None
            yield episode.id, row, target.turns[turn], answer


def score_open_qa(dataset, decisions, *, histories=None):
    """Score a string answer by normalized exact match and token F1."""
    from .scorer import _rate

    per = {ep.id: {"turns": []} for ep in dataset.episodes}
    totals = Counter()
    for eid, row, target, answer in _turns(dataset, decisions):
        gold = _normalize_open_answer(target.get("answer"))
        if not gold:
            raise ValueError(f"empty text target: {eid}/{row['turn_id']}")
        pred = _normalize_open_answer(answer) if row["termination"] == "completed" else ""
        metrics = {"exact_match": exact_match(pred, gold), "token_f1": token_f1(pred, gold), "valid_answer": bool(pred)}
        totals.update(metrics)
        per[eid]["turns"].append({"turn_id": row["turn_id"], "termination": row["termination"], **metrics})
    n = sum(len(ep["turns"]) for ep in per.values())
    return {"scorer": "open_qa_v1", "per_episode": per, "aggregate": {
        "exact_match": _rate(totals["exact_match"], n), "token_f1": _rate(totals["token_f1"], n),
        "valid_answer_rate": _rate(totals["valid_answer"], n)}}


def _labels(values):
    if (not isinstance(values, list) or len(values) < 2
            or any(not isinstance(v, str) or not v.strip() for v in values)
            or len(set(values)) != len(values)):
        raise ValueError("expected at least two distinct nonempty labels")
    return values


def score_closed_qa_choice(dataset, decisions, *, histories=None):
    """Match answer.choice to the case-sensitive options of each question."""
    from .scorer import _rate

    per = {ep.id: {"turns": []} for ep in dataset.episodes}
    totals, terminations = Counter(), Counter()
    for eid, row, target, answer in _turns(dataset, decisions):
        options = _labels(target.get("options"))
        gold = target.get("answer")
        if not isinstance(gold, dict) or gold.get("choice") not in options:
            raise ValueError(f"invalid choice reference: {eid}/{row['turn_id']}")
        structured = isinstance(answer, dict) and set(answer) == {"choice"}
        choice = answer["choice"] if structured else answer
        termination = row["termination"]
        valid, correct = match_choice(choice if termination == "completed" else None, gold["choice"], options)
        strict = (row.get("output_validation") or {}).get("strict_compliance") is True
        metrics = {"correct": correct, "valid_answer": valid,
                   "ama_format": valid and structured and strict,
                   "execution_failed": termination not in {"completed", "invalid_decision"}}
        totals.update(name for name, matched in metrics.items() if matched)
        terminations[termination] += 1
        per[eid]["turns"].append({"turn_id": row["turn_id"], "termination": termination,
                                  "strict_output_compliance": strict, **metrics})
    n = sum(terminations.values())
    return {"scorer": "closed_qa_choice_v1", "per_episode": per, "aggregate": {
        "accuracy": _rate(totals["correct"], n), "valid_answer_rate": _rate(totals["valid_answer"], n),
        "ama_format_rate": _rate(totals["ama_format"], n), "execution_failure_count": totals["execution_failed"],
        "termination_counts": dict(sorted(terminations.items()))}}


def score_classification(dataset, decisions, *, histories=None):
    """Match a single label per episode against eval.json rules.labels."""
    from .scorer import _rate

    def key(label):
        return " ".join(label.split()).casefold() if isinstance(label, str) else None

    rules = dataset.eval_config.rules if dataset.eval_config else {}
    labels = _labels(rules.get("labels"))
    vocabulary = {key(label): label for label in labels}
    if len(vocabulary) != len(labels):
        raise ValueError("duplicate classification labels after normalization")
    if any(len(ep.turns) != 1 for ep in dataset.episodes):
        raise ValueError("classification expects one turn per episode")
    per = {}
    for eid, row, target, answer in _turns(dataset, decisions):
        gold = target.get("answer")
        if not isinstance(gold, dict) or key(gold.get("label")) not in vocabulary:
            raise ValueError(f"invalid label target: {eid}/{row['turn_id']}")
        label = answer["label"] if isinstance(answer, dict) and set(answer) == {"label"} else answer
        label_key = key(label)
        is_object = isinstance(answer, dict) and bool(label_key)
        pred = vocabulary.get(label_key) if row["termination"] == "completed" else None
        per[eid] = {"turn_id": row["turn_id"], "submitted": row["decision"] is not None,
                    "predicted_label": pred, "correct": pred == vocabulary[key(gold["label"])],
                    "valid_choice": pred is not None, "answer_is_object": is_object, "termination": row["termination"]}
    fields = {"accuracy": "correct", "valid_choice": "valid_choice", "completion": "submitted",
              "answer_object_format": "answer_is_object"}
    aggregate = {name: _rate(sum(row[field] for row in per.values()), len(per)) for name, field in fields.items()}
    return {"scorer": "classification_top1_v1", "per_episode": per, "aggregate": aggregate}
