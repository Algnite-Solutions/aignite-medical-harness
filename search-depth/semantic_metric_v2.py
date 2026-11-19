"""Evaluator-only semantic agreement between sampled answers; no reference answer."""
from metrics_v2 import aggregate_samples, normalize_answer


class SemanticScorer:
    def __init__(self, embeddings, trace):
        self.embeddings, self.trace = embeddings, trace

    def evaluate(self, samples, label, similarity_floor=.8, *, anchor_answer=None):
        answers = list(dict.fromkeys(normalize_answer(s.answer) for s in samples if s.answer and not s.error))
        if anchor_answer is not None and (not isinstance(anchor_answer, str) or not normalize_answer(anchor_answer)):
            raise ValueError('Terminal semantic scoring requires the actual final answer')
        inputs = list(dict.fromkeys(answers + ([normalize_answer(anchor_answer)] if answers and anchor_answer is not None else [])))
        vectors = self.embeddings.vectors(inputs, self.trace, label) if inputs else []
        if len(vectors) != len(inputs):
            raise ValueError('Semantic vector count does not match unique answers')
        result = aggregate_samples('semantic_concentration', samples,
                                   answer_vectors=dict(zip(inputs, vectors)), similarity_floor=similarity_floor,
                                   anchor_answer=anchor_answer)
        result['embedding_model'] = getattr(self.embeddings, 'model', 'all-MiniLM-L6-v2')
        return result
