"""Evaluator-only gold cosine similarity, with shared caching and retry diagnostics."""
from __future__ import annotations

from dataclasses import replace
import json
import math
import threading
import time
import urllib.error
import urllib.request


class EmbeddingCache:
    def __init__(self, url='http://127.0.0.1:8100/v1/embeddings', model='all-MiniLM-L6-v2',
                 max_inflight=2, dimension=384, event_prefix='oracle'):
        self.url, self.model, self.dimension = url, model, dimension
        self.event_prefix = event_prefix
        self.lock, self.gate, self.cache = threading.Lock(), threading.BoundedSemaphore(max_inflight), {}
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def vectors(self, texts, trace, label):
        clipped = [text[:900] for text in texts]
        with self.lock:
            missing = list(dict.fromkeys(text for text in clipped if text not in self.cache))
        for start in range(0, len(missing), 32):
            batch = missing[start:start + 32]
            payload = {'model': self.model, 'input': batch, 'truncate_prompt_tokens': 256}
            for attempt in range(3):
                try:
                    trace.emit(self.event_prefix + '_embedding_request', label=label, attempt=attempt + 1,
                               endpoint=self.url, payload=payload, evaluator_only=True)
                    request = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                        headers={'Content-Type': 'application/json'})
                    with self.gate, self.opener.open(request, timeout=120) as response:
                        body = json.load(response)
                    rows = sorted(body['data'], key=lambda row: row['index'])
                    if [r['index'] for r in rows] != list(range(len(batch))):
                        raise ValueError('Embedding response indices do not match inputs')
                    vectors = [row['embedding'] for row in rows]
                    if any(len(v) != self.dimension or any(not math.isfinite(x) for x in v) or
                           not any(x != 0 for x in v) for v in vectors):
                        raise ValueError('Invalid embedding dimensions, values or zero vector')
                    with self.lock:
                        self.cache.update(zip(batch, vectors))
                    trace.emit(self.event_prefix + '_embedding_response', label=label, attempt=attempt + 1,
                               response=body, evaluator_only=True)
                    break
                except Exception as exc:
                    status = getattr(exc, 'code', None)
                    retryable = (isinstance(exc, (urllib.error.URLError, TimeoutError, OSError)) and
                                 (status is None or status in (408, 429, 500, 502, 503, 504)))
                    trace.emit(self.event_prefix + '_embedding_error', label=label, attempt=attempt + 1,
                               error=f'{type(exc).__name__}: {exc}', retryable=retryable)
                    if not retryable or attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
        with self.lock:
            return [self.cache[text] for text in clipped]


class OracleScorer:
    def __init__(self, reference, embeddings, trace):
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError('Oracle requires a nonempty evaluator-only gold diagnosis')
        self.reference, self.embeddings, self.trace = reference, embeddings, trace

    def score(self, samples, label):
        indices = [i for i, s in enumerate(samples) if s.answer and not s.error]
        if not indices:
            return samples
        vectors = self.embeddings.vectors([self.reference] + [samples[i].answer for i in indices], self.trace, label)
        gold = vectors[0]
        gold_norm = math.sqrt(sum(x*x for x in gold))
        output = list(samples)
        for index, vector in zip(indices, vectors[1:]):
            cosine = sum(a*b for a, b in zip(gold, vector)) / (gold_norm * math.sqrt(sum(x*x for x in vector)))
            output[index] = replace(samples[index], oracle_similarity=max(-1., min(1., cosine)))
        return output
