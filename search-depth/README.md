# Search depth: imported algorithm reference

New answer-based metrics and the unified depth 0/1/2/3 runner are documented in
[METRICS_V2.zh-CN.md](METRICS_V2.zh-CN.md). Run `run_metrics_v2.py` to print a plan;
real execution requires `--execute`. The imported legacy files below remain unchanged.

Copied from AI Studio project `63180104`,
`/ossfs/workspace/aignite-medical-harness/search-depth`, on 2026-10-25.
The 25 original files remain byte-for-byte unchanged. Source hashes, byte sizes
and scope are in [SOURCE_MANIFEST.json](SOURCE_MANIFEST.json).
Datasets, run logs, credentials and model weights were not copied.

Read [LOGIC_REVIEW.zh-CN.md](LOGIC_REVIEW.zh-CN.md) for the current logic review.
`HANDOVER.md` and `REPORT.md` are historical upstream documentation, not a claim
that the old environment or every causal explanation has been validated here.

Core entrypoints:

- `lookahead_select.py`: sampled straight-line rollouts, endpoint evaluation and
  whole-block commitment; `delta` and `sim` signals.
- `consistency_select.py`: greedy absolute-consistency-change baseline.
- `oracle_select.py`: greedy gold-similarity baseline with majority termination.
- `plain_diagnosis.py` and `plain_mv8.py`: single-trajectory and voting baselines,
  plus shared parsing, embedding and trajectory-export helpers.
- `config.py` and `endpoints.py`: legacy settings and endpoint rotation.
- `*_v1.py`: historical variants, not the audited current algorithm.

Offline verification, from the repository root:

```bash
.venv/bin/python -m pytest -q search-depth/audit/test_logic.py \
  --junitxml=search-depth/audit/pytest_results.xml
```

These tests execute the unchanged current algorithm with deterministic fake
environments and sampled values. Network connections are prohibited. Some tests
deliberately reproduce defects: a passing test is evidence of the observed
behavior, not acceptance of the legacy algorithm as correct.

The imported scripts retain historical `/root/ama_data` paths and `qwen35-t10`
aliases. Live execution requires an explicit local dataset/model configuration
and the decisions in the review; copying the source does not configure a new
experiment. This import changes no existing Agent, UI, model service or scores.
