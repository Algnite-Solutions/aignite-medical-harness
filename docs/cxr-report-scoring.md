# Versioned CXR report scoring

The importer, findings-only task and saved Decisions are unchanged. Scoring
reads evaluator-only reference findings and saved `decision.answer.findings`.
It never reads raw messages to recover another answer or calls a generation API.

## What the two scores measure

`mimic_cxr_automedbench_v1` remains the default and retains the pinned upstream
rules and format checks. Its historical results are reproducible. A limitation:
two empty observation-label sets earn F1=1, even when neither report contains a
recognized clinical finding. Lack of rule coverage does not establish normality.

`mimic_cxr_assertion_v2` is an **AMA experimental diagnostic**, not an official
AutoMedBench metric or a validated clinical measure. It fixes identified rule
failures while keeping v1 available for comparison:

- An assertion is `(concept, state)`, with state present, absent or uncertain.
  F1 is `2 TP / (2 TP + FP + FN)` over exact assertion sets; empty unions earn zero.
  Unmentioned concepts are unknown, never true negatives.
- The 12 upstream concepts are retained, with atelectasis added. Consolidation
  coverage is broadened; adenopathy/mass requires an actual finding mention.
  Mere paratracheal-region or ordinary lymph-node mentions are insufficient.
- Sentence/clause boundaries and an eight-word preceding window limit negation
  scope. Pseudo-negation such as “no interval change” is treated as stability.
  Both present and absent assertions may coexist, e.g. for different sides.
- Raw findings retain the 40–8000-character and 20-letter limits. Printable
  Unicode is accepted; control characters except newline, carriage return and
  tab are rejected. NFKC and common punctuation normalization affect scoring
  copies only. Saved reports are unchanged.
- ROUGE-L uses the upstream tokenizer/LCS implementation on normalized text.
  The diagnostic weighted score remains `0.7 assertion F1 + 0.3 ROUGE-L F1`.
  These inherited weights have not been clinically calibrated.
- Missing/invalid reports score zero and remain in the expected-turn denominator.
  Strict AMA JSON compliance is a separate interface metric and never gates
  content scoring. Reference coverage and valid-report coverage are reported.

The rules do **not** validate anatomy, laterality, severity, temporal comparisons,
all negation constructions, or whether a finding is supported by the image.
Unsupported terminology can still be missed. Even identical uncovered reports
have assertion F1=0 and ROUGE-L=1: report the components, not just the weighted
number. A generic normal-report baseline is useful because frequent negative
findings can earn overlap without case-specific interpretation.

## Architecture and offline replay

`cxr_report_v2.py` extracts assertions, checks report usability and scores expected
turns. It registers alongside v1 in `scorer.py`. `cxr_evaluation.py` verifies run
manifests, rejects duplicate/unexpected Decisions, checks equal ordered cohorts
and references, and compares v1/v2. Existing v1 metrics, when present, must replay
exactly. It saves TP/FP/FN, recognized assertions, empty-set counts and format
subgroup diagnostics. Format-defined subgroups are not causal comparisons.

Use the new comparison script to preserve historical metrics:

```bash
python scripts/compare_cxr_scores.py \
  --run /path/to/glm-run \
  --run /path/to/qwen-run \
  --run /path/to/deepseek-run \
  --out local_data/cxr-score-comparison-v2
```

Install AMA in the active environment (`pip install -e .`) first. Use a new output
directory each time. `--dataset /path/to/dataset` supports explicitly relocated
frozen datasets; cohort/turn/reference checks still apply. Input and scorer source
SHA-256 hashes are recorded and inputs are checked again before writing results.
Matching hashes establish byte identity, not clinical validity. Keep comparison
outputs private: episode IDs, clinical labels and optional judge analyses are
restricted data. No images, reports or per-case output belong in Git.

For a new run copy, native `ama eval RUN --scorer mimic_cxr_assertion_v2` also
works, but ordinary `ama eval` replaces that run's `metrics.json`. Use the
comparison script when preserving historical results matters.

## Optional independent GREEN score

[GREEN's official code](https://github.com/Stanford-AIMI/GREEN) evaluates candidate
reports against references using a local language-model judge. Its score is
matched findings divided by matched findings plus clinically significant errors.
It is independent of the rule score and does not see the chest image.

Use a **separate Python 3.11/3.12 environment** for `green_score==0.0.13`, whose
dependency constraints exclude Python 3.13. Install AMA there too. Obtain a full
local checkpoint of the intended official GREEN model, e.g.
`StanfordAIMI/GREEN-RadLlama2-7b`, recording the downloaded model revision.
The upstream implementation uses CUDA by default; `--green-cpu` explicitly
selects slow CPU inference. This adapter does not provide an MPS backend.
For an 8GB GPU, 7B FP16 weights alone exceed VRAM. Official 2B/2.7B GREEN
variants are smaller alternatives worth measuring at batch size one, not a
guarantee of fitting. Use the same checkpoint and precision for every evaluated
model; scores from different GREEN variants are not interchangeable.

```bash
python -m pip install -c scripts/green-constraints.txt -e . \
  'green_score @ https://github.com/Stanford-AIMI/GREEN/archive/29567040fba813e1d62503954ec234e056807d05.zip'
python scripts/compare_cxr_scores.py \
  --run /path/to/glm-run --run /path/to/qwen-run --run /path/to/deepseek-run \
  --out local_data/cxr-green-comparison \
  --green-model /absolute/path/to/complete/local/GREEN-checkpoint
```

GREEN is imported only when explicitly requested. Checkpoint weights/configuration
are hashed, package versions are recorded, and Hugging Face offline mode is set
during inference. Batch size is one. Prompts above 1536 tokens are rejected to
avoid silent truncation under upstream's 2048 total-token budget. Invalid reports
remain zero; missing/nonfinite scores and malformed judge analyses fail clearly.
There is no fallback from GREEN to a lexical score. Analyses are saved privately
for review, including raw output when validation fails. Omitted zero-count error
categories are accepted, matching official GREEN behavior. The compatibility
constraints prevent new PyArrow versions requiring NumPy 2 from breaking GREEN's
NumPy 1 runtime. A GREEN score still needs expert scrutiny; it is not clinical ground
truth. Install/checkpoint problems do not prevent independent v1/v2 replay.

## Frozen 100-study diagnostic comparison

Offline replay on 2026-10-25 used the same three saved runs, all 100 references,
and no regenerated reports. All 300 historical v1 per-case scores reproduced.

| Model | v1 weighted | v2 weighted | v2 assertion F1 | v2 valid reports |
| --- | ---: | ---: | ---: | ---: |
| GLM-5.3-Flash | 0.3352 | 0.3485 | 0.4172 | 93/100 |
| Qwen3.8-Flash | 0.3008 | 0.3662 | 0.4362 | 100/100 |
| DeepSeek-v4.1-Flash-1017 | 0.2326 | 0.3379 | 0.4017 | 100/100 |

An uninformative constant placeholder dropped from 0.2658 to 0.0278 (v2 assertion
F1=0; residual lexical overlap remains). A constant normal report scored 0.2689
under v2, demonstrating a remaining frequency/negative-finding bias. Reference
assertions were recognized in 96/100 cases; this is coverage, not accuracy.
DeepSeek's extra valid report results from accepting a Unicode en dash.

These values demonstrate metric sensitivity, not a validated new model ranking.
Multiple rule changes were introduced together, and the original generation
budgets differed across models. Adapter contract tests are not clinical
evaluation evidence.

## Supplementary GREEN evaluation

On 2026-10-26, the same saved reports were evaluated locally using
`StanfordAIMI/GREEN-RadPhi2` (2.7B), model revision
`5ed02c254d8278b0e64cfea0e74ccc89a0b9bff0`, and the GREEN source revision pinned
above. Inference used an RTX 4060 Laptop GPU, FP16 without quantization, batch
size one, greedy decoding and the official 2048 total-token limit. All 293 valid
report pairs passed the 1536-token prompt limit without truncation.

| Model | GREEN, all 100 studies | Valid reports | GREEN, common 93 valid studies |
| --- | ---: | ---: | ---: |
| GLM-5.3-Flash | 0.2814 | 93/100 | 0.3026 |
| Qwen3.8-Flash | 0.3058 | 100/100 | 0.3031 |
| DeepSeek-v4.1-Flash-1017 | 0.2738 | 100/100 | 0.2721 |

All 300 cases were accounted for: 293 judge evaluations and seven GLM cases
without usable saved findings, scored zero. There were no judge execution or
parsing failures. Scores were checked against matched-finding and significant
error counts, and the 22 original input files remained byte-identical. These
checks verify execution and arithmetic, not clinical correctness.

The common-valid subset is diagnostic only; it does not replace the all-100
denominator. GLM and Qwen are close on those 93 studies. GLM's strict valid
reports scored 0.3136 versus 0.2873 for recovered non-strict valid reports;
different cases comprise the groups, so this is not a causal format comparison.

The run used a private checkpointing driver with the official GREEN backend;
it did not regenerate reports. Restricted inputs, per-case analyses and execution
records remain outside Git. These are subset results from the smaller RadPhi2
judge, not official AutoMedBench results or interchangeable with a 7B GREEN
evaluation. Generation budgets still differed, and no clinical expert review was
performed.
