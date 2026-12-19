# AgentClinic under the AMA CDM Paradigm

This document describes importing and evaluating the five AgentClinic OpenQA variants under AMA's
**single-doctor deterministic-tool** (CDM) paradigm without introducing Patient or Measurement LLMs.

## Dataset Provenance and Licensing

Only `medqa` and `nejm` are official upstream AgentClinic releases. `spec`, `mimiciv`, and `lang` are
**local reconstructions** created for internal benchmarking; always report them as reconstructed and do
not equate their scores 1:1 with the AgentClinic paper.

| Variant | Provenance | Cases (`diagnosis` / `all`) | License & Access | Known Caveats |
| --- | --- | ---: | --- | --- |
| `medqa` | Official `agentclinic_medqa_extended.jsonl` (`SamuelSchmidgall/AgentClinic`) | 215 / 215 | MIT License (MedQA / USMLE) | Exam vignettes rather than longitudinal EHR |
| `nejm` | Official `agentclinic_nejm_extended.jsonl` + clinical JPEGs | 90 / 120 | MIT (repo); NEJM/MMS terms for figures (research only) | 30 non-diagnosis items excluded in `diagnosis` split; composite figures unsplit |
| `spec` | Local reconstruction from `openlifescienceai/medmcqa` (rev `91c6572`, 41 val + 219 train, 9 specialties, `gpt-6.2-sol` extraction) | 260 / 260 (`primary`: 211) | Apache 2.0 (MedMCQA) | No clinician review; `primary` splits into `interactive` (134) + `history_only` (77); `etiology` (22), `alternate` (19), `source_issue` (8) isolated |
| `mimiciv` | Local OSCE reconstruction from credentialed MIMIC-IV v3.1 `hosp` + MIMIC-IV-Note `discharge.csv.gz` (24h window, max 64 tests/case) | 200 / 200 | PhysioNet Credentialed Health Data License 1.5.0 | Restricted, do not redistribute; no clinician review; **100% omit physical exams** |
| `lang` | Local multilingual reconstruction from `agentclinic_medqa.jsonl` (rev `b6fbe22`, 107 cases × 7 languages via `gpt-6.2-sol`) | 749 / 749 (`primary`: 518) | MIT License (derived from AgentClinic MedQA) | Machine-translated; no native-speaker review; `answer_cue` (140), `limited_results` (84), `target_mismatch` (7) isolated |

## Deterministic Tools

- **OSCE variants (`medqa`, `spec`, `mimiciv`, `lang`)**: `list_examinations`, `get_examination(exam_id)`, `list_tests`, `get_test(test_id)`.
- **Multimodal variant (`nejm`)**: `exam_and_test_findings`, `list_imaging` (returns `image_id` and source `modalities` without releasing `evidence_ids`), `request_image(image_id)`.
- All tools live in `src/ama/importers/agentclinic_cdm_tools.py`. Catalog calls (`list_*`) do not release citeable evidence IDs.

## Shared NAS Layout and Reproduction

Processed datasets are hosted on NAS under `/mnt/nas/data/processed/ama_benchmark/agentclinic/`
(macOS mount: `/Volumes/nas-data/processed/ama_benchmark/agentclinic/`). `mimiciv` is symlinked to
restricted local storage under PhysioNet DUA.

### 1. Import from Raw Sources

```bash
# OSCE variant (medqa, spec, mimiciv, lang)
VARIANT=medqa RAW=/mnt/nas/data/incoming/agentclinic/agentclinic-medqa \
  OUT=/path/to/medqa/open_qa bash scripts/run_agentclinic_cdm.sh import

# Multimodal NEJM variant
VARIANT=nejm RAW=/mnt/nas/data/incoming/agentclinic/agentclinic-nejm \
  IMAGES_DIR=/mnt/nas/data/incoming/agentclinic/agentclinic-nejm/images \
  OUT=/path/to/nejm/open_qa bash scripts/run_agentclinic_cdm.sh import
```

### 2. Run and Evaluate (Direct `ama` CLI or Wrapper)

```bash
# Direct CLI (same pattern as mimic_cdm)
ama run /mnt/nas/data/processed/ama_benchmark/agentclinic/medqa/open_qa \
  --model dgx-qwen36 --split diagnosis \
  --tools src/ama/importers/agentclinic_cdm_tools.py \
  --concurrency 4 --max-calls 24 --timeout 600

ama eval "$RUN" --dimension answer

# Or via helper wrapper
DATASET=/mnt/nas/data/processed/ama_benchmark/agentclinic/nejm/open_qa \
  MODEL=dgx-qwen36 SPLIT=diagnosis bash scripts/run_agentclinic_cdm.sh run
```

## Baseline Results (2026-12-19, 3,028 Trajectories)

All runs use `--split diagnosis`, `--max-calls 24`, `--concurrency 4`, and the default
`dgx-qwen36-judge` three-class rubric (`correct = 1.0`, `partial = 0.5`, `incorrect = 0.0`,
`unscored = 0` across all 3,028 episodes). *Note: `spec` and `lang` rows below are from the initial
`qwen3.6` reconstruction and will be refreshed with the `gpt-6.2-sol` reviewed runs (`primary` splits)
once `ac-sol-sl` completes.*

### Diagnostic Accuracy and Rubric Score

| Dataset | N | `dgx-qwen36` Strict (Rubric) | `qwen4-max` Strict (Rubric) | Δ (4-Max − 3.6) | Valid (`3.6` / `4-Max`) | Both Wrong (`0.0`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `medqa` | 215 | 85.1% (0.877) | 95.3% (0.956) | +10.2 pp | 215 / 215 | 7 |
| `nejm` (full image) | 90 | 70.0% (0.733) | 86.7% (0.867) | +16.7 pp | 87 / 87 | 9 |
| `spec` | 260 | 76.5% (0.802) | 87.7% (0.896) | +11.2 pp | 260 / 260 | 14 |
| `mimiciv` | 200 | 52.0% (0.658) | 61.0% (0.690) | +9.0 pp | 200 / 200 | 31 |
| `lang` | 749 | 81.4% (0.844) | 94.3% (0.954) | +12.8 pp | 747 / 749 | 17 |

*NEJM retry sensitivity (isolated retry of the 6 non-completed episodes, primary table unchanged):*
- `dgx-qwen36`: all 3 completed (`nejm-0110` recovered to `1.0`; `nejm-0018` and `nejm-0023` scored `0.0`) → `71.1%` (64/90, 90/90 valid).
- `qwen4-max`: `nejm-0036` recovered to `1.0` → `87.8%` (79/90, 88/90 valid); `nejm-0015` and `nejm-0102` deterministically returned cloud `HTTP 400` on `physical` clinical photos.

### Available vs. Retrieved & Cited Evidence

Callable tool units exclude the upfront presenting history (`hpi`). Leaf sub-fields count nested items
inside examination findings and test results (for `nejm`, `exam-findings` is counted as 1 free-text
unit plus source modality tags on `image-1`).

| Dataset | Avail Units (avg / max) | Avail Leaves (avg / max) | `3.6` Ret. Cov. | `4-Max` Ret. Cov. | `3.6` Cite/Ret | `4-Max` Cite/Ret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `medqa` | 5.04 / 10 | 13.75 / 29 | 88.3% | 89.0% | 73.6% | 81.8% |
| `nejm` | 2.00 / 2 | 2.19 / 3 | 92.2% | 100.0% | 84.9% | 83.9% |
| `spec` | 0.94 / 7 | 0.94 / 7 | 95.3% | 100.0% | 95.4% | 96.5% |
| `mimiciv` | 23.85 / 63 | 69.53 / 175 | **18.4%** | **20.5%** | **49.8%** | **76.5%** |
| `lang` | 5.01 / 9 | 14.19 / 29 | 83.2% | 88.9% | 73.3% | 81.7% |

### `lang` Seven-Language Paired Breakdown (107 Cases per Language)

| Language | `dgx-qwen36` Strict (Rubric) | `dgx-qwen36` Ret. Cov. | `qwen4-max` Strict (Rubric) | `qwen4-max` Ret. Cov. | Δ (4-Max − 3.6) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `en` | 86.9% (0.897) | 87.3% | 98.1% (0.981) | 89.8% | +11.2 pp |
| `es` | 86.0% (0.879) | 85.1% | 94.4% (0.958) | 90.0% | +8.4 pp |
| `zh` | 83.2% (0.850) | 83.0% | 94.4% (0.953) | 89.2% | +11.2 pp |
| `fa` | 80.4% (0.836) | 82.6% | 96.3% (0.967) | 88.5% | +15.9 pp |
| `fr` | 78.5% (0.822) | 86.1% | 94.4% (0.958) | 86.8% | +15.9 pp |
| `ko` | 78.5% (0.822) | 76.9% | 89.7% (0.930) | 89.7% | +11.2 pp |
| `hi` | 76.6% (0.799) | 81.3% | 92.5% (0.930) | 88.1% | +15.9 pp |
