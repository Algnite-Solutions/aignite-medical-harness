# AgentClinic under the AMA CDM Paradigm

This document describes importing and evaluating the five AgentClinic OpenQA variants under AMA's
**single-doctor deterministic-tool** (CDM) paradigm without introducing Patient or Measurement LLMs.

## Dataset provenance and access

Only `medqa` and `nejm` are official upstream AgentClinic releases. `spec`, `mimiciv`, and `lang` are
**local reconstructions** created for internal benchmarking; always report them as reconstructed and do
not equate their scores 1:1 with the AgentClinic paper.

| Variant | Provenance | Cases (`diagnosis` / `all`) | License & Access | Known Caveats |
| --- | --- | ---: | --- | --- |
| `medqa` | Official `agentclinic_medqa_extended.jsonl` (`SamuelSchmidgall/AgentClinic`) | 215 / 215 | MIT License (MedQA / USMLE) | Exam vignettes rather than longitudinal EHR |
| `nejm` | Official `agentclinic_nejm_extended.jsonl` + clinical JPEGs | 90 / 120 | MIT (repo); NEJM/MMS terms for figures (research only) | 30 non-diagnosis items excluded in `diagnosis` split; composite figures unsplit |
| `spec` | Local reconstruction from `openlifescienceai/medmcqa` (rev `91c6572`, 41 val + 219 train, 9 specialties, `gpt-6.2-sol` extraction) | 260 / 260 (`primary`: 211) | Apache 2.0 (MedMCQA) | No clinician review; `primary` splits into `interactive` (134) + `history_only` (77); `etiology` (22), `alternate` (19), `source_issue` (8) isolated |
| `mimiciv` | Local OSCE reconstruction from credentialed MIMIC-IV v3.1 `hosp` + MIMIC-IV-Note `discharge.csv.gz` (24h window, max 64 tests/case) | 200 / 200 | PhysioNet Credentialed Health Data License 1.5.0 | Restricted, do not redistribute; no clinician review; **100% omit physical exams** |
| `lang` | Local multilingual reconstruction from `agentclinic_medqa.jsonl` (rev `b6fbe22`, 107 English originals + 642 translations via `gpt-6.2-sol`) | 749 / 749 (`primary`: 518) | MIT License (derived from AgentClinic MedQA) | Machine-translated; no native-speaker review; `answer_cue` (140), `limited_results` (84), `target_mismatch` (7) isolated |

## Deterministic Tools

- **OSCE variants (`medqa`, `spec`, `mimiciv`, `lang`)**: `list_examinations`, `get_examination(exam_id)`, `list_tests`, `get_test(test_id)`.
- **Multimodal variant (`nejm`)**: `exam_and_test_findings`, `list_imaging` (returns `image_id` and source `modalities` without releasing `evidence_ids`), `request_image(image_id)`.
- All tools live in `src/ama/importers/agentclinic_tools.py`. Catalog calls (`list_*`) do not release citeable evidence IDs.

## Shared NAS Layout and Reproduction

Processed datasets are hosted on NAS under `/mnt/nas/data/processed/ama_benchmark/agentclinic/`
(macOS mount: `/Volumes/nas-data/processed/ama_benchmark/agentclinic/`). `mimiciv` is symlinked to
restricted local storage under PhysioNet DUA.

### 1. Import from Raw Sources

```bash
# OSCE variant (medqa, spec, mimiciv, lang)
VARIANT=medqa RAW=/mnt/nas/data/incoming/agentclinic/agentclinic-medqa \
  OUT=/path/to/medqa/open_qa bash scripts/run_agentclinic.sh import

# Multimodal NEJM variant
VARIANT=nejm RAW=/mnt/nas/data/incoming/agentclinic/agentclinic-nejm \
  IMAGES_DIR=/mnt/nas/data/incoming/agentclinic/agentclinic-nejm/images \
  OUT=/path/to/nejm/open_qa bash scripts/run_agentclinic.sh import
```

### 2. Reproduce reviewed subsets (Spec and Lang)

The counts above refer to the reviewed files. A raw import generates `all`, `diagnosis`,
`sample` and, for NEJM, `non_diagnosis`. For the reviewed splits, use the matching
JSONL and `splits.json` together. Set `REVIEWED` to the folder containing `spec/` and `lang/`.

```bash
for v in spec lang; do
  VARIANT="$v" RAW="$REVIEWED/$v" OUT="./datasets-out/$v/open_qa" \
    bash scripts/run_agentclinic.sh import --splits-file "$REVIEWED/$v/splits.json"
done
```

The file contains the SHA-256 of the exact source JSONL bytes and additional split names
mapped to AMA episode IDs. Example with a placeholder digest:

```json
{"source_sha256": "<64 hex digits>", "splits": {"primary": ["agentclinic-spec-0001"]}}
```

Keep the source order intact. Built-in splits cannot be overwritten. Use the full source
when applying a full review. Run `--split primary` for the reviewed subset or `--split diagnosis`
for the full diagnostic run. Keep each Lang original and its six translations together.

### 3. Run and Evaluate (Direct `ama` CLI or Wrapper)

```bash
# Direct CLI (same pattern as mimic_cdm)
ama run /mnt/nas/data/processed/ama_benchmark/agentclinic/medqa/open_qa \
  --model dgx-qwen36 --split diagnosis \
  --tools src/ama/importers/agentclinic_tools.py \
  --concurrency 4 --max-calls 24 --timeout 600

ama eval "$RUN" --dimension answer

# Or via helper wrapper
DATASET=/mnt/nas/data/processed/ama_benchmark/agentclinic/nejm/open_qa \
  MODEL=dgx-qwen36 SPLIT=diagnosis bash scripts/run_agentclinic.sh run
```
