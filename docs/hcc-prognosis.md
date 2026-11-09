# HCC prognosis: fixed validation and shared research cohort

`codex/hcc-prognosis-dataset` maintains the HCC dataset on current AMA main.
`codex/hcc-prognosis-research` retains the original experiment history. Use the
standard AMA scientific-research runtime; Codex compatibility is a separate
system prompt and prepared data, not an AMA execution engine.

## Frozen protocol

| Role | Patients | Purpose |
|---|---:|---|
| Validation | 85 | The six-sequence patients from the original seed-42 sample of 100 |
| Historical subset | 17 | Exactly the patients in the November 5 archived author ablation; a subset of the 85 |
| Research | 369 | Every other eligible patient, with labels; shared by every validation case |
| Quarantine | 8 | Invalid/uncertain endpoints, excluded before splitting |

There are 462 source HCC patients and 454 eligible patients. The research pool
includes 304 six-sequence records and 65 with missing sequences, including 17
without numerical MRI. Keep all 369; missingness is explicit. `smoke` selects the
first historical ID. The split is locked by identity, not regenerated per run.

The task is preoperative cumulative recurrence incidence at day 730 after surgery.
Recurrence is the event of interest; death before recurrence is competing; early
censoring does not establish a negative outcome. Clinical timing is user-attested,
time units are inferred as days, and endpoint interpretation remains under audit.
Clinical-to-radiomics alignment is reconstructed by exact clinical tuples, not an
official identity mapping. Feature provenance is preserved; image existence checks
do not establish that these exact features were extracted from the current NIfTI bytes.

This is development validation, not an untouched external test. The 17 archived
patients are comparable by identity, but the original research runs used 453 other
patients per target. The new 369-patient cohort changes the experiment. Preserve
original reported scores; compare old/new predictions only after scoring both on
the same patient subset with identical weights/rules. Report completion separately;
the archived research condition has one failed case. Do not attribute a historical
score difference solely to the runtime. The archive's `executed-source` also contains
changes beyond the original Git branch.

## Rebuild from current NAS sources

Install `.[hcc,research]` for use, or `.[dev,research]` for development/tests.
No importer or preparation command makes a model/API request.

```sh
HCC_NAS=/Volumes/nas-data
HCC_SHARED=/Volumes/Shared/人工智能专项
HCC_RAW="$HCC_NAS/raw/hcc-prognosis/radiomics/20261104-v1"
HCC_RELEASE="$HCC_NAS/processed/hcc-prognosis/20261109-fixed85-v2"

# One-time staging into a NEW snapshot; leaves original tables untouched.
.venv/bin/python -m ama.hcc_dataset stage-radiomics \
  --source "$HCC_SHARED/预后工作流v1/specification/data" --out "$HCC_RAW"

# One-time freeze from the original eligible cohort and archived 17 identities.
.venv/bin/python -m ama.hcc_dataset freeze-split \
  --legacy-dataset "$HCC_SHARED/hcc-prognosis-build-20261104/hcc-prognosis-c" \
  --previous-config "$HCC_SHARED/hcc-author-ablation17-20261105-v2/frozen-config.json" \
  --out "$HCC_RELEASE/split-lock.json"

.venv/bin/ama import hcc-prognosis \
  --source "$HCC_NAS/incoming/HCC多组学数据/临床数据.xlsx" \
  --radiomics-root "$HCC_RAW" \
  --identity-key "$HCC_SHARED/hcc-prognosis-build-20261104/private-identity-key.bin" \
  --split-lock "$HCC_RELEASE/split-lock.json" \
  --image-root "$HCC_NAS/incoming/HCC多组学数据/SRRSH_PLC_MRI_多序列MRI" \
  --out "$HCC_RELEASE/source"
```

These locations were built during onboarding. Commands refuse existing outputs;
reuse the release for inference, or choose a new output directory for a rebuild.
The identity key must remain the same to preserve patient IDs. It is never copied
into a dataset or export. The importer verifies all eight source hashes before
alignment, checks the full eligible identity set and split membership, and rejects
ambiguous matches. Source/endpoint changes require review and a new protocol lock;
never silently resample or overwrite the original release. `--legacy-root` remains
an alias for `--radiomics-root`.

The source dataset contains standard `dataset.json`, `episodes.jsonl`,
`instructions.txt`, evaluator-only `targets.jsonl`/`eval.json`, and these resources:

- `research/cohort.jsonl`: one labeled research pool, with `id`, preoperative
  `clinical`, numerical `features`, `available_sequences`, and `endpoint`.
- `research/targets/ID.json`: the same predictor fields for one validation patient,
  with no endpoint. No postoperative predictors or direct identities are exposed.
- `data-lock.json` and `split-lock.json`: input hashes and frozen memberships.
- `private/`: identity join audit, quarantine reasons, unit flags and image audit.
- `sample-cohort.lock.json` / `full-cohort.lock.json`: reviewed 17/85 suite identities.

Initial inputs are clinical/laboratory values and existing six-sequence radiomics.
Raw MRI, masks, other omics, and paper/code references are not agent inputs in this
release. Paper/code experiments can later add a separate, explicitly hashed input
bundle without changing the patient split. Keep all generated patient files and
transcripts on controlled storage, outside Git.

## Prepare and run one AMA research case

Run the current [synthetic Docker contracts](research/README.md) to obtain a valid
`runs/research-isolation.json` receipt. The runtime checks the receipt against the
engine, image and policy and its expiry; preparation does not fabricate or certify it.

```sh
HCC_EPISODE="$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["smoke_id"])' "$HCC_RELEASE/split-lock.json")"
.venv/bin/python -m ama.hcc_dataset prepare-case \
  --source "$HCC_RELEASE/source" --episode "$HCC_EPISODE" \
  --out "$HCC_RELEASE/agent-inputs" \
  --isolation-receipt "$PWD/runs/research-isolation.json"
HCC_CASE="$HCC_RELEASE/agent-inputs/cases/$HCC_EPISODE"

.venv/bin/ama run "$HCC_RELEASE/source" --episode "$HCC_EPISODE" \
  --model YOUR_REGISTERED_MODEL --research-config "$HCC_CASE/research.json"
# Score the resulting native run separately:
.venv/bin/ama eval runs/RUN_DIRECTORY
# For exploratory use, replace run with chat; chat is not scored.
```

Preparation reads only locked visible inputs, never evaluator/private files. It
copies the cohort once into the export's `shared/` directory and reuses that file
for additional cases. Each case has a small one-episode AMA projection, its unlabeled
`target.json`, `input-files.json`, and a native `research.json`. The research child
receives `/input/cohort/target.json` and `/input/cohort/cohort.jsonl`; large matrices
are not inserted into the parent's text context. The parent receives clinical/lab
evidence, a sequence inventory and a cohort description, then requests research.

**Use one matching `--episode` per case configuration.** Main's research inputs are
fixed for an invocation: do not run all 85 with one patient's configuration. Verify
the target ID against the current episode before analysis. Configurations contain
an absolute shared-cohort path for main's safe file staging; regenerate them after
moving the export or changing mount locations. Each validation case gets the same
research pool, with no per-patient leave-one-out rewrite.

Prepare standard regression resources separately:

```sh
for HCC_SUITE in sample full; do
  .venv/bin/ama regression prepare --benchmark hcc-prognosis --suite "$HCC_SUITE" \
    --source "$HCC_RELEASE/source" --source-lock "$HCC_RELEASE/source/$HCC_SUITE-cohort.lock.json" \
    --nas-root "$HCC_NAS"
done
```

The standard NAS locations are `processed/ama-evaluation/hcc-prognosis/sample`
and `full`. They separate input metadata from evaluator bindings and use the
ordinary preparation/check/scoring contracts. Registration does not enable
execution automatically. Scientific research is enabled explicitly through
`ama run/chat --research-config`; regression preparation itself does not turn on
research or schedule a batch.

The scorer `hcc_recurrence_cif730_holdout_audit_v2` freezes reverse-KM censoring
weights from the research cohort in `eval.json`. It retains the archived scorer's
left-limit/tie convention. Early-censored validation patients contribute zero
weighted loss but remain in the denominator. Missing/invalid predictions or
unsupported censoring weights make the full-cohort Brier score unavailable.
Scores remain audit-only; the old leave-one-out v1 scores are a different protocol.

## Standalone Codex CLI

Use [the system prompt](../prompts/codex-ama.md) and
[the HCC output schema](../prompts/codex-hcc-decision.schema.json). The prompt uses
Codex's native tools and returns the stored AMA `Decision`, including `turn_id`.
AMA's native output-v3 response remains unchanged and omits that field.

```sh
HCC_REPO="$PWD"
codex exec --ignore-user-config --ephemeral --skip-git-repo-check \
  --sandbox workspace-write --cd "$HCC_CASE/inputs" \
  -m gpt-6.1-sol -c 'model_reasoning_effort="high"' -c 'web_search="disabled"' \
  -c "model_instructions_file=\"$HCC_REPO/prompts/codex-ama.md\"" \
  --output-schema "$HCC_REPO/prompts/codex-hcc-decision.schema.json" \
  --output-last-message "$HCC_CASE/codex-decision.json" \
  "Process episode $HCC_EPISODE at turn t1 using only the authorized AMA inputs."
.venv/bin/python -m ama.hcc_dataset validate-decision \
  --case-dir "$HCC_CASE" --decision "$HCC_CASE/codex-decision.json"
```

Use the installed managed `codex` wrapper and retain managed policy. The documented
[`model_instructions_file`](https://learn.chatgpt.com/docs/config-file/config-reference)
replaces Codex's built-in instructions for this invocation. The prompt is a behavior
contract, not a filesystem isolation mechanism; private comparison runs need the
approved data-access environment. Never use the source/evaluator directory as the
Codex working directory. The first milestone exercises Codex on synthetic data only.
A validated standalone Decision is not a fabricated AMA runtime transcript or a
native `ama eval` run; a later comparison must bind its patient identity and retain
Codex's own execution/accounting records.

## Verification and continued work

```sh
.venv/bin/python -m pytest -q -m 'not research_docker'
RUN_RESEARCH_DOCKER=1 .venv/bin/python -m pytest -q \
  tests/research/test_docker.py tests/research/test_hcc_dataset.py -m research_docker
```

Tests cover source/key drift, ambiguous joins, split overlap, missing sequences,
endpoint/censoring boundaries, forbidden output fields, shared cohort reuse,
standalone decision validation, the standard importer lifecycle and a synthetic
HCC analysis through current AMA delegation and real Docker. Recognized macOS
AppleDouble metadata beside expected input files is ignored by NAS preflight;
arbitrary hidden files and sidecars for evaluator files remain forbidden.

For a local synthetic Codex case, use a fresh ignored directory:

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
from tests.support.hcc import imported
from ama.hcc_dataset import prepare_case
source, fixture = imported(Path('runs/hcc-synthetic'))
print(prepare_case(source, fixture['ids'][0], Path('runs/hcc-synthetic/visible')))
PY
```

Set `HCC_CASE` to the printed case directory and `HCC_EPISODE` to its directory
name, then use the standalone command above. Synthetic labels are artificial and
have no performance interpretation. Rebase this branch onto main as work continues,
preserve the private release locks, and rerun importer/regression/research contracts.
Historical reproduction and scored 85-patient AMA/Codex comparisons are subsequent
experiments, not results claimed by this onboarding milestone.

### Onboarding verification (2026-11-09)

- Based on main `163e9611d6c26d5d51ced87736608295294661aa`; original HCC tip
  `9ba718870bb7b4238ab67fdc8d9b309211dd1336` remains preserved.
- Current NAS import: 462 source / 454 eligible / 8 quarantined; 85 validation,
  369 research, historical 17 contained; all 85 predictor records equal the archive.
- Standard 17/85 NAS suites and one private case export prepared successfully.
- Full deterministic suite: 981 passed, 1 skipped; 10 Docker tests passed.
- Standalone managed Codex CLI (`gpt-6.1-sol`, high): five successful shell
  executions, verified synthetic input hashes, executed a day-730 cohort prior,
  and returned a validated Decision. Its synthetic risk of 0.20 has no clinical
  performance interpretation. No scored patient inference was performed.

Local detailed smoke records are under ignored `runs/hcc-onboarding/`; the NAS
release has the import report and a verification record. Source files, identity
keys and patient-level outputs are not committed to the branch.
