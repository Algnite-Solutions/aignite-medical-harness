# Grounding and dataset onboarding

Grounding records the evidence each Agent claim cites and checks what the Agent
received when it made that claim. An offline reviewer can follow the recorded
links to text, images, table fields, PDF extracts, and computation results.
Semantic review checks whether those materials actually support the claim.

The [prompt appendix](grounding-prompts.md) contains all fixed Agent, Judge and
Codex adapter instructions with version information and message assembly rules.

## Quickstart

Use the [team evaluation branch](https://github.com/Algnite-Solutions/aignite-medical-harness/tree/research/ama-eval).
A standard serial `ama run` records Grounding by default for any valid AMA
dataset. The command below runs a public image question with the main Agent.
Set `MODEL_ALIAS` to an image-capable model configured in `ama.json`.

~~~sh
python -m pip install -e ".[grounding]"
ama validate datasets/slake_demo
ama run datasets/slake_demo --model "$MODEL_ALIAS" --episode slake-train-000153
~~~

With the Judge environment configured, the same command automatically reviews
the completed run. The CLI prints the run directory and a separate Grounding
review status. Open `grounding/review.json` there for claim-level results and
`grounding/events.jsonl` for the event trace.

For another dataset, replace the directory and episode ID. Add `--tools` or
`--remote-tools` when the task uses ordinary tools. Add `--research-config`
only when the task offers delegated research. Use `--no-grounding` to select
the legacy response contract. Concurrent scheduling, a run-wide time budget,
and recovery currently use their existing run paths and report that Grounding
was skipped.

### Configure the automatic Judge

Set `AMA_GROUNDING_SSH_HOST` in an approved run environment. It can be an SSH
config alias with the server address, account, and authentication configured
in OpenSSH. The server account needs `python3` and `codex` on its PATH in
noninteractive SSH sessions. The Codex CLI must be signed in with ChatGPT.

~~~sh
export AMA_GROUNDING_SSH_HOST=ama-grounding-judge
ssh -T -o BatchMode=yes "$AMA_GROUNDING_SSH_HOST" 'command -v python3 && codex login status'
~~~

On PowerShell, set the variable with
`$env:AMA_GROUNDING_SSH_HOST = "ama-grounding-judge"`. In a local `.env` file,
use `AMA_GROUNDING_SSH_HOST=ama-grounding-judge` without `export`. Use the
batch-mode probe above for key or SSH-agent authentication. Environments with
an approved OpenSSH password helper can set `SSH_ASKPASS` and
`SSH_ASKPASS_REQUIRE=force` where supported, and omit `-o BatchMode=yes` from
the probe. Keep credentials in the runtime environment's authentication
mechanism.

The Judge receives assertion-specific evidence views and any needed image
attachments. The run environment controls which materials may be sent to the
server's ChatGPT-backed Judge. Use the same access controls for the resulting
review files as for the source run. The Agent model still comes from `--model`,
and the Grounding evaluator does not load the dataset answer key.

## 1. Start with the synthetic dataset

Use the [grounding demo](../../datasets/grounding_demo/) to check the optional
research handoff. Its single synthetic episode combines an image crop and a
projected JSONL value backed by an original CSV, with a frozen research config.

From the repository root:

~~~sh
python -m pip install -e ".[research,grounding]"
ama validate datasets/grounding_demo
~~~

Dataset validation is offline. The CLI checks the dataset schema, unique IDs, split membership, safe artifact paths, reference targets, and the presence of instructions. The deterministic integration test uses the same dataset, a scripted model and an in-process test sandbox:

~~~sh
python -m pip install -e ".[dev,research]"
python -m pytest -q tests/research/test_grounding_onboarding.py
~~~

For a real local smoke test, build the isolated Docker image and use a model alias configured for image input, tool calls and images returned by tools. For supported Docker setup and private-data receipts, follow the [research runtime guide](README.md#build-and-validate-without-patient-data). Use the alias from your local model registry via the MODEL_ALIAS environment variable.

~~~sh
docker build -t ama-scientific-research:swerex-1.4.0 deploy/research
ama run datasets/grounding_demo --episode synthetic-calibration \
  --model "$MODEL_ALIAS" \
  --research-config datasets/grounding_demo/research.json
~~~

Set RUN_DIR to the directory printed by ama run. Start inspection with its episode's claims. Set CLAIM_ID to a final claim ID returned by the first command.

~~~sh
ama evidence claims "$RUN_DIR" --episode synthetic-calibration
ama evidence lookup "$RUN_DIR" --episode synthetic-calibration --claim "$CLAIM_ID" \
  --source-root datasets/grounding_demo/sources
ama eval "$RUN_DIR"
~~~

A successful demo has a completed decision, a sealed research job and a final claim linked to a sealed child claim. In the child's references, the image shows a verified request attachment and its crop region. The structured read resolves to row 2, column 2 of calibration.csv. The demo uses the unscored scorer. Its target shows the expected answer, and ama eval reports completion and format diagnostics.

## 2. Build an AMA dataset directory

Follow the [dataset format](../ama-dataset.md). Start with one representative episode and a dev or smoke split.

| Artifact | Owner and contract |
|---|---|
| dataset.json | Declare schema ama-dataset, a dataset name and split membership. Record the source version, license and split derivation in the data card. |
| episodes.jsonl | One object per line. Every episode ID is unique. Within it, each turn and evidence ID is unique. Turn array order governs release. Each evidence item carries text or a safe dataset-relative file. |
| instructions.txt | State the task, the dataset-specific answer type and any limits. Grounding supplies the final reply envelope. |
| artifacts/ | Store public or synthetic visible material with stable paths. Use UTF-8 text or a supported image format for regular episode evidence. Keep artifacts required by a sealed study immutable or record their hashes. |
| targets.jsonl and eval.json | Keep reference answers and scoring rules here. The evaluator loads them separately. Choose a registered scorer for task metrics or use unscored for an engineering smoke. |
| provenance.jsonl | Optional importer provenance for human or offline processing. The Grounding runtime receives source maps through research input configuration. |
| research.json | Configure the child model, sandbox image, budgets, and input manifest. Place the example or public config alongside the dataset, and resolve paths relative to that file. |

Standard serial `ama run` records and reviews the evidence ledger.
`ama chat --grounding` uses the same ledger for exploration. The parent can see
its released episode evidence. The child receives the released context at
delegation time, successful diagnostic outputs, and the explicitly configured
inputs. A sealed job returns a delivery evidence ID and an individual ID for
each sealed claim. One research delegation is available per episode.

Visible evidence paths reject the standard evaluator and provenance files. Keep answer keys, future observations, evaluation output and patient identifiers out of instructions, observations, tool input and staged research files. A research config's input list is shared by the episodes it runs. A dataset with per-case fixtures should release those through the corresponding episode, or run each case with its own frozen input config. Keep private material and runs outside the repository and use the [private-data isolation receipt procedure](README.md#build-and-validate-without-patient-data).

## 3. Choose the evidence path

| Source | How to expose and audit it |
|---|---|
| Episode text or image | Add it to that turn's evidence and cite its evidence ID. Trusted diagnostic tools can release evidence through ToolResult. The audit binds a release to the actual captured request. |
| Child image read | Read the staged path from /input/bundle.json. Call research_read_image with path and optional bbox. PNG, JPEG, GIF and WebP are supported for single frames up to 5 MiB and 16,777,216 pixels. The bbox is four integers, left, top, right, bottom, in the staged image's pixel grid. Right and bottom are exclusive. Allow a subsequent child model request to receive the image before submitting findings. |
| Child structured field | Stage a JSON or JSONL file and use research_read_fields. Each pointer selects one scalar. Include a positive, one-based row for JSONL. Use /input/context.json to read already released text through a pointer. |
| PDF text or tables | Stage a PDF as an explicitly approved research input. Use research_read_pdf for extractable text with a one-based page. Extracted records and tables need a selector that identifies the original PDF page and verifies the extracted content. See [research source tools](../../src/ama/evidence/research_tools.py) and the [source resolver](../../src/ama/evidence/sources.py). |
| Calculated value | Run sandbox_exec with a program, declared inputs and output JSON pointers. Lookup verifies the code, recorded execution, input and output hashes. For arbitrary programs the exact field-read scope is unknown. Review method validity and any upstream mappings separately. |

The research input manifest stores a staged filename and SHA-256 for each file. For a projected field that should point to an upstream table, attach an input origin map with its own SHA-256. See the [example research config](../../datasets/grounding_demo/research.json) and [CSV map](../../datasets/grounding_demo/calibration.origins.json). The map stays in the controller's audit data. The child receives the approved projected input.

An input map uses schema ama-input-origins-v1 and binds the staged input SHA-256 and format (json or jsonl). Its materials entries specify relative file paths under an authorized source root and original byte hashes. For CSV and XLSX, a tables rule maps a pointer prefix and projected record to an original row and column. For a single JSON input, use the empty string as the record key in rows. For JSONL, use the line number as a string. Source rows and columns are one-based, with CSV header records included and an XLSX sheet name supplied. Specify id_column and the row key to verify record identity. Install the grounding extra for XLSX and PDF readers.

Supply --source-root only during offline lookup. To drill into the origin of a declared input used by a computation, supply the claim, evidence ID, --input, --pointer, and --row for JSONL. Lookup records source status, coordinates and values when matched. The original file must have the registered bytes.

## 4. Record a claim and seal the handoff

Child tools return evidence IDs. The research child can record intermediate claims and submit results by writing a JSON file in /work and calling research_submit. A representative submission is shown below. Replace the example IDs with the actual tool responses.

~~~json
{
  "findings": {"color": "red", "calibration": 7},
  "method": "Inspected the cropped image and read the calibration field.",
  "limitations": ["Synthetic example."],
  "artifacts": [],
  "claims": [
    {"claim": "The square is red.", "evidence_ids": ["IMAGE_EVIDENCE"]},
    {"claim": "The calibration value is 7.", "evidence_ids": ["FIELD_EVIDENCE"]}
  ]
}
~~~

A grounded submission can be sealed after a verified image or structured/PDF read supplies its evidence, or after successful execution under the research contract. A successful research_run returns both the delivery ID and claim_evidence items. The main Agent can cite specific sealed claims. The final reply records the answer and reasoning as individual evidence-linked claims:

~~~json
{
  "answer": {"value": {"color": "red", "calibration": 7}, "evidence_ids": ["COLOR_CLAIM", "CALIBRATION_CLAIM"]},
  "reasoning": [
    {"text": "The cropped image shows a red square.", "evidence_ids": ["COLOR_CLAIM"]},
    {"text": "The mapped calibration field contains 7.", "evidence_ids": ["CALIBRATION_CLAIM"]}
  ]
}
~~~

Use a nonempty reasoning array. A null answer represents abstention. The runtime records an invalid reply in the ledger and retains the original reply for answer extraction. Keep metrics for output format compliance and semantic correctness distinct.

## 5. Read and review a run

| Location | Purpose |
|---|---|
| manifest.json | Run and selected episode identity, model settings, protocol and Grounding schema. For a finished run it records the ledger checksum. |
| decisions.jsonl and messages.json | Normalized task decisions and the conversation used for interpretation. |
| grounding/events.jsonl | Ordered release, request, tool result, claim, delegation and handoff records. Claim event IDs are scoped to the run and episode. |
| grounding/blobs/ | Content-addressed original materials and model requests used for offline replay. Treat the run directory as sensitive when its inputs are sensitive. |
| grounding/review.json | Automatic review after run finalization. Contains received and cited evidence IDs, claim outcomes, final citation scores, aggregates, prompt digests, and `review_status`. A semantic review also contains the Judge inputs and responses. |
| grounding/judge-calls.jsonl | Codex invocation status, request hashes, thread IDs and usage when available. |
| research/JOB/ | Staged input manifest, child trajectory, tool records, and sealed submissions with content hashes. |

Use ama evidence lookup with --claim to follow an answer or intermediate claim. Use --submission with the research: ID to review the sealed child claims, optionally adding --evidence to select one binding.

Start with visibility and source status, then read the binding's chain and handoff. For a child image, image_read.status=verified records that the captured request carried the matching bytes. A crop's source.value.original_region gives its rectangle on the staged original image. For structured evidence, source.upstream reports the match against the authorized source root. Inspect reasons such as unconfirmed, not_mapped, source_root_required, version_mismatch, or incomplete when any expected link is missing. Verify the final statement against those materials as a separate semantic review.

The current writer emits Grounding schema 2. The offline resolver also reads historical schema 1 ledgers. Keep a run's manifest, ledger, and blobs together. The [source map resolver](../../src/ama/evidence/origins.py) and [ledger resolver](../../src/ama/evidence/lookup.py) define the verified statuses.

## 6. Review recorded assertions

Check `review_status` in the automatic report before reading aggregate scores.

| Status | What to check |
| --- | --- |
| `reviewed` | Semantic review ran without invalid Judge replies. Check `claims`, `unavailable_final_replies` and the metric denominators for coverage. |
| `replay_only` | The report has the replayable claims and references. See `review_reason` for a missing SSH configuration or an unfinished run. |
| `judge_unavailable` | Judge preflight failed. See `review_error`, verify the configured SSH account and Codex login, then rerun review on the existing ledger. |
| `incomplete` | One or more Judge requests failed or returned invalid output. Valid judgments remain available. Inspect `judge_requests` and each affected claim's `review`. |

Successful ordinary tools with material but no evidence ID receive an ID for
the recorded result. Existing IDs are kept. The model must receive the result
before its citation can be verified. The ID identifies the tool response and
its contents, while claims are judgments the agent records separately.

Set `RUN_DIR` to the directory printed by `ama run`. A schema 2 ledger can
be replayed or sent to the configured Judge again without rerunning the Agent.
Write retry results to a separate file to preserve the automatic report.

```sh
ama grounding-eval "$RUN_DIR" --out "$RUN_DIR/grounding/replay.json"
ama grounding-eval "$RUN_DIR" --codex-ssh --include-judge-io \
  --out "$RUN_DIR/grounding/review-rerun.json"
```

Use `--episode EPISODE` to limit a review to one example. For a separate
Judge experiment, `--model JUDGE` selects a configured AMA model alias in place
of `--codex-ssh`. With a judge, review uses the task
context for the assertion's own turn, then distinguishes all received materials
from explicit citations and their resolved sources. The judge's evidence
locations are checked against the materials in its view. The output records
the prompt version and digests, the first local failure if any, and the origin
of a final citation error when its evidence chain locates the source. Use
`--include-judge-io` to retain the exact judge text input and response in a
private review directory.

For a disputed result, find the claim in `claims` and inspect its
`request_id`, `received_evidence_ids`, and `evidence_ids`. When the received
evidence step ran a verification, `review.received.found` and
`review.received.verified` contain the two judgments. The first failing local
check sets `role_outcome` to `hallucination`, `uncited_input_reliance`,
`uncited_output`, or `insufficient_citations`. `citation_score` separately
reports how well a final answer or reasoning sentence is supported by the
original sources reachable through its actual citations.

The role mistake rate divides the number of local failures by the number of
recorded assertions that needed evidence and could be judged as either passing
or failing. An absent role has no rate. Global Citation Recall averages across
the final units that could be verified, including those that need no citation.
Complete, partial and absent support to cited source materials score 1, 0.5 and
0. Explicit contradictions remain visible in review output. A compound
statement can score 0.5 when other substantive parts are supported. Delegation
success is measured by the task's existing capability evaluator.

The optional `scripts/run_grounding_codex.py` pilot uses a Codex CLI already
signed into ChatGPT. Its adapter calls the configured CLI with images and
routes tool requests through AMA. It records Codex thread IDs, token usage
and request hashes. Use public or approved data with the chosen provider.

## 7. Dataset PR checklist

1. Target the research/ama-eval branch. Add a data card with the dataset source, license, freeze/version information, split derivation, evidence/target visibility and evaluation unit.
2. Provide a public or synthetic fixture, a reproducible import or preparation command, and a run command with a configured model alias. For a registered importer, update the [importer registry](../../src/ama/importers/__init__.py) and [catalog](../../src/ama/catalog.py). A formatted dataset directory works by path.
3. Run `ama validate`, then choose 2–3 representative episodes. Cover the evidence types used by the dataset. Verify the captured attachment for an image, the exact field for structured data, or the returned value for a computation.
4. Run the selected episodes in the intended environment. Open `grounding/review.json` and trace the final answer and a reasoning sentence back to the producing request and original evidence. Follow the sealed chain when the task delegates. Include a sanitized example or deterministic test in the PR.
5. Define task scorer inputs and metrics separately. Use `ama eval` for the task scorer. Standard serial runs use the shared Grounding evaluator for any dataset. Add a separate process specification for benchmark-specific behaviors, such as the delegated SLAKE evaluation exposed by `ama process-eval`.
