# AMA dataset format

Array order defines when evidence is released. An optional `available_at` must be a real timestamp.

| File | Contents | Read by |
|---|---|---|
| dataset.json | schema, name, splits | run, chat and eval |
| episodes.jsonl | one Episode per line | run, chat and eval |
| instructions.txt | global task instructions | run and chat |
| targets.jsonl | per-turn reference answers | eval only |
| eval.json | scorer and optional rules | eval only |
| provenance.jsonl | source locators | neither run nor eval |

`dataset.json`:
```json
{"schema":"ama-dataset","name":"example","splits":{"test":["image-1"]}}
```

One line of `episodes.jsonl`:
```json
{"id":"image-1","turns":[{"id":"t1","evidence":[{"id":"scan","type":"image","file":"artifacts/scan.jpg"}]}]}
```

Evidence needs at least one of `text` or a safe relative `file`. Type, observation and true availability time are optional; omit absent values. JPEG, PNG, GIF and WebP evidence is sent as image content. Other files are read as UTF-8 text; unsupported binary formats must be converted first. Global task requirements belong in instructions.txt, not repeated in each observation.

Episode IDs are unique across a dataset; Turn and Evidence IDs are unique within an Episode. Known timestamps must be monotonic.

Decision:
```json
{"turn_id":"t1","answer":{"caption":"A chest image.","cuis":[]},"citations":["scan"],"reasoning_summary":"The visible anatomy supports this description."}
```

The task defines the answer. Null means abstention and requires no citations. Citations may reference only evidence released so far.

A ROCOv2 target line:
```json
{"id":"image-1","turns":{"t1":{"answer":{"caption":"A chest image.","cuis":[]},"required_evidence":["scan"]}}}
```

Use `{"scorer":"rocov2"}` in `eval.json`. Without an evaluation configuration, the runner reports completion only.

### Reuse the closed-QA choice scorer

Set `eval.json` to `{"scorer":"closed_qa_choice_v1"}`. For each expected turn,
record its allowed labels and reference choice in `targets.jsonl`.

```json
{"id":"question-1","turns":{"t1":{"options":["A","B","C"],"answer":{"choice":"B"}}}}
```

Use the same labels in the prompt. A completed Decision can submit `{"choice":"B"}`
or the string `"B"` as its answer. Matching is exact and case-sensitive. Missing,
failed and invalid answers contribute zero to accuracy on the full expected cohort.
Unknown or duplicate prediction turns are rejected. The CLI reports Decision
format compliance separately in `output_quality`.

Use this scorer for comparable choice tasks. Record any dataset-specific final
metric and its configuration in the dataset's documentation. The existing
PMC-VQA, MedFrameQA and MedXpertQA-MM scorer IDs still support their frozen
`eval.json` files and historical report formats.

Both run and chat use the same Agent. The runner owns the final envelope; dataset instructions describe only the task and answer fields. Run requests a concise 2–4 sentence evidence-based `reasoning_summary`. Chat remains exploratory.

Contract version 2 preserves the raw reply and records `output_validation` alongside the normalized Decision. A complete Decision takes precedence over a matching shorter answer, even when surrounded by prose. Conflicting conclusions and explicitly wrong turn IDs fail extraction. An unambiguous bare answer is recoverable, but absent citations and summary remain marked missing. Only an explicit summary field or a labeled “Reasoning summary” block supplies the summary. No additional model calls are made.

Trusted tools declare released IDs through `ToolResult.evidence_ids`; successful releases are recorded in `diagnostics.jsonl` and remain available throughout the episode. IDs mentioned only in result text or an imaging catalog are not registered. Unknown citations are retained and reported invalid without erasing a recoverable conclusion. Parsed decisions and validation are stored in `decisions.jsonl`, without duplicate diagnostic records.

New runs use log schema v3: `messages.json` maps episode IDs to ordered protocol messages, including the system prompt. `decisions.jsonl` stores parsed results and a zero-based, end-exclusive `message_range` into the episode's messages; raw replies are not duplicated. `diagnostics.jsonl` contains tool definitions, evidence releases, errors and model-call statistics with `message_index` (the intended response position; failed calls may not produce a message). Snapshots are atomically replaced after each exchange, including caught errors and interrupts; a hard kill can lose the current exchange. Historical logs remain readable and unchanged. The base run log uses selected episodes and expected turns for evaluation checks. Grounding adds a ledger fingerprint and content hashes for evidence and requests.

`ama eval` reports task scores and `aggregate.output_quality`: recoverable-answer rate, strict output compliance, valid nonempty citations, and summary presence. Rates use all expected turns as the denominator. Strict compliance measures the four-field JSON envelope and types; citation validity is checked separately. These metrics do not establish clinical grounding or summary quality. Versionless historical runs remain readable, with new quality metrics set to null.

`--tools file.py` loads trusted tools. Instructions default to instructions.txt and can be replaced with `--instruction-file`; manifests record model configuration, expected turns and protocol versions; the actual system prompt is retained in each episode’s messages. Only eval opens reference answers and rules. Failed and missing turns remain in evaluation denominators.

Use `ama validate DATASET` for offline validation. The [Grounding onboarding guide](research/grounding.md) covers claim-level records and a runnable synthetic fixture. See the [code walkthrough](minimal-agent.zh-CN.md) for more examples.
