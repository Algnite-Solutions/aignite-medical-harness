# Small, explicit retrieval-mode comparisons

Use `python -m ama.retrieval_experiment` to compare off, tool and prefetch on the
same explicitly selected cases. It invokes the native runner and real Model client;
no FakeModel is used for an executed comparison. Unit tests use synthetic models
only to check budget, destination and bookkeeping contracts.

Inputs are a frozen AMA dataset, its configured model alias, a private cohort,
fixed retrieval arguments and an exact expected HTTPS model base URL. The cohort
must contain 1–3 unique single-view episodes selected before inspecting answers:

```text
{"cases":[{"episode_id":"ACTUAL_EPISODE_ID","image_id":"ACTUAL_IMAGE_ID",
           "image_sha256":"ACTUAL_64_CHARACTER_SHA256"}]}
```

Use the trusted cohort from a prior experiment if comparing the same cases. The
runner refuses changed image IDs/bytes, mismatched destinations or a changed
existing experiment plan. Do not put API keys in arguments, cohort or config files;
use the existing environment/key-file mechanisms.

```bash
python -m ama.retrieval_experiment /path/to/frozen/dataset \
  --cohort local_data/medheb/cohort.json --model MODEL \
  --expected-base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --retrieval-config local_data/medheb/retrieval.json \
  --output local_data/medheb/experiments/comparison \
  --max-requests 18 --max-calls 2 --decision-retries 1
```

Without `--execute`, this only writes a private plan; it does not call a provider
or load API keys. Review that plan and the data-sharing scope before adding
`--execute`: execution sends the selected observation images, task instructions,
and (when retrieved) reference annotations to that exact model endpoint. Targets
are read only by native evaluation after all inference has finished.

The three conditions share the same cohort, model parameters, output token cap,
model call cap and retry policy. Default limits allow at most 9 tasks and 18 model
requests. Requests are reserved in the persisted counter before sending, including
attempts that fail. Resuming skips finished tasks without erasing raw records.
Source hashes and cohort hash are saved in plan.json. A changed source/plan needs
a new output directory; do not reuse a comparison to hide prior failures.

Outputs remain in ignored `local_data`: native manifests, messages, diagnostics,
decisions and scoring files, plus aggregate status/summary. They can contain
restricted clinical text and identifiers; the committed source contains neither.

The summary separates:

- Whether a search succeeded, and whether its result preceded an actually
  successful model request. This verifies transport into context, not correct use.
- First-pass strict compliance versus final compliance after explicit correction.
  Corrections share max-calls with initial inference and tool round trips. With
  max-calls=2 a tool round trip can consume the entire budget, leaving no correction.
- Valid parsed Decisions versus task score. Failed output is not silently repaired.
- End-to-end task time versus server retrieval time. Conditions run in fixed order;
  warm caches and a small sample prevent a causal performance ranking.

For the findings-only MIMIC dataset, scoring is the existing pinned lightweight
`mimic_cxr_automedbench_v1` backend (rule observation F1 and ROUGE-L), not an official
clinical leaderboard. One generation of three cases establishes neither clinical
benefit nor statistical significance. Use it as an integration/failure-analysis
probe before requesting authorization and budget for a larger evaluation.
