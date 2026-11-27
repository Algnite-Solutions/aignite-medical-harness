# Delegated scientific research

AMA's diagnostic agent can optionally call `research_run(question)` once per episode.
An independent child writes and executes its own analysis in a restricted SWE-ReX
workspace. Validated, sealed findings return as citable evidence. The parent then
submits the existing output-v3 Decision, or continues/abstains if research fails.
The answer remains dataset-defined. Passing these engineering contracts does not
establish scientific validity, accuracy, adoption, or benefit.

Enable with `ama run DATASET --research-config research.json` or the same option on
`ama chat DATASET --episode ID`. With no option, research configuration, optional
dependencies, child models and Docker are not loaded. V1 supports serial output-v3
run/chat only; recovery, resume, concurrency and `--max-run-seconds` are rejected.
Existing local or remote diagnostic tools still compose with the research tool.
The diagnostic agent has no research shell tool. Recursive delegation is absent.

## Configuration

By default the research child inherits the current parent's model alias and exact
configuration (including endpoint, credential environment-variable name, sampling
options and service tier). Changing `ama chat --model` therefore changes both agents.
AMA freezes that configuration in the run's `research-model.json`; it does not copy
the credential value. Legacy `model`/`model_config_path` fields do not override this
default. To deliberately use a different child, set `inherit_parent_model: false`
and provide both fields. Parent and child keep independent conversation histories
and model instances. The effective child alias/path are recorded in the manifest.

```json
{
  "version": 1,
  "inherit_parent_model": true,
  "image": "ama-scientific-research:swerex-1.4.0",
  "model": "research-model",
  "model_config_path": "models.json",
  "data_class": "private",
  "isolation_receipt": "runs/research-isolation.json",
  "inputs": [
    {"name": "cohort.jsonl", "path": "/approved/projected/cohort.jsonl", "sha256": "REPLACE_WITH_64_HEX_DIGEST"}
  ]
}
```

Configuration paths are relative to the configuration file. The caller explicitly
approves input files and their hashes; the model can choose neither host paths nor
cohort membership. Project out evaluator-only fields before configuring a cohort.
Never configure targets, future observations, previous predictions, or scoring
outputs as inputs. Staging copies and hashes up to 512 MiB of configured input
files in bounded chunks. Large matrices stay in `/input` or `/work`, not the model
conversation. Only released observation/diagnostic material enters `context.json`.
Chat follow-ups retain the current turn; `/next` releases the next observation.

Set `require_sealed_research: true` to make delegation mandatory in `ama run`. A completed
turn whose episode has no sealed research submission is then recorded with
`termination: delegation_missing`, an empty decision and no output validation; the reply
stays in `messages.json` for audit. One sealed job satisfies every later turn of the same
episode. The default is `false`, and chat mode is not affected.

Defaults: 4 GiB memory, 2 CPUs, 40 child model calls (maximum 40), 24 commands, 120 seconds per
command, 900 seconds per run case including a 30-second cleanup reserve, 120 seconds for one
model request of the child (`model_call_seconds`, at most 600). In chat,
the 900-second deadline starts at the research invocation; human idle outside the
active research job is excluded. The child retries transient model request failures
up to twice per request by default (`model_retries`, integer 0–3; 0 disables retries).
Connection failures, transport timeouts, HTTP 408/409/429 and 5xx can be retried;
authentication/configuration errors, known quota/spend-limit errors, certificate
verification failures and malformed/incomplete model responses are not retried.
Backoff starts at 1 second and doubles; a valid numeric or HTTP-date `Retry-After`
is a minimum. Retries stop if the delay cannot fit the active time budget with
at least one second left for a request. Each failed attempt consumes one of the
existing child model calls, and waiting consumes the existing case time budget.
They do not restart research, rerun accepted tools, recreate the workspace, change
the model/service tier, or add another submission attempt. The latest controller
budget feedback is appended for the retry; earlier messages, tool outputs and
call IDs remain unchanged so every attempted request can be reconstructed.

An outer case deadline with a model request still in flight remains terminal:
late responses are discarded and never trigger tools or another request. Sandbox
commands and diagnostic tools are never automatically replayed. A disconnected or
timed-out API request may have run at the provider; missing usage stays unknown,
and a model retry can incur additional provider charges. Every attempt is retained
in `trajectory.json`; `research_model_error` records the retry decision and delay.
These child-specific retries do not enable retries for the diagnostic parent or
ordinary `Agent` callers. See the official [error guidance](https://developers.openai.com/api/docs/guides/error-codes).
With research enabled, diagnostic tool invocations also have an outer deadline:
run mode uses the remaining case budget; chat bounds an active diagnostic
invocation without charging human idle time. An ambiguous diagnostic timeout
stops the current tool batch, all further parent/research/model work, and later
episodes. Its outcome and tool usage remain unknown. The original call ID is
preserved, and late results never enter released context or citable evidence.
Trusted diagnostic code may keep running in a daemon thread and may have
noninterruptible side effects; the controller does not claim to cancel those
side effects, does not retry, and does not reuse the stopped episode.

The child receives its actual budget in the initial message and in a bounded
structured wrapper around every tool result, including failed/unknown tool calls.
Feedback reports model calls and executions used/remaining, active and total time
remaining, the cleanup reserve, and the per-command limit. Model-call counts are
updated once per model attempt (including failures), so multiple tools in one response share that
count; execution counts follow actual execution attempts. Tool errors, nonzero
exit codes and audit accounting remain visible.

Generic instructions tell the child to prepare its submission before the last
model call, reserve a call for `research_submit`, and stop expanding optional
analysis as the budget runs low. This is guidance, not automatic submission or a
forced finding. A completed file without successful submission still yields no
evidence when the budget is exhausted. Deterministic tests cover final-call
submission, failures and batch accounting. Budget feedback does not guarantee
completion or establish scientific validity; frozen experiments remain unchanged.

The child receives `sandbox_exec`, `sandbox_read_file`, `sandbox_write_file`, and
`research_submit`. A persistent official ReX bash session and host-backed files
survive across commands. Each command runs a separate detached bash process:
shell variables, process-local Python/R state and `cd` do **not** persist. Store
state in files and explicitly load it in later scripts. Python/R programs can
process entire datasets and return short summaries.

## Build and validate without patient data

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,research]'
docker build -t ama-scientific-research:swerex-1.4.0 deploy/research
.venv/bin/python -m pytest -q
RUN_RESEARCH_DOCKER=1 .venv/bin/python -m pytest -q tests/research/test_docker.py
```

The image uses a digest-pinned official Python base, pinned Python runtime
requirements, R and base survival support. The installed Python and Debian
package inventories are in `/opt/ama/`. Runtime audit records the exact image ID,
engine identity, dependency versions, resource measurements and controller source
hashes. No task-specific programs or datasets are in the image.

Docker contracts are explicit opt-in. They run real synthetic commands, never a
model/API request. The network test requires reachable positive controls for NAS
`10.214.105.104:445`, DGX `10.214.105.106:8000`, external TCP, another case, and a
controlled local listener reached from a normal bridge container. NAS/DGX probes
are TCP handshakes only. Override hosts with `AMA_RESEARCH_NAS_HOST` and
`AMA_RESEARCH_DGX_HOST` for another deployment. A failed/unavailable positive
control cannot yield a passing private-data receipt.

The resulting `runs/research-isolation.json` binds the engine, image and controller
policy hashes and expires after 24 hours. Private configuration fails closed on
missing/stale/mismatched/incomplete receipts, before a model request. Synthetic
configuration is for explicitly synthetic fixtures only. Re-run contracts after
changing runtime/policy sources or the image; do not hand-edit passing receipts.

When using a local RootlessKit Docker engine whose container IPs are only
reachable within its network namespace, set `AMA_RESEARCH_ROOTLESS_PID` to
that engine's local `dockerd` PID for both validation and inference. The
controller relays SWE-ReX traffic through a case-local loopback socket. The
container remains non-root and uses the same internal network and firewall.

### Look up original material

An onboarded dataset can attach an `origins` path and SHA-256 to a research input.
AMA saves that map with the exact staged input version. The controller retains the
map while the sandbox receives only the approved input files.
`research_read_fields` records each scalar JSON or JSONL field returned to the model.
Look up its evidence ID with the original data root to verify the source file hash
and the original row and column. Calculations that execute arbitrary Python or R
record input files and report the field-read scope as unknown.

With `--grounding`, a vision-capable research model can call
`research_read_image(path, bbox)` on an image listed in `/input/bundle.json`.
Omit `bbox` for the full image or supply `[left, top, right, bottom]` in
the staged image's pixel coordinates for a crop. The tool accepts single-frame
PNG, JPEG, WebP and GIF up to 5 MiB and 16,777,216 pixels. The next child model
request carries the image attachment. Once that request includes the image, a
child can submit findings without executing code and cite the returned evidence
ID. The same evidence lookup follows the handoff to the staged source and maps
a crop back to that file's coordinates.

Review a sealed delivery by the `research:...` evidence ID returned by
`research_run`. Optionally pass `--evidence` to select a citation in that
delivery. The lookup returns its matching sealed claims. An image reference
reports `image_read.status=verified` when the tool succeeded and its image
attachment is verified in the captured child model request for the claim.
The returned IDs locate the tool call, result, and request. Missing or
invalid records leave the read unconfirmed.

```sh
ama evidence lookup RUN --episode EP --submission 'research:JOB:DIGEST' --evidence IMAGE_EVIDENCE
```

For HCC, use `prepare-case --grounding --source-root /mnt/nas/data` or the same
`--source-root` with `scripts.hcc_grounding`. Preparation checks the approved
clinical workbook, baseline alignment and MRI feature tables against the import
lock, then binds their selectors to `target.json` and `cohort.jsonl`. Query a
specific input field from a calculated claim with the normal evidence command.

```sh
ama evidence lookup RUN --episode EP --claim CLAIM --evidence EVIDENCE \
  --source-root /mnt/nas/data --input /input/cohort/target.json --pointer /clinical/Age
```

For JSONL inputs, pass `--row` with the one-based input line number. Original CSV
rows count records including the header. XLSX locations include the worksheet and
one-based row and column. Install `ama[hcc]` to read XLSX source cells. Lookup
reports unavailable source maps and changes to original file versions.

### Claims as evidence

With `--grounding`, every claim an agent records becomes evidence that a later
claim can cite. A claim is its text with the evidence IDs it rests on.
`record_claims` returns the evidence ID of each claim it records. The result of
`research_run` carries a `claim_evidence` list with the evidence ID of each
sealed claim, next to the delivery's own ID, so the main agent can cite one sealed
claim instead of the whole delivery.

The final reply of the main agent is one JSON object. `answer` is
`{"value": <the dataset-defined answer or null>, "evidence_ids": [...]}` and
`reasoning` is an array of `{"text": <one sentence>, "evidence_ids": [...]}`
items, which may also carry fields the dataset instructions define, such as
localization boxes. The answer and every sentence are recorded as claims. From
them AMA writes the decision that the scorers read, with `answer`, `citations` and
`reasoning_summary`. A reply that does not follow this shape is recorded as
invalid and its text is scored as it stands. A reply wrapped in one Markdown code fence is
read the same way, and the episode record notes it (`reply_notes`). A claims array beside
`answer` and `reasoning` is dropped and noted the same way.

A lookup of a claim cited as evidence returns a `chain`: the claim it records and
that claim's own references, followed recursively without a limit on depth. Every
link must be a claim recorded strictly earlier than the claim citing it, so a
chain cannot loop back. A claim cited as evidence is traceable only when every
link of its chain is.

```sh
ama evidence lookup RUN --episode EP --claim CLAIM
```

## Isolation, limits and sealing

Each case has a private Docker `--internal` network and no published ports. On the
tested OrbStack platform, `gateway_mode=isolated` also prevented host control, so
a separate setup-only helper installs IPv4/IPv6 OUTPUT DROP rules in the case
network namespace, permitting only ESTABLISHED/RELATED replies. The helper has
NET_ADMIN only, no input/work/socket/key mounts, and is removed before child work.
The workload remains nonroot, read-only root filesystem, all capabilities dropped,
no-new-privileges, no model credentials, no Docker socket, and no NAS mount.
Host control connects directly to the container IP. SWE-ReX 1.4.0 uses a fresh
`aiohttp` session per request with its default `trust_env=False`; global proxy
variables are not changed. Proxy-environment coverage is part of native tests.

`/input` is read-only; `/work` is a dedicated host bind mount retained after crash
or OOM. A 512 MiB workspace admission/monitoring limit is **not a hard filesystem
quota**. `/tmp` is a 128 MiB noexec tmpfs. Reads open path components by descriptor,
refuse symlinks and nonregular files, cap source files at 5 MiB and returned JSON
at 64 KiB. Commands redirect output to workspace logs before RPC; host audit
copies are independent of bounded model responses. Resource audit captures cgroup
memory peak/events and CPU counters when available, and final Docker OOM state.
Timeouts attempt ReX interruption, independently record process groups, and remove
the whole container rather than assuming SIGINT cleaned up descendants.

Submission requires at least one successful command and a bounded, finite JSON
object with `findings`, `method`, `limitations`, and artifact paths. Writers are
paused before safe file reads. Exact accepted bytes and hashes are copied into
host-only sealed storage. Invalid submission resumes the workspace for repair.
Successful submission removes all writers before evidence release and stops the
child, including later tool calls in the same batch, without a final model request.
Artifact validation limits are 16 files, 5 MiB each, and 32 MiB total. Parent-facing
findings and identities must fit within 64 KiB. Workspace outputs need not all fit
that submission bound. Failed research releases no evidence or default answer.

## Audit and interpretation

`research/JOB/` contains `input/`, retained `work/`, host-only `audit/`,
`events.jsonl`, `trajectory.json`, and successful `sealed/` findings. The parent
transcript remains in ordinary `messages.json`. The run manifest records separate
parent, child, and combined actual model-call token totals and durations; nested
wall times are not summed. Missing provider usage remains explicit. Dollar cost
requires applicable provider prices and is not inferred from token counts alone.
Attempted research, sealed output and final citation are separate events. Citation
does not imply adoption or benefit. Existing v3 invalid-citation diagnostics and
recoverable-answer semantics are unchanged, as is independent evaluation.

Four failure classes are recreated synthetically: oversized output/file reads,
invalid/nonfinite submission and repair, timeout with orphan descendants, and OOM
with retained workspace. No historical research scripts are replayed.

A generic Responses model is selected by `"api":"responses"` in `models.json`.
It accepts the explicitly configured model, `reasoning_effort`, `service_tier`
(including Flex), and `max_output_tokens`. It uses `store=false`, replays full
output items including encrypted reasoning and correct function `call_id`s, and
has no automatic model/tier fallback or transport-internal retry. The research
child owns the bounded retry policy above, so attempts remain individually audited.
See official
[function calling](https://developers.openai.com/api/docs/guides/function-calling)
and [Flex processing](https://developers.openai.com/api/docs/guides/flex-processing).

After synthetic/Docker gates and independent review, the separately authorized
private smoke is exactly one frozen case, with its outcome absent and an approved
projected cohort. Configure only data paths/hashes and generic model aliases; use
ordinary `ama run ... --episode ... --research-config ...`. Retain failures, do not
select/rerun a nicer case, and do not run `ama eval` for this smoke. No author code,
papers, previous results or task-specific executor are part of this capability.

## Chat progress display

`ama chat ... --research-config research.json` shows basic child progress by default.
Use `--research-display verbose` for code/tool-argument previews, public child reply
text, and combined stdout/stderr previews, or `--research-display off` to suppress
child progress. The explicit flag requires `--research-config` and is rejected by
`ama run`. Python callers may pass `research_display="basic"`, `"verbose"`, or
`"off"` to `execute(..., mode="chat", research_config=...)`.

Basic mode shows stages, file paths, model-call/remaining-budget metadata, accepted
command counts (`n/max`), exit codes, confirmed archived log paths, and one terminal status
after cleanup and audit. A requested tool is distinct from an accepted command;
a nonzero exit can be repaired, and timeouts/uncertain outcomes never appear as
successful execution. Chinese phase labels use the `[research]` prefix; exit zero is
labelled 成功结束 and a nonzero exit 失败退出. Terminal deadline, timeout, unknown
outcome, cancellation, archive, cleanup and audit failures are distinguished using
exception types and structured runtime state, never error-message guesses. Skipped tools after submission are not reported as executed.
Only successfully archived logs receive a complete-log path. Terminal success
requires sealed evidence and completed cleanup/audit.
Model recovery also appears in basic mode: the error category/HTTP status,
retry number, wait and remaining calls are visible without printing credentials,
raw provider error bodies, or model reasoning.

Verbose mode prints a sensitivity warning once. Code previews are capped at
16 KiB, public text/output at 4 KiB, paths at 1 KiB, and rendered events at 24 KiB
(UTF-8), with explicit truncation and references to existing audit files. Known
parent/child model keys and the runtime authentication token are masked in memory
before truncation; ANSI/OSC and other terminal control characters are escaped.
Untrusted preview lines are indented so code/output cannot impersonate progress events.
Provider reasoning fields, encrypted reasoning and raw response objects are never
forwarded to the display callback. No new raw display log is created.

These controls apply only to the research progress display. **The parent's full
tool return and final chat response remain visible, including potentially sensitive
findings, in basic, verbose and off modes.** Verbose output can still contain
sensitive clinical data, code and values other than known credentials. Display
failures disable display without changing research results, model inputs, budgets,
or audit content; KeyboardInterrupt continues to cancel rather than being swallowed.
