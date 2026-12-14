# Synthetic MIMIC-CDM demo

These four invented examples exercise the interactive CDM tools, paired
answer tasks and post-hoc scoring. They contain no patient data and are
unsuitable for measuring clinical performance.

Case 1 has a hidden primary reference with a complication and a separate
secondary condition. Classification keeps its four-label vocabulary. OpenQA
grades only the primary reference and reports coarse label agreement separately.
The offline tests check that the discharge entry stays out of agent requests.

From the repository root with the development dependencies installed, run the
complete offline check with scripted agent and judge responses.

```bash
python -m pytest -q tests/evaluation/answer/test_paired_mimic_cdm.py
```

Both datasets are ready to use. Each directory contains the synthetic histories,
tool results, task instructions and its own answer key. Run a new session for
each mode. The following commands use the internal Qwen3.6 service.

```bash
ama run datasets/mimic_cdm_demo/classification --model dgx-qwen36 --timeout 600 \
  --tools src/ama/importers/mimic_cdm_tools.py --runs-root runs/classification
ama run datasets/mimic_cdm_demo/open_qa --model dgx-qwen36 --timeout 600 \
  --tools src/ama/importers/mimic_cdm_tools.py --runs-root runs/open_qa
```

The two `ama run` commands use the configured model service. Use the run paths
they print for `CLASSIFICATION_RUN` and `OPEN_QA_RUN` below. Classification
scoring is offline. OpenQA uses the internal Qwen3.6 service for semantic grading
and MedVAL-4B for the four-level risk assessment. Both read the same saved answers.

```bash
ama eval "$CLASSIFICATION_RUN" --dimension answer
ama eval "$OPEN_QA_RUN" --dimension answer --timeout 600
ama eval "$OPEN_QA_RUN" --dimension answer --timeout 600 \
  --eval-config datasets/mimic_cdm_demo/open_qa/eval.medval_risk.json
```

To try DashScope with the synthetic OpenQA cases, set `DASHSCOPE_API_KEY`
in your local `.env` and select the DashScope agent in `ama.json`.

```bash
ama run datasets/mimic_cdm_demo/open_qa \
  --model qwen3.8-flash --tools src/ama/importers/mimic_cdm_tools.py --runs-root runs/demo
```

See [post-hoc evaluation](../../docs/ama-evaluation.md) for the target format,
prompt choices, output files and credentialed benchmark commands.
