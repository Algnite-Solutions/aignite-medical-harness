# Synthetic MIMIC-CDM demo

These four invented examples exercise the CDM importer, paired task builder,
interactive tools and post-hoc scoring. They contain no patient data and are
unsuitable for measuring clinical performance.

From the repository root with the development dependencies installed, run the
complete offline check with scripted agent and judge responses.

```bash
python -m pytest -q tests/evaluation/answer/test_paired_mimic_cdm.py
```

To inspect the paired datasets or try a registered model, generate them in a
fresh output directory. The generator uses the same builder as the private
benchmark. It requires no network or credentials.

```bash
python datasets/mimic_cdm_demo/generate.py --out local_data/cdm-demo
ama run local_data/cdm-demo/classification --model dgx-qwen36 --timeout 600 \
  --tools src/ama/importers/mimic_cdm_tools.py --runs-root runs/classification
ama run local_data/cdm-demo/open_qa --model dgx-qwen36 --timeout 600 \
  --tools src/ama/importers/mimic_cdm_tools.py --runs-root runs/open_qa
```

The two `ama run` commands use the configured model service. Use the run paths
they print for `CLASSIFICATION_RUN` and `OPEN_QA_RUN` below. Classification
scoring is offline. The two OpenQA assessments use the configured judge.

```bash
ama eval "$CLASSIFICATION_RUN" --dimension answer
ama eval "$OPEN_QA_RUN" --dimension answer --timeout 600
ama eval "$OPEN_QA_RUN" --dimension answer --timeout 600 \
  --eval-config local_data/cdm-demo/open_qa/eval.medval_risk.json
```

See [post-hoc evaluation](../../docs/ama-evaluation.md) for the target format,
prompt choices, output files and credentialed benchmark commands.
