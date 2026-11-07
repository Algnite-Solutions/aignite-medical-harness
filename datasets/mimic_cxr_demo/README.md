# MIMIC-CXR three-study demo

Three real studies (seven JPEG images) from the prepared MIMIC-CXR-JPG 2.1.0
AutoMedBench pilot10 package on the lab NAS. Each study supplies all its views
(2, 3 and 2 images respectively) and evaluator-only reference findings.

Selection: the first three entries of the frozen source test split, in source
order. Image bytes, reference findings, task instructions and scorer configuration
are unchanged. Only episode/evidence IDs and image filenames use demo aliases.
Source hashes and selection details are recorded in `import_report.json`.

From the repository root:

```bash
pip install -e '.[mimic-cxr]'
# Existing DGX alias; requires campus network/VPN.
export DGX_API_KEY=EMPTY
ama chat datasets/mimic_cxr_demo --episode demo-cxr-001 --model dgx-qwen36
ama run datasets/mimic_cxr_demo --split test --model dgx-qwen36
ama eval /path/to/the/run-directory-printed-above
```

Use `/quit` to exit chat. Reference findings remain in evaluator-only
`targets.jsonl`. Evaluation uses `mimic_cxr_automedbench_v1`. This is a small
workflow example; full-cohort performance is reported separately.

These credentialed samples are shared in the private project repository for
authorized users; retain the [PhysioNet source access terms](https://physionet.org/content/mimic-cxr-jpg/2.1.0/).
See the [MIMIC-CXR data card](../mimic_cxr/DATASET_CARD.md) for the complete task.
