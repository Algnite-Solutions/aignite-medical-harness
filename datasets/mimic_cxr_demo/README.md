# MIMIC-CXR task demo

Three synthetic studies with four hand-drawn JPEG schematics, fictional reference
findings and complete AMA dataset files. `synthetic-002` contains frontal and lateral
views. Images are visibly marked synthetic; this is a software demo, not a real
MIMIC-CXR downsample or a clinical evaluation set.

From the repository root:

```bash
pip install -e '.[mimic-cxr]'
# Existing DGX model alias; requires campus network/VPN.
export DGX_API_KEY=EMPTY
ama chat datasets/mimic_cxr_demo --episode synthetic-001 --model dgx-qwen36
# Multi-view example: --episode synthetic-002
ama run datasets/mimic_cxr_demo --split test --model dgx-qwen36
ama eval /path/to/the/run-directory-printed-above
```

Use `/quit` to exit chat. Replace `dgx-qwen36` with another configured vision model
if needed. Reference findings are evaluator-only in `targets.jsonl`; the demo uses
the existing `mimic_cxr_automedbench_v1` scorer. Scores here exercise the software
workflow. Construction notes and image hashes are in `import_report.json`.

For the real-data task, source access and import instructions, see the
[MIMIC-CXR data card](../mimic_cxr/DATASET_CARD.md).
