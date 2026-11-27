# MedFrameQA real-data demo · 三例真实数据演示

Three questions from the published MedFrameQA test release, with 2, 3 and 5
frames respectively. All 10 images retain the original embedded JPEG bytes.
The questions, option text and option order are preserved. Answers are available
to evaluation through `targets.jsonl`. The normal runner reads the question and
images, and the `medframeqa_v1` scorer compares option labels.

三题均来自真实 MedFrameQA test 快照，分别包含 2、3、5 帧，共 10 张原始图片。
原题、选项、答案和图像顺序已逐项对照 Parquet 校验。图中的教学字幕、标注与原始
画面保持一致。上游元数据可能与题干描述不同，演示按发布版本保留这些差异。

## Run

From the repository root, install AMA and validate the dataset locally.

```sh
python -m pip install -e .
python - <<'PY'
from pathlib import Path
from ama.data import validate_dataset

errors = validate_dataset(Path("datasets/medframeqa_demo"))
print("\n".join(errors) if errors else "demo dataset valid")
raise SystemExit(bool(errors))
PY
```

Set `AMA_MODEL` to a configured vision-capable alias and provide its credentials.
Run these commands from the repository root.

```sh
ama chat datasets/medframeqa_demo \
  --episode medframeqa-000b7e049f00684b704bf2dc505b9d4a9687df77f33465df7c8bf9486e1e2278 \
  --model "$AMA_MODEL"
ama run datasets/medframeqa_demo --split test --model "$AMA_MODEL"
ama eval /path/to/the/run-directory-printed-above
```

Use `/quit` to exit chat. Other episode IDs are in `dataset.json`. Each
`ama chat` session selects one episode. `ama run` saves all three Decisions,
then `ama eval` reads the references and reports option accuracy, valid-answer
rate and strict output compliance.

## Source and selection

Source repository `SuhaoYu1020/MedFrameQA`, revision
`96083ae9405b2fdb687005c65902f2ee3d7c9f12`, split `test`, candidate pool 2,851.
For each frame count in `[2, 3, 5]`, select the episode with the smallest
SHA-256 of its original question ID. Output the three selected episodes in
that frame-count order. The selection uses source data, independently of model
predictions. The cases also occur in the separately frozen onboarding200 cohort.
The three-case demo is intended for inspection and interactive use.

`import_report.json` records the ordered episode IDs, source shard hashes,
source image slots and every image digest. AMA adds positional option labels
and routes frames through `frame_N` evidence IDs. Episode IDs use the existing
importer's SHA-256 mapping. Source questions and options retain their text and
order, and original image bytes are copied directly. The standard sample/full
preparation commands are documented in the data cards.

[English data card](../../docs/medframeqa.md) · [中文数据卡](../../docs/medframeqa.zh-CN.md)

## Attribution and license

Suhao Yu, Haojin Wang, Juncheng Wu, Cihang Xie and Yuyin Zhou.
*MedFrameQA: A Multi-Image Medical VQA Benchmark for Clinical Reasoning* (2025).
The published dataset card declares CC BY 4.0. Retain author attribution, the
source and license links, and the conversion description above when reusing
this subset. The dataset license statement is the redistribution basis for
this demo. Underlying educational-video copyrights have not been independently
audited for each frame.

[Pinned source and license declaration](https://huggingface.co/datasets/SuhaoYu1020/MedFrameQA/blob/96083ae9405b2fdb687005c65902f2ee3d7c9f12/README.md) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ·
[Paper](https://arxiv.org/abs/2505.16964) ·
[Official repository](https://github.com/haojinw0027/MedFrameQA)
