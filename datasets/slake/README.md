# SLAKE English VQA in AMA

Source: [BoKelvin/SLAKE](https://huggingface.co/datasets/BoKelvin/SLAKE), pinned revision `a9083ce6c34ac3ffb17671a605962924d8a8f9e9` (CC BY 4.0). Cite the [SLAKE authors](https://www.med-vqa.com/slake/). Source annotation Git blobs and the image archive SHA-256 were checked against the pinned source lock.

## Dataset and scoring

The importer preserves the English train/validation/test splits: 4,919 / 1,053 / 1,061 questions. The full dataset has 7,033 single-turn episodes and 642 distinct images. Each episode contains its original question and image. Reference answers and source metadata remain evaluator-only; run-stage access is checked without targets. One train answer is missing (`slake-train-001622`) and is explicitly rejected by the scorer if evaluated.

New imports use `open_qa`. CLOSED questions with a Yes/No reference use `classification`. All other questions use `keyword_match` and optionally `llm_judge` with `--judge-model MODEL`. Missing and failed answers stay in their group denominator. The historical `slake_v1` results below use different metrics.

The complete read-only dataset is at `/mnt/nas/data/processed/SLAKE/slake-task`; raw data, evaluation references and detailed run records remain under `/mnt/nas/data/incoming/Automedbench/SLAKE/`. Git contains only the four licensed train examples in [`slake_demo`](../slake_demo/DATASET_CARD.md), not the full dataset, credentials or per-question run records. NAS and experiment dataset files were compared byte-for-byte by an aggregate digest of all 649 task files; the NAS copy also contains two data cards.

## Optimized AMA comparison

[optimized100.lock.json](optimized100.lock.json) freezes the exact 100 English test question IDs, source file hashes, 67 image hashes and SLAKE string-answer prompt hash. The cohort has 63 OPEN and 37 CLOSED questions, 89 `vqa` and 11 `kvqa` questions, and 38 CT / 38 X-Ray / 24 MRI question instances. The prompt was selected on validation data before the fixed test comparison. The experiment used one AMA call per question, no tools, temperature 0, an 8,192-token cap and the same images, questions and `slake_v1` scorer for all three models.

| Model | Exact match | Valid answers | OPEN token F1 |
|---|---:|---:|---:|
| DGX Qwen3.6-35B-A3B | 69/100 | 100/100 | 0.6341 |
| DeepSeek V4 Flash (`deepseek-flash`) | 56/100 | 100/100 | 0.5460 |
| GLM-5.3-Flash (`glm-5.3-flash`) | 59/100 | 99/100 | 0.5397 |

One GLM request returned HTTP 500; that question stays in the 100-question denominator. [baseline.json](baseline.json) records full aggregate scores, cohort/prompt identities and model configurations. [models.json](models.json) contains the three matching provider configurations with environment-variable names only, no keys. The Qwen deployment weight hash was not verified; provider-side reasoning behavior is not fully matched. Scores were generated before the main `2d6245d` output-contract update; the experiment prompt and scorer identities remain frozen, but inference was not repeated on that code revision.

The [reproduction assessment](reproduction.md) gives the paper reference and limitations. The paper's model, training, full evaluation population and accuracy protocol differ, so a strict paper-to-AMA reproduction ratio is N/A. This is medical image question answering, not a full diagnostic-agent evaluation.

## Reproduce from the frozen cohort

```bash
python3 -m pip install -e '.[dev,slake]'
export DATASET=/mnt/nas/data/processed/SLAKE/slake-task
export RUN_ROOT=/mnt/nas/data/incoming/Automedbench/SLAKE/runs/optimized100-new
# Supply API keys through the configured environment variables.
bash scripts/run_slake.sh verify
bash scripts/run_slake.sh smoke --root "$RUN_ROOT" --alias qwen3.6-dgx
bash scripts/run_slake.sh run --root "$RUN_ROOT" --alias qwen3.6-dgx
```

Use `--alias deepseek-flash` or `--alias glm-5.3-flash` for the other models. `prepare --evaluation-lock PATH` verifies the committed cohort and writes a separate evaluator-only target identity. `compare --evaluation-lock PATH --root "$RUN_ROOT" --alias ... --out PATH` scores saved native runs without regenerating answers. The script accepts up to three attempts for transport/HTTP 408/429/5xx failures and freezes every received answer. Provider credentials and model access are required for new requests. Detailed source and publication checks are in [validation.json](validation.json).
