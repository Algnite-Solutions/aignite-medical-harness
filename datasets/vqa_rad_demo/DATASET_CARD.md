# vqa_rad_demo — Dataset Card

## Source and license

Source: https://huggingface.co/datasets/flaviagiammarino/vqa-rad/tree/bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9

License: HF dataset card: CC0-1.0. AutoMedBench scoring code: non-commercial research only; see docs/licenses/AutoMedBench-LICENSE.txt.

## Research use

Three real VQA-RAD examples for running and scoring the AMA image-QA task.

## Construction

The first three records of the frozen seed-42 test200 subset, in source order. Original test row positions are 0, 1 and 3 (zero-based). Each record is one episode and one turn with image and question evidence. Questions, reference answers and PNG image bytes are copied unchanged from the prepared parent package.

## Size

- Episodes: 3
- Turns: 3
- Evidence items: 6

## Scoring and targets

Scorer: `vqa_rad_automedbench_v1`. Target records: 3.

## Artifacts

Three PNG images under artifacts/. Answers and answer-derived question types are in evaluator-only targets.jsonl. import_report.json records source and selection; checksums.json covers every package file except itself. Run commands are in docs/vqa-rad.md.

## Limitations and reporting

Two yes/no questions and one open-ended question. Use this small demo to inspect the data flow and output format. Report model benchmark results on the fixed test200 subset.
