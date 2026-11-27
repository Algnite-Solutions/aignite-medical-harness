# SLAKE delegated VQA in AMA

Source: [BoKelvin/SLAKE](https://huggingface.co/datasets/BoKelvin/SLAKE), pinned revision `a9083ce6c34ac3ffb17671a605962924d8a8f9e9` (CC BY 4.0), the same source and lock as the plain SLAKE import. Cite the [SLAKE authors](https://www.med-vqa.com/slake/). This is the first version of the main-agent and Research Sub-agent evaluation. It is a new benchmark and does not compare with `slake_v1`.

## Task

The main agent must call `research_run` once before its final answer and base the answer on the sealed findings. It sees the whole image and cannot crop it. A closer look is delegated: the sub-agent opens the staged image or a region with `research_read_image`.
The final reply is one JSON object. `answer` is `{"value": <a short phrase>, "evidence_ids": [...]}` and `reasoning` is an array of sentences, each with the evidence it rests on. Every recorded claim is evidence that a later claim can cite: the delivery lists the evidence ID of each sealed claim, and `record_claims` returns the ID of each claim it records. For a question that asks where a local organ or finding is, the main agent adds boxes in original image pixels to the reasoning sentence that locates it.

The instruction text is frozen together with the cohort.

Knowledge questions carry `excluded: knowledge_question` in their target and are never scored.

## Dataset

Model-visible files mirror the plain import: 7,033 English single-turn episodes and 642 images, with the new `instructions.txt`. Evaluator-only files add:

- `counting`: the integer reference, for the 328 questions whose reference answer is an integer.
- `localization`: the source detection boxes a where-question's answer must overlap, with a review status.
- `eval.json`: scorer `slake_delegated_v1` with the normalization version, IoU threshold, answer aliases and anatomy terms.

The dataset is not in Git. Build it with `python -m ama.cli import slake-delegated --source RAW --out local_data/slake-delegated`. The same source gives byte-identical output.

## Cohort

One frozen [cohort](test.lock.json) of 100 questions selects what is run. It draws CT and MRI vision questions of the test split. X-Ray questions stay out: their images carry no pixel-level label map, so a localization reference cannot be confirmed. Selection is stratified by source content type with a floor of 12 integer-counting and 12 where-type questions, takes questions with a localization reference first and confirmed references before pending ones, allows at most three questions per image and uses a fixed seed. Questions whose answers were examined while the protocol was developed stay out.

| Questions | Images | OPEN / CLOSED | CT / MRI | Counting | Where-type |
|---:|---:|---|---|---:|---:|
| 100 | 54 | 70 / 30 | 67 / 33 | 16 | 18 |

## Scoring

`slake_delegated_v1` is deterministic. A scored answer needs both a rule-correct answer and a sealed research job.

| Answer tier | Condition | Counted correct |
|---|---|---|
| `exact` | Equal after NFKC, case folding and punctuation removal | Yes |
| `normalized` | Equal after singular forms, number words and frozen label aliases | Yes |
| `reference_covered` | Every reference word appears, with no added negation or other organ | Yes |
| `residual` | Anything else in an OPEN question | Left to the answer judge |
| `mismatch` | A CLOSED, yes/no or single-number question that differs | No |

- Localization: the IoU between the submitted boxes and the reference boxes. Extra boxes dilute it; a missing or malformed line scores zero.
- Counting: a numeral or one number word is parsed; a failed parse scores zero. Accuracy, parse rate and MAE are reported.
- Delegation: read from the main agent's conversation. No `research_run` call or no sealed result is `delegation_missing`, and the answer is not scored.

## Grounding

The evaluator follows the evidence of the answer and of every reasoning sentence. A sentence is traceable when each evidence ID it cites leads to material a model received, following a cited claim to that claim's own evidence. Once judged, it is grounded when the material it cites directly supports it and each claim it cites is itself grounded and carried faithfully. Citing the whole delivery is satisfied by any sealed claim that is.

| Part | Traceable | Grounded, once judged |
|---|---|---|
| the answer | every binding of the answer claim holds, through the chain | supported, and every cited claim is grounded and carried faithfully |
| a reasoning sentence | the same | the same |
| a box | carried by a traceable sentence | its sentence is grounded and the chain reaches image evidence |

Without a judge, the report gives traceable counts and correctness by traceability for the answers the rules decide. With a judge, it gives correctness by grounding. A pair with an unknown side is `undecided`. A reply that does not follow the JSON shape is recorded as invalid, and its text is still scored.

## Localization references

A reference uses SLAKE's own detection boxes. A named organ or finding maps to its label; wording such as `kidney` maps to both sides. A generic `abnormality` maps to the abnormality labels of that image. The reference is `auto` when one label remains and `pending` when several remain or a label-map mask contradicts the box.

`mask.png` is a label map for CT and MRI images. An X-Ray `mask.png` is the radiograph with its detection boxes drawn on it, so X-Ray images carry boxes and no mask to confirm them; those references record `mask_check: unavailable`.

A pending reference is scored only after review. Review sheets and the decision list are written next to the dataset, and `apply_localization_review` stores the decisions. Every reference in the cohort has status `auto`, so none waits for a review.

## Status

Built on Windows and on Linux (DGX Spark) on 2026-11-25 with byte-identical output; the importer lifecycle test passed on Linux. Details are in [validation.json](validation.json).
