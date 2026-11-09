# SLAKE reproduction and AMA capability assessment

## Paper reference

The [SLAKE paper, Tables 4–5](https://www4.comp.polyu.edu.hk/~csxmwu/papers/ISBI-2021-SLAKE.pdf#page=4) reports English VGG+SAN accuracy of 72.73% on vision-only questions and 70.27% on knowledge-based questions without KG. Their simple unweighted mean is 71.50%; the authors do not report it as a combined overall accuracy. These task-trained classifiers use the paper's full evaluation population and classification protocol. The AMA experiment uses a fixed 100-question sample, generative models and lexical `slake_v1` scoring. **Strict paper-to-AMA reproduction ratio: N/A.** Dividing an AMA score by 71.50% would not be a valid reproduction ratio.

## One optimized AMA experiment

The exact test IDs and public input hashes are committed in [optimized100.lock.json](optimized100.lock.json). The frozen string-answer prompt was selected using validation questions before the three-model test. All models received the same 100 questions and original images, one AMA call per question, no tools, temperature 0 and max_tokens 8192. The scorer uses only the final answer; reasoning text and histories cannot repair a wrong or missing answer.

| Model | Exact match | Valid answers | OPEN token F1 |
|---|---:|---:|---:|
| DGX Qwen3.6-35B-A3B | 69/100 | 100/100 | 0.6341 |
| DeepSeek V4 Flash (`deepseek-flash`) | 56/100 | 100/100 | 0.5460 |
| GLM-5.3-Flash (`glm-5.3-flash`) | 59/100 | 99/100 | 0.5397 |

The GLM endpoint returned HTTP 500 for one item; it remains a zero in the denominator. [baseline.json](baseline.json) stores the full aggregate values, model configurations and experiment cohort/prompt hashes. Raw replies and reference answers remain outside Git. Qwen's service weight identity was not verified; provider-side reasoning defaults differ. The saved runs predate main `2d6245d` and were not regenerated on that revision.

## Interpretation

SLAKE exercises anatomy, modality, finding and knowledge questions grounded in an image; 11 of the 100 questions are knowledge-based, but no external knowledge graph was supplied. The observed valid answers and content scores support onboarding it as a medical VQA component. They do not establish full diagnostic-agent competence or clinical safety. The current three-model comparison measures performance inside the optimized AMA workflow; it cannot isolate an AMA-versus-direct-model capability gap. A matched direct-model run and paper-matched weights/population would be needed for those separate claims.
