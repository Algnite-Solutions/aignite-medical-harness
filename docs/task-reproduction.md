# Reproducibility assessment for imported tasks

Every task onboarding PR should discuss reproduction in its **Summary**, with a linked evidence table. A successful import establishes data compatibility; evaluation must additionally establish what the task measures and whether AMA preserves the model's ability to perform it.

Record the original paper or official result with a table/page citation, model and weights, training/fine-tuning, data revision and split, evaluation population and denominator, metric, input information/tools, and inference protocol. Report the corresponding AMA conditions and absolute scores alongside it. If the exact evaluation population or model identity is unknown, state that explicitly.

Use these comparison labels:

- **Matched reproduction:** same model/weights and training, equivalent evaluation samples, inputs, metric and inference conditions. For a positive, higher-is-better reference metric, report `reproduction ratio = AMA score / reference score`, both absolute scores, and the percentage-point difference. A ratio above 100% is possible and is not the fraction of samples reproduced.
- **Approximate comparison:** a similar model, different training, changed sample coverage or protocol. Show scores and differences with their limitations; do not label the quotient a strict reproduction ratio.
- **Not comparable / not established:** incompatible metrics/tasks or missing evidence. Record `N/A` with the reason and the missing experiment. Similar model names alone do not establish comparable ability.

The Summary must answer both questions:

1. **Can an agent perform this diagnostic task?** Identify whether the dataset tests full diagnosis or a component such as image question answering. Discuss the paper and AMA results, valid completion, relevant simple baselines, and the evidence still missing for a diagnostic or multi-step agent claim. If baselines or clinical validation are absent, leave those claims unestablished.
2. **Does AMA introduce a capability gap?** Prefer paired runs with the same model, samples, images, budget and scorer through a reference/native workflow and AMA. Report raw replies, output validity, missing conclusions/truncation, request failures and content scores separately. Diagnose mapping, image transfer, prompt, budget, tool, parsing and scoring differences. A low AMA score alone does not locate the cause.

Choose prompt or tool changes on validation data, freeze the variant, and state whether subsequent test evidence is disjoint by question or by image. Preserve failed attempts and received replies. Do not change the scorer or repair malformed answers to improve benchmark scores. Distinguish a measured workflow gap from a missing domain tool, and distinguish a paired prompt ablation from paper reproduction.

Suggested Summary sentence: “Paper/reference: …; AMA: …; comparability: …; reproduction ratio: …/N/A because … . Task suitability: … . AMA gap: observed/not observed/unresolved, supported by … .”
