# MedXpertQA-MM real dev demo

Three real questions, four unchanged source images: MM-2000, MM-2001,
MM-2004 (one, one, two images in the original order). Selection is dev
source indices 0, 1, 4, chosen before any model evaluation to cover both
single-image and multi-image inputs. This is neither sample100 nor test200.

Source: TsinghuaC3I/MedXpertQA, Hugging Face revision
`7e7c465a68eb2b866926bfa59c8c9d17a8daba65` (MM/dev.jsonl and images.zip).
The upstream dataset card declares MIT. Redistribution here follows that
published declaration; LICENSE retains the upstream copyright and terms.
Underlying exam/image sources are discussed in the paper; individual image
copyright chains were not independently established. No image was synthesized.
Credit: Yuxin Zuo et al., MedXpertQA (ICML 2025), arXiv:2501.18362v3.

`checksums.json` pins all dataset inputs, targets, provenance and image bytes.
`import_report.json` records source file hashes; provenance records image
order and hashes. Targets and category metadata are evaluator-only.

Install from repository root: `pip install -e '.[medxpertqa-mm]'`.
Offline standard runner/evaluator: `python scripts/medxpertqa_mm_demo.py`.
The predefined fixed-A FakeModel tests plumbing, not medical ability.
See [full source evidence and reproduction instructions](../../docs/medxpertqa-mm.md).
