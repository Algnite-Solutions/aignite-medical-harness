# SLAKE chat demo

Four English questions and four distinct images from the SLAKE **train** split. This small, runnable AMA dataset is for checking image delivery and interactive `ama chat`; it is not part of the fixed 100-question test cohort or a benchmark score.

```bash
python -m pip install -e ".[slake]"
# Configure a vision-capable model alias and its API key first.
ama chat datasets/slake_demo --episode slake-train-000029 --model dgx-qwen36
```

The `dgx-qwen36` alias in `ama.json` requires access to the DGX network service and `DGX_API_KEY`. Substitute another verified vision-capable alias if needed. Other episode IDs are in `dataset.json`; `ama chat` accepts one `--episode` at a time. Reference answers in `targets.jsonl` are read only by evaluation, not by chat.

Source: [BoKelvin/SLAKE](https://huggingface.co/datasets/BoKelvin/SLAKE), revision `a9083ce6c34ac3ffb17671a605962924d8a8f9e9`, CC BY 4.0. Cite the [SLAKE authors](https://www.med-vqa.com/slake/). The original questions, answers, and JPEG bytes are unchanged. `import_report.json` records each source index, question ID, image path, and image SHA-256. The four cases cover CT, MRI and X-Ray, OPEN and CLOSED answers, and `vqa` and `kvqa` questions. The scorer is `slake_v1`.
