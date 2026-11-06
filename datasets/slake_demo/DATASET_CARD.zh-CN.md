# SLAKE 交互抽测小样本

从 SLAKE **train** split 选取 4 道英文题、4 张不同影像，组成可直接运行的 AMA 数据目录。用途是检查图像输入与 `ama chat` 交互，不属于固定的 100 道 test 题组，也不产生基准成绩。

```bash
python -m pip install -e ".[slake]"
# 先配置支持视觉的模型别名和对应 API 密钥。
ama chat datasets/slake_demo --episode slake-train-000029 --model dgx-qwen36
```

`ama.json` 中的 `dgx-qwen36` 需要能访问 DGX 内网服务，并设置 `DGX_API_KEY`；也可换成已验证支持图像的模型别名。其余题目 ID 见 `dataset.json`；每次 `ama chat` 指定一道题。参考答案保存在 `targets.jsonl`，运行聊天时不会读取。

来源：[BoKelvin/SLAKE](https://huggingface.co/datasets/BoKelvin/SLAKE)，固定 revision `a9083ce6c34ac3ffb17671a605962924d8a8f9e9`，许可 CC BY 4.0；使用时请引用 [SLAKE 作者](https://www.med-vqa.com/slake/)。题目、答案和 JPEG 图像字节未改动；`import_report.json` 记录原始索引、题号、图片路径及 SHA-256。样本覆盖 CT、MRI、X-Ray、OPEN/CLOSED 和 `vqa`/`kvqa`；评分器为 `slake_v1`。
