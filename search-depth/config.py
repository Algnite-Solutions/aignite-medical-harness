"""search-depth/ 下所有脚本共享的默认配置。

改这里就能统一改动所有脚本的默认模型 / 温度 / 工具 / 数据集 / 采样档位 / 提示词，
不必再逐个脚本找 DEFAULT_* 或 SYSTEM 常量。

温度说明
--------
温度**不在本文件里作为主来源**：它由 ama.json 里模型别名的定义决定
（例如 qwen35-t10 → temperature 1.0，qwen35 → 0.7）。
`TEMPERATURE = None` 表示沿用别名自带温度；要覆盖就写具体数值，
脚本会在 Model.from_config(...) 之后调用 apply_temperature(...) 套用。
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"

# ---------------------------------------------------------------- 全局默认
MODEL = "qwen35-t10"                          # ama.json 里的别名
TEMPERATURE: float | None = None              # None = 沿用别名自带温度
DATASET = "/root/ama_data/medthinkvqa_test"   # MedThinkVQA test（720 例）
# 路径可被环境变量覆盖，便于把 ama.json 放到本地盘（REPO 在 NFS 上时，
# Model.from_config 每次调用都重读该文件，高并发下会打满 NFS）。
CONFIG_PATH = os.environ.get("AMA_CONFIG_PATH", str(REPO / "ama.json"))  # 模型别名定义文件

# 句向量服务（语义相似度 / 一致性置信度都走这里）
EMBED_URL = "http://localhost:8100/v1/embeddings"
EMBED_MODEL = "all-MiniLM-L6-v2"

# 常用工具文件的绝对路径（"" = 不挂工具）
TOOLS_NONE = ""
TOOLS_MEDICAL = str(REPO / "src/ama/medical_tools.py")
TOOLS_IMAGE_ONLY = str(REPO / "src/ama/image_analysis_tools.py")

# 仅作文档参考：ama.json 里常用别名的温度
MODEL_TEMPERATURES = {
    "qwen3vl-local": 0.0, "qwen35": 0.7, "qwen35-t10": 1.0, "qwen35-t13": 1.3,
}

# analyze_images 的视觉专家模型（图像经工具描述时使用）。
# 用本地 Qwen3.5-9B（localhost:8000，vision:true），免费且不依赖外部余额——
# 之前错指到远端 deepseek-flash，余额耗尽后 HTTP 402 导致读图全废。
# VISION_CONFIG 用绝对路径，避免 cwd 不在仓库根时找不到 ama.json。
VISION_MODEL = "qwen35-t10"
VISION_CONFIG = str(REPO / "ama.json")

# ---------------------------------------------------------------- 提示词
# 普通 agent（plain_diagnosis.py）的 system prompt：
# 隐藏选项 + 直接输出病情；图像不可见，必须调 analyze_images 才能读图，其余工具按需调用。
SYSTEM_DIAGNOSIS = (
    "This is an open-ended diagnostic reasoning task. Read the clinical history and examine the "
    "provided images. You are NOT given answer options: determine the single most likely diagnosis "
    "yourself.\n"
    "The images are NOT directly visible to you. You must call `analyze_images` to read them — once "
    "per image, passing exactly one image evidence ID per call. Diagnosing without calling it means "
    "working blind, so inspect images you intend to rely on.\n"
    "You may also call the other tools when they genuinely narrow the differential: `pubmed_search` "
    "and `guideline_search` for typical imaging features and disease associations, `paper_fulltext` "
    "to verify a specific article, `clinical_trial_search` only when trial availability matters. "
    "Use them sparingly and only when they change your reasoning.\n"
    "When you are ready, write the final diagnosis on its own line in exactly this form:\n"
    "Final diagnosis: <short disease or syndrome name>\n"
    "Write it as plain text with nothing after it. Do NOT use LaTeX or \\boxed{}, do not output "
    "JSON, and never wrap the answer in tool-call XML such as <tool_call> or <function=...>."
)

# consistency_select.py 与 plain_diagnosis 对齐：同一份 SYSTEM_DIAGNOSIS，
# 隐藏 options、输出病名（不再用数据集的五选一 instructions.txt）。

# ---------------------------------------------------------------- 逐脚本默认
SCRIPTS: dict[str, dict] = {
    # 普通 agent：单条轨迹，隐藏选项直接输出病情；图像走工具
    "plain_diagnosis": {
        "system": "SYSTEM_DIAGNOSIS",
        "tools": TOOLS_MEDICAL,     # 检索工具 + analyze_images
        "images": "tool_only",      # 图像不进 prompt，必须调 analyze_images（"direct" = 内联）
        "max_calls": 50,            # 逐图 analyze_images + 多轮检索，需留足调用预算
        "limit": 20,                # 默认取数据集前 N 个 case
        "workers": 8,               # 并发 case 数（I/O 密集：远端视觉+NCBI，可远超核数）
    },
    # 一致性选择搜索：每步 N 次采样，选 |Δ置信度| 最大的候选（题面/契约与 plain_diagnosis 对齐）
    "consistency_select": {
        "system": "SYSTEM_DIAGNOSIS",
        "tools": TOOLS_MEDICAL,     # 检索工具 + analyze_images
        "n": 8,                     # 每步采样数
        "min_votes": 2,             # ≥ 该数作答且严格过半一致 → 多数票终止（4 = 与 oracle 同口径）
        "max_steps": 25,            # 搜索步数上限
        "limit": 20,                # 默认取数据集前 N 个 case
        "workers": 2,               # 并发 case 数（每 case 内部已开 N 个线程）
    },
    # 多数投票搜索（2026-10-19 起：去掉 oracle 信号，改无监督）
    # 原 oracle 引导版（直接回答与标准答案的嵌入相似度为选择信号，含泄漏）见 oracle_select_v1.py。
    "oracle_select": {
        "system": "SYSTEM_DIAGNOSIS",
        "tools": TOOLS_MEDICAL,
        "n": 8,                     # 每步动作候选采样数
        "m": 8,                     # 直接回答评估采样数（pool / rollout 各 M 次）
        "min_votes": 4,             # 作答候选达到该数且严格过半一致 → 多数票终止
        "max_steps": 25,
        "limit": 20,
        "workers": 4,               # 主模型在 8000/8001 两副本轮转，可提高并发 case 数
    },
}


def default(script: str, key: str, fallback=None):
    """取某个脚本的默认值，例如 default("plain_diagnosis", "tools")。"""
    value = SCRIPTS.get(script, {}).get(key, fallback)
    # 提示词以字符串名登记，取值时解引用到 config 里的实际文本。
    if isinstance(value, str) and key in {"system", "system_tail"} and value in globals():
        return globals()[value]
    return value


def apply_temperature(model, temperature: float | None = TEMPERATURE):
    """把 TEMPERATURE 覆盖到已加载的 Model 上；None 表示保留别名自带温度。"""
    if temperature is not None:
        model.config["temperature"] = float(temperature)
    return model