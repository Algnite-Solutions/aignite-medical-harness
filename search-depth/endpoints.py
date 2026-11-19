"""多端点轮转：把主模型 / 视觉模型的调用分摊到多个 ama.json 别名（如 8000/8001 两个副本）。

轮转只改变「哪张卡接这次请求」，不改变采样分布，因此结果与单端点可比。
三个脚本（plain_diagnosis / consistency_select / oracle_select）共用这里。
"""
from __future__ import annotations

import itertools
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

_aliases: list[str] = []
_rr = itertools.count()


def set_aliases(aliases: list[str]) -> None:
    """登记参与轮转的别名列表；为空或只有一个时不轮转。"""
    global _aliases
    _aliases = [a for a in (aliases or []) if a]


def next_alias(default: str) -> str:
    """取下一个别名；未配置时回退到 default。"""
    if not _aliases:
        return default
    return _aliases[next(_rr) % len(_aliases)]


def enable_vision_round_robin(config_path: str) -> None:
    """替换 analyze_images 的模块级 _default_model，让视觉专家也在多个副本间轮转。"""
    if len(_aliases) <= 1:
        return
    import sys
    sys.path.insert(0, str(REPO / "src"))
    import ama.image_analysis_tools as IAT
    from ama.model import Model
    rr = itertools.count()

    def _factory():
        alias = _aliases[next(rr) % len(_aliases)]
        return Model.from_config(alias, config_path, timeout=600)

    IAT._default_model = _factory