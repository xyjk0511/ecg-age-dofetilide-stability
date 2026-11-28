"""规格文件读取：spec.json 是唯一权威来源（合同四.1）。

代码只从这里取窗口点、最少人数、判定界、QC 门槛等数值；不接受
命令行覆盖、函数参数覆盖或环境变量（合成模式允许显式覆盖参数）。
"""
from __future__ import annotations

import json
from pathlib import Path

_SPEC_PATH = Path(__file__).resolve().parent / "spec.json"


def load_spec(path=None) -> dict:
    p = Path(path) if path else _SPEC_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def trial_spec(spec: dict, trial: str) -> dict:
    t = spec["trials"].get(trial)
    if t is None:
        raise KeyError(f"unknown trial {trial!r}")
    return t
