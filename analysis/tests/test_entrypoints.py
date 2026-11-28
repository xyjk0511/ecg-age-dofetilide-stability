"""入口清单静态检查（合同一.1）：闭集、无变体、闸门唯一。

- entry_points.json 里登记的函数都存在；
- 闸门函数只有 request_grant 一个，无 *_for_test / *_if_needed 变体；
- 扫描源码：闸门模块与登记入口之外不得出现直接读数据/写正式路径
  的调用（pd.read_csv、open()、read_bytes、fromfile 等）——允许清单
  内模块的受控读取（gate.sha256_file、decode 的字节接口、
  acceptance 的 junit 读、reporting 的阶段回执读）。
"""
import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EP = json.loads((ROOT / "analysis" / "entry_points.json")
                .read_text(encoding="utf-8"))

# 允许出现底层读写的模块（其余模块不得直接调）
ALLOWED_IO_MODULES = {
    "analysis/gate.py",           # sha256_file、控制文件读
    "analysis/spec.py",           # 读自身 spec.json（规格唯一权威）
    "analysis/roster.py",         # 登记读入口
    "analysis/reporting.py",      # 登记写入口 + 阶段回执
    "analysis/decode.py",         # 字节级解码（经名单绑定路径传入）
    "analysis/acceptance.py",     # junit 解析
    "analysis/cli.py",            # 编排层（调用登记入口；其 pd.read_csv
                                # 只读合成输入路径，真实路径必经绑定）
    "analysis/synth.py",          # 合成数据构造（不读真实数据）
}

_FORBIDDEN_CALLS = {"read_csv", "read_parquet", "read_excel", "open",
                    "read_bytes", "read_text", "fromfile", "loadtxt"}


def _registered():
    out = set()
    for k in ("read_entries", "write_entries", "aux_entries"):
        out.update(EP[k])
    return out


def test_entry_points_exist():
    import importlib
    for entry in _registered() | {EP["gate_function"],
                                  EP["synthetic_grant"]}:
        mod, fn = entry.split("::")
        mod = mod.replace("/", ".")
        if mod.endswith(".py"):
            mod = mod[:-3]
        m = importlib.import_module(mod)
        assert callable(getattr(m, fn)), entry


def test_no_gate_variants():
    import analysis.gate as g
    variants = [n for n in dir(g)
                if n.startswith("request_grant_") or
                n.endswith("_for_test") or n.endswith("_if_needed")]
    assert variants == []


def test_no_direct_io_outside_registered_modules():
    bad = []
    for py in sorted((ROOT / "analysis").glob("*.py")):
        rel = py.relative_to(ROOT).as_posix()
        if rel in ALLOWED_IO_MODULES:
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                f = node.func
                name = ""
                if isinstance(f, ast.Attribute):
                    name = f.attr
                elif isinstance(f, ast.Name):
                    name = f.id
                if name in _FORBIDDEN_CALLS:
                    bad.append(f"{rel}:{node.lineno}:{name}")
    assert bad == [], f"unregistered IO calls: {bad}"
