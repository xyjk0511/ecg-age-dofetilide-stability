"""同一正式命令行分支在纯合成隔离根里的端到端测试（合同七）。

用测试专用信任根运行同一份 cli.py --real：缺一件就拒绝、齐全才放行，
正式结果只在接受完整链后提交。变异证据（9.3）见 test_mutation.py。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.gate import sha256_file
from conftest import read_json, write_json

CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0


BOOT = ("import sys,runpy;sys.path.insert(0,r'" + str(ROOT) +
        "');runpy.run_module('%s',run_name='__main__')")


def _env():
    """-I 子进程不继承父 sys.path；显式给仓库根。"""
    import os
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT)
    return e


def _cli_real(trust_root, out_dir, extra=None):
    cmd = [sys.executable, "-I", "-X", "utf8", "-c", BOOT % "analysis.cli",
           "--real",
           "--root-digest", str(trust_root["root_digest"]),
           "--release", str(trust_root["release"]),
           "--manifest", str(trust_root["manifest"]),
           "--input-root", str(trust_root["input_dir"]),
           "--stage", "primary",
           "--out", str(out_dir)]
    if extra:
        cmd += extra
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", creationflags=CREATE_NO_WIN, env=_env())


def test_real_cli_full_chain_commits(tmp_path, trust_root):
    """齐全放行：真实模式分支在测试信任根下提交正式结果。"""
    out = tmp_path / "formal"
    p = _cli_real(trust_root, out)
    assert p.returncode == 0, p.stderr
    assert (out / "_completion.json").exists()
    assert (out / "main_result.csv").exists()
    comp = json.loads((out / "_completion.json").read_text(encoding="utf-8"))
    assert comp["mode"] == "real"
    assert "main_result.csv" in comp["tables"]


def test_real_cli_missing_manifest_rejected(tmp_path, trust_root):
    out = tmp_path / "formal"
    cmd = [sys.executable, "-I", "-X", "utf8", "-c", BOOT % "analysis.cli",
           "--real",
           "--root-digest", str(trust_root["root_digest"]),
           "--release", str(trust_root["release"]),
           "--input-root", str(trust_root["input_dir"]),
           "--stage", "primary", "--out", str(out)]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", creationflags=CREATE_NO_WIN, env=_env())
    assert p.returncode != 0
    assert "E_NO_MANIFEST" in p.stderr or "E_NO_RELEASE" in p.stderr
    assert not out.exists() or not list(out.glob("*.csv"))


def test_real_cli_spec_override_rejected(tmp_path, trust_root):
    out = tmp_path / "formal"
    p = _cli_real(trust_root, out, extra=["--spec-override", "trigger=140"])
    assert p.returncode != 0
    assert "E_SPEC_OVERRIDE" in p.stderr


def test_real_cli_tampered_input_rejected(tmp_path, trust_root):
    """放行链全过但输入文件被改一个字节 -> 逐项核对拒绝，无结果。"""
    f = trust_root["input_dir"] / "demo_j.xpt"
    b = bytearray(f.read_bytes())
    b[-1] ^= 0xFF
    f.write_bytes(bytes(b))
    out = tmp_path / "formal"
    p = _cli_real(trust_root, out)
    assert p.returncode != 0
    assert "E_MANIFEST" in p.stderr
    assert not out.exists() or not list(out.glob("*.csv"))


def test_real_cli_no_real_bytes_read_before_precheck(tmp_path, trust_root):
    """凭据预检失败时真实数据字节读取次数为零（G15/合同三.1）：
    根摘要不匹配时，输入文件根本没被打开——用删掉输入文件仍报
    E_ROOT_MISMATCH（而非 E_MANIFEST_INPUT）证明。"""
    for f in trust_root["input_dir"].glob("*.xpt"):
        f.unlink()
    trust_root["root_digest"].write_text("0" * 64, encoding="utf-8")
    out = tmp_path / "formal"
    p = _cli_real(trust_root, out)
    assert p.returncode != 0
    assert "E_ROOT_MISMATCH" in p.stderr
