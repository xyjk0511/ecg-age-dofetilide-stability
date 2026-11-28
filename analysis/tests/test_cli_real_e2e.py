"""同一正式命令行分支在纯合成隔离根里的端到端测试（合同七）。

用测试专用信任根运行同一份 cli.py --real：缺一件就拒绝、齐全才放行。
"""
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

CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(
    subprocess, "CREATE_NO_WINDOW") else 0

BOOT = ("import sys,runpy;sys.path.insert(0,r'" + str(ROOT) +
        "');runpy.run_module('%s',run_name='__main__')")


def _env():
    import os
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT)
    return e


def _run(cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", creationflags=CREATE_NO_WIN,
                          env=_env())


def _cli_real(trust_root, synth_inputs, stage, work, extra=None):
    cmd = [sys.executable, "-I", "-X", "utf8", "-c",
           BOOT % "analysis.cli",
           "--real", "--stage", stage,
           "--root-digest", str(trust_root["root_digest"]),
           "--release", str(trust_root["release"]),
           "--manifest", str(trust_root["manifest"]),
           "--input-root", str(synth_inputs["input_dir"]),
           "--work", str(work)]
    if extra:
        cmd += extra
    return _run(cmd)


def test_real_roster_full_chain_commits(tmp_path, trust_root, synth_inputs):
    work = tmp_path / "work"
    p = _cli_real(trust_root, synth_inputs, "roster", work)
    assert p.returncode == 0, p.stderr
    comp = json.loads((work / "roster" / "_completion.json")
                      .read_text(encoding="utf-8"))
    assert comp["mode"] == "real"
    assert "roster_ecgdmmld.csv" in comp["tables"]


def test_real_switch_only_rejected(tmp_path, synth_inputs):
    work = tmp_path / "work"
    cmd = [sys.executable, "-I", "-X", "utf8", "-c",
           BOOT % "analysis.cli", "--real", "--stage", "roster",
           "--input-root", str(synth_inputs["input_dir"]),
           "--work", str(work)]
    p = _run(cmd)
    assert p.returncode != 0
    assert "E_NO_RELEASE" in p.stderr


def test_real_self_made_release_rejected(tmp_path, synth_inputs):
    """调用者自造放行记录但根摘要不符 -> 拒绝。"""
    fake = tmp_path / "fake_release.json"
    fake.write_text("{}", encoding="utf-8")
    root = tmp_path / "root.txt"
    root.write_text("0" * 64, encoding="utf-8")
    work = tmp_path / "work"
    cmd = [sys.executable, "-I", "-X", "utf8", "-c",
           BOOT % "analysis.cli", "--real", "--stage", "roster",
           "--root-digest", str(root), "--release", str(fake),
           "--manifest", str(tmp_path / "none.json"),
           "--input-root", str(synth_inputs["input_dir"]),
           "--work", str(work)]
    p = _run(cmd)
    assert p.returncode != 0
    assert "E_ROOT_MISMATCH" in p.stderr or "E_NO_RELEASE" in p.stderr


def test_real_root_mismatch_rejected(tmp_path, trust_root, synth_inputs):
    trust_root["root_digest"].write_text("0" * 64, encoding="utf-8")
    p = _cli_real(trust_root, synth_inputs, "roster", tmp_path / "w")
    assert p.returncode != 0
    assert "E_ROOT_MISMATCH" in p.stderr


def test_real_spec_override_rejected(tmp_path, trust_root, synth_inputs):
    p = _cli_real(trust_root, synth_inputs, "roster", tmp_path / "w",
                  extra=["--spec-override", "min_complete_subjects=17"])
    assert p.returncode != 0
    assert "E_SPEC_OVERRIDE" in p.stderr


def test_real_missing_manifest_rejected(tmp_path, trust_root, synth_inputs):
    work = tmp_path / "w"
    cmd = [sys.executable, "-I", "-X", "utf8", "-c",
           BOOT % "analysis.cli", "--real", "--stage", "roster",
           "--root-digest", str(trust_root["root_digest"]),
           "--release", str(trust_root["release"]),
           "--input-root", str(synth_inputs["input_dir"]),
           "--work", str(work)]
    p = _run(cmd)
    assert p.returncode != 0
    assert "E_NO_MANIFEST" in p.stderr


def test_real_tampered_input_rejected(tmp_path, trust_root, synth_inputs):
    f = synth_inputs["dmm_csv"]
    b = bytearray(f.read_bytes())
    b[-1] ^= 0xFF
    f.write_bytes(bytes(b))
    p = _cli_real(trust_root, synth_inputs, "roster", tmp_path / "w")
    assert p.returncode != 0
    assert "E_MANIFEST" in p.stderr


def test_real_no_input_bytes_read_before_precheck(tmp_path, trust_root,
                                                 synth_inputs):
    """凭据预检失败时真实数据字节读取次数为零（G15/合同三.1）：
    根摘要不匹配时输入文件删掉也仍报 E_ROOT_MISMATCH。"""
    for f in synth_inputs["input_dir"].glob("*.csv"):
        f.unlink()
    trust_root["root_digest"].write_text("0" * 64, encoding="utf-8")
    p = _cli_real(trust_root, synth_inputs, "roster", tmp_path / "w")
    assert p.returncode != 0
    assert "E_ROOT_MISMATCH" in p.stderr


def test_real_age_inference_without_qt_receipt_rejected(
        tmp_path, trust_root, synth_inputs):
    """缺 qt_gate 解锁记录就跑 age_inference -> E_QT_UNLOCK。"""
    work = tmp_path / "w"
    (work / "stages").mkdir(parents=True)
    p = _cli_real(trust_root, synth_inputs, "age_inference", work)
    assert p.returncode != 0
    assert "E_QT_UNLOCK" in p.stderr


def test_real_analyze_without_age_receipt_rejected(
        tmp_path, trust_root, synth_inputs):
    """analyze 阶段有同轮 roster + qt_gate 但缺上游年龄推理完成记录 -> 拒绝 E_STAGE。"""
    work = tmp_path / "w"
    assert _cli_real(trust_root, synth_inputs, "roster", work).returncode == 0
    assert _cli_real(trust_root, synth_inputs, "qt_gate", work,
                     extra=["--with-qt"]).returncode == 0
    p = _cli_real(trust_root, synth_inputs, "analyze", work)
    assert p.returncode != 0
    assert "E_STAGE" in p.stderr


def test_synthetic_roster_e2e(tmp_path, synth_inputs):
    work = tmp_path / "w"
    cmd = [sys.executable, "-I", "-X", "utf8", "-c",
           BOOT % "analysis.cli", "--synthetic", "--stage", "roster",
           "--work", str(work),
           "--ecgdmmld-clinical", str(synth_inputs["dmm_csv"]),
           "--ecgdmmld-records", str(synth_inputs["dmm_rec_csv"]),
           "--ecgdmmld-sha256sums", str(synth_inputs["dmm_sums_txt"]),
           "--ecgcipa-clinical", str(synth_inputs["adeg_csv"]),
           "--ecgcipa-adsl", str(synth_inputs["adsl_csv"]),
           "--ecgcipa-records", str(synth_inputs["cipa_rec_csv"]),
           "--ecgcipa-sha256sums", str(synth_inputs["cipa_sums_txt"])]
    p = _run(cmd)
    assert p.returncode == 0, p.stderr
    assert (work / "roster" / "roster_ecgdmmld.csv").exists()
