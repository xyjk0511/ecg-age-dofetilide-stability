"""p01b-ecg 收尾返工第 3 次（HIGH·A / HIGH·C / MEDIUM·C）回归测试。

严格遵循先红后绿（TDD）：每条先用触发输入在现代码上验证失败，再实施最小针对性修复。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import gate as G
from analysis import roster as R, summarize, synth
from analysis.spec import load_spec, trial_spec
from conftest import read_json, write_json, write_stub_preprocess

SPEC = load_spec()
T_DMM = trial_spec(SPEC, "ecgdmmld")
T_CIPA = trial_spec(SPEC, "ecgcipa")

CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(
    subprocess, "CREATE_NO_WINDOW") else 0
BOOT = ("import sys,runpy;sys.path.insert(0,r'" + str(ROOT) +
        "');runpy.run_module('%s',run_name='__main__')")


def _env():
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT)
    return e


def _run_cli(args, cwd=None):
    cmd = [sys.executable, "-I", "-X", "utf8", "-c",
           BOOT % "analysis.cli"] + args
    return subprocess.run(cmd, cwd=cwd or ROOT, capture_output=True, text=True,
                          encoding="utf-8", creationflags=CREATE_NO_WIN,
                          env=_env())


def _write_stub_model_files(base_dir: Path, *, src_text: str,
                            dropout: float = 0.0):
    """写入合成无训练参数 ResNet1d 替身（源码文本由调用方给定以覆盖不同写法）。"""
    import torch

    wdir = base_dir / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    src_path = base_dir / "resnet.py"
    src_path.write_text(src_text, encoding="utf-8")
    cfg_path = wdir / "config.json"
    cfg_path.write_text(
        json.dumps({
            "seq_length": 4096,
            "net_filter_size": [64],
            "net_seq_lengh": [4096],
            "kernel_size": 17,
            "dropout_rate": dropout,
        }),
        encoding="utf-8",
    )
    pth_path = wdir / "model.pth"
    torch.save({"model": {}}, str(pth_path))
    digests = {
        "model_source_sha256": G.sha256_file(src_path),
        "model_config_sha256": G.sha256_file(cfg_path),
        "model_checkpoint_sha256": G.sha256_file(pth_path),
    }
    return wdir, src_path, cfg_path, pth_path, digests


def _build_full_wave_fixture(tmp_path: Path, dmm_df: pd.DataFrame,
                             cipa_adeg: pd.DataFrame, cipa_adsl: pd.DataFrame):
    """把给定的合成临床 DataFrame 与全尺寸（1000Hz/10000点）合成波形写入 tmp_path。"""
    spec_now = load_spec()
    inp = tmp_path / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    dmm_csv = inp / "ecgdmmld_clinical.csv"
    dmm_df.to_csv(dmm_csv, index=False)
    adeg_csv = inp / "ecgcipa_adeg.csv"
    cipa_adeg.to_csv(adeg_csv, index=False)
    adsl_csv = inp / "ecgcipa_adsl.csv"
    cipa_adsl.to_csv(adsl_csv, index=False)

    dmm_ids = sorted(set(dmm_df["EGREFID"].astype(str)) - {""})
    # CiPA 分 APERIOD 构造不同峰峰值：P1 小幅、P2 大幅，使替身预测的
    # 个体差值可手算（D = ptp_DII(P2) - ptp_DII(P1)）。
    cipa_ids_p1 = sorted(set(
        cipa_adeg[cipa_adeg["APERIOD"] == 1]["EGREFID"].astype(str)) - {""})
    cipa_ids_p2 = sorted(set(
        cipa_adeg[cipa_adeg["APERIOD"] == 2]["EGREFID"].astype(str)) - {""})

    t = np.arange(10000) / 1000.0
    sig_default = np.stack([
        0.5 * np.sin(2 * np.pi * 1.2 * t + i * 0.3)
        + 0.05 * np.sin(2 * np.pi * 25 * t + i) for i in range(12)])
    sig_p1 = np.stack([0.5 * np.sin(2 * np.pi * 1.2 * t + i * 0.3)
                       for i in range(12)])          # DII ptp ≈ 1.0
    sig_p2 = np.stack([2.0 * np.sin(2 * np.pi * 1.2 * t + i * 0.3)
                       for i in range(12)])          # DII ptp ≈ 4.0

    def _mk_waves(rids, prefix, sig):
        rec_rows, waves = [], {}
        for rid in rids:
            rel = f"{prefix}/{rid}"
            hea, dat = synth.make_wfdb_record(rid, signal=sig)
            waves[f"{rel}.hea"] = hea
            waves[f"{rel}.dat"] = dat
            rec_rows.append({"record_id": rid, "relpath": rel})
        sums = "\n".join(
            f"{hashlib.sha256(b).hexdigest()}  {name}"
            for name, b in sorted(waves.items())) + "\n"
        return pd.DataFrame(rec_rows), waves, sums

    dmm_rec, dmm_waves, dmm_sums = _mk_waves(dmm_ids, "raw/dmm", sig_default)
    cipa_p1_rec, cipa_p1_waves, cipa_p1_sums = _mk_waves(cipa_ids_p1, "raw/cipa", sig_p1)
    cipa_p2_rec, cipa_p2_waves, cipa_p2_sums = _mk_waves(cipa_ids_p2, "raw/cipa", sig_p2)
    cipa_rec = pd.concat([cipa_p1_rec, cipa_p2_rec], ignore_index=True)
    cipa_waves = {**cipa_p1_waves, **cipa_p2_waves}
    cipa_sums = cipa_p1_sums + cipa_p2_sums

    dmm_rec_csv = inp / "ecgdmmld_records.csv"
    dmm_rec.to_csv(dmm_rec_csv, index=False)
    cipa_rec_csv = inp / "ecgcipa_records.csv"
    cipa_rec.to_csv(cipa_rec_csv, index=False)
    dmm_sums_txt = inp / "ecgdmmld_sha256sums.txt"
    dmm_sums_txt.write_text(dmm_sums, encoding="utf-8")
    cipa_sums_txt = inp / "ecgcipa_sha256sums.txt"
    cipa_sums_txt.write_text(cipa_sums, encoding="utf-8")
    spec_copy = inp / "spec_copy.json"
    spec_copy.write_text(json.dumps(spec_now), encoding="utf-8")

    wave_dir = tmp_path / "waves"
    for rel, b in {**dmm_waves, **cipa_waves}.items():
        p = wave_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)

    file_map = {
        "ecgdmmld_clinical": ("ecgdmmld_clinical.csv", dmm_csv),
        "ecgdmmld_records": ("ecgdmmld_records.csv", dmm_rec_csv),
        "ecgdmmld_sha256sums": ("ecgdmmld_sha256sums.txt", dmm_sums_txt),
        "ecgcipa_adeg": ("ecgcipa_adeg.csv", adeg_csv),
        "ecgcipa_adsl": ("ecgcipa_adsl.csv", adsl_csv),
        "ecgcipa_records": ("ecgcipa_records.csv", cipa_rec_csv),
        "ecgcipa_sha256sums": ("ecgcipa_sha256sums.txt", cipa_sums_txt),
        "spec_copy": ("spec_copy.json", spec_copy),
    }
    manifest = synth.manifest_for_files(file_map)
    return {
        "input_dir": inp, "wave_dir": wave_dir,
        "dmm_csv": dmm_csv, "adeg_csv": adeg_csv, "adsl_csv": adsl_csv,
        "manifest": manifest,
    }


def _pp_entry(base, model_digests):
    pp_f, rr_f, pp_s, rr_s = write_stub_preprocess(base, model_digests or {})
    return {"preprocess_file": pp_f, "preprocess_sha256": pp_s,
            "reproduction_receipt_file": rr_f,
            "reproduction_receipt_sha256": rr_s}


def _make_real_trust(base: Path, manifest_obj: dict, model_digests: dict):
    spec_now = load_spec()
    base.mkdir(parents=True, exist_ok=True)
    prereg_body = base / "PREREG_BODY.txt"
    prereg_body.write_text("synthetic prereg body\n", encoding="utf-8")
    seal = {"prereg_body_file": str(prereg_body),
            "prereg_body_sha256": G.sha256_file(prereg_body)}
    seal_path = base / "prereg_seal.json"
    write_json(seal_path, seal)
    man_path = base / "input_manifest.json"
    write_json(man_path, manifest_obj)
    code_files = {rel: G.sha256_file(ROOT / rel)
                  for rel in spec_now["required_code_files"]}
    nodeids = ["analysis/tests/test_smoke.py::test_smoke_placeholder"]
    acc = {"all_required_tests_passed": True,
           "tests_collected": 1, "tests_passed": 1,
           "test_nodeids": nodeids, "code_files": code_files}
    acc_path = base / "acceptance.json"
    write_json(acc_path, acc)

    import platform
    import scipy
    dep_versions = {
        "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }
    rel = {
        "run_id": "final3-test-run-1",
        "prereg_seal_file": str(seal_path),
        "prereg_seal_sha256": G.sha256_file(seal_path),
        "acceptance_file": str(acc_path),
        "acceptance_sha256": G.sha256_file(acc_path),
        "input_manifest_file": str(man_path),
        "input_manifest_sha256": G.sha256_file(man_path),
        "granted_stages": ["roster", "qt_gate", "age_inference", "analyze"],
        "pending_items": [],
        "approved_code_files": code_files,
        "approved_dep_versions": dep_versions,
        "approved_model_artifacts": dict(model_digests),
        "approved_preprocess": _pp_entry(base, model_digests),
    }
    rel_path = base / "release.json"
    write_json(rel_path, rel)
    root = base / "root_digest.txt"
    root.write_text(G.sha256_file(rel_path), encoding="utf-8")
    return {"base": base, "manifest": man_path, "release": rel_path,
            "root_digest": root}


# ---------- 1. HIGH·A：CiPA 目标期实际发生但首日缺测时，该访视仍须列行计缺失 ----------

def test_final3_item1_cipa_visit_with_only_non_day1_records_still_listed(tmp_path):
    """HIGH·A：CiPA 201 按计划 P2 接受地尔硫卓；P2 实际治疗记录全部 APERDAY=2，P1 首日完整。
    预期逐访视表 P1 为 1 纳入 0 缺失、P2 为 0 纳入 1 缺失（P2 实际发生过，首日缺测计缺失）。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])
    # P2（APERIOD=2）的全部记录改为 APERDAY=2：目标期实际发生，但首日规定点缺测
    adeg.loc[adeg["APERIOD"] == 2, "APERDAY"] = 2

    rc = R.build_roster_ecgcipa(adeg, adsl, T_CIPA)
    qcc = {i: (True, "") for ids in rc["record_ids"] for i in ids}
    rqc = summarize.apply_qc(rc, qcc)
    _, stc = summarize.flow_table(rqc, T_CIPA, extra_subjects=["201"])
    rmc = R.extract_randomized_meta(adeg, "ecgcipa", T_CIPA, adsl=adsl)
    svc = summarize.sequence_visit_table(
        stc, rmc, "ecgcipa", roster_qc=rqc, tspec=T_CIPA)

    assert set(svc["visit"]) == {"P1", "P2"}, (
        f"P2 实际发生但首日缺测时整行不得消失，实际行: {svc.to_dict('records')}")
    p1 = svc[svc["visit"] == "P1"].iloc[0]
    p2 = svc[svc["visit"] == "P2"].iloc[0]
    assert (int(p1["n_randomized"]), int(p1["n_included"]),
            int(p1["n_missing"])) == (1, 1, 0)
    assert (int(p2["n_randomized"]), int(p2["n_included"]),
            int(p2["n_missing"])) == (1, 0, 1)


# ---------- 2. HIGH·C：模型源码用 @dataclass 时不得继承调用方延迟注解 ----------

_STUB_RESNET_DATACLASS = (
    "from dataclasses import dataclass\n"
    "import torch\n"
    "import torch.nn as nn\n"
    "\n"
    "@dataclass\n"
    "class Cfg:\n"
    "    scale: float = 6.0\n"
    "\n"
    "class ResNet1d(nn.Module):\n"
    "    def __init__(self, input_dim, blocks_dim, n_classes, kernel_size, dropout_rate):\n"
    "        super().__init__()\n"
    "        self._scale = Cfg().scale\n"
    "    def forward(self, x):\n"
    "        return torch.full((x.shape[0], 1), self._scale, dtype=x.dtype, device=x.device)\n"
)


def test_final3_item2_dataclass_model_source_loads_and_predicts(tmp_path):
    """HIGH·C：已登记正确摘要的 resnet.py 定义 @dataclass 配置类（scale=3.0），
    源码无 `from __future__ import annotations`；正式年龄阶段须退出 0、
    每条替身预测恰为 6.0（dataclass 配置 scale=6.0），
    并写出回执。"""
    dmm_df = synth.dmmld_clinical_rows(["101", "102", "103"])
    cipa_adeg = synth.cipa_adeg_rows(["201"])
    cipa_adsl = synth.cipa_adsl_rows(["201"])
    fx = _build_full_wave_fixture(tmp_path / "fx", dmm_df, cipa_adeg, cipa_adsl)
    wdir, src_p, _, _, digests = _write_stub_model_files(
        tmp_path / "model", src_text=_STUB_RESNET_DATACLASS)
    trust = _make_real_trust(tmp_path / "trust", fx["manifest"], digests)
    work = tmp_path / "work"
    base = [
        "--real",
        "--root-digest", str(trust["root_digest"]),
        "--release", str(trust["release"]),
        "--manifest", str(trust["manifest"]),
        "--input-root", str(fx["input_dir"]),
        "--work", str(work),
    ]
    assert _run_cli(base + ["--stage", "roster"]).returncode == 0
    assert _run_cli(base + ["--stage", "qt_gate", "--with-qt"]).returncode == 0
    p_inf = _run_cli(base + [
        "--stage", "age_inference", "--trials", "ecgcipa",
        "--wave-dir", str(fx["wave_dir"]),
        "--weights-dir", str(wdir), "--model-source", str(src_p),
    ])
    assert p_inf.returncode == 0, (
        f"@dataclass 模型源码下 age_inference 应退出 0，实际 stderr: {p_inf.stderr}")
    assert (work / "stages" / "age_inference_receipt.json").is_file()
    rv = json.loads((work / "stages" / "record_values.json").read_text(
        encoding="utf-8"))
    assert rv and all(v == pytest.approx(6.0) for v in rv.values())


# ---------- 3. MEDIUM·C：--model-source 相对路径时 __file__ 必须是绝对路径 ----------

_STUB_RESNET_FILE_URI = (
    "from pathlib import Path\n"
    "import torch\n"
    "import torch.nn as nn\n"
    "\n"
    "_SCALE = float(Path(__file__).as_uri().rsplit('/', 1)[-1] == 'resnet.py') * 6.0\n"
    "\n"
    "class ResNet1d(nn.Module):\n"
    "    def __init__(self, input_dim, blocks_dim, n_classes, kernel_size, dropout_rate):\n"
    "        super().__init__()\n"
    "    def forward(self, x):\n"
    "        return torch.full((x.shape[0], 1), _SCALE, dtype=x.dtype, device=x.device)\n"
)


def test_final3_item3_relative_model_source_gives_absolute_dunder_file(tmp_path):
    """MEDIUM·C：--model-source 传相对路径、模型代码调用 Path(__file__).as_uri()；
    正式年龄阶段须退出 0、每条替身预测恰为 6.0（_SCALE=6.0）。"""
    dmm_df = synth.dmmld_clinical_rows(["101", "102", "103"])
    cipa_adeg = synth.cipa_adeg_rows(["201"])
    cipa_adsl = synth.cipa_adsl_rows(["201"])
    fx = _build_full_wave_fixture(tmp_path / "fx", dmm_df, cipa_adeg, cipa_adsl)
    wdir, src_p, _, _, digests = _write_stub_model_files(
        tmp_path / "model", src_text=_STUB_RESNET_FILE_URI)
    trust = _make_real_trust(tmp_path / "trust", fx["manifest"], digests)
    work = tmp_path / "work"
    base = [
        "--real",
        "--root-digest", str(trust["root_digest"]),
        "--release", str(trust["release"]),
        "--manifest", str(trust["manifest"]),
        "--input-root", str(fx["input_dir"]),
        "--work", str(work),
    ]
    assert _run_cli(base + ["--stage", "roster"]).returncode == 0
    assert _run_cli(base + ["--stage", "qt_gate", "--with-qt"]).returncode == 0
    # 以 tmp_path 为工作目录、相对路径 ../model/resnet.py 指向替身源码
    rel_src = os.path.relpath(src_p, tmp_path)
    assert not os.path.isabs(rel_src)
    p_inf = _run_cli(base + [
        "--stage", "age_inference", "--trials", "ecgcipa",
        "--wave-dir", str(fx["wave_dir"]),
        "--weights-dir", str(wdir), "--model-source", rel_src,
    ], cwd=tmp_path)
    assert p_inf.returncode == 0, (
        f"相对 --model-source 下 age_inference 应退出 0，实际 stderr: {p_inf.stderr}")
    assert (work / "stages" / "age_inference_receipt.json").is_file()
    rv = json.loads((work / "stages" / "record_values.json").read_text(
        encoding="utf-8"))
    assert rv and all(v == pytest.approx(6.0) for v in rv.values())
