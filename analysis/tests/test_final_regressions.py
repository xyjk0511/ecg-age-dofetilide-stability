"""p01b-ecg 收尾返工（TASK_FINAL.md 条目 1-10）回归测试。

严格遵循先红后绿（TDD）：先用复审报告中的触发输入编写测试并确认在现代码上失败，再实施针对性修复。
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import cli as cli_mod
from analysis import gate as G
from analysis import qtgate, roster as R, summarize, synth
from analysis.spec import load_spec, trial_spec
from conftest import read_json, rebind_root, write_json, write_stub_preprocess

SPEC = load_spec()
T_DMM = trial_spec(SPEC, "ecgdmmld")
T_CIPA = trial_spec(SPEC, "ecgcipa")

CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(
    subprocess, "CREATE_NO_WINDOW") else 0
BOOT = ("import sys,runpy;sys.path.insert(0,r'" + str(ROOT) +
        "');runpy.run_module('%s',run_name='__main__')")


def _env():
    import os
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT)
    return e


def _run_cli(args):
    cmd = [sys.executable, "-I", "-X", "utf8", "-c",
           BOOT % "analysis.cli"] + args
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", creationflags=CREATE_NO_WIN,
                          env=_env())


def _make_stub_model(base_dir: Path, *, scale_factor: float = 1.0,
                     dropout: float = 0.0, ckpt_tag: str = "v1"):
    """在 tmp_path 中构造无训练参数的合成 ResNet1d 替身（不接触真实权重）。"""
    import torch

    wdir = base_dir / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    src_path = base_dir / "resnet.py"
    src_path.write_text(
        "import torch\n"
        "import torch.nn as nn\n"
        "class ResNet1d(nn.Module):\n"
        "    def __init__(self, input_dim, blocks_dim, n_classes, kernel_size, dropout_rate):\n"
        "        super().__init__()\n"
        "    def forward(self, x):\n"
        f"        lead = x[:, 1, :]\n"
        f"        return (lead.max(dim=1).values - lead.min(dim=1).values).unsqueeze(1) * {scale_factor!r}\n",
        encoding="utf-8",
    )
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
    torch.save({"model": {}, "tag": ckpt_tag}, str(pth_path))
    digests = {
        "model_source_sha256": G.sha256_file(src_path),
        "model_config_sha256": G.sha256_file(cfg_path),
        "model_checkpoint_sha256": G.sha256_file(pth_path),
    }
    return wdir, src_path, cfg_path, pth_path, digests


def _build_small_full_fixture(tmp_path: Path, *, share_id_e00001: bool = False,
                              with_visits_p1_p2: bool = False,
                              with_morning: bool = False):
    """构造 3 名 DMM + 1 名 CiPA 的全尺寸（1000Hz/10000点）合成输入夹具。"""
    dmm_df = synth.dmmld_clinical_rows(["101", "102", "103"])
    if with_visits_p1_p2:
        dmm_df.loc[dmm_df["TRTA"] == "Dofetilide", "VISIT"] = "P1"
        dmm_df.loc[dmm_df["TRTA"] == "Placebo", "VISIT"] = "P2"
    if with_morning:
        morn_rows = []
        rec_n = 9000
        for s in ("101", "102", "103"):
            for per, vis in (("Dofetilide", "P1"), ("Placebo", "P2")):
                for tpt in (1.5, 2.0, 2.5, 3.0):
                    for _ in range(3):
                        rec_n += 1
                        row = dmm_df.iloc[0].to_dict()
                        row.update({
                            "EGREFID": f"M{rec_n}", "RANDID": s,
                            "TRTA": per, "TPT": tpt, "BASELINE": "N",
                            "VISIT": vis if with_visits_p1_p2 else "P1",
                        })
                        morn_rows.append(row)
        dmm_df = pd.concat([dmm_df, pd.DataFrame(morn_rows)], ignore_index=True)

    cipa_adeg = synth.cipa_adeg_rows(["201"])
    cipa_adsl = synth.cipa_adsl_rows(["201"])
    if share_id_e00001:
        # 让 CiPA 的第一条记录也叫 E00001（与 DMM 第一条同名但不同波形/路径）
        first_cipa_id = cipa_adeg[cipa_adeg["DTYPE"] == ""]["EGREFID"].iloc[0]
        cipa_adeg.loc[cipa_adeg["EGREFID"] == first_cipa_id, "EGREFID"] = "E00001"

    inp = tmp_path / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    dmm_csv = inp / "ecgdmmld_clinical.csv"
    dmm_df.to_csv(dmm_csv, index=False)
    adeg_csv = inp / "ecgcipa_adeg.csv"
    cipa_adeg.to_csv(adeg_csv, index=False)
    adsl_csv = inp / "ecgcipa_adsl.csv"
    cipa_adsl.to_csv(adsl_csv, index=False)

    dmm_ids = dmm_df["EGREFID"].tolist()
    cipa_ids = sorted(set(cipa_adeg["EGREFID"]) - {""})

    # 造全尺寸波形：DMM 默认振幅 0.5；CiPA 的第一条（含 E00001）用明显不同振幅 2.5
    t = np.arange(10000) / 1000.0
    sig_default = np.stack([
        0.5 * np.sin(2 * np.pi * 1.2 * t + i * 0.3)
        + 0.05 * np.sin(2 * np.pi * 25 * t + i) for i in range(12)])
    sig_cipa_special = np.stack([
        2.5 * np.sin(2 * np.pi * 1.2 * t + i * 0.3)
        + 0.05 * np.sin(2 * np.pi * 25 * t + i) for i in range(12)])

    def _write_trial_waves(rids, prefix, special_ids=()):
        rec_rows, waves = [], {}
        special = set(special_ids)
        for rid in rids:
            rel = f"{prefix}/{rid}"
            sig = sig_cipa_special if rid in special else sig_default
            hea, dat = synth.make_wfdb_record(rid, signal=sig)
            waves[f"{rel}.hea"] = hea
            waves[f"{rel}.dat"] = dat
            rec_rows.append({"record_id": rid, "relpath": rel})
        sums = "\n".join(
            f"{hashlib.sha256(b).hexdigest()}  {name}"
            for name, b in sorted(waves.items())) + "\n"
        return pd.DataFrame(rec_rows), waves, sums

    dmm_rec, dmm_waves, dmm_sums = _write_trial_waves(dmm_ids, "raw/dmm")
    cipa_special = ["E00001"] if share_id_e00001 else [cipa_ids[0]]
    cipa_rec, cipa_waves, cipa_sums = _write_trial_waves(
        cipa_ids, "raw/cipa", special_ids=cipa_special)

    dmm_rec_csv = inp / "ecgdmmld_records.csv"
    dmm_rec.to_csv(dmm_rec_csv, index=False)
    cipa_rec_csv = inp / "ecgcipa_records.csv"
    cipa_rec.to_csv(cipa_rec_csv, index=False)
    dmm_sums_txt = inp / "ecgdmmld_sha256sums.txt"
    dmm_sums_txt.write_text(dmm_sums, encoding="utf-8")
    cipa_sums_txt = inp / "ecgcipa_sha256sums.txt"
    cipa_sums_txt.write_text(cipa_sums, encoding="utf-8")
    spec_copy = inp / "spec_copy.json"
    spec_copy.write_text(json.dumps(SPEC), encoding="utf-8")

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
        "dmm_rec_csv": dmm_rec_csv, "cipa_rec_csv": cipa_rec_csv,
        "dmm_sums_txt": dmm_sums_txt, "cipa_sums_txt": cipa_sums_txt,
        "spec_copy": spec_copy, "manifest": manifest,
    }


def _make_real_trust_root(tmp_path: Path, manifest_obj: dict,
                          model_digests: dict | None):
    base = tmp_path / "trust"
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
                  for rel in SPEC["required_code_files"]}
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
        "run_id": "final-test-run-1",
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
    }
    if model_digests is not None:
        rel["approved_model_artifacts"] = dict(model_digests)
    pp_f, rr_f, pp_s, rr_s = write_stub_preprocess(
        base, model_digests or {})
    rel["approved_preprocess"] = {
        "preprocess_file": pp_f, "preprocess_sha256": pp_s,
        "reproduction_receipt_file": rr_f,
        "reproduction_receipt_sha256": rr_s}
    rel_path = base / "release.json"
    write_json(rel_path, rel)
    root = base / "root_digest.txt"
    root.write_text(G.sha256_file(rel_path), encoding="utf-8")
    return {"base": base, "manifest": man_path, "release": rel_path,
            "root_digest": root}


# ---------- 1. 名单外记录的 RR/QT 字符串不得出现在任何解析结果里 ----------

def test_final_item1_outside_row_rr_qt_never_parsed(tmp_path, monkeypatch):
    """条目 1：90 条候选 + 1 条名单外记录（RR_OUTSIDE / QT_OUTSIDE），
    监控所有 CSV/pandas 解析输出，名单外行的 RR/QT 字符串不得出现在任何解析结果中。"""
    df = synth.dmmld_clinical_rows(["101", "102", "103"])  # 90 行
    extra = df.iloc[[0]].copy()
    extra["EGREFID"] = "OUTSIDE"
    extra["TPT"] = 24.0
    extra["RR"] = "RR_OUTSIDE"
    extra["QT"] = "QT_OUTSIDE"
    df_all = pd.concat([df, extra], ignore_index=True)
    assert len(df_all) == 91
    csv_path = tmp_path / "dmm_91.csv"
    df_all.to_csv(csv_path, index=False)

    parsed_tokens = []

    orig_dict_reader = csv.DictReader

    class SpyDictReader(orig_dict_reader):
        def __next__(self):
            row = super().__next__()
            parsed_tokens.extend(str(v) for v in row.values())
            return row

    orig_reader = csv.reader

    class SpyReader:
        def __init__(self, *a, **kw):
            self._inner = orig_reader(*a, **kw)

        @property
        def line_num(self):
            return self._inner.line_num

        def __iter__(self):
            return self

        def __next__(self):
            row = next(self._inner)
            parsed_tokens.extend(str(v) for v in row)
            return row

    orig_read_csv = pd.read_csv

    def spy_read_csv(*a, **kw):
        res = orig_read_csv(*a, **kw)
        for col in res.columns:
            parsed_tokens.extend(res[col].astype(str).tolist())
        return res

    monkeypatch.setattr(csv, "DictReader", SpyDictReader)
    monkeypatch.setattr(csv, "reader", SpyReader)
    monkeypatch.setattr(pd, "read_csv", spy_read_csv)

    allowed = set(df["EGREFID"].astype(str))
    out = R.read_clinical_csv_filtered(
        None, csv_path, T_DMM["qt_columns"],
        allowed_record_ids=allowed, record_col="EGREFID", mode="synthetic")
    assert len(out) == 90
    assert "OUTSIDE" not in set(out["EGREFID"].astype(str))
    assert "RR_OUTSIDE" not in parsed_tokens
    assert "QT_OUTSIDE" not in parsed_tokens


# ---------- 2. 跨试验同编号（两试验各有一条 E00001）不得串用预测 ----------

def test_final_item2_cross_trial_same_record_id_no_collision(tmp_path):
    """条目 2：两试验各有一条 E00001，合跑时 CiPA 受试者的 D 须与单跑完全一致，
    且 CiPA 校验计数为 54/54（非 53/54）。"""
    fx = _build_small_full_fixture(tmp_path, share_id_e00001=True)
    base = [
        "--synthetic",
        "--ecgdmmld-clinical", str(fx["dmm_csv"]),
        "--ecgdmmld-records", str(fx["dmm_rec_csv"]),
        "--ecgdmmld-sha256sums", str(fx["dmm_sums_txt"]),
        "--ecgcipa-clinical", str(fx["adeg_csv"]),
        "--ecgcipa-adsl", str(fx["adsl_csv"]),
        "--ecgcipa-records", str(fx["cipa_rec_csv"]),
        "--ecgcipa-sha256sums", str(fx["cipa_sums_txt"]),
    ]

    # 单跑 CiPA
    w_single = tmp_path / "work_single"
    assert _run_cli(base + ["--work", str(w_single), "--stage", "roster"]).returncode == 0
    assert _run_cli(base + ["--work", str(w_single), "--stage", "qt_gate", "--with-qt"]).returncode == 0
    p_s_inf = _run_cli(base + ["--work", str(w_single), "--stage", "age_inference",
                               "--trials", "ecgcipa", "--wave-dir", str(fx["wave_dir"])])
    assert p_s_inf.returncode == 0, p_s_inf.stderr
    p_s_ana = _run_cli(base + ["--work", str(w_single), "--stage", "analyze",
                               "--trials", "ecgcipa"])
    assert p_s_ana.returncode == 0, p_s_ana.stderr
    ind_single = pd.read_csv(w_single / "analyze" / "individual_differences.csv")
    d_single = float(ind_single.loc[ind_single["trial"] == "ecgcipa", "D_years"].iloc[0])
    assert abs(d_single) > 0.5  # 非零（与默认振幅 0.5 区分开）

    # 合跑 DMM + CiPA
    w_both = tmp_path / "work_both"
    assert _run_cli(base + ["--work", str(w_both), "--stage", "roster"]).returncode == 0
    assert _run_cli(base + ["--work", str(w_both), "--stage", "qt_gate", "--with-qt"]).returncode == 0
    p_b_inf = _run_cli(base + ["--work", str(w_both), "--stage", "age_inference",
                               "--trials", "all", "--wave-dir", str(fx["wave_dir"])])
    assert p_b_inf.returncode == 0, p_b_inf.stderr
    p_b_ana = _run_cli(base + ["--work", str(w_both), "--stage", "analyze",
                               "--trials", "all"])
    assert p_b_ana.returncode == 0, p_b_ana.stderr

    inf_rec = read_json(w_both / "stages" / "age_inference_receipt.json")
    assert inf_rec["checksum_verified_records"]["ecgcipa"] == 54
    assert inf_rec["checksum_verified_records"]["ecgdmmld"] == 90
    ind_both = pd.read_csv(w_both / "analyze" / "individual_differences.csv")
    d_both = float(ind_both.loc[ind_both["trial"] == "ecgcipa", "D_years"].iloc[0])
    assert d_both == pytest.approx(d_single, abs=1e-9)


# ---------- 3. 模型身份绑定到放行记录，加载前逐项核对并写入完成回执 ----------

def test_final_item3_model_identity_bound_to_release(tmp_path):
    """条目 3：放行记录登记模型源码/配置/检查点 SHA-256；
    缺项或篡改任一项均在加载前拒绝；一致时成功并把三项摘要写入完成回执。"""
    fx = _build_small_full_fixture(tmp_path)
    wdir_ok, src_ok, _, _, digests_ok = _make_stub_model(
        tmp_path / "model_ok", scale_factor=1.0, dropout=0.0, ckpt_tag="v1")
    wdir_bad_cfg, src_bad, _, _, _ = _make_stub_model(
        tmp_path / "model_bad_cfg", scale_factor=9.0, dropout=0.1, ckpt_tag="v1")
    wdir_bad_ckpt, _, _, _, _ = _make_stub_model(
        tmp_path / "model_bad_ckpt", scale_factor=1.0, dropout=0.0, ckpt_tag="v2")

    trust = _make_real_trust_root(tmp_path / "t1", fx["manifest"], digests_ok)
    work = tmp_path / "work_real_model"
    real_base = [
        "--real",
        "--root-digest", str(trust["root_digest"]),
        "--release", str(trust["release"]),
        "--manifest", str(trust["manifest"]),
        "--input-root", str(fx["input_dir"]),
        "--work", str(work),
    ]
    assert _run_cli(real_base + ["--stage", "roster"]).returncode == 0
    assert _run_cli(real_base + ["--stage", "qt_gate", "--with-qt"]).returncode == 0

    # 3a. 传入未批准的替身模型源码 -> 拒绝，不写回执
    p_bad_src = _run_cli(real_base + [
        "--stage", "age_inference", "--trials", "ecgcipa",
        "--wave-dir", str(fx["wave_dir"]),
        "--weights-dir", str(wdir_ok), "--model-source", str(src_bad),
    ])
    assert p_bad_src.returncode != 0
    assert "E_MODEL_HASH" in p_bad_src.stderr
    assert not (work / "stages" / "age_inference_receipt.json").exists()

    # 3b. 传入未批准的模型配置（config.json 不符） -> 拒绝
    p_bad_cfg = _run_cli(real_base + [
        "--stage", "age_inference", "--trials", "ecgcipa",
        "--wave-dir", str(fx["wave_dir"]),
        "--weights-dir", str(wdir_bad_cfg), "--model-source", str(src_ok),
    ])
    assert p_bad_cfg.returncode != 0
    assert "E_MODEL_HASH" in p_bad_cfg.stderr

    # 3c. 传入未批准的检查点（model.pth 不符） -> 拒绝
    p_bad_ckpt = _run_cli(real_base + [
        "--stage", "age_inference", "--trials", "ecgcipa",
        "--wave-dir", str(fx["wave_dir"]),
        "--weights-dir", str(wdir_bad_ckpt), "--model-source", str(src_ok),
    ])
    assert p_bad_ckpt.returncode != 0
    assert "E_MODEL_HASH" in p_bad_ckpt.stderr

    # 3d. 传入与放行记录一致的三项 -> 成功且完成回执写入三项摘要
    p_ok = _run_cli(real_base + [
        "--stage", "age_inference", "--trials", "ecgcipa",
        "--wave-dir", str(fx["wave_dir"]),
        "--weights-dir", str(wdir_ok), "--model-source", str(src_ok),
    ])
    assert p_ok.returncode == 0, p_ok.stderr
    rec = read_json(work / "stages" / "age_inference_receipt.json")
    assert rec.get("model_artifacts") == digests_ok

    # 3e. 放行记录缺少模型摘要时，age_inference 拒绝
    trust_no_m = _make_real_trust_root(tmp_path / "t2", fx["manifest"], None)
    work2 = tmp_path / "work_no_model_hash"
    real_no_m = [
        "--real",
        "--root-digest", str(trust_no_m["root_digest"]),
        "--release", str(trust_no_m["release"]),
        "--manifest", str(trust_no_m["manifest"]),
        "--input-root", str(fx["input_dir"]),
        "--work", str(work2),
    ]
    assert _run_cli(real_no_m + ["--stage", "roster"]).returncode == 0
    assert _run_cli(real_no_m + ["--stage", "qt_gate", "--with-qt"]).returncode == 0
    p_missing = _run_cli(real_no_m + [
        "--stage", "age_inference", "--trials", "ecgcipa",
        "--wave-dir", str(fx["wave_dir"]),
        "--weights-dir", str(wdir_ok), "--model-source", str(src_ok),
    ])
    assert p_missing.returncode != 0
    assert "E_MODEL_HASH" in p_missing.stderr


# ---------- 4. 分析范围超过已推理范围必须拒绝 ----------

def test_final_item4_analyze_rejects_unexecuted_trial_scope(tmp_path):
    """条目 4：只对 ecgcipa 做了 age_inference，随后跑默认 analyze（all），
    必须拒绝并报错，不得把未推理的 ecgdmmld 记成 100% QC 失败。"""
    fx = _build_small_full_fixture(tmp_path)
    work = tmp_path / "work_scope"
    base = [
        "--synthetic", "--work", str(work),
        "--ecgdmmld-clinical", str(fx["dmm_csv"]),
        "--ecgdmmld-records", str(fx["dmm_rec_csv"]),
        "--ecgdmmld-sha256sums", str(fx["dmm_sums_txt"]),
        "--ecgcipa-clinical", str(fx["adeg_csv"]),
        "--ecgcipa-adsl", str(fx["adsl_csv"]),
        "--ecgcipa-records", str(fx["cipa_rec_csv"]),
        "--ecgcipa-sha256sums", str(fx["cipa_sums_txt"]),
    ]
    assert _run_cli(base + ["--stage", "roster"]).returncode == 0
    assert _run_cli(base + ["--stage", "qt_gate", "--with-qt"]).returncode == 0
    assert _run_cli(base + ["--stage", "age_inference", "--trials", "ecgcipa",
                            "--wave-dir", str(fx["wave_dir"])]).returncode == 0

    p_ana = _run_cli(base + ["--stage", "analyze"])  # 默认 --trials all
    assert p_ana.returncode != 0
    assert "E_STAGE" in p_ana.stderr or "E_PROVENANCE" in p_ana.stderr
    assert not (work / "analyze" / "_completion.json").exists()


# ---------- 5. 缺 QC 结果立即停止并报错，不默认为 QC 失败 ----------

def test_final_item5_missing_qc_stops_trial():
    """条目 5：完整受试者 30 条记录仅 29 条有 QC（缺 1 条 QC 结果），
    必须停止并抛 TrialStopError(E_QC_MISSING)，不得按 QC 失败继续计算。"""
    df = synth.dmmld_clinical_rows(["101"])
    r = R.build_roster_ecgdmmld(df, T_DMM)
    all_ids = [i for ids in r["record_ids"] for i in ids]
    assert len(all_ids) == 30
    qc_29 = {i: (True, "") for i in all_ids[1:]}
    vals_30 = {i: 1.0 for i in all_ids}
    with pytest.raises(R.TrialStopError) as e:
        summarize.trial_pipeline(r, qc_29, vals_30, T_DMM)
    assert e.value.code == "E_QC_MISSING"


# ---------- 6. 逐访视（P1、P2 等）分行报告纳入与缺失，不合并为 P1|P2 ----------

def test_final_item6_per_visit_inclusion_and_missing():
    """条目 6：3 人各有 P1、P2 实际访视时，sequence_visit_summary 按 P1、P2 分行报告。"""
    df = synth.dmmld_clinical_rows(["101", "102", "103"])
    df.loc[df["TRTA"] == "Dofetilide", "VISIT"] = "P1"
    df.loc[df["TRTA"] == "Placebo", "VISIT"] = "P2"
    r = R.build_roster_ecgdmmld(df, T_DMM)
    qc = {i: (True, "") for ids in r["record_ids"] for i in ids}
    rq = summarize.apply_qc(r, qc)
    _, status = summarize.flow_table(rq, T_DMM, extra_subjects=["101", "102", "103"])
    rand_meta = R.extract_randomized_meta(df, "ecgdmmld", T_DMM)
    sv = summarize.sequence_visit_table(status, rand_meta, "ecgdmmld")

    assert not any("|" in str(v) for v in sv["visit"])
    assert set(sv["visit"]) == {"P1", "P2"}
    for vis in ("P1", "P2"):
        row = sv[(sv["planned_sequence"] == "BE") & (sv["visit"] == vis)].iloc[0]
        assert int(row["n_randomized"]) == 3
        assert int(row["n_included"]) == 3
        assert int(row["n_missing"]) == 0

    # ECGCIPA 同样应拆成 P1、P2 两行，不合并为 P1|P2
    adeg = synth.cipa_adeg_rows(["201", "202"])
    adsl = synth.cipa_adsl_rows(["201", "202"])
    rc = R.build_roster_ecgcipa(adeg, adsl, T_CIPA)
    qcc = {i: (True, "") for ids in rc["record_ids"] for i in ids}
    rqc = summarize.apply_qc(rc, qcc)
    _, stc = summarize.flow_table(rqc, T_CIPA, extra_subjects=["201", "202"])
    rmc = R.extract_randomized_meta(adeg, "ecgcipa", T_CIPA, adsl=adsl)
    svc = summarize.sequence_visit_table(stc, rmc, "ecgcipa")
    assert not any("|" in str(v) for v in svc["visit"])
    assert set(svc["visit"]) == {"P1", "P2"}


# ---------- 7. 核对方案所有承诺报告均已实现（与内置阻塞清单一致） ----------

def test_final_item7_all_prereg_promised_reports_realized(tmp_path):
    """条目 7：修完第 6 条后，端到端 analyze 必须产出方案 §3.2-§四 全部承诺报告，
    且 sequence_visit_summary 按实际访视分行、无 P1|P2 合并。"""
    fx = _build_small_full_fixture(tmp_path, with_visits_p1_p2=True, with_morning=True)
    work = tmp_path / "work_promises"
    base = [
        "--synthetic", "--work", str(work),
        "--ecgdmmld-clinical", str(fx["dmm_csv"]),
        "--ecgdmmld-records", str(fx["dmm_rec_csv"]),
        "--ecgdmmld-sha256sums", str(fx["dmm_sums_txt"]),
        "--ecgcipa-clinical", str(fx["adeg_csv"]),
        "--ecgcipa-adsl", str(fx["adsl_csv"]),
        "--ecgcipa-records", str(fx["cipa_rec_csv"]),
        "--ecgcipa-sha256sums", str(fx["cipa_sums_txt"]),
    ]
    assert _run_cli(base + ["--stage", "roster"]).returncode == 0
    assert _run_cli(base + ["--stage", "qt_gate", "--with-qt"]).returncode == 0
    assert _run_cli(base + ["--stage", "age_inference",
                            "--wave-dir", str(fx["wave_dir"])]).returncode == 0
    p_ana = _run_cli(base + ["--stage", "analyze"])
    assert p_ana.returncode == 0, p_ana.stderr

    out = work / "analyze"
    for fname in (
        "flow_table.csv", "subject_status_ecgdmmld.csv",
        "subject_status_ecgcipa.csv", "qc_summary.csv",
        "statistics.csv", "adjudication.csv",
        "sequence_visit_summary.csv", "individual_differences.csv",
        "morning_window_control.csv", "qt_gate.csv",
        "individual_differences_ecgdmmld.png",
        "individual_differences_ecgcipa.png",
    ):
        assert (out / fname).is_file(), f"missing promised report {fname}"

    sv = pd.read_csv(out / "sequence_visit_summary.csv")
    assert not any("|" in str(v) for v in sv["visit"])
    assert set(sv[sv["trial"] == "ecgdmmld"]["visit"]) == {"P1", "P2"}
    assert set(sv[sv["trial"] == "ecgcipa"]["visit"]) == {"P1", "P2"}


# ---------- 8. 晨间与主窗口之间复用同一条 ECG 必须停止 ----------

def test_final_item8_morning_and_main_window_duplicate_ecg_stops(tmp_path):
    """条目 8：同一人同一治疗期内，E00004 同时出现在 1.5h 和 6.5h，
    建名单前应在全部候选上查重并停止（E_ROSTER_CONFLICT）。"""
    base_df = synth.dmmld_clinical_rows(["101"])
    morn_row = base_df[(base_df["TRTA"] == "Dofetilide") & (base_df["TPT"] == 6.5)].iloc[[0]].copy()
    dup_id = morn_row["EGREFID"].iloc[0]
    morn_row["TPT"] = 1.5
    morn_row["BASELINE"] = "N"
    df_dup = pd.concat([base_df, morn_row], ignore_index=True)

    with pytest.raises(R.TrialStopError) as e:
        R.build_roster_ecgdmmld(df_dup, T_DMM)
    assert e.value.code == R.E_ROSTER_CONFLICT
    assert dup_id in e.value.detail


# ---------- 9. 校验表里无关的 medians/ 条目不得阻止建名单 ----------

def test_final_item9_unrelated_medians_in_sha256sums_ignored(tmp_path, synth_inputs):
    """条目 9：全部候选均指向 raw/，仅在 SHA256SUMS 里增加无关的 medians/299/UNRELATED.hea，
    roster 阶段应忽略该无关条目并成功退出 0。"""
    cipa_sums_with_medians = tmp_path / "cipa_sums_extra_medians.txt"
    orig = synth_inputs["cipa_sums_txt"].read_text(encoding="utf-8")
    cipa_sums_with_medians.write_text(
        orig + "a" * 64 + "  medians/299/UNRELATED.hea\n"
        + "b" * 64 + "  medians/299/UNRELATED.dat\n",
        encoding="utf-8",
    )
    work = tmp_path / "work_medians_ok"
    p = _run_cli([
        "--synthetic", "--stage", "roster", "--work", str(work),
        "--ecgdmmld-clinical", str(synth_inputs["dmm_csv"]),
        "--ecgdmmld-records", str(synth_inputs["dmm_rec_csv"]),
        "--ecgdmmld-sha256sums", str(synth_inputs["dmm_sums_txt"]),
        "--ecgcipa-clinical", str(synth_inputs["adeg_csv"]),
        "--ecgcipa-adsl", str(synth_inputs["adsl_csv"]),
        "--ecgcipa-records", str(synth_inputs["cipa_rec_csv"]),
        "--ecgcipa-sha256sums", str(cipa_sums_with_medians),
    ])
    assert p.returncode == 0, p.stderr
    assert (work / "roster" / "roster_ecgcipa.csv").is_file()


# ---------- 10. 空 QT/RR 单元格不崩溃，按预注册规则排除该人 QT 配对、其余人继续 ----------

def test_final_item10_empty_qt_cell_excludes_subject_no_crash(tmp_path):
    """条目 10：三人合成数据，把 101 名单内一条原始 QT 留空（空字符串），
    正式 qt_gate 退出 0、排除 101 并记原因、其余两人继续计算，不得抛 ValueError。"""
    dmm_df = synth.dmmld_clinical_rows(["101", "102", "103"])
    dmm_df["QT"] = dmm_df["QT"].astype(object)
    mask = (dmm_df["RANDID"] == "101") & (dmm_df["TRTA"] == "Dofetilide") & (dmm_df["TPT"] == 6.5)
    dmm_df.loc[dmm_df[mask].index[0], "QT"] = ""

    cipa_adeg = synth.cipa_adeg_rows(["201"])
    cipa_adsl = synth.cipa_adsl_rows(["201"])
    inp = tmp_path / "inp"
    inp.mkdir()
    dmm_csv = inp / "dmm.csv"; dmm_df.to_csv(dmm_csv, index=False)
    adeg_csv = inp / "adeg.csv"; cipa_adeg.to_csv(adeg_csv, index=False)
    adsl_csv = inp / "adsl.csv"; cipa_adsl.to_csv(adsl_csv, index=False)

    dmm_rec, _, dmm_sums = synth.records_and_sums(dmm_df["EGREFID"].tolist(), prefix="raw/dmm")
    cipa_rec, _, cipa_sums = synth.records_and_sums(
        sorted(set(cipa_adeg["EGREFID"]) - {""}), prefix="raw/cipa")
    dmm_rec_p = inp / "dmm_rec.csv"; dmm_rec.to_csv(dmm_rec_p, index=False)
    cipa_rec_p = inp / "cipa_rec.csv"; cipa_rec.to_csv(cipa_rec_p, index=False)
    dmm_sums_p = inp / "dmm_sums.txt"; dmm_sums_p.write_text(dmm_sums, encoding="utf-8")
    cipa_sums_p = inp / "cipa_sums.txt"; cipa_sums_p.write_text(cipa_sums, encoding="utf-8")

    work = tmp_path / "work_empty_qt"
    common = [
        "--synthetic", "--work", str(work),
        "--ecgdmmld-clinical", str(dmm_csv),
        "--ecgdmmld-records", str(dmm_rec_p),
        "--ecgdmmld-sha256sums", str(dmm_sums_p),
        "--ecgcipa-clinical", str(adeg_csv),
        "--ecgcipa-adsl", str(adsl_csv),
        "--ecgcipa-records", str(cipa_rec_p),
        "--ecgcipa-sha256sums", str(cipa_sums_p),
    ]
    p_r = _run_cli(common + ["--stage", "roster"])
    assert p_r.returncode == 0, p_r.stderr
    p_q = _run_cli(common + ["--stage", "qt_gate", "--with-qt"])
    assert p_q.returncode == 0, p_q.stderr
    rec = read_json(work / "stages" / "qt_gate_receipt.json")
    td = rec["trials"]["ecgdmmld"]
    assert "101" in td["excluded"] and td["excluded"]["101"]
    assert td["n_pairs"] == 2

    # 同样验证空 RR 字符串不崩溃并排除该人
    df_rr = synth.dmmld_clinical_rows(["101", "102", "103"])
    df_rr["RR"] = df_rr["RR"].astype(object)
    m_rr = (df_rr["RANDID"] == "102") & (df_rr["TRTA"] == "Placebo") & (df_rr["TPT"] == -0.5)
    df_rr.loc[df_rr[m_rr].index[0], "RR"] = ""
    r_rr = R.build_roster_ecgdmmld(df_rr, T_DMM)
    pairs_rr, excl_rr, _ = qtgate.subject_qt_pairs(df_rr[T_DMM["qt_columns"]], r_rr, T_DMM)
    assert "102" in excl_rr and excl_rr["102"]
    assert len(pairs_rr) == 2
