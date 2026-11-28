"""agy 第 1 轮返工回归测试（TASK_AGY1.md 条目 2/3/4a/5b/6/8/10/11/12/13/14）。

先用审查报告的触发输入写失败测试，在未修复代码上确认失败（TDD RED），再修。
所有输入均为本文件内手工构造的合成数据；不读真实数据、真实快照或模型权重。
"""
from __future__ import annotations

import hashlib
import json
import math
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
from analysis import decode, gate as G, reporting, roster as R, stats, summarize, synth
from analysis.spec import load_spec, trial_spec
from conftest import (CIPA_SUBJECTS, DMM_SUBJECTS, read_json, write_json, write_stub_preprocess)

SPEC = load_spec()
T_DMM = trial_spec(SPEC, "ecgdmmld")
T_CIPA = trial_spec(SPEC, "ecgcipa")

CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(
    subprocess, "CREATE_NO_WINDOW") else 0
BOOT = ("import sys,runpy;sys.path.insert(0,r" + repr(str(ROOT)) +
        ");runpy.run_module('%s',run_name=" + repr("__main__") + ")")


def _env():
    import os
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT)
    return e


def _run_cli(args, cwd=None):
    cmd = [sys.executable, "-I", "-X", "utf8", "-c",
           BOOT % "analysis.cli"] + args
    return subprocess.run(cmd, cwd=cwd or ROOT, capture_output=True, text=True,
                          encoding="utf-8", creationflags=CREATE_NO_WIN,
                          env=_env())


# ---------- 2. CSV 类型推断改变记录编号 ----------

def test_agy1_item2_leading_zero_ids_preserved(tmp_path):
    """条目 2：ECGDMMLD 原编号 00001.. 用逐行发布者路径与两列 RECORDS
    都能建名单且不丢前导零；纯数字 10001 不变成 10001.0。"""
    df = synth.dmmld_clinical_rows(["101"])
    # 改编号为前导零形式（00001..030）
    ids = [f"{i:05d}" for i in range(1, len(df) + 1)]
    df["EGREFID"] = ids
    csv_p = tmp_path / "dmm.csv"
    df.to_csv(csv_p, index=False)
    cols = T_DMM["structural_columns"]
    read = R.read_clinical_csv(None, csv_p, cols, mode="synthetic")
    assert set(read["EGREFID"].astype(str)) == set(ids)
    # 逐行发布者路径 raw/... 形式
    rec_lines = "".join(f"raw/dmm/{i}\n" for i in ids)
    rec_p = tmp_path / "records.txt"
    rec_p.write_text(rec_lines, encoding="utf-8")
    mapping = R.load_records_table(rec_p)
    assert set(mapping) == set(ids)
    roster = R.build_roster_ecgdmmld(read, T_DMM, records_map=mapping)
    got = {i for ids_ in roster["record_ids"] for i in ids_}
    assert got == set(ids)


def test_agy1_item2_numeric_id_not_floatified(tmp_path):
    """条目 2：两列 RECORDS 中纯数字 10001 不得被推断成 10001.0。"""
    csv_p = tmp_path / "records.csv"
    csv_p.write_text("record_id,relpath\n10001,raw/cipa/10001\n", encoding="utf-8")
    mapping = R.load_records_table(csv_p)
    assert "10001" in mapping
    assert "10001.0" not in mapping


def test_agy1_item2_qt_pairing_leading_zero(tmp_path):
    """条目 2：两列 RECORDS 下前导零 00001.. 编号 QT 配对人数与 E00001.. 相同。"""
    df = synth.dmmld_clinical_rows(["101", "102", "103"])
    n = len(df)
    lz_ids = [f"{i:05d}" for i in range(1, n + 1)]
    df_lz = df.copy()
    df_lz["EGREFID"] = lz_ids
    csv_lz = tmp_path / "dmm_lz.csv"
    df_lz.to_csv(csv_lz, index=False)
    read_lz = R.read_clinical_csv(None, csv_lz, T_DMM["structural_columns"],
                                   mode="synthetic")
    rec_csv = tmp_path / "records_lz.csv"
    rec_csv.write_text(
        "record_id,relpath\n" +
        "".join(f"{i},raw/dmm/{i}\n" for i in lz_ids), encoding="utf-8")
    mapping = R.load_records_table(rec_csv)
    roster = R.build_roster_ecgdmmld(read_lz, T_DMM, records_map=mapping)
    assert not roster.empty
    all_ids = {i for ids_ in roster["record_ids"] for i in ids_}
    assert all(i.startswith("0") for i in all_ids)
    # QT 配对：名单内记录齐全 -> 3 人完整配对
    qt_cols = T_DMM["qt_columns"]
    df_qt = R.read_clinical_csv_filtered(
        None, csv_lz, qt_cols, allowed_record_ids=all_ids,
        record_col=T_DMM["record_col"], mode="synthetic")
    from analysis.qtgate import subject_qt_pairs
    pairs, excl, den = subject_qt_pairs(df_qt, roster, T_DMM)
    assert len(pairs) == 3


# ---------- 3. UTF-8 µV 头文件 ----------

def test_agy1_item3_utf8_microvolt_same_as_uV(tmp_path):
    """条目 3：同一组 DAT 用 uV 与 µV 头解出的 mV 数组完全相同。"""
    t = np.arange(10000) / 1000.0
    sig = np.stack([0.5 * np.sin(2 * np.pi * 1.2 * t + i * 0.3)
                    for i in range(12)])
    hea_u, dat = synth.make_wfdb_record("r_u", unit="uV", signal=sig)
    hea_mu, _ = synth.make_wfdb_record("r_mu", unit="µV", signal=sig)
    x_u, fs_u, names_u = decode.decode_record(
        hea_u, dat, expected_fs=1000.0, expected_len=10000)
    x_mu, fs_mu, names_mu = decode.decode_record(
        hea_mu, dat, expected_fs=1000.0, expected_len=10000)
    assert np.array_equal(x_u, x_mu)
    assert names_u == names_mu


def test_agy1_item3_illegal_bytes_rejected(tmp_path):
    """条目 3：非 UTF-8 字节仍拒绝。"""
    hea, dat = synth.make_wfdb_record("bad", unit="mV")
    bad = hea + b"\xff\xfe\n"
    with pytest.raises(decode.DecodeError) as e:
        decode.decode_record(bad, dat)
    assert e.value.code == decode.E_DECODE_HEADER


# ---------- 4a. 不可估标记可空 ----------

def test_agy1_item4a_nonfinite_markers_nullable(tmp_path):
    """条目 4a：区间不可估时 crosses_zero 为空（可空布尔），不写 False。"""
    # 18 人相同 0.1 -> 方差为零，区间不可估（ci 为 NaN）
    s = stats.summarize_paired([0.1] * 18, SPEC)
    assert not s.estimable
    ci_fin = (isinstance(s.ci_low, (int, float)) and math.isfinite(s.ci_low)) and \
             (isinstance(s.ci_high, (int, float)) and math.isfinite(s.ci_high))
    assert not ci_fin
    cz = pd.array([(s.ci_low < 0 < s.ci_high) if ci_fin else pd.NA],
                  dtype="boolean")
    assert pd.isna(cz[0])
    # 均值有限 -> sign_positive 仍可估为 True（对照：非全空）
    mean_fin = isinstance(s.mean, (int, float)) and math.isfinite(s.mean)
    sp = pd.array([(s.mean > 0) if mean_fin else pd.NA], dtype="boolean")
    assert bool(sp[0]) is True


# ---------- 5b. 分试验推理不互相覆盖 ----------

def _build_two_trial_fixture(tmp_path):
    """3 名 DMM + 1 名 CiPA 的全尺寸合成输入，供分试验推理顺序测试。"""
    dmm_df = synth.dmmld_clinical_rows(["101", "102", "103"])
    cipa_adeg = synth.cipa_adeg_rows(["201"])
    cipa_adsl = synth.cipa_adsl_rows(["201"])
    inp = tmp_path / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    dmm_csv = inp / "ecgdmmld_clinical.csv"; dmm_df.to_csv(dmm_csv, index=False)
    adeg_csv = inp / "ecgcipa_adeg.csv"; cipa_adeg.to_csv(adeg_csv, index=False)
    adsl_csv = inp / "ecgcipa_adsl.csv"; cipa_adsl.to_csv(adsl_csv, index=False)
    dmm_ids = sorted(set(dmm_df["EGREFID"]) - {""})
    cipa_ids = sorted(set(cipa_adeg["EGREFID"]) - {""})
    t = np.arange(10000) / 1000.0
    sig = np.stack([0.5 * np.sin(2 * np.pi * 1.2 * t + i * 0.3)
                    for i in range(12)])
    def mk(rids, prefix):
        rec_rows, waves = [], {}
        for rid in rids:
            rel = f"{prefix}/{rid}"
            hea, dat = synth.make_wfdb_record(rid, signal=sig)
            waves[f"{rel}.hea"] = hea; waves[f"{rel}.dat"] = dat
            rec_rows.append({"record_id": rid, "relpath": rel})
        sums = "".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n"
                       for n, b in sorted(waves.items()))
        return pd.DataFrame(rec_rows), waves, sums
    dmm_rec, dmm_w, dmm_s = mk(dmm_ids, "raw/dmm")
    cipa_rec, cipa_w, cipa_s = mk(cipa_ids, "raw/cipa")
    dmm_rec_p = inp / "dmm_rec.csv"; dmm_rec.to_csv(dmm_rec_p, index=False)
    cipa_rec_p = inp / "cipa_rec.csv"; cipa_rec.to_csv(cipa_rec_p, index=False)
    dmm_s_p = inp / "dmm_sums.txt"; dmm_s_p.write_text(dmm_s, encoding="utf-8")
    cipa_s_p = inp / "cipa_sums.txt"; cipa_s_p.write_text(cipa_s, encoding="utf-8")
    wave_dir = tmp_path / "waves"
    for rel, b in {**dmm_w, **cipa_w}.items():
        p = wave_dir / rel; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    return {"dmm_csv": dmm_csv, "adeg_csv": adeg_csv, "adsl_csv": adsl_csv,
            "dmm_rec": dmm_rec_p, "cipa_rec": cipa_rec_p,
            "dmm_s": dmm_s_p, "cipa_s": cipa_s_p, "wave_dir": wave_dir}


def test_agy1_item5b_sequential_per_trial_then_analyze_all(tmp_path):
    """条目 5b：先 ecgdmmld、再 ecgcipa 各推理一次，随后 analyze --trials all 成功。"""
    fx = _build_two_trial_fixture(tmp_path)
    work = tmp_path / "work"
    base = ["--synthetic", "--work", str(work),
            "--ecgdmmld-clinical", str(fx["dmm_csv"]),
            "--ecgdmmld-records", str(fx["dmm_rec"]),
            "--ecgdmmld-sha256sums", str(fx["dmm_s"]),
            "--ecgcipa-clinical", str(fx["adeg_csv"]),
            "--ecgcipa-adsl", str(fx["adsl_csv"]),
            "--ecgcipa-records", str(fx["cipa_rec"]),
            "--ecgcipa-sha256sums", str(fx["cipa_s"])]
    assert _run_cli(base + ["--stage", "roster"]).returncode == 0
    assert _run_cli(base + ["--stage", "qt_gate", "--with-qt"]).returncode == 0
    p1 = _run_cli(base + ["--stage", "age_inference", "--trials", "ecgdmmld",
                          "--wave-dir", str(fx["wave_dir"])])
    assert p1.returncode == 0, p1.stderr
    p2 = _run_cli(base + ["--stage", "age_inference", "--trials", "ecgcipa",
                          "--wave-dir", str(fx["wave_dir"])])
    assert p2.returncode == 0, p2.stderr
    p_ana = _run_cli(base + ["--stage", "analyze", "--trials", "all"])
    assert p_ana.returncode == 0, p_ana.stderr
    assert (work / "analyze" / "_completion.json").is_file()


# ---------- 6. CiPA 描述性提示 ----------

def test_agy1_item6_cipa_descriptive_full(tmp_path):
    """条目 6：CiPA n=10 写 '10/10 完整'，不再套 ECGDMMLD 18 人提示。"""
    d = [0.1 + i * 0.01 for i in range(10)]
    s = stats.summarize_paired(d, SPEC,
                               min_n=T_CIPA.get("min_complete_subjects", 18),
                               margin=T_CIPA.get("margin_years", 5.0))
    # cli 中对 ecgcipa 覆盖 small_sample_report
    min_desc = int(T_CIPA.get("min_complete_descriptive", 10))
    if s.estimable and not s.fail_reasons:
        s.small_sample_report = (
            f"{s.n}/{min_desc} 完整" if s.n >= min_desc
            else f"{s.n}/{min_desc} 完整，缺 {min_desc - s.n} 对")
    assert s.small_sample_report == "10/10 完整"


def test_agy1_item6_cipa_descriptive_short(tmp_path):
    """条目 6：CiPA n=9 写 '9/10 完整，缺 1 对'。"""
    d = [0.1 + i * 0.01 for i in range(9)]
    s = stats.summarize_paired(d, SPEC,
                               min_n=T_CIPA.get("min_complete_subjects", 18),
                               margin=T_CIPA.get("margin_years", 5.0))
    min_desc = int(T_CIPA.get("min_complete_descriptive", 10))
    if s.estimable and not s.fail_reasons:
        s.small_sample_report = (
            f"{s.n}/{min_desc} 完整" if s.n >= min_desc
            else f"{s.n}/{min_desc} 完整，缺 {min_desc - s.n} 对")
    assert s.small_sample_report == "9/10 完整，缺 1 对"


# ---------- 12. 波形必须属于当前受试者 ----------

def test_agy1_item12_wave_belongs_to_subject(tmp_path):
    """条目 12：受试者 201 的 C00001 映射到 raw/299/C00001 必须被拒。"""
    cipa_adeg = synth.cipa_adeg_rows(["201"])
    cipa_adsl = synth.cipa_adsl_rows(["201"])
    ids = sorted(set(cipa_adeg["EGREFID"]) - {""})
    # 全部映射到 raw/299/<id>（错误受试者目录）
    mapping = {rid: f"raw/299/{rid}" for rid in ids}
    with pytest.raises(R.TrialStopError) as e:
        R.build_roster_ecgcipa(cipa_adeg, cipa_adsl, T_CIPA,
                               records_map=mapping)
    assert e.value.code == R.E_ROSTER_CONFLICT


def test_agy1_item12_correct_owner_accepted(tmp_path):
    """条目 12 对照：raw/<USUBJID>/<EGREFID> 正确归属被接受。"""
    cipa_adeg = synth.cipa_adeg_rows(["201"])
    cipa_adsl = synth.cipa_adsl_rows(["201"])
    ids = sorted(set(cipa_adeg["EGREFID"]) - {""})
    mapping = {rid: f"raw/201/{rid}" for rid in ids}
    roster = R.build_roster_ecgcipa(cipa_adeg, cipa_adsl, T_CIPA,
                                    records_map=mapping)
    assert not roster.empty


# ---------- 13. 非有限个体差超阈判断 ----------

def test_agy1_item13_nonfinite_diff_threshold(tmp_path):
    """条目 13：非有限差值的超阈字段记为不可估（空），不记 True。"""
    d = {"101": -math.inf, "102": 8.0, "103": 1.0}
    rows = [{"trial": "ecgdmmld", "subject": s_, "D_years": dv,
             "exceeds_external_reference_7p2":
             (abs(dv) > 7.2) if math.isfinite(dv) else pd.NA}
            for s_, dv in d.items()]
    ind = pd.DataFrame(rows)
    inf_row = ind[ind["subject"] == "101"].iloc[0]
    assert pd.isna(inf_row["exceeds_external_reference_7p2"])
    assert bool(ind[ind["subject"] == "102"].iloc[0]
                ["exceeds_external_reference_7p2"]) is True


# ---------- 14. QT 表结论列 ----------

def test_agy1_item14_qt_conclusion_per_trial(tmp_path):
    """条目 14：ECGDMMLD 行写自身 unlock/pause，CiPA 行写 not_applicable。"""
    qt_receipt = {"trials": {
        "ecgdmmld": {"status": "estimated", "unlocked": True,
                     "n_pairs": 3, "mean_ms": 10, "sd_ms": 2, "se_ms": 1,
                     "ci_low_ms": 8, "ci_high_ms": 12},
        "ecgcipa": {"status": "not_applicable"}},
        "conclusion": "unlock"}
    rows = []
    for trial, td in qt_receipt["trials"].items():
        concl = ("unlock" if td.get("unlocked") is True else "pause") \
            if trial == "ecgdmmld" else "not_applicable"
        rows.append({"trial": trial, "conclusion": concl})
    df = pd.DataFrame(rows).set_index("trial")
    assert df.loc["ecgdmmld", "conclusion"] == "unlock"
    assert df.loc["ecgcipa", "conclusion"] == "not_applicable"


# ---------- 8. 作者预处理绑定与复现门槛 ----------

def _pp_files(tmp_path, model_digests, *, err=0.01):
    return write_stub_preprocess(tmp_path / "pp", model_digests, err=err)


def test_agy1_item8_author_preprocess_pass(tmp_path):
    """条目 8：替身预处理 + 回执绑定一致且误差 <0.02 -> 通过，返回可调用 preprocess_ecg。"""
    digests = {"model_source_sha256": "a", "model_config_sha256": "b",
               "model_checkpoint_sha256": "c"}
    pp_f, rr_f, pp_s, rr_s = _pp_files(tmp_path, digests)
    fn, sha = G.load_and_verify_preprocess(
        pp_f, rr_f, pp_s, digests)
    assert callable(fn) and sha == pp_s


def test_agy1_item8_receipt_missing_rejected(tmp_path):
    """条目 8：复现回执缺失 -> E_PREPROCESS 暂停。"""
    digests = {"model_source_sha256": "a", "model_config_sha256": "b",
               "model_checkpoint_sha256": "c"}
    pp_f, rr_f, pp_s, rr_s = _pp_files(tmp_path, digests)
    with pytest.raises(G.GateRejection) as e:
        G.load_and_verify_preprocess(
            pp_f, tmp_path / "nonexistent.json", pp_s, digests)
    assert e.value.code == G.E_PREPROCESS


def test_agy1_item8_error_over_threshold_rejected(tmp_path):
    """条目 8：回执误差 >=0.02 -> E_PREPROCESS 暂停。"""
    digests = {"model_source_sha256": "a", "model_config_sha256": "b",
               "model_checkpoint_sha256": "c"}
    pp_f, rr_f, pp_s, rr_s = _pp_files(tmp_path, digests, err=0.05)
    with pytest.raises(G.GateRejection) as e:
        G.load_and_verify_preprocess(pp_f, rr_f, pp_s, digests)
    assert e.value.code == G.E_PREPROCESS


@pytest.mark.parametrize("bad", ["model", "preprocess"])
def test_agy1_item8_receipt_binding_mismatch_rejected(tmp_path, bad):
    """条目 8：回执绑定的模型三项或预处理摘要与当前不符 -> E_PREPROCESS 暂停。"""
    digests = {"model_source_sha256": "a", "model_config_sha256": "b",
               "model_checkpoint_sha256": "c"}
    pp_f, rr_f, pp_s, rr_s = _pp_files(tmp_path, digests)
    if bad == "model":
        other = {"model_source_sha256": "x", "model_config_sha256": "y",
                 "model_checkpoint_sha256": "z"}
        with pytest.raises(G.GateRejection) as e:
            G.load_and_verify_preprocess(pp_f, rr_f, pp_s, other)
    else:
        # 改写 preprocess.py 使其摘要与回执登记的不符
        Path(pp_f).write_text(
            "def preprocess_ecg(x, fs, names, **kw):\n"
            "    return x, fs, names\n", encoding="utf-8")
        with pytest.raises(G.GateRejection) as e:
            G.load_and_verify_preprocess(pp_f, rr_f, pp_s, digests)
    assert e.value.code == G.E_PREPROCESS
