"""p01b-ecg 返工任务第 1 轮（TASK_FIX1.md 口径更正 + 条目 1-20）回归测试。

先按任务书给出的输入编写并在未修复代码上验证失败（TDD RED），再实施修复。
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
from analysis import decode, gate as G, predictor, qtgate, reporting, roster as R, stats, summarize, synth
from analysis.spec import load_spec, trial_spec
from conftest import CIPA_SUBJECTS, DMM_SUBJECTS, read_json, rebind_root, write_json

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


# ---------- 1. CRITICAL：零方差精确判断（18 个 0.1）+ sd=0 不留数值区间 ----------

def test_fix1_item1_zero_variance_primary_18_point_1():
    """条目 1a：18 个完全相同的 0.1 -> 精确零方差，主裁决不可判定，区间不得留数值。"""
    s = stats.summarize_paired([0.1] * 18, SPEC)
    assert s.decision == "不可判定"
    assert not s.estimable and not s.adjudicable
    assert "zero_variance" in s.fail_reasons
    assert math.isnan(s.ci_low) and math.isnan(s.ci_high)


def test_fix1_item1_zero_variance_precision_18_point_1():
    """条目 1b：18 个 0.1 -> ECGCIPA 精度栏填“不可估”，半宽 NaN。"""
    hw, verdict, ok = stats.summarize_precision([0.1] * 18, SPEC)
    assert verdict == "不可估"
    assert not ok
    assert math.isnan(hw)


def test_fix1_item1_zero_variance_qt_18_point_1():
    """条目 1c：18 个 0.1 -> QT 闸门不可估且暂停，区间不得留数值。"""
    r = stats.qt_gate_evaluate([0.1] * 18, SPEC)
    assert r.status == "not_estimable"
    assert r.unlocked is False
    assert r.reason == "zero_variance"
    assert math.isnan(r.ci_low) and math.isnan(r.ci_high)


# ---------- 2. CRITICAL：WFDB 零点解析（独立手写头文件，不用生成器） ----------

def _hand_hea(rec_name, fmt, gain_field, adc_res, adc_zero, n_samples=10):
    leads = ["I", "II", "III", "AVR", "AVL", "AVF",
             "V1", "V2", "V3", "V4", "V5", "V6"]
    lines = [f"{rec_name} 12 1000 {n_samples}"]
    for lb in leads:
        lines.append(
            f"{rec_name}.dat {fmt} {gain_field} {adc_res} {adc_zero} 0 0 0 {lb}")
    return ("\n".join(lines) + "\n").encode("ascii")


def test_fix1_item2_wfdb_fmt16_paren_baseline():
    """条目 2a：fmt 16, 100(50)/mV, res=16, adc_zero=0, digital=150 -> 1.000 mV。"""
    hea = _hand_hea("h1", "16", "100(50)/mV", 16, 0, n_samples=4)
    dat = np.full((4, 12), 150, dtype="<i2").tobytes()
    x, fs, names = decode.decode_record(hea, dat)
    assert np.allclose(x, 1.0, atol=1e-12), f"got {x[0, 0]}"


def test_fix1_item2_wfdb_fmt16_adc_zero_without_paren():
    """条目 2b：fmt 16, 100/mV, res=16, adc_zero=50, digital=150 -> 1.000 mV。"""
    hea = _hand_hea("h2", "16", "100/mV", 16, 50, n_samples=4)
    dat = np.full((4, 12), 150, dtype="<i2").tobytes()
    x, fs, names = decode.decode_record(hea, dat)
    assert np.allclose(x, 1.0, atol=1e-12), f"got {x[0, 0]}"


def test_fix1_item2_wfdb_fmt32_uv_paren_baseline():
    """条目 2c：fmt 32, 2(100)/uV, res=32, adc_zero=0, digital=2100 -> 1.000 mV。"""
    hea = _hand_hea("h3", "32", "2(100)/uV", 32, 0, n_samples=4)
    dat = np.full((4, 12), 2100, dtype="<i4").tobytes()
    x, fs, names = decode.decode_record(hea, dat)
    assert np.allclose(x, 1.0, atol=1e-12), f"got {x[0, 0]}"


# ---------- 3. CRITICAL：qt_gate 必须核对冻结 roster 回执，且读之前过滤名单外行 ----------

def test_fix1_item3_qt_gate_requires_roster_receipt(tmp_path, synth_inputs):
    """条目 3a：工作区无 roster 回执时，qt_gate --with-qt 必须拒绝。"""
    work = tmp_path / "no_roster_work"
    p = _run_cli([
        "--synthetic", "--stage", "qt_gate", "--with-qt",
        "--work", str(work),
        "--ecgdmmld-clinical", str(synth_inputs["dmm_csv"]),
        "--ecgcipa-clinical", str(synth_inputs["adeg_csv"]),
        "--ecgcipa-adsl", str(synth_inputs["adsl_csv"]),
    ])
    assert p.returncode != 0
    assert "E_STAGE" in p.stderr or "E_PROVENANCE" in p.stderr


def test_fix1_item3_qt_gate_filters_before_parsing_outside_rows(tmp_path):
    """条目 3b：90 条候选 + 1 条窗口外记录（RR/QT 放不可解析毒值），
    read_clinical_csv_filtered 读之前过滤，名单外行从未解析进内存。"""
    df = synth.dmmld_clinical_rows(["101", "102", "103"])  # 3*2*5*3 = 90 条
    extra = df.iloc[[0]].copy()
    extra["EGREFID"] = "OUTSIDE_999"
    extra["TPT"] = 24.0
    extra["RR"] = "POISON_NOT_A_FLOAT"
    extra["QT"] = "POISON_NOT_A_FLOAT"
    df_all = pd.concat([df, extra], ignore_index=True)
    csv_path = tmp_path / "dmm_with_outside.csv"
    df_all.to_csv(csv_path, index=False)

    allowed = set(df["EGREFID"].astype(str))
    out = R.read_clinical_csv_filtered(
        None, csv_path, T_DMM["qt_columns"],
        allowed_record_ids=allowed, record_col="EGREFID", mode="synthetic")
    assert len(out) == 90
    assert "OUTSIDE_999" not in set(out["EGREFID"].astype(str))


# ---------- 4. CRITICAL：真实模式 age_inference 禁用合成预测器、无波形/无权重拒绝 ----------

def test_fix1_item4_real_age_inference_refuses_without_weights_or_waves(
        tmp_path, trust_root, synth_inputs):
    """条目 4：真实模式 age_inference 绝不使用 SyntheticFeaturePredictor，
    不给波形目录/无真实权重时必须拒绝且不写成功回执。"""
    work = tmp_path / "w_real"
    # 先跑真实 roster 和真实 qt_gate
    p_r = _run_cli([
        "--real", "--stage", "roster",
        "--root-digest", str(trust_root["root_digest"]),
        "--release", str(trust_root["release"]),
        "--manifest", str(trust_root["manifest"]),
        "--input-root", str(synth_inputs["input_dir"]),
        "--work", str(work),
    ])
    assert p_r.returncode == 0, p_r.stderr
    p_q = _run_cli([
        "--real", "--stage", "qt_gate", "--with-qt",
        "--root-digest", str(trust_root["root_digest"]),
        "--release", str(trust_root["release"]),
        "--manifest", str(trust_root["manifest"]),
        "--input-root", str(synth_inputs["input_dir"]),
        "--work", str(work),
    ])
    assert p_q.returncode == 0, p_q.stderr

    # 真实模式 age_inference 无波形目录 & 无权重 -> 必须拒绝，不写 age_inference_receipt
    p_a = _run_cli([
        "--real", "--stage", "age_inference",
        "--root-digest", str(trust_root["root_digest"]),
        "--release", str(trust_root["release"]),
        "--manifest", str(trust_root["manifest"]),
        "--input-root", str(synth_inputs["input_dir"]),
        "--work", str(work),
    ])
    assert p_a.returncode != 0
    assert not (work / "stages" / "age_inference_receipt.json").exists()


# ---------- 5. CRITICAL：放行批准清单与命令行 --manifest 比对 ----------

def test_fix1_item5_cli_swapped_manifest_rejected(
        tmp_path, trust_root, synth_inputs):
    """条目 5：命令行另给不同路径的 --manifest 必须拒绝。"""
    other = tmp_path / "other_manifest.json"
    other.write_text(trust_root["manifest"].read_text(encoding="utf-8"),
                     encoding="utf-8")
    p = _run_cli([
        "--real", "--stage", "roster",
        "--root-digest", str(trust_root["root_digest"]),
        "--release", str(trust_root["release"]),
        "--manifest", str(other),
        "--input-root", str(synth_inputs["input_dir"]),
        "--work", str(tmp_path / "w_swap"),
    ])
    assert p.returncode != 0
    assert "E_MANIFEST_HASH" in p.stderr


# ---------- 6. CRITICAL：遗留上一轮回执拒绝 & record_values.json 缺失拒绝 ----------

def test_fix1_item6_stale_receipt_from_previous_run_rejected(
        tmp_path, trust_root, synth_inputs):
    """条目 6a：遗留上一轮（不同 run_id）的 qt_gate_receipt 必须拒绝。"""
    work = tmp_path / "w_stale"
    p_r = _run_cli([
        "--real", "--stage", "roster",
        "--root-digest", str(trust_root["root_digest"]),
        "--release", str(trust_root["release"]),
        "--manifest", str(trust_root["manifest"]),
        "--input-root", str(synth_inputs["input_dir"]),
        "--work", str(work),
    ])
    assert p_r.returncode == 0, p_r.stderr
    p_q = _run_cli([
        "--real", "--stage", "qt_gate", "--with-qt",
        "--root-digest", str(trust_root["root_digest"]),
        "--release", str(trust_root["release"]),
        "--manifest", str(trust_root["manifest"]),
        "--input-root", str(synth_inputs["input_dir"]),
        "--work", str(work),
    ])
    assert p_q.returncode == 0, p_q.stderr

    # 模拟新一轮放行（run_id 改为 test-run-2）但工作区遗留了 test-run-1 的回执
    rel = read_json(trust_root["release"])
    rel["run_id"] = "test-run-2"
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    p_inf = _run_cli([
        "--real", "--stage", "age_inference",
        "--root-digest", str(trust_root["root_digest"]),
        "--release", str(trust_root["release"]),
        "--manifest", str(trust_root["manifest"]),
        "--input-root", str(synth_inputs["input_dir"]),
        "--work", str(work),
    ])
    assert p_inf.returncode != 0
    assert "E_PROVENANCE" in p_inf.stderr


def test_fix1_item6_missing_record_values_rejected(tmp_path, synth_inputs):
    """条目 6b：analyze 时 record_values.json 缺失必须拒绝，不得默认为空。"""
    work = tmp_path / "w_missing_rv"
    # 跑完合成 roster + qt_gate，手工留一个 age_inference_receipt 但不放 record_values.json
    base_args = [
        "--synthetic", "--work", str(work),
        "--ecgdmmld-clinical", str(synth_inputs["dmm_csv"]),
        "--ecgdmmld-records", str(synth_inputs["dmm_rec_csv"]),
        "--ecgdmmld-sha256sums", str(synth_inputs["dmm_sums_txt"]),
        "--ecgcipa-clinical", str(synth_inputs["adeg_csv"]),
        "--ecgcipa-adsl", str(synth_inputs["adsl_csv"]),
        "--ecgcipa-records", str(synth_inputs["cipa_rec_csv"]),
        "--ecgcipa-sha256sums", str(synth_inputs["cipa_sums_txt"]),
    ]
    assert _run_cli(base_args + ["--stage", "roster"]).returncode == 0
    assert _run_cli(base_args + ["--stage", "qt_gate", "--with-qt"]).returncode == 0
    # 写入一个假的 age_inference 回执但缺少 record_values.json
    write_json(work / "stages" / "age_inference_receipt.json", {
        "artifact_type": "age_inference_receipt",
        "stage": "age_inference",
        "committed": True,
        "mode": "synthetic",
        "run_id": "synthetic",
        "records_predicted": 1,
        "qc": {},
    })
    p = _run_cli(base_args + ["--stage", "analyze"])
    assert p.returncode != 0
    assert "E_PROVENANCE" in p.stderr or "E_STAGE" in p.stderr


# ---------- 7. HIGH：ECGDMMLD 同治疗期内基线和窗口复用同一条 ECG 停止 ----------

def test_fix1_item7_dmmld_same_period_reused_ecg_stops():
    """条目 7：30 个位置 29 个唯一编号（同人同期基线与窗口复用同一 EGREFID）必须停止。"""
    df = synth.dmmld_clinical_rows(["101"])  # 2 期 × 5 点 × 3 = 30 行
    base_id = df[(df["TRTA"] == "Dofetilide") & (df["TPT"] == -0.5)]["EGREFID"].iloc[0]
    win_idx = df[(df["TRTA"] == "Dofetilide") & (df["TPT"] == 6.5)].index[0]
    df.loc[win_idx, "EGREFID"] = base_id
    assert df["EGREFID"].nunique() == 29
    with pytest.raises(R.TrialStopError) as e:
        R.build_roster_ecgdmmld(df, T_DMM)
    assert e.value.code == R.E_ROSTER_CONFLICT


# ---------- 8. HIGH：ECGDMMLD 流程表分母（3 名随机化 -> 1 可配对 -> 1 完整）+ 序列/访视 ----------

def test_fix1_item8_dmmld_flow_table_denominators_and_first_fail():
    """条目 8：3 名随机化（S1 两期完整、S2 仅非目标治疗、S3 仅活性期）
    -> 随机化 3、元数据可配对 1、最终完整 1；每人都有首个失败原因。"""
    df1 = synth.dmmld_clinical_rows(["S1"])
    df2 = synth.dmmld_clinical_rows(["S2"])
    df2["EGREFID"] = "S2_" + df2["EGREFID"].astype(str)
    df2["TRTA"] = "Moxifloxacin"  # 非目标治疗
    df3 = synth.dmmld_clinical_rows(["S3"])
    df3["EGREFID"] = "S3_" + df3["EGREFID"].astype(str)
    df3 = df3[df3["TRTA"] == "Dofetilide"].copy()  # 仅活性期
    df_all = pd.concat([df1, df2, df3], ignore_index=True)

    r = R.build_roster_ecgdmmld(df_all, T_DMM)
    qc = {i: (True, "") for ids in r["record_ids"] for i in ids}
    rq = summarize.apply_qc(r, qc)
    all_subj = sorted(df_all["RANDID"].astype(str).unique())
    flow, status = summarize.flow_table(rq, T_DMM, extra_subjects=all_subj)
    assert flow["randomized_subjects"] == 3
    assert flow["metadata_pairable_subjects"] == 1
    assert flow["complete_subjects"] == 1
    assert "checksum_verified_records" in flow
    st = status.set_index("subject")
    assert bool(st.loc["S1", "complete"]) is True
    assert bool(st.loc["S2", "complete"]) is False and st.loc["S2", "first_fail_reason"]
    assert bool(st.loc["S3", "complete"]) is False and st.loc["S3", "first_fail_reason"]
    # §3.6 序列与访视表
    rand_meta = R.extract_randomized_meta(df_all, "ecgdmmld", T_DMM)
    sv = summarize.sequence_visit_table(status, rand_meta, "ecgdmmld")
    assert int(sv["n_randomized"].sum()) == 3
    assert int(sv["n_included"].sum()) == 1
    assert int(sv["n_missing"].sum()) == 2


# ---------- 9. HIGH：ECGCIPA 候选资格四处漏洞 ----------

def test_fix1_item9_cipa_cross_period_egrefid_stops():
    """条目 9a：同一 EGREFID 出现在两期（54 位置 53 唯一）必须停止。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])
    p1_id = adeg[(adeg["APERIOD"] == 1) & (adeg["DTYPE"] == "")]["EGREFID"].iloc[0]
    p2_mask = (adeg["APERIOD"] == 2) & (adeg["DTYPE"] == "") & (adeg["ATPT"] == "-1 hrs") & (adeg["EGREPNUM"] == 1)
    adeg.loc[p2_mask, "EGREFID"] = p1_id
    with pytest.raises(R.TrialStopError) as e:
        R.build_roster_ecgcipa(adeg, adsl, T_CIPA)
    assert e.value.code == R.E_ROSTER_CONFLICT


def test_fix1_item9_cipa_medians_mapping_rejected_in_roster():
    """条目 9b：映射指向 medians/ 在正式 build_roster_ecgcipa 中必须拒绝。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])
    ids = sorted(set(adeg["EGREFID"]) - {""})
    rmap = {i: f"raw/201/{i}" for i in ids}
    rmap[ids[0]] = f"medians/201/{ids[0]}"
    with pytest.raises(R.TrialStopError) as e:
        R.build_roster_ecgcipa(adeg, adsl, T_CIPA, records_map=rmap)
    assert e.value.code == R.E_ROSTER_CONFLICT


def test_fix1_item9_cipa_exact_duplicate_raw_row_stops():
    """条目 9c：原始行完全重复（同 EGREFID 同 PARAMCD）不得静默去重，必须停止。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])
    dup_row = adeg[adeg["DTYPE"] == ""].iloc[[0]].copy()
    adeg2 = pd.concat([adeg, dup_row], ignore_index=True)
    with pytest.raises(R.TrialStopError) as e:
        R.build_roster_ecgcipa(adeg2, adsl, T_CIPA)
    assert e.value.code == R.E_ROSTER_CONFLICT


def test_fix1_item9_cipa_conflicting_trta_on_later_paramcd_stops():
    """条目 9d：同一波形后一个 PARAMCD 行上的冲突 TRTA 必须在去重前发现并停止。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])
    first_id = adeg[adeg["DTYPE"] == ""]["EGREFID"].iloc[0]
    later_idx = adeg[(adeg["EGREFID"] == first_id) & (adeg["PARAMCD"] == "RR")].index[0]
    adeg.loc[later_idx, "TRTA"] = "Moxifloxacin"
    with pytest.raises(R.TrialStopError) as e:
        R.build_roster_ecgcipa(adeg, adsl, T_CIPA)
    assert e.value.code == R.E_ROSTER_CONFLICT


# ---------- 10. HIGH：发布者 RECORDS 原格式 + CiPA SHA256SUMS 核对 ----------

def test_fix1_item10_publisher_records_raw_format(tmp_path):
    """条目 10a：发布者 RECORDS 是无表头逐行 raw/<subject>/<id> 格式。"""
    p = tmp_path / "RECORDS"
    p.write_text("raw/101/E00001\nraw/101/E00002\n", encoding="utf-8")
    m = R.load_records_table(p)
    assert m == {"E00001": "raw/101/E00001", "E00002": "raw/101/E00002"}


def test_fix1_item10_cipa_missing_from_sha256sums_refuses_roster(
        tmp_path, synth_inputs):
    """条目 10b：CiPA 校验表里缺少名单记录时，正式 roster 必须拒绝输出名单。"""
    bad_sums = tmp_path / "empty_cipa_sums.txt"
    bad_sums.write_text("0" * 64 + "  raw/cipa/OTHER.hea\n", encoding="utf-8")
    work = tmp_path / "w_bad_cipa_sums"
    p = _run_cli([
        "--synthetic", "--stage", "roster", "--work", str(work),
        "--ecgdmmld-clinical", str(synth_inputs["dmm_csv"]),
        "--ecgdmmld-records", str(synth_inputs["dmm_rec_csv"]),
        "--ecgdmmld-sha256sums", str(synth_inputs["dmm_sums_txt"]),
        "--ecgcipa-clinical", str(synth_inputs["adeg_csv"]),
        "--ecgcipa-adsl", str(synth_inputs["adsl_csv"]),
        "--ecgcipa-records", str(synth_inputs["cipa_rec_csv"]),
        "--ecgcipa-sha256sums", str(bad_sums),
    ])
    assert p.returncode != 0
    assert "E_CHECKSUM" in p.stderr
    assert not (work / "roster" / "roster_ecgcipa.csv").exists()


# ---------- 11. HIGH：缺预测值停止试验，不让完整人数与统计人数不一致 ----------

def test_fix1_item11_missing_prediction_stops_trial():
    """条目 11：QC 全部通过的完整受试者缺预测值 -> 属于产物缺失，抛 TrialStopError。"""
    df = synth.dmmld_clinical_rows(["101"])
    r = R.build_roster_ecgdmmld(df, T_DMM)
    qc = {i: (True, "") for ids in r["record_ids"] for i in ids}
    # 故意空预测值字典
    with pytest.raises(R.TrialStopError) as e:
        summarize.trial_pipeline(r, qc, {}, T_DMM)
    assert e.value.code == "E_PREDICTION_MISSING"


# ---------- 12. HIGH：非有限值不静默删掉，三处一律不可估 ----------

def test_fix1_item12_nonfinite_not_silently_dropped():
    """条目 12：18 个交替 0、1 加一个 Inf -> 主裁决不可判定；
    精度栏不可估；QT 差 [55,60,65,Inf] -> 不可估并暂停。"""
    d19 = [0.0, 1.0] * 9 + [float("inf")]
    s = stats.summarize_paired(d19, SPEC)
    assert s.decision == "不可判定"
    assert not s.estimable and not s.adjudicable
    assert "nonfinite_difference" in s.fail_reasons

    hw, verdict, ok = stats.summarize_precision(d19, SPEC)
    assert verdict == "不可估" and not ok and math.isnan(hw)

    q = stats.qt_gate_evaluate([55.0, 60.0, 65.0, float("inf")], SPEC)
    assert q.status == "not_estimable"
    assert q.unlocked is False
    assert q.reason == "nonfinite_difference"


# ---------- 13. HIGH：冻结预处理无条件由 I、II 重建 III/AVR/AVL/AVF ----------

def test_fix1_item13_preprocess_unconditionally_reconstructs_limb_leads():
    """条目 13：完整 12 导联，I=1、II=2、输入 III=7 -> 重建后 III=II-I=1，
    两倍缩放后中间稳态约 2.0（绝非约 14.0）。"""
    names = ["DI", "DII", "DIII", "AVR", "AVL", "AVF",
             "V1", "V2", "V3", "V4", "V5", "V6"]
    x = np.zeros((12, 10000), dtype=np.float64)
    x[0, :] = 1.0  # I
    x[1, :] = 2.0  # II
    x[2, :] = 7.0  # 输入 III（应被无条件覆盖为 II - I = 1.0）
    x[3, :] = 9.0  # 输入 AVR（应被覆盖为 -(1+2)/2 = -1.5）
    x[4, :] = 9.0  # 输入 AVL（应被覆盖为 1 - 2/2 = 0.0）
    x[5, :] = 9.0  # 输入 AVF（应被覆盖为 2 - 1/2 = 1.5）
    y = predictor.preprocess_lima(x, 1000.0, names, SPEC)
    # 取远离边缘补零/重采样过渡区的中心区 [500:3500]
    assert float(np.mean(y[2, 500:3500])) == pytest.approx(2.0, abs=0.05)
    assert float(np.mean(y[3, 500:3500])) == pytest.approx(-3.0, abs=0.05)
    assert float(np.mean(y[4, 500:3500])) == pytest.approx(0.0, abs=0.05)
    assert float(np.mean(y[5, 500:3500])) == pytest.approx(3.0, abs=0.05)


# ---------- 14. HIGH：验收记录 code_files 接入执行代码核对 + 空集拒签 ----------

def test_fix1_item14_acceptance_refuses_empty_code_files(tmp_path):
    """条目 14a：验收签发器缺少 --code-files 时必须非零退出、不签发。"""
    req = tmp_path / "req.json"
    write_json(req, {"nodeids": ["analysis/tests/test_a.py::test_one"]})
    j = tmp_path / "j.xml"
    j.write_text(
        '<?xml version="1.0"?><testsuite tests="1">'
        '<testcase classname="analysis/tests/test_a.py" name="test_one"/>'
        '</testsuite>', encoding="utf-8")
    out = tmp_path / "acc.json"
    p = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-c",
         BOOT % "analysis.acceptance",
         "--required-tests", str(req), "--junitxml", str(j),
         "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN, env=_env())
    assert p.returncode != 0
    assert not out.exists()


def test_fix1_item14_gate_checks_acceptance_code_files_match(trust_root):
    """条目 14b：验收记录中的 code_files 与放行批准执行代码集合不等 -> E_CODE_SET。"""
    acc = read_json(trust_root["acceptance"])
    first_k = next(iter(acc["code_files"]))
    acc["code_files"][first_k] = "0" * 64
    write_json(trust_root["acceptance"], acc)
    rel = read_json(trust_root["release"])
    rel["acceptance_sha256"] = G.sha256_file(trust_root["acceptance"])
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(
            root_digest_file=trust_root["root_digest"],
            release_file=trust_root["release"],
            stage="roster",
            code_files=cli_mod._code_files(SPEC),
        )
    assert e.value.code == G.E_CODE_SET


# ---------- 15. HIGH：analyze 输出目录脏时拒绝，不提前写 subject_status_*.csv ----------

def test_fix1_item15_analyze_dirty_dir_writes_no_subject_status(
        tmp_path, trust_root, synth_inputs):
    """条目 15：正式 analyze 遇输出目录非空拒绝时，work 目录下不得留下
    subject_status_*.csv 或任何本次结果文件。"""
    work = tmp_path / "w_dirty"
    assert _run_cli([
        "--real", "--stage", "roster",
        "--root-digest", str(trust_root["root_digest"]),
        "--release", str(trust_root["release"]),
        "--manifest", str(trust_root["manifest"]),
        "--input-root", str(synth_inputs["input_dir"]),
        "--work", str(work),
    ]).returncode == 0
    assert _run_cli([
        "--real", "--stage", "qt_gate", "--with-qt",
        "--root-digest", str(trust_root["root_digest"]),
        "--release", str(trust_root["release"]),
        "--manifest", str(trust_root["manifest"]),
        "--input-root", str(synth_inputs["input_dir"]),
        "--work", str(work),
    ]).returncode == 0
    (work / "analyze").mkdir(parents=True)
    (work / "analyze" / "stale.csv").write_text("old\n", encoding="utf-8")
    p = _run_cli([
        "--real", "--stage", "analyze",
        "--root-digest", str(trust_root["root_digest"]),
        "--release", str(trust_root["release"]),
        "--manifest", str(trust_root["manifest"]),
        "--input-root", str(synth_inputs["input_dir"]),
        "--work", str(work),
    ])
    assert p.returncode != 0
    assert "E_OUTPUT_DIRTY" in p.stderr
    assert not list(work.glob("subject_status_*.csv"))
    assert not (work / "analyze" / "_completion.json").exists()


# ---------- 16. HIGH：程序自带未实现承诺阻塞清单 ----------

def test_fix1_item16_builtin_unimplemented_promises_block_formal_analyze(
        tmp_path, trust_root, monkeypatch):
    """条目 16：即使放行记录 pending_items=[]，程序内置未实现清单非空时
    正式 analyze 必须自动拒绝 E_STAGE_PENDING。"""
    monkeypatch.setattr(
        G, "BUILTIN_BLOCKING_PROMISES",
        {"analyze": [{"name": "simulated_unimplemented_promise"}]})
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(
            root_digest_file=trust_root["root_digest"],
            release_file=trust_root["release"],
            stage="analyze",
            code_files=cli_mod._code_files(SPEC),
        )
    assert e.value.code == G.E_STAGE_PENDING


# ---------- 18. MEDIUM：合成模式 ADSL 列白名单 + 读取观察器 ----------

def test_fix1_item18_synthetic_adsl_uses_whitelist_observer(
        tmp_path, synth_inputs, monkeypatch):
    """条目 18：合成模式读取 ADSL 也只按白名单读列（用读取观察器断言 usecols）。"""
    adsl_df = pd.read_csv(synth_inputs["adsl_csv"])
    adsl_df["AGE"] = "POISON_AGE"
    adsl_df["AVAL"] = "POISON_AVAL"
    bad_adsl = tmp_path / "adsl_poison.csv"
    adsl_df.to_csv(bad_adsl, index=False)

    seen_usecols = []
    orig_read_csv = pd.read_csv

    def spy_read_csv(filepath, *a, **kw):
        if isinstance(filepath, (str, Path)) and \
                Path(filepath).resolve() == bad_adsl.resolve():
            seen_usecols.append(kw.get("usecols"))
        return orig_read_csv(filepath, *a, **kw)

    monkeypatch.setattr(pd, "read_csv", spy_read_csv)

    args = type("A", (), {
        "stage": "roster",
        "ecgdmmld_clinical": str(synth_inputs["dmm_csv"]),
        "ecgdmmld_records": str(synth_inputs["dmm_rec_csv"]),
        "ecgdmmld_sha256sums": str(synth_inputs["dmm_sums_txt"]),
        "ecgcipa_clinical": str(synth_inputs["adeg_csv"]),
        "ecgcipa_adsl": str(bad_adsl),
        "ecgcipa_records": str(synth_inputs["cipa_rec_csv"]),
        "ecgcipa_sha256sums": str(synth_inputs["cipa_sums_txt"]),
        "with_qt": False,
    })()
    cli_mod._load_roster(None, SPEC, mode="synthetic", args=args)
    assert len(seen_usecols) == 1
    assert set(seen_usecols[0]) == set(T_CIPA["adsl_columns"])
    assert "AGE" not in seen_usecols[0] and "AVAL" not in seen_usecols[0]


def test_fix1_item18_selector_cli_never_reads_interval_columns(
        tmp_path, synth_inputs, monkeypatch):
    """条目 17/18：用读取观察器证明正式入口 _clinical_for_trial 在 roster 阶段
    只传 structural_columns，绝不读取 RR/QT 等间期列。"""
    seen_usecols = []
    orig_read_csv = pd.read_csv

    def spy_read_csv(filepath, *a, **kw):
        if isinstance(filepath, (str, Path)) and \
                Path(filepath).resolve() == synth_inputs["dmm_csv"].resolve():
            seen_usecols.append(list(kw.get("usecols") or []))
        return orig_read_csv(filepath, *a, **kw)

    monkeypatch.setattr(pd, "read_csv", spy_read_csv)
    args = type("A", (), {
        "stage": "roster",
        "ecgdmmld_clinical": str(synth_inputs["dmm_csv"]),
        "with_qt": False,
    })()
    df = cli_mod._clinical_for_trial(None, SPEC, "ecgdmmld",
                                     mode="synthetic", args=args)
    assert len(seen_usecols) == 1
    assert set(seen_usecols[0]) == set(T_DMM["structural_columns"])
    assert "RR" not in seen_usecols[0] and "QT" not in seen_usecols[0]
    assert "RR" not in df.columns and "QT" not in df.columns


# ---------- 19. MEDIUM：QT 下限恰等于 0 的精确输入 ----------

def test_fix1_item19_qt_lower_bound_exactly_zero():
    """条目 19：三个差值给出精确 ci_low == 0.0，严格 L>0 判定暂停。"""
    d = [1.4841377117503303, 2.4841377117503303, 3.4841377117503303]
    r = stats.qt_gate_evaluate(d, SPEC)
    assert r.status == "estimated"
    assert r.ci_low == 0.0
    assert r.unlocked is False
    assert r.reason == "lower_bound_not_above_zero"


# ---------- 20. MEDIUM：晨间 1.5-3h 对照数值 + 个体差值分布图 ----------

def test_fix1_item20_morning_window_control_and_individual_plot(tmp_path):
    """条目 20：晨间 1.5-3h 对照按同管线单列计算数值，且生成个体差值分布图 PNG。"""
    # 造 3 人同时含主窗口(6.5-8)与晨间窗口(1.5-3)的临床数据
    base_df = synth.dmmld_clinical_rows(["101", "102", "103"])
    morn_rows = []
    rec_n = 9000
    for s in ("101", "102", "103"):
        for per in ("Dofetilide", "Placebo"):
            for tpt in (1.5, 2.0, 2.5, 3.0):
                for k in range(3):
                    rec_n += 1
                    row = base_df.iloc[0].to_dict()
                    row.update({"EGREFID": f"M{rec_n}", "RANDID": s,
                                "TRTA": per, "TPT": tpt, "BASELINE": "N"})
                    morn_rows.append(row)
    df_all = pd.concat([base_df, pd.DataFrame(morn_rows)], ignore_index=True)

    r_morn = R.build_roster_ecgdmmld_morning(df_all, T_DMM)
    assert len(r_morn) == 3 * 2 * 5  # 3人×2期×(1基线+4晨间点)
    qc = {i: (True, "") for ids in r_morn["record_ids"] for i in ids}
    # 设多菲利特晨间窗口=3, 基线=1; 安慰剂晨间窗口=2, 基线=1 -> D_i = (3-1)-(2-1)=1
    vals = {}
    for idx, row in r_morn.iterrows():
        s_off = {"101": 0.0, "102": 0.5, "103": -0.5}[row["subject"]]
        for rid in row["record_ids"]:
            if row["period_label"] == "Dofetilide" and row["point_kind"] == "window":
                vals[rid] = 3.0 + s_off
            elif row["period_label"] == "Placebo" and row["point_kind"] == "window":
                vals[rid] = 2.0
            else:
                vals[rid] = 1.0
    morn_spec = dict(T_DMM, window_tpts=T_DMM["morning_window_tpts"])
    flow, st, d_morn, _, _ = summarize.trial_pipeline(r_morn, qc, vals, morn_spec)
    assert flow["complete_subjects"] == 3
    assert d_morn["101"] == pytest.approx(1.0)
    assert d_morn["102"] == pytest.approx(1.5)
    assert d_morn["103"] == pytest.approx(0.5)

    # 个体差值分布图渲染
    png_path = tmp_path / "ind_diff.png"
    reporting.render_individual_diff_plot(d_morn, "ecgdmmld", png_path)
    assert png_path.is_file() and png_path.stat().st_size > 1000


# ---------- 口径更正：ECGDMMLD 有效暂停不阻止 ECGCIPA ----------

def test_fix1_qt_pause_does_not_block_ecgcipa(tmp_path):
    """方案口径更正：ECGDMMLD 有效暂停不阻止 ECGCIPA 的 age_inference 与 analyze。"""
    # 构造 3 人 ECGDMMLD（qt_active_extra=0 -> 有效 pause）+ 2 人 ECGCIPA + 全尺寸波形
    dmm_df = synth.dmmld_clinical_rows(["101", "102", "103"], qt_active_extra=0.0)
    cipa_adeg = synth.cipa_adeg_rows(["201", "202"])
    cipa_adsl = synth.cipa_adsl_rows(["201", "202"])
    inp = tmp_path / "inp"
    inp.mkdir()
    dmm_csv = inp / "dmm.csv"; dmm_df.to_csv(dmm_csv, index=False)
    adeg_csv = inp / "adeg.csv"; cipa_adeg.to_csv(adeg_csv, index=False)
    adsl_csv = inp / "adsl.csv"; cipa_adsl.to_csv(adsl_csv, index=False)

    dmm_ids = dmm_df["EGREFID"].tolist()
    cipa_ids = sorted(set(cipa_adeg["EGREFID"]) - {""})
    # 仅需 cipa 全尺寸波形（1000Hz, 10000点）验证 ECGCIPA 不被 ECGDMMLD 暂停阻塞
    dmm_rec, dmm_w, dmm_s = synth.records_and_sums(dmm_ids, prefix="raw/dmm")
    cipa_rec, cipa_w, cipa_s = synth.records_and_sums(
        cipa_ids, prefix="raw/cipa", full_ids=cipa_ids)
    dmm_rec_p = inp / "dmm_rec"; dmm_rec_p.write_text("\n".join(dmm_rec["relpath"]) + "\n", encoding="utf-8")
    cipa_rec_p = inp / "cipa_rec"; cipa_rec_p.write_text("\n".join(cipa_rec["relpath"]) + "\n", encoding="utf-8")
    dmm_s_p = inp / "dmm_s.txt"; dmm_s_p.write_text(dmm_s, encoding="utf-8")
    cipa_s_p = inp / "cipa_s.txt"; cipa_s_p.write_text(cipa_s, encoding="utf-8")
    wdir = tmp_path / "waves"
    for rel, b in {**dmm_w, **cipa_w}.items():
        p = wdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)

    work = tmp_path / "w_cipa"
    common = [
        "--synthetic", "--work", str(work),
        "--ecgdmmld-clinical", str(dmm_csv),
        "--ecgdmmld-records", str(dmm_rec_p),
        "--ecgdmmld-sha256sums", str(dmm_s_p),
        "--ecgcipa-clinical", str(adeg_csv),
        "--ecgcipa-adsl", str(adsl_csv),
        "--ecgcipa-records", str(cipa_rec_p),
        "--ecgcipa-sha256sums", str(cipa_s_p),
    ]
    assert _run_cli(common + ["--stage", "roster"]).returncode == 0
    assert _run_cli(common + ["--stage", "qt_gate", "--with-qt"]).returncode == 0
    qt_rec = read_json(work / "stages" / "qt_gate_receipt.json")
    assert qt_rec["conclusion"] == "pause"

    # ECGDMMLD 单独跑 age_inference 必须拒绝
    p_dmm = _run_cli(common + ["--stage", "age_inference", "--trials", "ecgdmmld",
                               "--wave-dir", str(wdir)])
    assert p_dmm.returncode != 0
    assert "E_QT_UNLOCK" in p_dmm.stderr

    # ECGCIPA 不被 ECGDMMLD 暂停阻止，顺利完成 age_inference 和 analyze
    p_cipa_inf = _run_cli(common + ["--stage", "age_inference", "--trials", "ecgcipa",
                                    "--wave-dir", str(wdir)])
    assert p_cipa_inf.returncode == 0, p_cipa_inf.stderr
    p_cipa_ana = _run_cli(common + ["--stage", "analyze", "--trials", "ecgcipa"])
    assert p_cipa_ana.returncode == 0, p_cipa_ana.stderr
    assert (work / "analyze" / "statistics.csv").is_file()
