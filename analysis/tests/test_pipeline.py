"""管线与预处理测试（§3.5 流程表、§3.2 估计量、预处理已知答案）。

- apply_qc/flow_table/person_differences 的手算预期；
- 预处理：重采样长度、补零位置、缩放倍数（第一阶段主预处理第 3、4 条）。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import roster as R, summarize
from analysis.predictor import preprocess_lima
from analysis.spec import load_spec, trial_spec
from analysis import synth

SPEC = load_spec()
T_DMM = trial_spec(SPEC, "ecgdmmld")


def test_preprocess_known_answer(spec):
    """预处理已知答案：10000 点 1000Hz -> 4000 点 400Hz，
    居中补零到 4096（前后各 48），乘 scale=2。"""
    x = np.tile(np.linspace(-0.5, 0.5, 10000), (12, 1))
    names = ["DI", "DII", "DIII", "AVR", "AVL", "AVF",
             "V1", "V2", "V3", "V4", "V5", "V6"]
    y = preprocess_lima(x, 1000.0, names, spec)
    assert y.shape == (12, 4096)
    assert y.dtype == np.float32
    # 前 48 点是补零（居中补零 4000->4096）
    assert np.all(y[:, :48] == 0)
    assert np.all(y[:, -48:] == 0)
    # 缩放：resample_poly 的抗混叠滤波有约 7% 纹波，峰峰值在 2×(1±10%)
    assert np.ptp(y[0]) == pytest.approx(2 * np.ptp(x[0]), rel=0.15)


def test_flow_and_differences_known_answer(dmm_clinical):
    r = R.build_roster_ecgdmmld(dmm_clinical, T_DMM)
    qc = {i: (True, "") for ids in r["record_ids"] for i in ids}
    # 预测值：每条记录一个确定值（这里都设 1 -> 各点均值 1 -> D=0）
    values = {i: 1.0 for i in qc}
    flow, status, d, extra, rq = summarize.trial_pipeline(
        r, qc, values, T_DMM)
    assert flow["randomized_subjects"] == 20
    assert flow["complete_subjects"] == 20
    assert all(v == pytest.approx(0.0) for v in d.values())
    # 不同值：活性期 2，安慰剂期 1 -> D_i = (2-2)-(1-1)=0（同一期内
    # 窗口-基线消掉）；改为活性期窗口 5、基线 1，安慰剂期窗口 2、基线 1
    v2 = {}
    for _, row in r.iterrows():
        per = row["period_label"]
        kind = row["point_kind"]
        for rid in row["record_ids"]:
            if per == "Dofetilide":
                v2[rid] = 5.0 if kind == "window" else 1.0
            else:
                v2[rid] = 2.0 if kind == "window" else 1.0
    _, status2, d2, _, _ = summarize.trial_pipeline(r, qc, v2, T_DMM)
    # D = (5-1) - (2-1) = 3
    assert all(v == pytest.approx(3.0) for v in d2.values())


def test_qc_failure_drops_subject(dmm_clinical):
    """一条记录 QC 失败 -> 该点不完整 -> 该受试者退出完整配对。"""
    r = R.build_roster_ecgdmmld(dmm_clinical, T_DMM)
    first_id = r["record_ids"].iloc[0][0]
    qc = {i: (True, "") for ids in r["record_ids"] for i in ids}
    qc[first_id] = (False, "flat_lead")
    values = {i: 1.0 for i in qc}
    flow, status, d, extra, rq = summarize.trial_pipeline(
        r, qc, values, T_DMM)
    subj = r.iloc[0]["subject"]
    row = status[status["subject"] == subj].iloc[0]
    assert not row["complete"]
    assert "QC failed" in row["first_fail_reason"]
    assert subj not in d
    assert flow["complete_subjects"] == 19


def test_first_fail_reason_recorded(dmm_clinical):
    """每人记首个失败原因（§3.5）。"""
    df = dmm_clinical[dmm_clinical["RANDID"].isin(["101", "102"])].copy()
    # 删 101 活性期窗口第一条
    df = df.drop(df[(df["RANDID"] == "101") & (df["TRTA"] == "Dofetilide")
                    & (df["TPT"] == 6.5)].index[0])
    r = R.build_roster_ecgdmmld(df, T_DMM)
    qc = {i: (True, "") for ids in r["record_ids"] for i in ids}
    flow, status, d, extra, rq = summarize.trial_pipeline(
        r, qc, {i: 1.0 for i in qc}, T_DMM)
    row = status[status["subject"] == "101"].iloc[0]
    assert not row["complete"]
    assert row["first_fail_reason"]
    row2 = status[status["subject"] == "102"].iloc[0]
    assert row2["complete"]
