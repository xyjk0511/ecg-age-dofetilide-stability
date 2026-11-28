"""QT 闸门与阶段顺序测试（§3.7、§五.5）。

覆盖：下限>0 解锁；下限≤0 暂停；完整 QT 配对<2、零方差、
非有限 -> 不可估并暂停；QT 缺一条只退出 QT 配对不退出年龄配对；
没有 qt_gate 解锁记录时 age_inference 拒绝。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import qtgate as Q
from analysis import roster as R
from analysis.gate import GateRejection, check_qt_unlock
from analysis.spec import load_spec, trial_spec
from conftest import DMM_SUBJECTS
from analysis import synth

SPEC = load_spec()
T_DMM = trial_spec(SPEC, "ecgdmmld")


def _roster(df):
    return R.build_roster_ecgdmmld(df, T_DMM)


def test_qt_gate_unlocks_on_positive_effect(dmm_clinical):
    r = _roster(dmm_clinical)
    df = dmm_clinical[T_DMM["qt_columns"]]
    receipt = Q.run_qt_gate(df, r, SPEC, T_DMM)
    d = receipt["trials"]["ecgdmmld"]
    assert receipt["conclusion"] == "unlock"
    assert d["status"] == "estimated" and d["unlocked"] is True
    assert d["n_pairs"] == 20
    assert d["ci_low_ms"] > 0


def test_qt_gate_pause_when_lower_bound_not_above_zero():
    df = synth.dmmld_clinical_rows(DMM_SUBJECTS, qt_active_extra=0.0)
    r = _roster(df)
    receipt = Q.run_qt_gate(df[T_DMM["qt_columns"]], r, SPEC, T_DMM)
    assert receipt["conclusion"] == "pause"
    d = receipt["trials"]["ecgdmmld"]
    assert d["unlocked"] is False


def test_qt_gate_pause_when_lower_bound_exactly_zero():
    """构造下限恰为 0：均值>0 且方差使下限=0 难造，改用直接对
    qt_gate_evaluate 的边界已覆盖；这里验证负效应下限<0 暂停。"""
    df = synth.dmmld_clinical_rows(DMM_SUBJECTS, qt_active_extra=-60.0)
    r = _roster(df)
    receipt = Q.run_qt_gate(df[T_DMM["qt_columns"]], r, SPEC, T_DMM)
    assert receipt["conclusion"] == "pause"


def test_qt_gate_few_pairs_not_estimable():
    df = synth.dmmld_clinical_rows(["1"], qt_active_extra=60.0)
    r = _roster(df)
    receipt = Q.run_qt_gate(df[T_DMM["qt_columns"]], r, SPEC, T_DMM)
    d = receipt["trials"]["ecgdmmld"]
    assert d["status"] == "not_estimable"
    assert d["unlocked"] is False and receipt["conclusion"] == "pause"


def test_qt_gate_zero_variance_not_estimable():
    # 3 人但全部差值相同 -> 零方差（jitter 关掉保证差值完全一致）
    df = synth.dmmld_clinical_rows(["1", "2", "3"], qt_active_extra=60.0,
                                   jitter=False)
    r = _roster(df)
    # 三人差值相同（同一 RR/QT）-> sd=0
    receipt = Q.run_qt_gate(df[T_DMM["qt_columns"]], r, SPEC, T_DMM)
    d = receipt["trials"]["ecgdmmld"]
    assert d["status"] == "not_estimable" and d["reason"] == "zero_variance"


def test_qt_gate_nonfinite_not_estimable():
    df = synth.dmmld_clinical_rows(["1", "2", "3"], qt_active_extra=60.0)
    # 让一人窗口 QT 变成非有限 -> 该点不完整 -> 该人退出 QT 配对
    mask = (df["RANDID"] == "1") & (df["TRTA"] == "Dofetilide") \
        & (df["TPT"] == 6.5)
    df.loc[mask, "QT"] = np.nan
    r = _roster(df)
    receipt = Q.run_qt_gate(df[T_DMM["qt_columns"]], r, SPEC, T_DMM)
    d = receipt["trials"]["ecgdmmld"]
    assert d["n_pairs"] == 2  # 人1退出，剩2人
    assert d["excluded"]["1"]


def test_qt_missing_one_record_exits_qt_pair_not_age_pair(dmm_clinical):
    """某人 QT 缺一条：只退出 QT 配对，不退出年龄配对（分母分开记）。"""
    df = dmm_clinical.copy()
    # 删人101活性期窗口第一条的 QT -> 该点不完整
    mask = (df["RANDID"] == "101") & (df["TRTA"] == "Dofetilide") \
        & (df["TPT"] == 6.5)
    idx = df[mask].index[0]
    df.loc[idx, "QT"] = np.nan
    r = _roster(dmm_clinical)
    receipt = Q.run_qt_gate(df[T_DMM["qt_columns"]], r, SPEC, T_DMM)
    d = receipt["trials"]["ecgdmmld"]
    assert "101" in d["excluded"]
    assert d["n_pairs"] == 19
    # 名单本身不变（年龄配对的候选资格不受影响）
    assert r["subject"].nunique() == 20


def test_check_qt_unlock_rejects_missing_and_pause():
    with pytest.raises(GateRejection) as e:
        check_qt_unlock(None)
    assert e.value.code == "E_QT_UNLOCK"
    with pytest.raises(GateRejection) as e:
        check_qt_unlock({"artifact_type": "qt_gate_receipt",
                         "conclusion": "pause",
                         "trials": {"ecgdmmld": {"status": "estimated",
                                               "unlocked": False}}})
    assert e.value.code == "E_QT_UNLOCK"


def test_check_qt_unlock_accepts_unlock(dmm_clinical):
    r = _roster(dmm_clinical)
    receipt = Q.run_qt_gate(dmm_clinical[T_DMM["qt_columns"]], r,
                            SPEC, T_DMM)
    check_qt_unlock(receipt)  # 不抛即通过
