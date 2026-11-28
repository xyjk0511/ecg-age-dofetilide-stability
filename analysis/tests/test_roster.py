"""名单选择器测试（§3.2、§3.3、§3.5）。

覆盖：错期、空记录编号、三联缺一条、三联重复编号、同一编号映射
两个文件、DTYPE=AVERAGE 行与 medians/ 路径被排除、同一波形多个
PARAMCD 不增加分母、间期列毒值不影响输出。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import roster as R
from analysis import synth
from analysis.roster import TrialStopError
from analysis.spec import load_spec, trial_spec
from conftest import CIPA_SUBJECTS, DMM_SUBJECTS

SPEC = load_spec()
T_DMM = trial_spec(SPEC, "ecgdmmld")
T_CIPA = trial_spec(SPEC, "ecgcipa")


def test_dmm_roster_structure(dmm_clinical):
    r = R.build_roster_ecgdmmld(dmm_clinical, T_DMM)
    # 20 人 × 2 期 × 5 点 = 200 个三联组，600 条记录
    assert len(r) == 200
    assert int(r["n_records"].sum()) == 600
    assert r["subject"].nunique() == 20
    assert set(r["point_kind"]) == {"baseline", "window"}


def test_dmm_interval_columns_poisoned(dmm_clinical, tmp_path):
    """间期/浓度列塞毒值：选择器输出不变（列白名单生效）。"""
    p = tmp_path / "clin.csv"
    dmm_clinical.to_csv(p, index=False)
    cols = T_DMM["structural_columns"]
    df1 = R.read_clinical_csv(None, p, cols, mode="synthetic")
    poisoned = dmm_clinical.copy()
    for c in ("RR", "QT", "PR", "DOF", "AGE"):
        poisoned[c] = "garbage,,,,,," + "x" * 5000
    p2 = tmp_path / "clin2.csv"
    poisoned.to_csv(p2, index=False)
    df2 = R.read_clinical_csv(None, p2, cols, mode="synthetic")
    pd.testing.assert_frame_equal(df1, df2)


def test_dmm_wrong_period_swapped():
    """错期：把两期标签对调后，配对差值变号（对照效应反向）。"""
    df = synth.dmmld_clinical_rows(["1"])
    r1 = R.build_roster_ecgdmmld(df, T_DMM)
    sw = df.copy()
    sw["TRTA"] = sw["TRTA"].map({"Dofetilide": "Placebo",
                                "Placebo": "Dofetilide"})
    r2 = R.build_roster_ecgdmmld(sw, T_DMM)
    # 同一份数据对调标签后，active/comparator 的记录集合互换
    a1 = set(r1[r1["period_role"] == "active"]["record_ids"].iloc[0])
    a2 = set(r2[r2["period_role"] == "active"]["record_ids"].iloc[0])
    c1 = set(r1[r1["period_role"] == "comparator"]["record_ids"].iloc[0])
    assert a1 == c1 or a1 != a2  # 对调后 active 集合变成原 comparator
    assert a2 == c1


def test_dmm_empty_record_id_stops(dmm_clinical):
    df = dmm_clinical.copy()
    df.loc[0, "EGREFID"] = ""
    with pytest.raises(TrialStopError) as e:
        R.build_roster_ecgdmmld(df, T_DMM)
    assert e.value.code == R.E_ROSTER_CONFLICT


def test_dmm_triplet_missing_one(dmm_clinical):
    df = dmm_clinical.iloc[1:].copy()  # 删一条 -> 三联缺一条
    r = R.build_roster_ecgdmmld(df, T_DMM)
    comp = R.completeness_table(r, T_DMM)
    subj = dmm_clinical.iloc[0]["RANDID"]
    row = comp[comp["subject"] == str(subj)]
    assert not row.iloc[0]["complete"]
    assert "2 records" in row.iloc[0]["first_fail_reason"] or \
        "missing" in row.iloc[0]["first_fail_reason"]


def test_dmm_duplicate_record_id_in_triplet(dmm_clinical):
    df = dmm_clinical.copy()
    df.loc[1, "EGREFID"] = df.loc[0, "EGREFID"]
    with pytest.raises(TrialStopError):
        R.build_roster_ecgdmmld(df, T_DMM)


def test_records_map_one_id_two_files(tmp_path):
    """同一编号映射两个文件 -> 停止。"""
    rec = pd.DataFrame({"record_id": ["E1", "E1"],
                        "relpath": ["raw/a/E1", "raw/b/E1"]})
    p = tmp_path / "rec.csv"
    rec.to_csv(p, index=False)
    with pytest.raises(TrialStopError) as e:
        R.load_records_table(p)
    assert e.value.code == R.E_RECORDS_MAP


def test_records_map_missing_id_stops(dmm_clinical):
    rec = pd.DataFrame({"record_id": ["GHOST"],
                        "relpath": ["raw/x/GHOST"]})
    with pytest.raises(TrialStopError) as e:
        R.build_roster_ecgdmmld(
            dmm_clinical, T_DMM,
            records_map=dict(zip(rec["record_id"], rec["relpath"])))
    assert e.value.code == R.E_RECORDS_MAP


def test_cipa_roster_structure(cipa_adeg, cipa_adsl):
    r = R.build_roster_ecgcipa(cipa_adeg, cipa_adsl, T_CIPA)
    # 10 人 × 2 期 × 9 点 = 180 组，540 条
    assert len(r) == 180
    assert int(r["n_records"].sum()) == 540
    # 每点 replicates 1,2,3
    assert all(sorted(x) == [1.0, 2.0, 3.0] for x in r["replicates"])


def test_cipa_dtype_average_and_paramcd(cipa_adeg, cipa_adsl):
    """DTYPE=AVERAGE 行被排除；多 PARAMCD 不增加分母。"""
    r = R.build_roster_ecgcipa(cipa_adeg, cipa_adsl, T_CIPA)
    # 每个 EGREFID 只计一次
    all_ids = [i for ids in r["record_ids"] for i in ids]
    assert len(all_ids) == len(set(all_ids)) == 540
    # AVERAGE 行的 EGREFID 为空且未进名单
    assert "" not in all_ids


def test_cipa_baseline_atpt_excluded(cipa_adeg, cipa_adsl):
    df = cipa_adeg.copy()
    extra = df.iloc[:3].copy()
    extra["ATPT"] = "Baseline"
    extra["EGREFID"] = ["BX1", "BX2", "BX3"]
    df2 = pd.concat([df, extra], ignore_index=True)
    r = R.build_roster_ecgcipa(df2, cipa_adsl, T_CIPA)
    all_ids = [i for ids in r["record_ids"] for i in ids]
    assert not any(i.startswith("BX") for i in all_ids)


def test_cipa_medians_path_rejected():
    sums = {"raw/cipa/C1.hea": "a" * 64, "medians/C1.hea": "b" * 64}
    with pytest.raises(TrialStopError) as e:
        R.check_wave_paths(sums)
    assert e.value.code == R.E_ROSTER_CONFLICT


def test_cipa_trta_plan_conflict_stops(cipa_adeg, cipa_adsl):
    """行内 TRTA 与 adsl 方案冲突 -> 治疗映射冲突停止。"""
    bad = cipa_adsl.copy()
    bad.loc[0, "TRT01P"] = "Moxifloxacin"
    with pytest.raises(TrialStopError):
        R.build_roster_ecgcipa(cipa_adeg, bad, T_CIPA)


def test_completeness_requires_both_periods(dmm_clinical):
    """缺整个安慰剂期 -> 该人不完整。"""
    df = dmm_clinical[dmm_clinical["TRTA"] != "Placebo"].copy()
    r = R.build_roster_ecgdmmld(df, T_DMM)
    comp = R.completeness_table(r, T_DMM)
    assert not comp["complete"].any()


def test_structural_whitelist_blocks_intervals(tmp_path, dmm_clinical):
    """列白名单之外（含间期）读不到：给 usecols 传间期列才拿得到，
    但选择器只传结构列。"""
    p = tmp_path / "c.csv"
    dmm_clinical.to_csv(p, index=False)
    df = R.read_clinical_csv(None, p, T_DMM["structural_columns"],
                             mode="synthetic")
    for bad in ("RR", "QT", "PR", "DOF", "AGE"):
        assert bad not in df.columns
