"""封存修订 C（C-20261128）回归测试：ECGCIPA 按 ATPT 文本解析名义小时选点。

全部使用合成数据，不读取任何真实临床表或波形。覆盖：
1. 回归测试：发布者序号编码 ATPTN（含缺 4 断档、非目标点、第 2 天、Baseline AVERAGE）
   下 ECGCIPA 名单组数（180）、唯一记录数（540）、完整受试者（10/10）与名义小时 tpt
   全部正确，且同一测试在修订前旧代码（backup-pre）上必然失败；
2. analysis/synth.py::cipa_adeg_rows 与发布者数据结构一致；
3. 非目标点（0.5、8.5、14、24 hrs 及 APERDAY=2）不进名单；
4. 未被排除的 Part 2 首日行 ATPT 畸形（缺空格、单数 hr、非数字、尾随文本、空串等）即停止，
   合法首尾空白去空白后正常解析；
5. 同选择范围内 ATPTN 与解析小时数不满足一一对应（多对一或一对多）及非法/NaN ATPTN 即停止；
6. 排除行（ATPT=Baseline、DTYPE=AVERAGE、空 EGREFID）先排除，不触发 ATPT 解析或映射报错；
7. 重复检查键与 TRTA 冲突检查键改用名义小时；
8. ECGDMMLD 名单与修订前逐字节一致，qt_gate 不碰 ECGCIPA；
9. 合成全链路（roster -> check_roster_structure -> qt_gate -> age_inference -> analyze）跑通。
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis import cli as cli_mod
from analysis import qtgate as qtgate_mod
from analysis import roster as R
from analysis import synth
from analysis.spec import load_spec, trial_spec

ROOT = Path(__file__).resolve().parents[2]
SPEC = load_spec()
T_DMM = trial_spec(SPEC, "ecgdmmld")
T_CIPA = trial_spec(SPEC, "ecgcipa")

EXPECTED_CIPA_BASE_HOURS = {-1.0, -0.5, 0.0}
EXPECTED_CIPA_WIN_HOURS = {2.0, 2.5, 3.5, 4.5, 5.0, 6.0}
EXPECTED_CIPA_ALL_HOURS = EXPECTED_CIPA_BASE_HOURS | EXPECTED_CIPA_WIN_HOURS

# 修订前（backup-pre）在确定性合成输入上产出的 ECGDMMLD CSV UTF-8 字节摘要
PRE_FIX_DMM_ROSTER_SHA256 = (
    "efb6652cfc1f4f88c9840a292d443634a03ca26d88cf4625f071352589d85039"
)
PRE_FIX_DMM_META_SHA256 = (
    "3cbdd9172aa83bae809473364c100483e857fb43ad61d4e8a507d5b2302bfeff"
)


def _load_checker_module():
    p = ROOT / "tools" / "check_roster_structure.py"
    spec = importlib.util.spec_from_file_location("check_roster_structure_atpt", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _build_ordinal_cipa_adeg_inline(
    subjects: list[str],
    seq: tuple[str, str] = ("Dofetilide", "Diltiazem+Dofetilide"),
    id_prefix: str = "P",
) -> pd.DataFrame:
    """独立于 analysis.synth 构造发布者序号编码 ATPTN 的合成 ADEG 表。

    使回归测试即使在 PYTHONPATH 指向 backup-pre 旧代码时，仍喂给旧 roster.py
    真实的发布者序号编码数据（1=-1 hrs, 2=-0.5 hrs, 3=0 hrs, 5=0.5 hrs,
    6=2 hrs ... 14=24 hrs, Day 2 15..18, Baseline AVERAGE），确保旧代码必败。
    """
    day1_points = [
        (1, "-1 hrs"),
        (2, "-0.5 hrs"),
        (3, "0 hrs"),
        (5, "0.5 hrs"),   # 缺 4，非目标点
        (6, "2 hrs"),
        (7, "2.5 hrs"),
        (8, "3.5 hrs"),
        (9, "4.5 hrs"),
        (10, "5 hrs"),
        (11, "6 hrs"),
        (12, "8.5 hrs"),  # 非目标点
        (13, "14 hrs"),   # 非目标点
        (14, "24 hrs"),   # 非目标点
    ]
    day2_points = [
        (15, "27.5 hrs"),
        (18, "48 hrs"),
    ]
    rows = []
    rec = 0
    for s in subjects:
        for ap, trt in ((1, seq[0]), (2, seq[1])):
            for atptn, atpt in day1_points:
                for rep in (1, 2, 3):
                    rec += 1
                    eg = f"{id_prefix}{rec:05d}"
                    for paramcd in ("QTCF", "QT", "RR"):
                        rows.append({
                            "USUBJID": s, "TRTA": trt,
                            "PARAMCD": paramcd, "APERIOD": ap,
                            "ATPT": atpt, "ATPTN": atptn, "APERDAY": 1,
                            "EGREPNUM": rep, "DTYPE": "",
                            "EGREFID": eg,
                            "AVAL": -999.0, "BASE": -999.0, "CHG": -999.0,
                        })
                    rows.append({
                        "USUBJID": s, "TRTA": trt, "PARAMCD": "QTCF",
                        "APERIOD": ap, "ATPT": atpt, "ATPTN": atptn,
                        "APERDAY": 1, "EGREPNUM": "", "DTYPE": "AVERAGE",
                        "EGREFID": "", "AVAL": -999.0, "BASE": -999.0,
                        "CHG": -999.0,
                    })
            rows.append({
                "USUBJID": s, "TRTA": trt, "PARAMCD": "QTCF",
                "APERIOD": ap, "ATPT": "Baseline", "ATPTN": 0,
                "APERDAY": 1, "EGREPNUM": "", "DTYPE": "AVERAGE",
                "EGREFID": "", "AVAL": -999.0, "BASE": -999.0,
                "CHG": -999.0,
            })
            for atptn, atpt in day2_points:
                for rep in (1, 2, 3):
                    rec += 1
                    eg = f"{id_prefix}{rec:05d}"
                    for paramcd in ("QTCF", "QT", "RR"):
                        rows.append({
                            "USUBJID": s, "TRTA": trt,
                            "PARAMCD": paramcd, "APERIOD": ap,
                            "ATPT": atpt, "ATPTN": atptn, "APERDAY": 2,
                            "EGREPNUM": rep, "DTYPE": "",
                            "EGREFID": eg,
                            "AVAL": -999.0, "BASE": -999.0, "CHG": -999.0,
                        })
    return pd.DataFrame(rows)


def test_atpt_ordinal_atptn_regression():
    """回归测试：发布者序号编码 ATPTN 下名单组数=180、唯一记录=540、完整人数=10/10。

    在 backup-pre 旧代码上本测试必然失败（旧代码把 ATPTN 序号 2/5/6 误当小时，
    只收 60 组、180 条记录、0/10 完整受试者）。
    """
    s1 = [str(n) for n in range(201, 206)]
    s2 = [str(n) for n in range(206, 211)]
    adeg1 = _build_ordinal_cipa_adeg_inline(
        s1, seq=("Dofetilide", "Diltiazem+Dofetilide"), id_prefix="A"
    )
    adeg2 = _build_ordinal_cipa_adeg_inline(
        s2, seq=("Diltiazem+Dofetilide", "Dofetilide"), id_prefix="B"
    )
    adeg = pd.concat([adeg1, adeg2], ignore_index=True)
    adsl = pd.concat([
        synth.cipa_adsl_rows(s1, seq=("Dofetilide", "Diltiazem+Dofetilide")),
        synth.cipa_adsl_rows(s2, seq=("Diltiazem+Dofetilide", "Dofetilide")),
    ], ignore_index=True)

    roster = R.build_roster_ecgcipa(adeg, adsl, T_CIPA)
    assert len(roster) == 180, f"expected 180 groups, got {len(roster)}"
    all_ids = [rid for ids in roster["record_ids"] for rid in ids]
    assert len(all_ids) == 540 and len(set(all_ids)) == 540
    assert roster["subject"].nunique() == 10

    comp = R.completeness_table(roster, T_CIPA)
    assert len(comp) == 10
    assert int(comp["complete"].sum()) == 10

    # 每人每期精确含 9 个名义小时点，tpt 为小时数而非 ATPTN 序号
    for (subj, plbl), grp in roster.groupby(["subject", "period_label"]):
        base_got = set(grp[grp["point_kind"] == "baseline"]["tpt"].tolist())
        win_got = set(grp[grp["point_kind"] == "window"]["tpt"].tolist())
        assert base_got == EXPECTED_CIPA_BASE_HOURS, (subj, plbl, base_got)
        assert win_got == EXPECTED_CIPA_WIN_HOURS, (subj, plbl, win_got)


def test_atpt_synth_cipa_matches_publisher_structure():
    """analysis/synth.py::cipa_adeg_rows 必须采用发布者序号 ATPTN（缺 4）与真实结构。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])

    day1_raw = adeg[(adeg["APERDAY"] == 1) & (adeg["DTYPE"] == "")]
    atptn_set = set(day1_raw["ATPTN"].unique().tolist())
    assert 4 not in atptn_set
    assert atptn_set == {1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}

    atpt_set = set(day1_raw["ATPT"].unique().tolist())
    for non_target in ("0.5 hrs", "8.5 hrs", "14 hrs", "24 hrs"):
        assert non_target in atpt_set

    assert (adeg["APERDAY"] == 2).any()
    assert ((adeg["ATPT"] == "Baseline") & (adeg["DTYPE"] == "AVERAGE")).any()

    roster = R.build_roster_ecgcipa(adeg, adsl, T_CIPA)
    assert len(roster) == 18
    assert int(roster["n_records"].sum()) == 54
    assert set(roster["tpt"].unique().tolist()) == EXPECTED_CIPA_ALL_HOURS


def test_atpt_non_target_points_and_day2_excluded():
    """非目标点（0.5/8.5/14/24 hrs）及第 2 天（APERDAY=2）不得进入名单。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])

    # 第 2 天存在非 'hrs' 标签也不应阻断第 1 天选点（不在 day_value=1 选择范围内）
    adeg_d2_lbl = adeg.copy()
    adeg_d2_lbl.loc[adeg_d2_lbl["APERDAY"] == 2, "ATPT"] = "Day 2 Follow-up"
    roster = R.build_roster_ecgcipa(adeg_d2_lbl, adsl, T_CIPA)

    assert len(roster) == 18
    assert set(roster["tpt"].unique().tolist()) == EXPECTED_CIPA_ALL_HOURS
    for forbidden_t in (0.5, 8.5, 14.0, 24.0, 27.5, 48.0):
        assert forbidden_t not in set(roster["tpt"].tolist())

    non_target_ids = set(
        adeg[
            (adeg["APERDAY"] == 2)
            | adeg["ATPT"].isin(["0.5 hrs", "8.5 hrs", "14 hrs", "24 hrs"])
        ]["EGREFID"].tolist()
    ) - {""}
    assert non_target_ids
    roster_ids = {rid for ids in roster["record_ids"] for rid in ids}
    assert roster_ids.isdisjoint(non_target_ids)


@pytest.mark.parametrize(
    "bad_atpt",
    [
        "2hrs",
        "2 hr",
        "two hrs",
        "2 hrs extra",
        "",
        "   ",
        "2 HRS",
        "+2 hrs",
        ".5 hrs",
        "2. hrs",
    ],
)
def test_atpt_malformed_label_stops(bad_atpt):
    """未被排除且在 Part 2 首日内的畸形 ATPT 一律以 E_ROSTER_SCHEMA 停止（目标点与非目标点均检查）。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])

    # 1. 目标点畸形
    bad_target = adeg.copy()
    mask_t = (
        (bad_target["APERIOD"] == 1)
        & (bad_target["APERDAY"] == 1)
        & (bad_target["DTYPE"] == "")
        & (bad_target["ATPT"] == "2 hrs")
    )
    bad_target.loc[mask_t, "ATPT"] = bad_atpt
    with pytest.raises(R.TrialStopError) as exc1:
        R.build_roster_ecgcipa(bad_target, adsl, T_CIPA)
    assert exc1.value.code == R.E_ROSTER_SCHEMA

    # 2. 非目标首日点（0.5 hrs）畸形同样必须停止，不得静默丢弃
    bad_nontarget = adeg.copy()
    mask_nt = (
        (bad_nontarget["APERIOD"] == 1)
        & (bad_nontarget["APERDAY"] == 1)
        & (bad_nontarget["DTYPE"] == "")
        & (bad_nontarget["ATPT"] == "0.5 hrs")
    )
    bad_nontarget.loc[mask_nt, "ATPT"] = bad_atpt
    with pytest.raises(R.TrialStopError) as exc2:
        R.build_roster_ecgcipa(bad_nontarget, adsl, T_CIPA)
    assert exc2.value.code == R.E_ROSTER_SCHEMA


def test_atpt_whitespace_trimmed_accepted():
    """ATPT 首尾空白先去空白后按严格正则解析为名义小时。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])
    mask = (adeg["DTYPE"] == "") & (adeg["ATPT"] == "2.5 hrs")
    adeg.loc[mask, "ATPT"] = "  2.5 hrs  "
    roster = R.build_roster_ecgcipa(adeg, adsl, T_CIPA)
    assert len(roster) == 18
    assert 2.5 in set(roster["tpt"].tolist())


def test_atpt_atptn_bijection_conflict_stops():
    """同选择范围内 ATPTN↔小时数不满足一一对应，或 ATPTN 非数值/NaN 一律停止。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])

    # 1. 同一 ATPTN (6) 对应两个不同小时数（2 hrs 与 2.5 hrs）
    bad_one_to_many = adeg.copy()
    mask1 = (
        (bad_one_to_many["APERIOD"] == 2)
        & (bad_one_to_many["APERDAY"] == 1)
        & (bad_one_to_many["DTYPE"] == "")
        & (bad_one_to_many["ATPT"] == "2.5 hrs")
    )
    bad_one_to_many.loc[mask1, "ATPTN"] = 6
    with pytest.raises(R.TrialStopError) as e1:
        R.build_roster_ecgcipa(bad_one_to_many, adsl, T_CIPA)
    assert e1.value.code == R.E_ROSTER_CONFLICT

    # 2. 同一小时数（2 hrs）对应两个不同 ATPTN（6 与 99）
    bad_many_to_one = adeg.copy()
    mask2 = (
        (bad_many_to_one["APERIOD"] == 2)
        & (bad_many_to_one["APERDAY"] == 1)
        & (bad_many_to_one["DTYPE"] == "")
        & (bad_many_to_one["ATPT"] == "2 hrs")
    )
    bad_many_to_one.loc[mask2, "ATPTN"] = 99
    with pytest.raises(R.TrialStopError) as e2:
        R.build_roster_ecgcipa(bad_many_to_one, adsl, T_CIPA)
    assert e2.value.code == R.E_ROSTER_CONFLICT

    # 3. 非目标首日点（0.5 hrs）误标为目标点的 ATPTN (6) 同样冲突停止
    bad_nt_collision = adeg.copy()
    mask3 = (
        (bad_nt_collision["APERIOD"] == 1)
        & (bad_nt_collision["APERDAY"] == 1)
        & (bad_nt_collision["DTYPE"] == "")
        & (bad_nt_collision["ATPT"] == "0.5 hrs")
    )
    bad_nt_collision.loc[mask3, "ATPTN"] = 6
    with pytest.raises(R.TrialStopError) as e3:
        R.build_roster_ecgcipa(bad_nt_collision, adsl, T_CIPA)
    assert e3.value.code == R.E_ROSTER_CONFLICT

    # 4. 未被排除行的 ATPTN 非数值或 NaN -> E_ROSTER_SCHEMA
    bad_str = adeg.copy()
    bad_str["ATPTN"] = bad_str["ATPTN"].astype(object)
    bad_str.loc[mask2, "ATPTN"] = "six"
    with pytest.raises(R.TrialStopError) as e4:
        R.build_roster_ecgcipa(bad_str, adsl, T_CIPA)
    assert e4.value.code == R.E_ROSTER_SCHEMA

    bad_nan = adeg.copy()
    bad_nan["ATPTN"] = bad_nan["ATPTN"].astype(float)
    bad_nan.loc[mask2, "ATPTN"] = math.nan
    with pytest.raises(R.TrialStopError) as e5:
        R.build_roster_ecgcipa(bad_nan, adsl, T_CIPA)
    assert e5.value.code == R.E_ROSTER_SCHEMA


def test_atpt_excluded_rows_bypass_parse_and_bijection():
    """ATPT=Baseline、DTYPE=AVERAGE 与空 EGREFID 行按原顺序先排除，不触发 ATPT 解析或映射报错。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])
    base_row = adeg[(adeg["DTYPE"] == "") & (adeg["APERDAY"] == 1)].iloc[[0]].copy()

    extras = []
    # 1. ATPT=Baseline（即使 DTYPE="" 且 EGREFID 非空，且 ATPTN 复用 6）
    r_base = base_row.copy()
    r_base["ATPT"] = "Baseline"
    r_base["ATPTN"] = 6
    r_base["DTYPE"] = ""
    r_base["EGREFID"] = "EXCL_BASE_1"
    extras.append(r_base)

    # 2. DTYPE=AVERAGE（畸形 ATPT 且空 ATPTN）
    r_avg = base_row.copy()
    r_avg["DTYPE"] = "AVERAGE"
    r_avg["ATPT"] = "unparseable avg"
    r_avg["ATPTN"] = ""
    r_avg["EGREFID"] = "EXCL_AVG_1"
    extras.append(r_avg)

    # 3. 空 EGREFID（畸形 ATPT 且空 ATPTN）
    r_blank = base_row.copy()
    r_blank["DTYPE"] = ""
    r_blank["ATPT"] = "Screening"
    r_blank["ATPTN"] = ""
    r_blank["EGREFID"] = ""
    extras.append(r_blank)

    adeg["ATPTN"] = adeg["ATPTN"].astype(object)
    adeg_all = pd.concat([adeg, *extras], ignore_index=True)

    roster = R.build_roster_ecgcipa(adeg_all, adsl, T_CIPA)
    assert len(roster) == 18
    assert int(roster["n_records"].sum()) == 54
    all_ids = {rid for ids in roster["record_ids"] for rid in ids}
    assert "EXCL_BASE_1" not in all_ids
    assert "EXCL_AVG_1" not in all_ids


def test_atpt_duplicate_and_trta_keys_use_nominal_hours():
    """重复检查键与 TRTA 冲突检查键改用名义小时，且下游 tpt 为名义小时。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])

    # 1. 同一波形同 PARAMCD 重复行（ATPT='2 hrs', ATPTN=6）-> E_ROSTER_CONFLICT
    dup = adeg[
        (adeg["APERIOD"] == 1)
        & (adeg["APERDAY"] == 1)
        & (adeg["DTYPE"] == "")
        & (adeg["ATPT"] == "2 hrs")
    ].iloc[[0]].copy()
    with pytest.raises(R.TrialStopError) as e1:
        R.build_roster_ecgcipa(pd.concat([adeg, dup], ignore_index=True), adsl, T_CIPA)
    assert e1.value.code == R.E_ROSTER_CONFLICT

    # 2. 同名义小时后一 PARAMCD 行 TRTA 冲突 -> E_ROSTER_CONFLICT
    bad_trta = adeg.copy()
    mask = (
        (bad_trta["APERIOD"] == 2)
        & (bad_trta["APERDAY"] == 1)
        & (bad_trta["DTYPE"] == "")
        & (bad_trta["ATPT"] == "2 hrs")
        & (bad_trta["PARAMCD"] == "RR")
    )
    bad_trta.loc[mask, "TRTA"] = "Dofetilide"
    with pytest.raises(R.TrialStopError) as e2:
        R.build_roster_ecgcipa(bad_trta, adsl, T_CIPA)
    assert e2.value.code == R.E_ROSTER_CONFLICT


def test_atpt_ecgdmmld_byte_identical_and_qt_gate_untouched():
    """ECGDMMLD 名单与修订前逐字节一致；ECGCIPA has_qt_gate=False 且 qt_gate 不碰 ECGCIPA。"""
    df = synth.dmmld_clinical_rows(["101", "102", "103"])
    df.loc[df["TRTA"] == "Dofetilide", "VISIT"] = "P1"
    df.loc[df["TRTA"] == "Placebo", "VISIT"] = "P2"

    r_now = R.build_roster_ecgdmmld(df, T_DMM).to_csv(index=False).encode("utf-8")
    m_now = R.extract_randomized_meta(df, "ecgdmmld", T_DMM).to_csv(index=False).encode("utf-8")
    assert hashlib.sha256(r_now).hexdigest() == PRE_FIX_DMM_ROSTER_SHA256
    assert hashlib.sha256(m_now).hexdigest() == PRE_FIX_DMM_META_SHA256

    # 若仓库内存在 backup-pre 备份，现场动态比对逐字节一致
    backup_roster = ROOT / "work" / "postreg-atpt" / "backup-pre" / "analysis" / "roster.py"
    if backup_roster.is_file():
        spec_old = importlib.util.spec_from_file_location("backup_pre_roster", backup_roster)
        assert spec_old is not None and spec_old.loader is not None
        # 以原包上下文无关的方式校验：仅对不依赖相对导入的 ECGDMMLD 摘要已由上方锁定，
        # 这里另确保文件哈希与修订 B 登记值一致
        assert hashlib.sha256(backup_roster.read_bytes()).hexdigest() == (
            "967c4b93800aef6f97138b67729c7831885c67cf15dd6afd60d6a223999cc1b6"
        )

    # ECGCIPA has_qt_gate=False，qt_gate 仅对 ECGDMMLD 运算且对 ECGCIPA 标 not_applicable
    assert T_CIPA["has_qt_gate"] is False
    dmm_roster = R.build_roster_ecgdmmld(df, T_DMM)
    qt_rec = qtgate_mod.run_qt_gate(df, dmm_roster, SPEC, T_DMM)
    assert qt_rec["trials"]["ecgcipa"]["status"] == "not_applicable"


def test_atpt_synthetic_full_chain_e2e(tmp_path):
    """合成全链路：roster -> check_roster_structure -> qt_gate -> age_inference -> analyze。"""
    # ECGDMMLD: 22 随机化（20 完整配对 + 2 名非目标药），满足结构核对全部 18 项
    dmm_subjs = [str(n) for n in range(101, 123)]
    dmm_df = synth.dmmld_clinical_rows(dmm_subjs)
    dmm_df.loc[dmm_df["TRTA"] == "Dofetilide", "VISIT"] = "P1"
    dmm_df.loc[dmm_df["TRTA"] == "Placebo", "VISIT"] = "P2"
    dmm_df.loc[dmm_df["RANDID"].isin(["121", "122"]), "TRTA"] = "Moxifloxacin"

    # ECGCIPA: 10 人（5:5 两相反序列），发布者标签 + 序号 ATPTN + 非目标点 + 第 2 天 + Baseline AVERAGE
    s1 = [str(n) for n in range(201, 206)]
    s2 = [str(n) for n in range(206, 211)]
    adeg1 = synth.cipa_adeg_rows(s1, seq=("Dofetilide", "Diltiazem+Dofetilide"))
    adeg2 = synth.cipa_adeg_rows(s2, seq=("Diltiazem+Dofetilide", "Dofetilide"))
    adeg2["EGREFID"] = adeg2["EGREFID"].apply(
        lambda x: f"C{int(x[1:]) + 10000:05d}" if isinstance(x, str) and x.startswith("C") else x
    )
    adeg_df = pd.concat([adeg1, adeg2], ignore_index=True)
    adsl_df = pd.concat([
        synth.cipa_adsl_rows(s1, seq=("Dofetilide", "Diltiazem+Dofetilide")),
        synth.cipa_adsl_rows(s2, seq=("Diltiazem+Dofetilide", "Dofetilide")),
    ], ignore_index=True)

    inp = tmp_path / "inputs"
    wave_dir = tmp_path / "waves"
    inp.mkdir(parents=True, exist_ok=True)
    wave_dir.mkdir(parents=True, exist_ok=True)

    dmm_csv = inp / "ecgdmmld_clinical.csv"
    adeg_csv = inp / "ecgcipa_adeg.csv"
    adsl_csv = inp / "ecgcipa_adsl.csv"
    dmm_df.to_csv(dmm_csv, index=False)
    adeg_df.to_csv(adeg_csv, index=False)
    adsl_df.to_csv(adsl_csv, index=False)

    # 共享确定性基波并按受试者与期微调幅度，确保各受试者 D_i 有限且方差非零
    t = np.arange(10000) / 1000.0
    base_sig = np.stack([
        0.5 * np.sin(2 * np.pi * 1.2 * t + i * 0.3) + 0.05 * np.sin(2 * np.pi * 25 * t + i)
        for i in range(12)
    ])

    def _write_trial_waves(df_ids: list[tuple[str, str, bool]], fmt: str, unit: str):
        rec_rows, sums_lines = [], []
        for subj, rid, is_active_win in df_ids:
            rel = f"raw/{subj}/{rid}"
            scale = (1.05 + 0.02 * (int(subj) % 10)) if is_active_win else 1.0
            hea, dat = synth.make_wfdb_record(rid, fmt=fmt, unit=unit, signal=base_sig * scale)
            p_hea = wave_dir / f"{rel}.hea"
            p_dat = wave_dir / f"{rel}.dat"
            p_hea.parent.mkdir(parents=True, exist_ok=True)
            p_hea.write_bytes(hea)
            p_dat.write_bytes(dat)
            rec_rows.append({"record_id": rid, "relpath": rel})
            sums_lines.append(f"{hashlib.sha256(hea).hexdigest()}  {rel}.hea")
            sums_lines.append(f"{hashlib.sha256(dat).hexdigest()}  {rel}.dat")
        return pd.DataFrame(rec_rows), "\n".join(sorted(sums_lines)) + "\n"

    dmm_pairs = [
        (str(r["RANDID"]), str(r["EGREFID"]), str(r["TRTA"]) == "Dofetilide" and float(r["TPT"]) > 0)
        for _, r in dmm_df[dmm_df["TRTA"].isin(["Dofetilide", "Placebo"])][
            ["RANDID", "EGREFID", "TRTA", "TPT"]
        ].drop_duplicates().iterrows()
    ]
    cipa_win_labels = {"2 hrs", "2.5 hrs", "3.5 hrs", "4.5 hrs", "5 hrs", "6 hrs"}
    cipa_pairs = [
        (
            str(r["USUBJID"]),
            str(r["EGREFID"]),
            str(r["TRTA"]) == "Dofetilide" and str(r["ATPT"]).strip() in cipa_win_labels,
        )
        for _, r in adeg_df[adeg_df["EGREFID"].astype(str).str.len() > 0][
            ["USUBJID", "EGREFID", "TRTA", "ATPT"]
        ].drop_duplicates().iterrows()
    ]
    dmm_rec, dmm_sums = _write_trial_waves(dmm_pairs, fmt="16", unit="mV")
    cipa_rec, cipa_sums = _write_trial_waves(cipa_pairs, fmt="32", unit="uV")

    dmm_rec_p = inp / "ecgdmmld_records.csv"
    cipa_rec_p = inp / "ecgcipa_records.csv"
    dmm_sums_p = inp / "ecgdmmld_sha256sums.txt"
    cipa_sums_p = inp / "ecgcipa_sha256sums.txt"
    dmm_rec.to_csv(dmm_rec_p, index=False)
    cipa_rec.to_csv(cipa_rec_p, index=False)
    dmm_sums_p.write_text(dmm_sums, encoding="utf-8")
    cipa_sums_p.write_text(cipa_sums, encoding="utf-8")

    work_dir = tmp_path / "work"
    base_args = [
        "--synthetic",
        "--work", str(work_dir),
        "--ecgdmmld-clinical", str(dmm_csv),
        "--ecgdmmld-records", str(dmm_rec_p),
        "--ecgdmmld-sha256sums", str(dmm_sums_p),
        "--ecgcipa-clinical", str(adeg_csv),
        "--ecgcipa-adsl", str(adsl_csv),
        "--ecgcipa-records", str(cipa_rec_p),
        "--ecgcipa-sha256sums", str(cipa_sums_p),
    ]

    assert cli_mod.main(base_args + ["--stage", "roster"]) == 0

    checker = _load_checker_module()
    chk = checker.check_roster_structure(work_dir)
    assert chk["status"] == "PASS", chk["failures"]
    assert chk["counts"]["ecgcipa_groups"] == 180
    assert chk["counts"]["ecgcipa_complete_subjects"] == 10
    assert chk["counts"]["ecgcipa_unique_records"] == 540

    assert cli_mod.main(base_args + ["--stage", "qt_gate", "--with-qt"]) == 0
    assert cli_mod.main(
        base_args + ["--stage", "age_inference", "--wave-dir", str(wave_dir)]
    ) == 0
    assert cli_mod.main(base_args + ["--stage", "analyze"]) == 0

    stats = pd.read_csv(work_dir / "analyze" / "statistics.csv")
    cipa_stat = stats[stats["trial"] == "ecgcipa"].iloc[0]
    assert int(cipa_stat["n"]) == 10
    assert cipa_stat["small_sample_report"] == "10/10 完整"

    flow = pd.read_csv(work_dir / "analyze" / "flow_table.csv")
    cipa_flow = dict(
        zip(flow[flow["trial"] == "ecgcipa"]["step"], flow[flow["trial"] == "ecgcipa"]["n"])
    )
    assert cipa_flow["randomized_subjects"] == 10
    assert cipa_flow["metadata_pairable_subjects"] == 10
    assert cipa_flow["candidate_records"] == 540
    assert cipa_flow["complete_subjects"] == 10
