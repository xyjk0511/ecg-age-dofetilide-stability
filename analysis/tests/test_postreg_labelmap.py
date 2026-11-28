"""封存修订 B（B-20261127）回归测试：ECGCIPA 版本化发布者标签对照。

全部使用合成数据，不读取任何真实临床表或波形。覆盖：
1. 版本化映射生效（Diltiazem+Dofetilide 标为 comparator，允许首尾空白，
   extract_randomized_meta 规范化序列与访视，tools/check_roster_structure.py PASS）；
2. 映射表外标签（大小写变体、顺序颠倒、内部多空格、其他药物）仍以 E_ROSTER_CONFLICT 停止；
3. 同组内（多 PARAMCD / 同组重复）或 ADSL 与 ADEG 间或重复 ADSL 行混用
   Diltiazem 与 Diltiazem+Dofetilide 按冲突停止；
4. TRTA 与计划真正冲突仍停（保留原负对照）；
5. 规格缺 publisher_label_map 时行为与修订前完全一致；
6. ECGDMMLD 行为不受影响。
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from analysis import cli as cli_mod
from analysis import roster as R
from analysis import summarize
from analysis import synth
from analysis.spec import load_spec, trial_spec

ROOT = Path(__file__).resolve().parents[2]
SPEC = load_spec()
T_DMM = trial_spec(SPEC, "ecgdmmld")
T_CIPA = trial_spec(SPEC, "ecgcipa")


def _load_checker_module():
    p = ROOT / "tools" / "check_roster_structure.py"
    spec = importlib.util.spec_from_file_location("check_roster_structure_lm", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _make_publisher_cipa_10():
    """构造 10 名 Part 2 受试者（5:5 两序列），对照期使用发布者原串 Diltiazem+Dofetilide。"""
    s1 = [str(n) for n in range(201, 206)]
    s2 = [str(n) for n in range(206, 211)]
    adeg1 = synth.cipa_adeg_rows(s1, seq=("Dofetilide", "Diltiazem+Dofetilide"))
    adeg2 = synth.cipa_adeg_rows(s2, seq=("Diltiazem+Dofetilide", "Dofetilide"))
    adsl1 = synth.cipa_adsl_rows(s1, seq=("Dofetilide", "Diltiazem+Dofetilide"))
    adsl2 = synth.cipa_adsl_rows(s2, seq=("Diltiazem+Dofetilide", "Dofetilide"))
    # 为 206 注入首尾空白验证先 strip 再精确匹配
    adsl2.loc[adsl2["USUBJID"] == "206", "TRT01P"] = " Diltiazem+Dofetilide "
    adeg2.loc[(adeg2["USUBJID"] == "206") & (adeg2["APERIOD"] == 1), "TRTA"] = (
        " Diltiazem+Dofetilide ")
    adeg1["EGREFID"] = adeg1["EGREFID"].map(lambda x: f"A{x}" if x else x)
    adeg2["EGREFID"] = adeg2["EGREFID"].map(lambda x: f"B{x}" if x else x)
    adeg = pd.concat([adeg1, adeg2], ignore_index=True)
    adsl = pd.concat([adsl1, adsl2], ignore_index=True)
    return adeg, adsl


def test_labelmap_spec_metadata_versioned():
    """规格保留原 periods 不变，仅在 trials.ecgcipa 下新增单条版本化映射。"""
    assert T_CIPA["periods"] == {
        "active": "Dofetilide",
        "comparator": "Diltiazem",
    }
    plm = T_CIPA["publisher_label_map"]
    assert plm["version"] == "B-20261127"
    assert isinstance(plm["source"], str) and plm["source"].strip()
    assert plm["map"] == {"Diltiazem+Dofetilide": "Diltiazem"}
    assert "publisher_label_map" not in T_DMM


def test_labelmap_cipa_publisher_comparator_maps_and_checker_passes(tmp_path):
    """Diltiazem+Dofetilide 映射为 comparator，序列与访视规范化，结构核对工具 PASS。"""
    adeg, adsl = _make_publisher_cipa_10()
    roster = R.build_roster_ecgcipa(adeg, adsl, T_CIPA)
    assert len(roster) == 180
    assert int(roster["n_records"].sum()) == 540

    # 201..205: P1=active, P2=comparator; 206..210: P1=comparator, P2=active
    for s in [str(n) for n in range(201, 206)]:
        m = dict(roster[roster["subject"] == s][["period_label", "period_role"]]
                 .drop_duplicates().values)
        assert m == {"1": "active", "2": "comparator"}
    for s in [str(n) for n in range(206, 211)]:
        m = dict(roster[roster["subject"] == s][["period_label", "period_role"]]
                 .drop_duplicates().values)
        assert m == {"1": "comparator", "2": "active"}

    # extract_randomized_meta 规范化计划序列且识别 Diltiazem+Dofetilide 目标期访视（含仅第 2 天情形）
    meta = R.extract_randomized_meta(adeg, "ecgcipa", T_CIPA, adsl=adsl)
    seq_counts = (meta[["subject", "planned_sequence"]]
                  .drop_duplicates()["planned_sequence"].value_counts().to_dict())
    assert seq_counts == {
        "Dofetilide->Diltiazem": 5,
        "Diltiazem->Dofetilide": 5,
    }
    for s in [str(n) for n in range(201, 211)]:
        vis = set(meta[meta["subject"] == s]["visit"].tolist())
        assert vis == {"P1", "P2"}

    # 仅 APERDAY=2 的 Diltiazem+Dofetilide 访视仍被 extract_randomized_meta 识别为目标期
    adeg_d2 = synth.cipa_adeg_rows(["211"], seq=("Dofetilide", "Diltiazem+Dofetilide"))
    adeg_d2.loc[adeg_d2["APERIOD"] == 2, "APERDAY"] = 2
    adsl_d2 = synth.cipa_adsl_rows(["211"], seq=("Dofetilide", "Diltiazem+Dofetilide"))
    meta_d2 = R.extract_randomized_meta(adeg_d2, "ecgcipa", T_CIPA, adsl=adsl_d2)
    assert set(meta_d2["visit"].tolist()) == {"P1", "P2"}
    assert meta_d2["planned_sequence"].iloc[0] == "Dofetilide->Diltiazem"

    # 端到端配合 tools/check_roster_structure.py：使用发布者标签生成名单后结构核对 PASS
    dmm_subjs = [str(n) for n in range(101, 123)]
    dmm_df = synth.dmmld_clinical_rows(dmm_subjs)
    dmm_df.loc[dmm_df["TRTA"] == "Dofetilide", "VISIT"] = "P1"
    dmm_df.loc[dmm_df["TRTA"] == "Placebo", "VISIT"] = "P2"
    # 22 随机化、20 完整（121、122 改为非目标药）
    dmm_df.loc[dmm_df["RANDID"].isin(["121", "122"]), "TRTA"] = "Moxifloxacin"
    dmm_csv = tmp_path / "dmm.csv"
    dmm_df.to_csv(dmm_csv, index=False)
    adeg_csv = tmp_path / "adeg.csv"
    adeg.to_csv(adeg_csv, index=False)
    adsl_csv = tmp_path / "adsl.csv"
    adsl.to_csv(adsl_csv, index=False)

    dmm_ids = sorted(dmm_df[dmm_df["TRTA"].isin(["Dofetilide", "Placebo"])]["EGREFID"].unique())
    cipa_ids = sorted(x for x in adeg["EGREFID"].unique() if x)
    dmm_rec, _, dmm_sums = synth.records_and_sums(dmm_ids, prefix="raw/dmm")
    cipa_rec, _, cipa_sums = synth.records_and_sums(cipa_ids, prefix="raw/cipa")
    dmm_rec_p = tmp_path / "dmm_rec.csv"
    cipa_rec_p = tmp_path / "cipa_rec.csv"
    dmm_sums_p = tmp_path / "dmm_sums.txt"
    cipa_sums_p = tmp_path / "cipa_sums.txt"
    dmm_rec.to_csv(dmm_rec_p, index=False)
    cipa_rec.to_csv(cipa_rec_p, index=False)
    dmm_sums_p.write_text(dmm_sums, encoding="utf-8")
    cipa_sums_p.write_text(cipa_sums, encoding="utf-8")

    work_dir = tmp_path / "work"
    rc = cli_mod.main([
        "--synthetic",
        "--stage", "roster",
        "--work", str(work_dir),
        "--ecgdmmld-clinical", str(dmm_csv),
        "--ecgdmmld-records", str(dmm_rec_p),
        "--ecgdmmld-sha256sums", str(dmm_sums_p),
        "--ecgcipa-clinical", str(adeg_csv),
        "--ecgcipa-adsl", str(adsl_csv),
        "--ecgcipa-records", str(cipa_rec_p),
        "--ecgcipa-sha256sums", str(cipa_sums_p),
    ])
    assert rc == 0
    checker = _load_checker_module()
    res = checker.check_roster_structure(work_dir)
    assert res["status"] == "PASS", res["failures"]
    assert res["counts"]["ecgcipa_sequence_counts"] == {
        "Dofetilide->Diltiazem": 5,
        "Diltiazem->Dofetilide": 5,
    }


@pytest.mark.parametrize(
    "bad_label",
    [
        "diltiazem+dofetilide",
        "Dofetilide+Diltiazem",
        "Diltiazem + Dofetilide",
        "DILTIAZEM+DOFETILIDE",
        "Moxifloxacin",
        "Placebo",
    ],
)
def test_labelmap_out_of_table_labels_stop(bad_label):
    """映射表外且非规格期名的任何标签（含大小写/顺序/空格变体）必须以 E_ROSTER_CONFLICT 停止。"""
    adeg = synth.cipa_adeg_rows(["201"], seq=("Dofetilide", bad_label))
    adsl = synth.cipa_adsl_rows(["201"], seq=("Dofetilide", bad_label))
    with pytest.raises(R.TrialStopError) as exc:
        R.build_roster_ecgcipa(adeg, adsl, T_CIPA)
    assert exc.value.code == R.E_ROSTER_CONFLICT


def test_labelmap_mixed_spellings_in_group_or_adsl_stop():
    """同组混用或 ADSL/ADEG 混用 Diltiazem 与 Diltiazem+Dofetilide 均按 E_ROSTER_CONFLICT 停止。"""
    # 1. 同组不同 PARAMCD 行混用两种写法
    adeg = synth.cipa_adeg_rows(["201"], seq=("Dofetilide", "Diltiazem+Dofetilide"))
    adsl = synth.cipa_adsl_rows(["201"], seq=("Dofetilide", "Diltiazem+Dofetilide"))
    mask = (adeg["APERIOD"] == 2) & (adeg["ATPTN"] == 2.0) & (adeg["PARAMCD"] == "QT")
    adeg_mixed_param = adeg.copy()
    adeg_mixed_param.loc[mask, "TRTA"] = "Diltiazem"
    with pytest.raises(R.TrialStopError) as e1:
        R.build_roster_ecgcipa(adeg_mixed_param, adsl, T_CIPA)
    assert e1.value.code == R.E_ROSTER_CONFLICT

    # 2. 同组不同重复号混用两种写法
    mask_rep = (adeg["APERIOD"] == 2) & (adeg["ATPTN"] == 2.0) & (adeg["EGREPNUM"] == 2)
    adeg_mixed_rep = adeg.copy()
    adeg_mixed_rep.loc[mask_rep, "TRTA"] = "Diltiazem"
    with pytest.raises(R.TrialStopError) as e2:
        R.build_roster_ecgcipa(adeg_mixed_rep, adsl, T_CIPA)
    assert e2.value.code == R.E_ROSTER_CONFLICT

    # 3. ADSL 为 Diltiazem+Dofetilide、ADEG 全为 Diltiazem（跨表混用）
    adeg_canon = synth.cipa_adeg_rows(["201"], seq=("Dofetilide", "Diltiazem"))
    with pytest.raises(R.TrialStopError) as e3:
        R.build_roster_ecgcipa(adeg_canon, adsl, T_CIPA)
    assert e3.value.code == R.E_ROSTER_CONFLICT

    # 4. ADSL 为 Diltiazem、ADEG 全为 Diltiazem+Dofetilide（反向跨表混用）
    adsl_canon = synth.cipa_adsl_rows(["201"], seq=("Dofetilide", "Diltiazem"))
    with pytest.raises(R.TrialStopError) as e4:
        R.build_roster_ecgcipa(adeg, adsl_canon, T_CIPA)
    assert e4.value.code == R.E_ROSTER_CONFLICT

    # 5. ADSL 同受试者两行混用两种写法 -> build_roster_ecgcipa 与 extract_randomized_meta 均停
    adsl_dup_mixed = pd.concat([adsl, adsl_canon], ignore_index=True)
    with pytest.raises(R.TrialStopError) as e5:
        R.build_roster_ecgcipa(adeg, adsl_dup_mixed, T_CIPA)
    assert e5.value.code == R.E_ROSTER_CONFLICT
    with pytest.raises(R.TrialStopError) as e6:
        R.extract_randomized_meta(adeg, "ecgcipa", T_CIPA, adsl=adsl_dup_mixed)
    assert e6.value.code == R.E_ROSTER_CONFLICT


def test_labelmap_trta_plan_conflict_negative_controls_preserved():
    """真实 TRTA 与计划冲突（期互换、后 PARAMCD 行冲突、未知计划）仍以 E_ROSTER_CONFLICT 停止。"""
    adeg = synth.cipa_adeg_rows(["201"], seq=("Dofetilide", "Diltiazem+Dofetilide"))
    adsl = synth.cipa_adsl_rows(["201"], seq=("Dofetilide", "Diltiazem+Dofetilide"))

    # 1. 期序相反：ADSL 为 Diltiazem+Dofetilide->Dofetilide，ADEG 为 Dofetilide->Diltiazem+Dofetilide
    adsl_rev = synth.cipa_adsl_rows(["201"], seq=("Diltiazem+Dofetilide", "Dofetilide"))
    with pytest.raises(R.TrialStopError) as e1:
        R.build_roster_ecgcipa(adeg, adsl_rev, T_CIPA)
    assert e1.value.code == R.E_ROSTER_CONFLICT

    # 2. 后一 PARAMCD 行 TRTA 与本组计划冲突
    adeg_bad_param = adeg.copy()
    mask = (adeg_bad_param["APERIOD"] == 2) & (adeg_bad_param["ATPTN"] == 2.0) & (
        adeg_bad_param["PARAMCD"] == "RR")
    adeg_bad_param.loc[mask, "TRTA"] = "Dofetilide"
    with pytest.raises(R.TrialStopError) as e2:
        R.build_roster_ecgcipa(adeg_bad_param, adsl, T_CIPA)
    assert e2.value.code == R.E_ROSTER_CONFLICT


def test_labelmap_missing_map_in_spec_matches_pre_amendment_behavior():
    """规格不含 publisher_label_map 时：Diltiazem+Dofetilide 停止，原 Diltiazem 照常通过。"""
    tspec_old = copy.deepcopy(T_CIPA)
    tspec_old.pop("publisher_label_map", None)

    adeg_pub = synth.cipa_adeg_rows(["201"], seq=("Dofetilide", "Diltiazem+Dofetilide"))
    adsl_pub = synth.cipa_adsl_rows(["201"], seq=("Dofetilide", "Diltiazem+Dofetilide"))
    with pytest.raises(R.TrialStopError) as exc:
        R.build_roster_ecgcipa(adeg_pub, adsl_pub, tspec_old)
    assert exc.value.code == R.E_ROSTER_CONFLICT

    adeg_old = synth.cipa_adeg_rows(["201"], seq=("Dofetilide", "Diltiazem"))
    adsl_old = synth.cipa_adsl_rows(["201"], seq=("Dofetilide", "Diltiazem"))
    r = R.build_roster_ecgcipa(adeg_old, adsl_old, tspec_old)
    assert len(r) == 18
    assert set(r["period_role"]) == {"active", "comparator"}


def test_labelmap_ecgdmmld_unaffected():
    """ECGDMMLD 不受 ECGCIPA publisher_label_map 影响，仅精确匹配 Dofetilide / Placebo。"""
    dmm = synth.dmmld_clinical_rows(["101", "102"])
    r = R.build_roster_ecgdmmld(dmm, T_DMM)
    assert len(r) == 20
    assert set(r["period_role"]) == {"active", "comparator"}

    # 将 102 的 Placebo 改为 Diltiazem+Dofetilide，ECGDMMLD 视为非目标期（不映射）
    dmm2 = dmm.copy()
    dmm2.loc[(dmm2["RANDID"] == "102") & (dmm2["TRTA"] == "Placebo"), "TRTA"] = (
        "Diltiazem+Dofetilide")
    r2 = R.build_roster_ecgdmmld(dmm2, T_DMM)
    assert set(r2[r2["subject"] == "102"]["period_role"]) == {"active"}


def test_labelmap_trial_wide_mixed_alias_stops():
    """复审第 1 轮条目 1：启用 publisher_label_map 时，同一试验内跨受试者并存
    Diltiazem 与 Diltiazem+Dofetilide 一律以 E_ROSTER_CONFLICT 停止；
    全试验一致只用其中一种写法时均正常通过。"""
    # 反例 1（复审指定）：全体单独 Diltiazem（201..209）加一名使用 Diltiazem+Dofetilide（210）
    s_base = [str(n) for n in range(201, 210)]
    adeg_base = synth.cipa_adeg_rows(s_base, seq=("Dofetilide", "Diltiazem"))
    adsl_base = synth.cipa_adsl_rows(s_base, seq=("Dofetilide", "Diltiazem"))
    adeg_one = synth.cipa_adeg_rows(["210"], seq=("Diltiazem+Dofetilide", "Dofetilide"))
    adsl_one = synth.cipa_adsl_rows(["210"], seq=("Diltiazem+Dofetilide", "Dofetilide"))
    adeg_one["EGREFID"] = adeg_one["EGREFID"].map(lambda x: f"M{x}" if x else x)
    adeg_mix1 = pd.concat([adeg_base, adeg_one], ignore_index=True)
    adsl_mix1 = pd.concat([adsl_base, adsl_one], ignore_index=True)

    with pytest.raises(R.TrialStopError) as e1:
        R.build_roster_ecgcipa(adeg_mix1, adsl_mix1, T_CIPA)
    assert e1.value.code == R.E_ROSTER_CONFLICT
    with pytest.raises(R.TrialStopError) as e2:
        R.extract_randomized_meta(adeg_mix1, "ecgcipa", T_CIPA, adsl=adsl_mix1)
    assert e2.value.code == R.E_ROSTER_CONFLICT

    # 反例 2（agy 第 1 条）：201..205 用 Diltiazem+Dofetilide，206..210 用 Diltiazem
    s1 = [str(n) for n in range(201, 206)]
    s2 = [str(n) for n in range(206, 211)]
    a1 = synth.cipa_adeg_rows(s1, seq=("Dofetilide", "Diltiazem+Dofetilide"))
    a2 = synth.cipa_adeg_rows(s2, seq=("Diltiazem", "Dofetilide"))
    a1["EGREFID"] = a1["EGREFID"].map(lambda x: f"A{x}" if x else x)
    a2["EGREFID"] = a2["EGREFID"].map(lambda x: f"B{x}" if x else x)
    adeg_mix2 = pd.concat([a1, a2], ignore_index=True)
    adsl_mix2 = pd.concat([
        synth.cipa_adsl_rows(s1, seq=("Dofetilide", "Diltiazem+Dofetilide")),
        synth.cipa_adsl_rows(s2, seq=("Diltiazem", "Dofetilide")),
    ], ignore_index=True)
    with pytest.raises(R.TrialStopError) as e3:
        R.build_roster_ecgcipa(adeg_mix2, adsl_mix2, T_CIPA)
    assert e3.value.code == R.E_ROSTER_CONFLICT
    with pytest.raises(R.TrialStopError) as e4:
        R.extract_randomized_meta(adeg_mix2, "ecgcipa", T_CIPA, adsl=adsl_mix2)
    assert e4.value.code == R.E_ROSTER_CONFLICT

    # 正对照：全试验一致只用 Diltiazem（兼容旧夹具）照常通过
    a_all_canon = synth.cipa_adeg_rows(["201", "202"], seq=("Dofetilide", "Diltiazem"))
    s_all_canon = synth.cipa_adsl_rows(["201", "202"], seq=("Dofetilide", "Diltiazem"))
    r_ok = R.build_roster_ecgcipa(a_all_canon, s_all_canon, T_CIPA)
    assert len(r_ok) == 36
    assert set(r_ok["period_role"]) == {"active", "comparator"}


def test_labelmap_non_day1_records_and_meta_labels_checked():
    """复审第 1 轮条目 2：非首日记录（APERDAY!=1）及 extract_randomized_meta 读取的全部访视，
    其 TRTA 与 ADSL 计划均须逐条核对；表外写法、大小写变体、跨表混用、与计划期序相反均停止。"""
    adeg = synth.cipa_adeg_rows(["201"], seq=("Dofetilide", "Diltiazem+Dofetilide"))
    adsl = synth.cipa_adsl_rows(["201"], seq=("Dofetilide", "Diltiazem+Dofetilide"))

    # 反例 1（Astra 第 2 条）：首日全部正确，追加一条第 2 天写作 Diltiazem 的跨表混用记录
    extra_d2 = adeg[(adeg["APERIOD"] == 2) & (adeg["DTYPE"] == "")].iloc[:1].copy()
    extra_d2["APERDAY"] = 2
    extra_d2["TRTA"] = "Diltiazem"
    extra_d2["EGREFID"] = "D2MIX01"
    adeg_d2_mix = pd.concat([adeg, extra_d2], ignore_index=True)
    with pytest.raises(R.TrialStopError) as e1:
        R.build_roster_ecgcipa(adeg_d2_mix, adsl, T_CIPA)
    assert e1.value.code == R.E_ROSTER_CONFLICT
    with pytest.raises(R.TrialStopError) as e2:
        R.extract_randomized_meta(adeg_d2_mix, "ecgcipa", T_CIPA, adsl=adsl)
    assert e2.value.code == R.E_ROSTER_CONFLICT

    # 反例 2（Astra 第 2 条）：P2 仅有第 2 天记录，且 TRTA 写成相反的 Dofetilide
    adeg_d2_opp = adeg.copy()
    adeg_d2_opp.loc[adeg_d2_opp["APERIOD"] == 2, "APERDAY"] = 2
    adeg_d2_opp.loc[adeg_d2_opp["APERIOD"] == 2, "TRTA"] = "Dofetilide"
    with pytest.raises(R.TrialStopError) as e3:
        R.build_roster_ecgcipa(adeg_d2_opp, adsl, T_CIPA)
    assert e3.value.code == R.E_ROSTER_CONFLICT
    with pytest.raises(R.TrialStopError) as e4:
        R.extract_randomized_meta(adeg_d2_opp, "ecgcipa", T_CIPA, adsl=adsl)
    assert e4.value.code == R.E_ROSTER_CONFLICT

    # 反例 3（Astra 第 2 条 + agy 第 5 条）：P2 无 ADEG 行或仅第 2 天，ADSL 写表外/小写标签
    adeg_p1_only = adeg[adeg["APERIOD"] == 1].copy()
    adsl_unreg = synth.cipa_adsl_rows(["201"], seq=("Dofetilide", "Unregistered-X"))
    with pytest.raises(R.TrialStopError) as e5:
        R.build_roster_ecgcipa(adeg_p1_only, adsl_unreg, T_CIPA)
    assert e5.value.code == R.E_ROSTER_CONFLICT
    with pytest.raises(R.TrialStopError) as e6:
        R.extract_randomized_meta(adeg_p1_only, "ecgcipa", T_CIPA, adsl=adsl_unreg)
    assert e6.value.code == R.E_ROSTER_CONFLICT

    adeg_d2_only_lc = adeg.copy()
    adeg_d2_only_lc.loc[adeg_d2_only_lc["APERIOD"] == 2, "APERDAY"] = 2
    adeg_d2_only_lc.loc[adeg_d2_only_lc["APERIOD"] == 2, "TRTA"] = "diltiazem+dofetilide"
    adsl_lc = synth.cipa_adsl_rows(["201"], seq=("Dofetilide", "diltiazem+dofetilide"))
    with pytest.raises(R.TrialStopError) as e7:
        R.build_roster_ecgcipa(adeg_d2_only_lc, adsl_lc, T_CIPA)
    assert e7.value.code == R.E_ROSTER_CONFLICT
    with pytest.raises(R.TrialStopError) as e8:
        R.extract_randomized_meta(adeg_d2_only_lc, "ecgcipa", T_CIPA, adsl=adsl_lc)
    assert e8.value.code == R.E_ROSTER_CONFLICT

    # 反例 4：首日正常，追加第 2 天大小写变体或表外 TRTA
    for bad_trta in ("diltiazem+dofetilide", "Unregistered-X"):
        bad_row = adeg[(adeg["APERIOD"] == 2) & (adeg["DTYPE"] == "")].iloc[:1].copy()
        bad_row["APERDAY"] = 2
        bad_row["TRTA"] = bad_trta
        bad_row["EGREFID"] = "D2BAD01"
        adeg_bad = pd.concat([adeg, bad_row], ignore_index=True)
        with pytest.raises(R.TrialStopError) as eb1:
            R.build_roster_ecgcipa(adeg_bad, adsl, T_CIPA)
        assert eb1.value.code == R.E_ROSTER_CONFLICT
        with pytest.raises(R.TrialStopError) as eb2:
            R.extract_randomized_meta(adeg_bad, "ecgcipa", T_CIPA, adsl=adsl)
        assert eb2.value.code == R.E_ROSTER_CONFLICT

    # 正对照：P2 仅有第 2 天且 TRTA 与计划一致（另带非目标 APERIOD=3）正常通过
    adeg_ok = adeg.copy()
    adeg_ok.loc[adeg_ok["APERIOD"] == 2, "APERDAY"] = 2
    p3 = adeg_ok[adeg_ok["APERIOD"] == 1].iloc[:1].copy()
    p3["APERIOD"] = 3
    p3["APERDAY"] = 2
    p3["TRTA"] = "Moxifloxacin"
    p3["EGREFID"] = "CP3_OK"
    adeg_ok = pd.concat([adeg_ok, p3], ignore_index=True)
    r_ok = R.build_roster_ecgcipa(adeg_ok, adsl, T_CIPA)
    m_ok = R.extract_randomized_meta(adeg_ok, "ecgcipa", T_CIPA, adsl=adsl)
    assert len(r_ok) == 9
    assert set(m_ok["visit"].tolist()) == {"P1", "P2"}


def test_labelmap_non_integer_aperiod_stops():
    """复审第 1 轮条目 3：APERIOD 为非整数（如 2.5）时必须以 E_ROSTER_SCHEMA 停止，
    不得截断成 2 或跳过一致性检查；精确整数浮点（1.0/2.0）照常通过。"""
    adeg = synth.cipa_adeg_rows(["201"], seq=("Dofetilide", "Diltiazem+Dofetilide"))
    adsl = synth.cipa_adsl_rows(["201"], seq=("Dofetilide", "Diltiazem+Dofetilide"))

    # 反例 1（Astra 第 3 条原反例）：P2 某时间点 12 行改为 APERIOD=2.5 且 TRTA=Unregistered-X
    adeg_frac_unreg = adeg.copy()
    adeg_frac_unreg["APERIOD"] = adeg_frac_unreg["APERIOD"].astype(float)
    mask_pt = (adeg_frac_unreg["APERIOD"] == 2.0) & (adeg_frac_unreg["ATPTN"] == 2.0)
    assert int(mask_pt.sum()) == 12
    adeg_frac_unreg.loc[mask_pt, "APERIOD"] = 2.5
    adeg_frac_unreg.loc[mask_pt, "TRTA"] = "Unregistered-X"
    with pytest.raises(R.TrialStopError) as e1:
        R.build_roster_ecgcipa(adeg_frac_unreg, adsl, T_CIPA)
    assert e1.value.code == R.E_ROSTER_SCHEMA
    with pytest.raises(R.TrialStopError) as e2:
        R.extract_randomized_meta(adeg_frac_unreg, "ecgcipa", T_CIPA, adsl=adsl)
    assert e2.value.code == R.E_ROSTER_SCHEMA

    # 反例 2：即使 TRTA 合法，APERIOD=2.5（无论首日或第 2 天）也必须以 E_ROSTER_SCHEMA 停止
    adeg_frac_ok_trt = adeg.copy()
    adeg_frac_ok_trt["APERIOD"] = adeg_frac_ok_trt["APERIOD"].astype(float)
    adeg_frac_ok_trt.loc[mask_pt, "APERIOD"] = 2.5
    with pytest.raises(R.TrialStopError) as e3:
        R.build_roster_ecgcipa(adeg_frac_ok_trt, adsl, T_CIPA)
    assert e3.value.code == R.E_ROSTER_SCHEMA
    with pytest.raises(R.TrialStopError) as e4:
        R.extract_randomized_meta(adeg_frac_ok_trt, "ecgcipa", T_CIPA, adsl=adsl)
    assert e4.value.code == R.E_ROSTER_SCHEMA

    adeg_frac_d2 = adeg_frac_ok_trt.copy()
    adeg_frac_d2.loc[mask_pt, "APERDAY"] = 2
    with pytest.raises(R.TrialStopError) as e5:
        R.build_roster_ecgcipa(adeg_frac_d2, adsl, T_CIPA)
    assert e5.value.code == R.E_ROSTER_SCHEMA
    with pytest.raises(R.TrialStopError) as e6:
        R.extract_randomized_meta(adeg_frac_d2, "ecgcipa", T_CIPA, adsl=adsl)
    assert e6.value.code == R.E_ROSTER_SCHEMA

    # 正对照：精确整数浮点 1.0 / 2.0 正常通过
    adeg_int_float = adeg.copy()
    adeg_int_float["APERIOD"] = adeg_int_float["APERIOD"].astype(float)
    r_ok = R.build_roster_ecgcipa(adeg_int_float, adsl, T_CIPA)
    m_ok = R.extract_randomized_meta(adeg_int_float, "ecgcipa", T_CIPA, adsl=adsl)
    assert len(r_ok) == 18
    assert set(m_ok["visit"].tolist()) == {"P1", "P2"}


@pytest.mark.parametrize(
    "case_id",
    [
        "astra_blank_egrefid_blank_aperiod",
        "agy_n1b_baseline_aperiod1_blank_trta",
        "agy_n1c_average_aperiod1_blank_trta",
        "agy_n1d_screening_blank_egrefid_blank_aperiod",
        "agy_n1f_baseline_aperiod_na_blank_trta",
    ],
)
def test_labelmap_excluded_rows_do_not_stop(tmp_path, case_id):
    """复审第 2 轮回归（5 例，修前副本与修后均应通过，撤回本次修复后全部失败）：
    名单前置排除行（DTYPE 非空、ATPT 属 exclude_atpt_values、EGREFID 为空）
    不做期号解析与逐条治疗核对，在 build_roster_ecgcipa 与 extract_randomized_meta
    两个入口均不得误停。"""
    if case_id == "astra_blank_egrefid_blank_aperiod":
        # Astra 例：10 人发布者标签 CSV 中为 201 追加一行 DTYPE=""、普通时间点、
        # EGREFID=""、APERIOD=""、TRTA 与计划一致；两入口与 CLI+结构核对均须通过
        adeg_base, adsl = _make_publisher_cipa_10()
        extra = adeg_base[
            (adeg_base["USUBJID"] == "201")
            & (adeg_base["DTYPE"] == "")
            & (adeg_base["ATPT"] != "Baseline")
        ].iloc[[0]].copy()
        extra["EGREFID"] = ""
        extra["APERIOD"] = ""
        adeg_csv = tmp_path / "adeg_astra.csv"
        adsl_csv = tmp_path / "adsl_astra.csv"
        pd.concat([adeg_base, extra], ignore_index=True).to_csv(adeg_csv, index=False)
        adsl.to_csv(adsl_csv, index=False)

        adeg_read = R.read_clinical_csv(
            None, adeg_csv, T_CIPA["structural_columns"], mode="synthetic"
        )
        r = R.build_roster_ecgcipa(adeg_read, adsl, T_CIPA)
        m = R.extract_randomized_meta(adeg_read, "ecgcipa", T_CIPA, adsl=adsl)
        assert len(r) == 180
        assert int(r["n_records"].sum()) == 540
        assert len(m) == 20

        # 端到端 CLI + tools/check_roster_structure.py PASS
        dmm_subjs = [str(n) for n in range(101, 123)]
        dmm_df = synth.dmmld_clinical_rows(dmm_subjs)
        dmm_df.loc[dmm_df["TRTA"] == "Dofetilide", "VISIT"] = "P1"
        dmm_df.loc[dmm_df["TRTA"] == "Placebo", "VISIT"] = "P2"
        dmm_df.loc[dmm_df["RANDID"].isin(["121", "122"]), "TRTA"] = "Moxifloxacin"
        dmm_csv = tmp_path / "dmm.csv"
        dmm_df.to_csv(dmm_csv, index=False)
        dmm_ids = sorted(
            dmm_df[dmm_df["TRTA"].isin(["Dofetilide", "Placebo"])]["EGREFID"].unique()
        )
        cipa_ids = sorted(x for x in adeg_base["EGREFID"].unique() if x)
        dmm_rec, _, dmm_sums = synth.records_and_sums(dmm_ids, prefix="raw/dmm")
        cipa_rec, _, cipa_sums = synth.records_and_sums(cipa_ids, prefix="raw/cipa")
        dmm_rec_p = tmp_path / "dmm_rec.csv"
        cipa_rec_p = tmp_path / "cipa_rec.csv"
        dmm_sums_p = tmp_path / "dmm_sums.txt"
        cipa_sums_p = tmp_path / "cipa_sums.txt"
        dmm_rec.to_csv(dmm_rec_p, index=False)
        cipa_rec.to_csv(cipa_rec_p, index=False)
        dmm_sums_p.write_text(dmm_sums, encoding="utf-8")
        cipa_sums_p.write_text(cipa_sums, encoding="utf-8")
        work_dir = tmp_path / "work_astra"
        rc = cli_mod.main([
            "--synthetic", "--stage", "roster", "--work", str(work_dir),
            "--ecgdmmld-clinical", str(dmm_csv),
            "--ecgdmmld-records", str(dmm_rec_p),
            "--ecgdmmld-sha256sums", str(dmm_sums_p),
            "--ecgcipa-clinical", str(adeg_csv),
            "--ecgcipa-adsl", str(adsl_csv),
            "--ecgcipa-records", str(cipa_rec_p),
            "--ecgcipa-sha256sums", str(cipa_sums_p),
        ])
        assert rc == 0
        res = _load_checker_module().check_roster_structure(work_dir)
        assert res["status"] == "PASS", res["failures"]
        return

    # agy N1b / N1c / N1d / N1f（单受试者 201 发布者标签基线 + 对应排除行）
    adeg = synth.cipa_adeg_rows(["201"], seq=("Dofetilide", "Diltiazem+Dofetilide"))
    adsl = synth.cipa_adsl_rows(["201"], seq=("Dofetilide", "Diltiazem+Dofetilide"))
    extra = adeg[adeg["DTYPE"] == ""].iloc[[0]].copy()
    if case_id == "agy_n1b_baseline_aperiod1_blank_trta":
        extra["ATPT"] = "Baseline"
        extra["DTYPE"] = ""
        extra["EGREFID"] = "BX_N1B"
        extra["APERIOD"] = 1
        extra["TRTA"] = ""
    elif case_id == "agy_n1c_average_aperiod1_blank_trta":
        extra["DTYPE"] = "AVERAGE"
        extra["ATPT"] = "2 hrs"
        extra["EGREFID"] = "AVG_N1C"
        extra["APERIOD"] = 1
        extra["TRTA"] = ""
    elif case_id == "agy_n1d_screening_blank_egrefid_blank_aperiod":
        extra["EGREFID"] = ""
        extra["DTYPE"] = ""
        extra["ATPT"] = "Screening"
        extra["APERIOD"] = ""
        extra["TRTA"] = ""
    elif case_id == "agy_n1f_baseline_aperiod_na_blank_trta":
        extra["ATPT"] = "Baseline"
        extra["DTYPE"] = ""
        extra["EGREFID"] = "BX_N1F"
        extra["APERIOD"] = "NA"
        extra["TRTA"] = ""
    else:
        raise AssertionError(f"unexpected case_id {case_id}")

    adeg_case = pd.concat([adeg, extra], ignore_index=True)
    r = R.build_roster_ecgcipa(adeg_case, adsl, T_CIPA)
    m = R.extract_randomized_meta(adeg_case, "ecgcipa", T_CIPA, adsl=adsl)
    assert len(r) == 18
    assert int(r["n_records"].sum()) == 54
    assert set(m["visit"].tolist()) == {"P1", "P2"}


def test_labelmap_excluded_row_nonempty_trta_trial_mix_and_meta_na_period():
    """复审第 2 轮补充边界：
    1. 排除行上的非空 TRTA 仍计入全试验“两种写法并存”检查（保守停止 E_ROSTER_CONFLICT）；
    2. 排除行带合法非空 TRTA 与非数值 APERIOD='NA' 时，两入口（含 extract_randomized_meta）均正常通过。"""
    adeg = synth.cipa_adeg_rows(["201"], seq=("Dofetilide", "Diltiazem+Dofetilide"))
    adsl = synth.cipa_adsl_rows(["201"], seq=("Dofetilide", "Diltiazem+Dofetilide"))

    # 1. 排除行（Baseline / AVERAGE / 空 EGREFID）带非空混用 TRTA="Diltiazem" 仍须触发全试验混用停止
    for kind in ("baseline", "average", "blank_egrefid"):
        bad = adeg[adeg["DTYPE"] == ""].iloc[[0]].copy()
        bad["TRTA"] = "Diltiazem"
        bad["APERIOD"] = ""
        if kind == "baseline":
            bad["ATPT"] = "Baseline"
            bad["EGREFID"] = "BX_MIX"
        elif kind == "average":
            bad["DTYPE"] = "AVERAGE"
            bad["EGREFID"] = "AVG_MIX"
        else:
            bad["EGREFID"] = ""
        adeg_mix = pd.concat([adeg, bad], ignore_index=True)
        with pytest.raises(R.TrialStopError) as e1:
            R.build_roster_ecgcipa(adeg_mix, adsl, T_CIPA)
        assert e1.value.code == R.E_ROSTER_CONFLICT
        with pytest.raises(R.TrialStopError) as e2:
            R.extract_randomized_meta(adeg_mix, "ecgcipa", T_CIPA, adsl=adsl)
        assert e2.value.code == R.E_ROSTER_CONFLICT

    # 2. 排除行带合法非空 TRTA="Dofetilide" 与 APERIOD="NA" 时，两入口均不报错
    ok_row = adeg[adeg["DTYPE"] == ""].iloc[[0]].copy()
    ok_row["ATPT"] = "Baseline"
    ok_row["DTYPE"] = ""
    ok_row["EGREFID"] = "BX_NA_VALID_TRTA"
    ok_row["APERIOD"] = "NA"
    ok_row["TRTA"] = "Dofetilide"
    adeg_ok = pd.concat([adeg, ok_row], ignore_index=True)
    r = R.build_roster_ecgcipa(adeg_ok, adsl, T_CIPA)
    m = R.extract_randomized_meta(adeg_ok, "ecgcipa", T_CIPA, adsl=adsl)
    assert len(r) == 18
    assert set(m["visit"].tolist()) == {"P1", "P2"}


@pytest.mark.parametrize(
    "only_kind",
    [
        "blank_egrefid",
        "average",
        "baseline",
    ],
)
def test_labelmap_meta_keeps_period_with_only_excluded_rows(tmp_path, only_kind):
    """复审第 3 轮回归（3 例，修后与 fix2/backup-pre 均通过，撤回本次修复后全部失败）：
    201 号 P1 完整，P2 只剩带合法期号 (APERIOD=2) 且与计划一致治疗
    (TRTA=Diltiazem+Dofetilide) 的排除行（空 EGREFID / DTYPE=AVERAGE /
    ATPT=Baseline）时，P2 实际已发生但无合格波形，extract_randomized_meta
    须保留 P1,P2，sequence_visit_table 须输出 ('P1',1,1,0) 与 ('P2',1,0,1)。"""
    seq = ("Dofetilide", "Diltiazem+Dofetilide")
    adeg = synth.cipa_adeg_rows(["201"], seq=seq)
    adsl = synth.cipa_adsl_rows(["201"], seq=seq)
    p1 = adeg[adeg["APERIOD"] == 1].copy()
    p2_tpl = adeg[(adeg["APERIOD"] == 2) & (adeg["ATPTN"] == 2.0)]

    if only_kind == "blank_egrefid":
        p2_row = p2_tpl[p2_tpl["DTYPE"] == ""].iloc[[0]].copy()
        p2_row["EGREFID"] = ""
    elif only_kind == "average":
        p2_row = p2_tpl[p2_tpl["DTYPE"] == "AVERAGE"].iloc[[0]].copy()
    elif only_kind == "baseline":
        p2_row = p2_tpl[p2_tpl["DTYPE"] == ""].iloc[[0]].copy()
        p2_row["ATPT"] = "Baseline"
        p2_row["ATPTN"] = 0
        p2_row["EGREFID"] = "P2_ONLY_BASELINE"
    else:
        raise AssertionError(f"unexpected only_kind {only_kind}")

    adeg_csv = tmp_path / f"adeg_p2_only_{only_kind}.csv"
    pd.concat([p1, p2_row], ignore_index=True).to_csv(adeg_csv, index=False)
    adeg_read = R.read_clinical_csv(
        None, adeg_csv, T_CIPA["structural_columns"], mode="synthetic"
    )

    rc = R.build_roster_ecgcipa(adeg_read, adsl, T_CIPA)
    assert len(rc) == 9
    assert int(rc["n_records"].sum()) == 27
    qcc = {i: (True, "") for ids in rc["record_ids"] for i in ids}
    rqc = summarize.apply_qc(rc, qcc)
    _, stc = summarize.flow_table(rqc, T_CIPA, extra_subjects=["201"])
    rmc = R.extract_randomized_meta(adeg_read, "ecgcipa", T_CIPA, adsl=adsl)
    assert sorted(rmc["visit"].tolist()) == ["P1", "P2"]

    svc = summarize.sequence_visit_table(
        stc, rmc, "ecgcipa", roster_qc=rqc, tspec=T_CIPA
    )
    summary_rows = list(
        svc[["visit", "n_randomized", "n_included", "n_missing"]].itertuples(
            index=False, name=None
        )
    )
    assert summary_rows == [("P1", 1, 1, 0), ("P2", 1, 0, 1)]


def test_labelmap_meta_excluded_row_invalid_fields_neither_prove_nor_stop():
    """复审第 3 轮负边界：P2 仅剩排除行，但排除行带空/NA/非整数 APERIOD 或
    空/与计划不一致的 TRTA 时，既不能触发停止，也不能证明 P2 已发生。"""
    seq = ("Dofetilide", "Diltiazem+Dofetilide")
    adeg = synth.cipa_adeg_rows(["201"], seq=seq)
    adsl = synth.cipa_adsl_rows(["201"], seq=seq)
    p1 = adeg[adeg["APERIOD"] == 1].copy()
    p2_base = adeg[(adeg["APERIOD"] == 2) & (adeg["DTYPE"] == "")].iloc[[0]].copy()

    cases = [
        {"EGREFID": "", "APERIOD": "", "TRTA": "Diltiazem+Dofetilide"},
        {"ATPT": "Baseline", "EGREFID": "P2_NA", "APERIOD": "NA", "TRTA": "Diltiazem+Dofetilide"},
        {"DTYPE": "AVERAGE", "EGREFID": "P2_2P5", "APERIOD": 2.5, "TRTA": "Diltiazem+Dofetilide"},
        {"ATPT": "Baseline", "EGREFID": "P2_EMPTY_TRTA", "APERIOD": 2, "TRTA": ""},
        {"DTYPE": "AVERAGE", "EGREFID": "P2_WRONG_TRTA", "APERIOD": 2, "TRTA": "Dofetilide"},
        {"EGREFID": "", "APERIOD": 2, "TRTA": "Moxifloxacin"},
    ]
    for overrides in cases:
        p2_row = p2_base.copy()
        for k, v in overrides.items():
            p2_row[k] = v
        adeg_case = pd.concat([p1, p2_row], ignore_index=True)
        rc = R.build_roster_ecgcipa(adeg_case, adsl, T_CIPA)
        rmc = R.extract_randomized_meta(adeg_case, "ecgcipa", T_CIPA, adsl=adsl)
        assert len(rc) == 9
        assert rmc["visit"].tolist() == ["P1"], (overrides, rmc.to_dict("records"))
