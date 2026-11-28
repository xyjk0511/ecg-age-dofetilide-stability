"""登记后第 4 轮修复回归测试（依据 work/postreg-fix3/review3/审查报告.md）。

只覆盖本轮指定的两条，每条均含正例与负对照，全部使用测试内自造合成夹具，
不依赖 work/ 或固定磁盘路径：
- 条目 1（HIGH/B）：规范等价的同名访视漏检。同一受试者两个治疗角色的实际访视
  在 Unicode NFC 规范化后相同（如 NFD "o"+U+0302 与 NFC "U+00F4"），结构核对
  工具必须判为同一访视并 FAIL、退出 1；同名同编码仍 FAIL；合法不同访视名仍 PASS。
- 条目 2（MEDIUM/C）：纯数字访视标签不得被数值推断合并。CSV 中 "01" 与 "1"、
  "9007199254740992" 与 "9007199254740993" 必须按原文本保留为不同访视，
  20 对完整、工具 PASS，不得合并。
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import cli, roster as R, synth
from analysis.spec import load_spec, trial_spec

SPEC = load_spec()
T_DMM = trial_spec(SPEC, "ecgdmmld")
CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(
    subprocess, "CREATE_NO_WINDOW") else 0

# 复审第二节反例：安慰剂期 "ô" 写成 NFD（o + U+0302），活性期为 NFC（U+00F4）
VISIT_NFC = "Visite de contr\u00f4le 1"
VISIT_NFD = "Visite de contro\u0302le 1"
assert VISIT_NFD != VISIT_NFC  # 逐字符不同、NFC 后相等


def _load_checker_module():
    tool_path = ROOT / "tools" / "check_roster_structure.py"
    assert tool_path.is_file(), f"missing checker tool: {tool_path}"
    spec = importlib.util.spec_from_file_location(
        "check_roster_structure_fix4", tool_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_synthetic_roster_work(
    tmp_path: Path,
    *,
    visit_active: str = "P1",
    visit_placebo: str = "P2",
    non_target_visit: str = "",
    override_101_placebo_visit: str | None = None,
    override_101_active_visit: str | None = None,
) -> tuple[int, Path]:
    """用正式 cli.main(--synthetic --stage roster) 构造 20 对 DMM + 10 人 CiPA 工作目录。"""
    inp = tmp_path / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    work = tmp_path / "work"

    ds = [str(n) for n in range(101, 121)]
    cs = [str(n) for n in range(201, 211)]

    dmm = synth.dmmld_clinical_rows(ds)
    morn = dmm[dmm["TPT"] > 0].copy()
    morn["EGREFID"] = "M" + morn["EGREFID"].astype(str)
    morn["TPT"] = morn["TPT"].map({6.5: 1.5, 7.0: 2.0, 7.5: 2.5, 8.0: 3.0})
    dmm = pd.concat([dmm, morn], ignore_index=True)
    dmm["VISIT"] = np.where(dmm["TRTA"] == "Placebo", visit_placebo, visit_active)

    if override_101_placebo_visit is not None:
        dmm.loc[
            (dmm["RANDID"] == "101") & (dmm["TRTA"] == "Placebo"), "VISIT"
        ] = override_101_placebo_visit
    if override_101_active_visit is not None:
        dmm.loc[
            (dmm["RANDID"] == "101") & (dmm["TRTA"] == "Dofetilide"), "VISIT"
        ] = override_101_active_visit

    extra = dmm.iloc[:2].copy()
    extra["RANDID"] = ["121", "122"]
    extra["TRTA"] = "Other"
    extra["VISIT"] = non_target_visit
    extra["EGREFID"] = ["X1", "X2"]
    dmm = pd.concat([dmm, extra], ignore_index=True)

    adeg = synth.cipa_adeg_rows(cs)
    adsl = synth.cipa_adsl_rows(cs)
    flip = {"Dofetilide": "Diltiazem", "Diltiazem": "Dofetilide"}
    m_adeg = adeg["USUBJID"].isin(cs[5:])
    adeg.loc[m_adeg, "TRTA"] = adeg.loc[m_adeg, "TRTA"].map(flip)
    for col in ("TRT01P", "TRT02P"):
        adsl.loc[adsl["USUBJID"].isin(cs[5:]), col] = (
            adsl.loc[adsl["USUBJID"].isin(cs[5:]), col].map(flip)
        )

    dmm_csv = inp / "ecgdmmld_clinical.csv"
    adeg_csv = inp / "ecgcipa_adeg.csv"
    adsl_csv = inp / "ecgcipa_adsl.csv"
    dmm.to_csv(dmm_csv, index=False)
    adeg.to_csv(adeg_csv, index=False)
    adsl.to_csv(adsl_csv, index=False)

    dmm_rec_lines, dmm_sum_lines = [], []
    for _, r in dmm[dmm["EGREFID"] != ""].drop_duplicates("EGREFID").iterrows():
        rel = f"raw/{r['RANDID']}/{r['EGREFID']}"
        dmm_rec_lines.append(rel)
        dmm_sum_lines.append(f"{'a'*64}  {rel}.hea")
        dmm_sum_lines.append(f"{'b'*64}  {rel}.dat")
    dmm_rec_p = inp / "ecgdmmld_records.csv"
    dmm_sum_p = inp / "ecgdmmld_sha256sums.txt"
    dmm_rec_p.write_text("\n".join(dmm_rec_lines) + "\n", encoding="utf-8")
    dmm_sum_p.write_text("\n".join(dmm_sum_lines) + "\n", encoding="utf-8")

    cipa_rec_lines, cipa_sum_lines = [], []
    for _, r in adeg[adeg["EGREFID"] != ""].drop_duplicates("EGREFID").iterrows():
        rel = f"raw/{r['USUBJID']}/{r['EGREFID']}"
        cipa_rec_lines.append(rel)
        cipa_sum_lines.append(f"{'c'*64}  {rel}.hea")
        cipa_sum_lines.append(f"{'d'*64}  {rel}.dat")
    cipa_rec_p = inp / "ecgcipa_records.csv"
    cipa_sum_p = inp / "ecgcipa_sha256sums.txt"
    cipa_rec_p.write_text("\n".join(cipa_rec_lines) + "\n", encoding="utf-8")
    cipa_sum_p.write_text("\n".join(cipa_sum_lines) + "\n", encoding="utf-8")

    rc = cli.main([
        "--synthetic",
        "--stage", "roster",
        "--work", str(work),
        "--ecgdmmld-clinical", str(dmm_csv),
        "--ecgdmmld-records", str(dmm_rec_p),
        "--ecgdmmld-sha256sums", str(dmm_sum_p),
        "--ecgcipa-clinical", str(adeg_csv),
        "--ecgcipa-adsl", str(adsl_csv),
        "--ecgcipa-records", str(cipa_rec_p),
        "--ecgcipa-sha256sums", str(cipa_sum_p),
    ])
    return rc, work


# ---------- 条目 1（HIGH/B）：规范等价的同名访视必须判为同一访视 ----------

def test_postreg4_item1_nfd_equivalent_visit_same_periods_fails(tmp_path):
    """复审第二节反例：101 活性期 "Visite de contrôle 1"（NFC）与
    安慰剂期 "Visite de contrôle 1"（NFD，o+U+0302）逐字符不同、NFC 后相等，
    结构核对工具必须报 same_visit_across_periods=1、19/20 对、FAIL、退出 1。"""
    checker = _load_checker_module()
    tool_path = ROOT / "tools" / "check_roster_structure.py"

    rc, work = _build_synthetic_roster_work(
        tmp_path / "nfd_same",
        visit_active="P1",
        visit_placebo="P2",
        override_101_active_visit=VISIT_NFC,
        override_101_placebo_visit=VISIT_NFD,
    )
    assert rc == 0, "roster itself does not compare visits across periods"
    res = checker.check_roster_structure(work)
    assert res["status"] == "FAIL", res
    assert res["counts"].get("ecgdmmld_same_visit_across_periods") == 1
    assert res["counts"].get("ecgdmmld_complete_pairs") == 19

    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", str(tool_path), str(work)],
        capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN,
    )
    assert proc.returncode == 1
    assert "STATUS: FAIL" in proc.stdout


def test_postreg4_item1_same_encoding_same_visit_still_fails(tmp_path):
    """负对照：同名同编码（两期都是 NFC 的 "Visite de contrôle 1"）仍必须 FAIL。"""
    checker = _load_checker_module()
    rc, work = _build_synthetic_roster_work(
        tmp_path / "nfc_same",
        visit_active="P1",
        visit_placebo="P2",
        override_101_active_visit=VISIT_NFC,
        override_101_placebo_visit=VISIT_NFC,
    )
    assert rc == 0
    res = checker.check_roster_structure(work)
    assert res["status"] == "FAIL", res
    assert res["counts"].get("ecgdmmld_same_visit_across_periods") == 1
    assert res["counts"].get("ecgdmmld_complete_pairs") == 19


def test_postreg4_item1_different_legal_visits_pass(tmp_path):
    """正例：不同的合法访视名（一 NFC 文本、一普通文本）仍 PASS、20 对完整。"""
    checker = _load_checker_module()
    rc, work = _build_synthetic_roster_work(
        tmp_path / "nfd_diff",
        visit_active=VISIT_NFC,
        visit_placebo="Follow-up B",
    )
    assert rc == 0
    res = checker.check_roster_structure(work)
    assert res["status"] == "PASS", res
    assert res["counts"].get("ecgdmmld_same_visit_across_periods") == 0
    assert res["counts"].get("ecgdmmld_complete_pairs") == 20


def test_postreg4_item1_roster_period_conflicts_use_nfc():
    """roster.py 侧：同一治疗期内 NFD 与 NFC 写法混合判冲突一致；
    跨期同访视不拦截（保持既有行为）。"""
    d = synth.dmmld_clinical_rows(["101"])
    d["VISIT"] = np.where(d["TRTA"] == "Placebo", "P2", VISIT_NFC)
    # 活性期 8.0h 三点改成 NFD：同期内 NFC/NFD 应判为同一访视、不冲突
    d.loc[
        (d["TRTA"] == "Dofetilide") & (d["TPT"] == 8.0), "VISIT"
    ] = VISIT_NFD
    roster = R.build_roster_ecgdmmld(d, T_DMM)
    assert set(roster.loc[roster["period_role"] == "active", "visit"]) == {
        VISIT_NFC
    }
    # 跨期同访视（两期都 P1）在 roster 侧不拦截（与 fix3 决定一致）
    d2 = synth.dmmld_clinical_rows(["101"])
    d2["VISIT"] = "P1"
    r2 = R.build_roster_ecgdmmld(d2, T_DMM)
    # 两期同访视在 roster 侧不拦截：每人每期 1 基线 + 4 窗点共 10 行
    assert len(r2) == 10


# ---------- 条目 2（MEDIUM/C）：纯数字访视标签按文本保留，不得合并 ----------

def test_postreg4_item2_numeric_visit_labels_not_merged(tmp_path):
    """复审第三节第 1 条反例：两期 "01" 与 "1"（文本不同、数值相同）、
    非目标期 "99"；预期按原文本保留、20 对完整、结构核对 PASS。"""
    checker = _load_checker_module()
    tool_path = ROOT / "tools" / "check_roster_structure.py"

    rc, work = _build_synthetic_roster_work(
        tmp_path / "num_labels",
        visit_active="01",
        visit_placebo="1",
        non_target_visit="99",
    )
    assert rc == 0
    ros = pd.read_csv(
        work / "roster" / "roster_ecgdmmld.csv",
        dtype=str, keep_default_na=False,
    )
    assert set(ros.loc[ros["period_role"] == "active", "visit"]) == {"01"}
    assert set(ros.loc[ros["period_role"] == "comparator", "visit"]) == {"1"}

    res = checker.check_roster_structure(work)
    assert res["status"] == "PASS", res
    assert res["counts"].get("ecgdmmld_same_visit_across_periods") == 0
    assert res["counts"].get("ecgdmmld_complete_pairs") == 20

    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", str(tool_path), str(work)],
        capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "STATUS: PASS" in proc.stdout


def test_postreg4_item2_big_int_visit_labels_not_merged(tmp_path):
    """复审同条第二个反例：9007199254740992 与 9007199254740993、非目标期 1.5，
    两标签数值本身不同，也不得因浮点/数值推断合并或转成 9007199254740992.0。"""
    checker = _load_checker_module()
    rc, work = _build_synthetic_roster_work(
        tmp_path / "bigint_labels",
        visit_active="9007199254740992",
        visit_placebo="9007199254740993",
        non_target_visit="1.5",
    )
    assert rc == 0
    ros = pd.read_csv(
        work / "roster" / "roster_ecgdmmld.csv",
        dtype=str, keep_default_na=False,
    )
    assert set(ros.loc[ros["period_role"] == "active", "visit"]) == {
        "9007199254740992"
    }
    assert set(ros.loc[ros["period_role"] == "comparator", "visit"]) == {
        "9007199254740993"
    }
    res = checker.check_roster_structure(work)
    assert res["status"] == "PASS", res
    assert res["counts"].get("ecgdmmld_same_visit_across_periods") == 0
    assert res["counts"].get("ecgdmmld_complete_pairs") == 20


def test_postreg4_item2_numeric_labels_preserved_via_read_path(tmp_path):
    """正例补充：经 CSV 入口（含 pandas 缺失记号恢复）后 "01" 保持文本 "01"，
    不归一成 "1"；随机化表也按原文本保留两期不同访视。"""
    rc, work = _build_synthetic_roster_work(
        tmp_path / "num_read_path",
        visit_active="01",
        visit_placebo="1",
        non_target_visit="99",
    )
    assert rc == 0
    rand = pd.read_csv(
        work / "roster" / "randomized_ecgdmmld.csv",
        dtype=str, keep_default_na=False,
    )
    sub = rand[rand["subject"] == "101"]
    assert set(sub["visit"]) == {"01", "1"}
