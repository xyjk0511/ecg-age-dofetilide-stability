"""登记后第 3 轮修复回归测试（依据 work/postreg-fix3/REVIEW2.md）。

覆盖第 2 轮复审指出的待修条目，每条均含正例与负对照，
全部使用测试内自造合成夹具，不依赖 work/ 或固定磁盘路径：
- 条目 1（HIGH/B）：整期或部分点访视写成 " NA "、"NA"、"na"、" n/a "、" NULL "、
  " <NA> "、" None "、" unknown " 等缺失记号（含首尾空白与大小写变体）时，必须在
  roster 阶段以 E_ROSTER_CONFLICT 停止且不生成回执；合法访视名（如
  " Treatment Visit 03 "、"Follow-up B"）仍通过并解锁 QT。
- 条目 2（HIGH/B，结构核对工具侧）：同一受试者两个治疗期指向同一次实际访视
  （复审第二节第 1 条反例：101 安慰剂期 P2 改为 P1）时，tools/check_roster_structure.py
  必须比较同一人两个治疗角色的实际访视并输出 FAIL（退出码 1）；任意合法不同访视名
  （如 " Treatment Visit 03 " 与 "Follow-up B"）通过。
  （注：roster.py 侧强制拦截与既有不可改旧测试 test_fix1_regressions.py 冲突，按任务书
  已停下并列证据，本轮不改旧测试。）
- 条目 3（D 类，结构核对工具加固与已知限制）：
  3a. CiPA 表中出现 Part 1 编号（非 spec.json:99 规定的 "2" 前缀，如将 201 改为 101）
      时 FAIL；
  3b. CiPA 期号与访视矛盾（保留期号 1/2 但两期访视均改为 P1）时 FAIL；
  3c. 回执 trials 字段类型错误（如非空列表）时输出 FAIL 和字段类型错误（退出码 1），
      不得抛 AttributeError 等未捕获异常；
  3d. KNOWN_LIMITATIONS.md 如实记录第 1、2、3 条及 qtgate/summarize 直接调用情形。
"""
from __future__ import annotations

import importlib.util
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

from analysis import cli, gate as G, qtgate as Q, roster as R, synth
from analysis.spec import load_spec, trial_spec

SPEC = load_spec()
T_DMM = trial_spec(SPEC, "ecgdmmld")
T_CIPA = trial_spec(SPEC, "ecgcipa")
CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(
    subprocess, "CREATE_NO_WINDOW") else 0


def _load_checker_module():
    tool_path = ROOT / "tools" / "check_roster_structure.py"
    assert tool_path.is_file(), f"missing checker tool: {tool_path}"
    spec = importlib.util.spec_from_file_location(
        "check_roster_structure_fix3", tool_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_synthetic_roster_work(
    tmp_path: Path,
    *,
    visit_active: str = "P1",
    visit_placebo: str = "P2",
    override_101_placebo_visit: str | None = None,
    override_101_active_visit: str | None = None,
) -> tuple[int, Path]:
    """用正式 cli.main(--synthetic --stage roster) 构造 20 对 DMM + 10 人 5:5 CiPA 工作目录。"""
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
    extra["VISIT"] = ""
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


def _rehash_receipt(work: Path, rel_paths: list[str]) -> None:
    rec_p = work / "stages" / "roster_receipt.json"
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    for rel in rel_paths:
        rec["artifacts"][rel] = G.sha256_file(work / rel)
    rec_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")


# ---------- 条目 1（HIGH/B）：带空格/大小写缺失记号 VISIT 必须在 roster 停 ----------

def test_postreg3_item1_padded_na_visit_stops_and_valid_custom_names_pass(tmp_path):
    """复审反例：整期访视写成 ' NA '、'NA'、'na'、' n/a '、' NULL '、' <NA> '、' None '
    等缺失记号时，必须在 roster 阶段以 E_ROSTER_CONFLICT 停止且不生成回执；
    合法访视名（' Treatment Visit 03 ' 与 'Follow-up B'）仍通过并解锁 QT。"""
    # 负对照 1：逐一测试各类带空白及大小写缺失记号（整期）-> build_roster 与 morning 均停
    missing_tokens = (
        " NA ", "NA", "na", " na ", " Na ", " n/a ", " N/A ",
        " NULL ", " null ", " <NA> ", " None ", " nan ", " unknown ",
    )
    for tok in missing_tokens:
        d = synth.dmmld_clinical_rows(["101", "102"])
        d["VISIT"] = np.where(d["TRTA"] == "Placebo", "P2", "P1")
        d.loc[(d["RANDID"] == "101") & (d["TRTA"] == "Dofetilide"), "VISIT"] = tok
        with pytest.raises(R.TrialStopError) as e_main:
            R.build_roster_ecgdmmld(d, T_DMM)
        assert e_main.value.code == R.E_ROSTER_CONFLICT, f"token={tok!r}"
        with pytest.raises(R.TrialStopError) as e_morn:
            R.build_roster_ecgdmmld_morning(d, T_DMM)
        assert e_morn.value.code == R.E_ROSTER_CONFLICT, f"token={tok!r}"

        # 随机化元信息提取也不得把 " NA " 等缺失记号当成真实访视名
        meta = R.extract_randomized_meta(d, "ecgdmmld", T_DMM)
        vis_101 = set(meta.loc[meta["subject"] == "101", "visit"])
        assert tok.strip() not in vis_101

    # 负对照 2：部分点写成 " NA " 也必须以 E_ROSTER_CONFLICT 停止
    d_part = synth.dmmld_clinical_rows(["101"])
    d_part["VISIT"] = np.where(d_part["TRTA"] == "Placebo", "P2", "P1")
    d_part.loc[
        (d_part["TRTA"] == "Dofetilide") & (d_part["TPT"] == 8.0), "VISIT"
    ] = " NA "
    with pytest.raises(R.TrialStopError) as e_part:
        R.build_roster_ecgdmmld(d_part, T_DMM)
    assert e_part.value.code == R.E_ROSTER_CONFLICT

    # 负对照 3（CLI 端到端，复审第一节原反例）：" NA "、"NA"、"na" 经 CSV 读取均退出 11 且无回执
    for tag, tok in (("padded_na", " NA "), ("exact_na", "NA"), ("lower_na", "na")):
        rc, work_bad = _build_synthetic_roster_work(
            tmp_path / tag, override_101_active_visit=tok
        )
        assert rc == 11, f"expected exit 11 for {tok!r}, got {rc}"
        assert not (work_bad / "stages" / "roster_receipt.json").exists()

    # 正例（复审第一节合法自定义访视名）：" Treatment Visit 03 " 与 "Follow-up B" 全链通过
    rc_ok, work_ok = _build_synthetic_roster_work(
        tmp_path / "valid_custom_visits",
        visit_active=" Treatment Visit 03 ",
        visit_placebo="Follow-up B",
    )
    assert rc_ok == 0
    assert (work_ok / "stages" / "roster_receipt.json").is_file()
    ros = pd.read_csv(
        work_ok / "roster" / "roster_ecgdmmld.csv",
        dtype=str,
        keep_default_na=False,
    )
    assert set(ros.loc[ros["period_role"] == "active", "visit"]) == {
        "Treatment Visit 03"
    }
    assert set(ros.loc[ros["period_role"] == "comparator", "visit"]) == {
        "Follow-up B"
    }
    # 同期合法自定义访视经 QT 闸门正常解锁
    d_ok = pd.read_csv(
        tmp_path / "valid_custom_visits" / "inputs" / "ecgdmmld_clinical.csv"
    )
    r_df = R.build_roster_ecgdmmld(d_ok, T_DMM)
    qt_rec = Q.run_qt_gate(d_ok[T_DMM["qt_columns"]], r_df, SPEC, T_DMM)
    assert qt_rec["conclusion"] == "unlock"
    assert qt_rec["trials"]["ecgdmmld"]["n_pairs"] == 20


# ---------- 条目 2（HIGH/B，核对工具侧）：同受试者两期同访视必须 FAIL ----------

def test_postreg3_item2_checker_rejects_same_visit_across_periods_and_allows_custom(tmp_path):
    """复审第二节第 1 条反例：101 安慰剂期 P2 改为 P1（与活性期同访视）时，
    tools/check_roster_structure.py 必须输出 FAIL 且退出码 1（不得报 20/20 PASS）；
    任意合法不同访视名（如 ' Treatment Visit 03 ' 与 'Follow-up B'）必须 PASS。"""
    checker = _load_checker_module()
    tool_path = ROOT / "tools" / "check_roster_structure.py"

    # 负对照 1（复审原反例）：101 安慰剂期 P2 -> P1，其余不变
    rc_same, work_same = _build_synthetic_roster_work(
        tmp_path / "same_visit",
        visit_active="P1",
        visit_placebo="P2",
        override_101_placebo_visit="P1",
    )
    assert rc_same == 0
    res_same = checker.check_roster_structure(work_same)
    assert res_same["status"] == "FAIL", res_same
    assert res_same["counts"]["ecgdmmld_complete_pairs"] == 19
    assert res_same["counts"].get("ecgdmmld_same_visit_across_periods") == 1
    assert any("same_visit" in f for f in res_same["failures"])

    proc_same = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", str(tool_path), str(work_same)],
        capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN,
    )
    assert proc_same.returncode == 1
    assert "STATUS: FAIL" in proc_same.stdout

    # 负对照 2：工具纵深防御对 roster 表中人为篡改为 "NA" / "na" 的访视也必须 FAIL
    rc_na, work_na = _build_synthetic_roster_work(tmp_path / "tamper_na")
    assert rc_na == 0
    ros_p = work_na / "roster" / "roster_ecgdmmld.csv"
    df_ros = pd.read_csv(ros_p, dtype=str, keep_default_na=False)
    df_ros.loc[
        (df_ros["subject"] == "101") & (df_ros["period_role"] == "active"),
        "visit",
    ] = "NA"
    df_ros.to_csv(ros_p, index=False)
    _rehash_receipt(work_na, ["roster/roster_ecgdmmld.csv"])
    res_na = checker.check_roster_structure(work_na)
    assert res_na["status"] == "FAIL", res_na
    assert res_na["counts"]["ecgdmmld_complete_pairs"] == 19

    # 正例：任意合法不同访视名（" Treatment Visit 03 " 与 "Follow-up B"）PASS
    rc_custom, work_custom = _build_synthetic_roster_work(
        tmp_path / "custom_valid",
        visit_active=" Treatment Visit 03 ",
        visit_placebo="Follow-up B",
    )
    assert rc_custom == 0
    res_custom = checker.check_roster_structure(work_custom)
    assert res_custom["status"] == "PASS", res_custom
    assert res_custom["counts"]["ecgdmmld_complete_pairs"] == 20
    assert res_custom["counts"].get("ecgdmmld_same_visit_across_periods") == 0


# ---------- 条目 3（D 类）：CiPA Part1 编号、期号与访视矛盾、回执 trials 类型错误 ----------

def test_postreg3_item3_checker_cipa_part1_visit_mismatch_and_bad_trials_type(tmp_path):
    """复审第二节第 2、3 条反例：
    1. CiPA 表中出现 Part 1 编号（将 201 改为 101）-> FAIL；
    2. CiPA 保留期号 1/2 但两期访视均改为 P1 -> FAIL；
    3. 回执 trials 字段改为非空列表 -> 输出 STATUS: FAIL 与字段类型错误，不抛异常；
    4. KNOWN_LIMITATIONS.md 如实记录第 1/2/3 条及 qtgate/summarize 直接调用情形。"""
    checker = _load_checker_module()
    tool_path = ROOT / "tools" / "check_roster_structure.py"

    # 负对照 1（复审第二节第 2 条案例一）：两张 CiPA 表中 201 -> 101（Part 1 编号）
    rc1, work_p1 = _build_synthetic_roster_work(tmp_path / "cipa_part1")
    assert rc1 == 0
    for fname in ("roster_ecgcipa.csv", "randomized_ecgcipa.csv"):
        p = work_p1 / "roster" / fname
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        df.loc[df["subject"] == "201", "subject"] = "101"
        df.to_csv(p, index=False)
    _rehash_receipt(
        work_p1, ["roster/roster_ecgcipa.csv", "roster/randomized_ecgcipa.csv"]
    )
    res_p1 = checker.check_roster_structure(work_p1)
    assert res_p1["status"] == "FAIL", res_p1
    assert "101" in res_p1["counts"].get("ecgcipa_non_part2_subjects", [])
    assert any("part2" in f.lower() for f in res_p1["failures"])

    # 负对照 2（复审第二节第 2 条案例二）：CiPA 保留期号 1/2，但 201 两张表访视全改为 P1
    rc2, work_vis = _build_synthetic_roster_work(tmp_path / "cipa_visits")
    assert rc2 == 0
    for fname in ("roster_ecgcipa.csv", "randomized_ecgcipa.csv"):
        p = work_vis / "roster" / fname
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        df.loc[df["subject"] == "201", "visit"] = "P1"
        df.to_csv(p, index=False)
    _rehash_receipt(
        work_vis, ["roster/roster_ecgcipa.csv", "roster/randomized_ecgcipa.csv"]
    )
    res_vis = checker.check_roster_structure(work_vis)
    assert res_vis["status"] == "FAIL", res_vis
    assert res_vis["counts"]["ecgcipa_complete_subjects"] == 9
    assert any("visit" in f.lower() for f in res_vis["failures"])

    # 负对照 3（复审第二节第 3 条）：回执 trials 改为非空列表 -> 输出 FAIL 且无 traceback
    rc3, work_bt = _build_synthetic_roster_work(tmp_path / "bad_trials")
    assert rc3 == 0
    rec_p = work_bt / "stages" / "roster_receipt.json"
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    rec["trials"] = ["ecgdmmld", "ecgcipa"]
    rec_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")

    res_bt = checker.check_roster_structure(work_bt)
    assert res_bt["status"] == "FAIL"
    assert any("trials" in f and "dict" in f for f in res_bt["failures"])

    proc_bt = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", str(tool_path), str(work_bt)],
        capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN,
    )
    assert proc_bt.returncode == 1
    assert "STATUS: FAIL" in proc_bt.stdout
    assert "AttributeError" not in proc_bt.stderr
    assert proc_bt.stderr.strip() == ""

    proc_bt_json = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", str(tool_path), str(work_bt), "--json"],
        capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN,
    )
    assert proc_bt_json.returncode == 1
    parsed = json.loads(proc_bt_json.stdout)
    assert parsed["status"] == "FAIL"

    # 正例：未篡改的标准 CiPA 名单与合法 dict 回执仍 PASS
    rc_ok, work_ok = _build_synthetic_roster_work(tmp_path / "cipa_ok")
    assert rc_ok == 0
    res_ok = checker.check_roster_structure(work_ok)
    assert res_ok["status"] == "PASS", res_ok
    assert res_ok["counts"]["ecgcipa_non_part2_subjects"] == []
    assert res_ok["counts"]["ecgcipa_complete_subjects"] == 10

    # KNOWN_LIMITATIONS.md 如实记录第 3 轮处理与 qtgate/summarize 直接调用情形
    kl = (ROOT / "analysis" / "KNOWN_LIMITATIONS.md").read_text(encoding="utf-8")
    for tok in ("qtgate.py", "summarize.py", "pd.NA", "test_fix1_regressions.py"):
        assert tok in kl, f"KNOWN_LIMITATIONS.md missing {tok!r}"
