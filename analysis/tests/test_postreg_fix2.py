"""登记后第 2 轮修复回归测试（依据 work/postreg-fix2/REVIEW1.md）。

覆盖第 1 轮复审指出的 5 项待修/规程条目，每条均含正例与负对照，
全部使用测试内自造合成夹具，不依赖 work/ 或固定磁盘路径：
- 条目 1（HIGH/A、B）：ECGDMMLD 整期 VISIT 全空（写为 UNKNOWN）必须在建名单阶段停止，不得解锁 QT；合法同期共享基线/主窗/晨间窗通过。
- 条目 2（MEDIUM/C）：CiPA ADSL 计划唯一性先限定为 Part 2 受试者（含首日缺测者），Part 1 编号冲突不阻断合法 Part 2 名单；Part 2 内冲突仍停。
- 条目 3（MEDIUM/C）：ENVIRONMENT.md 签发说明明确正式签发用项目外信任根经批准独立冻结的登记后测试清单、保留第 5 版原 216 项清单不动、当前候选清单仅用于临时演练。
- 条目 4（MEDIUM/C）：ENVIRONMENT.md 准备说明明确冻结 spec_copy.json 取用 phase2/seal-final/p01b/spec_copy/spec_copy.json，不得复制现行 analysis/spec.json，保留摘要检查。
- 条目 5（第 3 条 D 类规程工具）：tools/check_roster_structure.py 对合法合成名单 PASS，对复审第三节反例（回执总数正确但 19 对 / CiPA 10:0）及摘要篡改 FAIL，且严格不读取 QT/RR/结局列。
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import cli, gate as G, qtgate as Q, roster as R, summarize, synth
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
        "check_roster_structure", tool_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_full_synthetic_roster_work(
    tmp_path: Path,
    *,
    break_dmm_balance: bool = False,
    cipa_single_seq: bool = False,
    drop_one_dmm_randomized: bool = False,
) -> Path:
    """用正式 cli._do_roster（synthetic 模式）构造完整的 roster 阶段输出目录。"""
    inp = tmp_path / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    work = tmp_path / "work"

    ds = [str(n) for n in range(101, 121)]  # 20 complete subjects
    cs = [str(n) for n in range(201, 211)]  # 10 Part 2 subjects

    dmm = synth.dmmld_clinical_rows(ds)
    morn = dmm[dmm["TPT"] > 0].copy()
    morn["EGREFID"] = "M" + morn["EGREFID"].astype(str)
    morn["TPT"] = morn["TPT"].map({6.5: 1.5, 7.0: 2.0, 7.5: 2.5, 8.0: 3.0})
    dmm = pd.concat([dmm, morn], ignore_index=True)
    dmm["VISIT"] = np.where(dmm["TRTA"] == "Placebo", "P2", "P1")

    extra_ids = ["121"] if drop_one_dmm_randomized else ["121", "122"]
    extra = dmm.iloc[:len(extra_ids)].copy()
    extra["RANDID"] = extra_ids
    extra["TRTA"] = "Other"
    extra["EGREFID"] = [f"X{i+1}" for i in range(len(extra_ids))]
    dmm = pd.concat([dmm, extra], ignore_index=True)

    if break_dmm_balance:
        # 复审第三节反例：将 101 活性期一条基线记录挪到主窗 6.5（回执总数仍为 20/200/600，
        # 但实际该基线点剩 2 条、6.5 点变 4 条，完整配对仅 19 人）
        mask = dmm["EGREFID"] == "E00001"
        assert int(mask.sum()) == 1
        dmm.loc[mask, "TPT"] = 6.5
        dmm.loc[mask, "BASELINE"] = "N"

    adeg = synth.cipa_adeg_rows(cs)
    adsl = synth.cipa_adsl_rows(cs)
    if not cipa_single_seq:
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
    assert rc == 0
    return work


# ---------- 条目 1（HIGH/A、B）：ECGDMMLD 整期 VISIT 全空必须停止 ----------

def test_postreg2_item1_dmmld_all_blank_visit_stops_and_valid_shared_passes(tmp_path):
    """复审反例：ECGDMMLD 整期 VISIT 全空（空白/NaN/UNKNOWN）时必须在建名单阶段以
    E_ROSTER_CONFLICT 停止，不得写为 UNKNOWN 并解锁 QT；合法同期共享基线/主窗/晨间窗
    及非目标治疗空 VISIT 均须通过。"""
    # 负对照 1：20 人队列中将 101 整个活性期 VISIT 置空 -> 建名单停止
    d20 = synth.dmmld_clinical_rows([str(n) for n in range(101, 121)])
    d20["VISIT"] = np.where(d20["TRTA"] == "Placebo", "P2", "P1")
    d20.loc[(d20["RANDID"] == "101") & (d20["TRTA"] == "Dofetilide"), "VISIT"] = ""
    with pytest.raises(R.TrialStopError) as e1:
        R.build_roster_ecgdmmld(d20, T_DMM)
    assert e1.value.code == R.E_ROSTER_CONFLICT

    # 负对照 2：整期 VISIT 为 NaN 或纯空白，或写为字面量 "UNKNOWN"，或缺少 VISIT 列 -> 均停止
    for bad_val in (np.nan, "   ", "UNKNOWN"):
        d_bad = synth.dmmld_clinical_rows(["101", "102"])
        d_bad["VISIT"] = np.where(d_bad["TRTA"] == "Placebo", "P2", "P1")
        d_bad.loc[
            (d_bad["RANDID"] == "101") & (d_bad["TRTA"] == "Dofetilide"),
            "VISIT",
        ] = bad_val
        with pytest.raises(R.TrialStopError) as eb:
            R.build_roster_ecgdmmld(d_bad, T_DMM)
        assert eb.value.code == R.E_ROSTER_CONFLICT
        with pytest.raises(R.TrialStopError) as ebm:
            R.build_roster_ecgdmmld_morning(d_bad, T_DMM)
        assert ebm.value.code == R.E_ROSTER_CONFLICT

    d_nocol = synth.dmmld_clinical_rows(["101"]).drop(columns=["VISIT"])
    with pytest.raises(R.TrialStopError) as enc:
        R.build_roster_ecgdmmld(d_nocol, T_DMM)
    assert enc.value.code == R.E_ROSTER_CONFLICT

    # 负对照 3（CLI 端到端）：合成 roster 阶段直接退出 11，不产出 roster_receipt.json
    d_cli = d20.copy()
    d_csv = tmp_path / "dmm_blank.csv"
    d_cli.to_csv(d_csv, index=False)
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])
    adeg_csv = tmp_path / "adeg.csv"
    adsl_csv = tmp_path / "adsl.csv"
    adeg.to_csv(adeg_csv, index=False)
    adsl.to_csv(adsl_csv, index=False)
    work = tmp_path / "cli_blank_work"
    rc = cli.main([
        "--synthetic", "--stage", "roster", "--work", str(work),
        "--ecgdmmld-clinical", str(d_csv),
        "--ecgcipa-clinical", str(adeg_csv),
        "--ecgcipa-adsl", str(adsl_csv),
    ])
    assert rc == 11
    assert not (work / "stages" / "roster_receipt.json").exists()

    # 正例：同一期共享基线、主窗与晨间窗（P1 / P2），且非目标治疗行 VISIT 为空 -> 全部通过并解锁 QT
    d_ok = synth.dmmld_clinical_rows(["101", "102"])
    morn = d_ok[d_ok["TPT"] > 0].copy()
    morn["EGREFID"] = "M" + morn["EGREFID"].astype(str)
    morn["TPT"] = morn["TPT"].map({6.5: 1.5, 7.0: 2.0, 7.5: 2.5, 8.0: 3.0})
    d_ok = pd.concat([d_ok, morn], ignore_index=True)
    d_ok["VISIT"] = np.where(d_ok["TRTA"] == "Placebo", "P2", "P1")
    non_target = d_ok.iloc[[0]].copy()
    non_target["RANDID"] = "121"
    non_target["TRTA"] = "Moxifloxacin"
    non_target["EGREFID"] = "X00001"
    non_target["VISIT"] = ""
    d_ok = pd.concat([d_ok, non_target], ignore_index=True)

    r_main = R.build_roster_ecgdmmld(d_ok, T_DMM)
    r_morn = R.build_roster_ecgdmmld_morning(d_ok, T_DMM)
    assert len(r_main) == 20 and int(r_main["n_records"].sum()) == 60
    assert len(r_morn) == 20 and int(r_morn["n_records"].sum()) == 60
    assert set(r_main.loc[r_main["period_role"] == "active", "visit"]) == {"P1"}
    assert set(r_main.loc[r_main["period_role"] == "comparator", "visit"]) == {"P2"}
    qt_rec = Q.run_qt_gate(d_ok[T_DMM["qt_columns"]], r_main, SPEC, T_DMM)
    assert qt_rec["conclusion"] == "unlock"
    assert qt_rec["trials"]["ecgdmmld"]["n_pairs"] == 2

    # 负对照 4（纵深防御）：人为向 qtgate / summarize 传入 visit="UNKNOWN" 或空 visit 的名单仍拒绝
    for bad_vis in ("UNKNOWN", ""):
        r_tampered = r_main.copy()
        r_tampered.loc[r_tampered["period_role"] == "active", "visit"] = bad_vis
        with pytest.raises(R.TrialStopError) as eq:
            Q.subject_qt_pairs(d_ok[T_DMM["qt_columns"]], r_tampered, T_DMM)
        assert eq.value.code == R.E_ROSTER_CONFLICT
        qc_ok = {rid: (True, "") for ids in r_tampered["record_ids"] for rid in ids}
        vals = {rid: 40.0 for rid in qc_ok}
        with pytest.raises(R.TrialStopError) as es:
            summarize.trial_pipeline(r_tampered, qc_ok, vals, T_DMM)
        assert es.value.code == R.E_ROSTER_CONFLICT


# ---------- 条目 2（MEDIUM/C）：CiPA ADSL 计划唯一性先限定 Part 2 ----------

def test_postreg2_item2_cipa_part1_adsl_conflict_ignored_part2_still_stops():
    """复审反例：Part 1 编号（如 101）在 ADSL 中有两条相反计划，不得阻断合法的 Part 2 名单
    与随机化表；但任何 Part 2 受试者（包括首日缺测或无 ADEG 行者）的计划冲突仍须停止。"""
    cs = [str(n) for n in range(201, 211)]
    adeg = synth.cipa_adeg_rows(cs)
    adsl = synth.cipa_adsl_rows(cs)
    flip = {"Dofetilide": "Diltiazem", "Diltiazem": "Dofetilide"}
    adeg.loc[adeg["USUBJID"].isin(cs[5:]), "TRTA"] = (
        adeg.loc[adeg["USUBJID"].isin(cs[5:]), "TRTA"].map(flip))
    for col in ("TRT01P", "TRT02P"):
        adsl.loc[adsl["USUBJID"].isin(cs[5:]), col] = (
            adsl.loc[adsl["USUBJID"].isin(cs[5:]), col].map(flip))

    # 正例：给不参与主对比的 Part 1 编号 101 加两条相反计划 -> Part 2 名单与序列表均通过
    part1_conflict = pd.concat([
        synth.cipa_adsl_rows(["101"], ("Dofetilide", "Diltiazem")),
        synth.cipa_adsl_rows(["101"], ("Diltiazem", "Dofetilide")),
    ], ignore_index=True)
    adsl_with_p1 = pd.concat([adsl, part1_conflict], ignore_index=True)

    roster_ok = R.build_roster_ecgcipa(adeg, adsl_with_p1, T_CIPA)
    meta_ok = R.extract_randomized_meta(adeg, "ecgcipa", T_CIPA, adsl=adsl_with_p1)
    assert len(roster_ok) == 180
    assert int(roster_ok["n_records"].sum()) == 540
    assert sorted(meta_ok["subject"].unique().tolist()) == cs
    seq_counts = (meta_ok[["subject", "planned_sequence"]]
                  .drop_duplicates()["planned_sequence"].value_counts().to_dict())
    assert seq_counts == {
        "Dofetilide->Diltiazem": 5,
        "Diltiazem->Dofetilide": 5,
    }

    # 负对照 1：Part 2 有首日记录的受试者（201）在 ADSL 中计划冲突 -> 两入口均停
    adsl_p2_conflict = pd.concat([
        adsl,
        synth.cipa_adsl_rows(["201"], ("Diltiazem", "Dofetilide")),
    ], ignore_index=True)
    with pytest.raises(R.TrialStopError) as e1:
        R.build_roster_ecgcipa(adeg, adsl_p2_conflict, T_CIPA)
    assert e1.value.code == R.E_ROSTER_CONFLICT
    with pytest.raises(R.TrialStopError) as e2:
        R.extract_randomized_meta(adeg, "ecgcipa", T_CIPA, adsl=adsl_p2_conflict)
    assert e2.value.code == R.E_ROSTER_CONFLICT

    # 负对照 2：Part 2 首日缺测受试者（211 仅 APERDAY=2 或完全不在 ADEG 中）在 ADSL 中计划冲突 -> 仍须停
    adsl_p2_missing_day1 = pd.concat([
        adsl,
        synth.cipa_adsl_rows(["211"], ("Dofetilide", "Diltiazem")),
        synth.cipa_adsl_rows(["211"], ("Diltiazem", "Dofetilide")),
    ], ignore_index=True)
    adeg_day2_only = synth.cipa_adeg_rows(["211"]).copy()
    adeg_day2_only["APERDAY"] = 2
    adeg_with_211 = pd.concat([adeg, adeg_day2_only], ignore_index=True)

    with pytest.raises(R.TrialStopError) as e3:
        R.build_roster_ecgcipa(adeg_with_211, adsl_p2_missing_day1, T_CIPA)
    assert e3.value.code == R.E_ROSTER_CONFLICT
    with pytest.raises(R.TrialStopError) as e4:
        R.extract_randomized_meta(
            adeg_with_211, "ecgcipa", T_CIPA, adsl=adsl_p2_missing_day1)
    assert e4.value.code == R.E_ROSTER_CONFLICT
    # 即使 211 在 ADEG 中完全无行也必须停
    with pytest.raises(R.TrialStopError) as e5:
        R.build_roster_ecgcipa(adeg, adsl_p2_missing_day1, T_CIPA)
    assert e5.value.code == R.E_ROSTER_CONFLICT


# ---------- 条目 3 & 4（MEDIUM/C）：ENVIRONMENT.md 签发与冻结规格副本说明 ----------

def test_postreg2_item3_and_item4_environment_docs():
    """核对 ENVIRONMENT.md：
    - 条目 3：正式签发使用经批准、独立冻结的登记后测试清单，第 5 版原 216 项清单保留不动，
      明确项目外信任根路径 D:/论文/work/trust-roots/p01b-ecg/，候选清单仅用于临时演练；
    - 条目 4：冻结规格副本使用 phase2/seal-final/p01b/spec_copy/spec_copy.json，
      不得复制现行 analysis/spec.json，并保留现有摘要检查说明。"""
    env_doc = (ROOT / "analysis" / "ENVIRONMENT.md").read_text(encoding="utf-8")

    # 条目 3 必需说明要素
    for tok in (
        "D:/论文/work/trust-roots/p01b-ecg/",
        "216",
        "登记后",
        "临时演练",
        "required_tests.candidate.json",
        "E_NODEID_SET",
    ):
        assert tok in env_doc, f"ENVIRONMENT.md missing item-3 token {tok!r}"

    # 条目 4 必需说明要素
    for tok in (
        "phase2/seal-final/p01b/spec_copy/spec_copy.json",
        "不得复制现行",
        "analysis/spec.json",
        "sha256",
        "bytes",
    ):
        assert tok in env_doc, f"ENVIRONMENT.md missing item-4 token {tok!r}"
    assert "`spec_copy.json` 是 `analysis/spec.json` 的内容副本" not in env_doc


# ---------- 条目 5（第 3 条 D 类操作规程工具）：只读结构核对工具 ----------

def test_postreg2_item5_check_roster_structure_valid_counterexample_and_no_qt(tmp_path):
    """核对只读工具 tools/check_roster_structure.py：
    1. 合法合成名单（DMM 22 随机化/20 完整配对/200 组/600 唯一记录、晨间不计；
       CiPA 10 人 5:5 两序列/180 组/540 唯一记录）-> PASS 且退出码 0；
    2. 复审第三节反例（回执总数仍为 20/200/600 与 10/180/540，但 DMM 仅 19 完整配对、
       CiPA 为 10:0）-> FAIL 且退出码非 0；
    3. 独立单边缺陷（仅 DMM 19 对、仅 CiPA 10:0、仅 DMM 21 随机化、摘要篡改）均 FAIL；
    4. 严格只读结构列，不读取任何 QT/RR/结局列（毒列注入 + pd.read_csv 打桩断言）。"""
    checker = _load_checker_module()
    tool_path = ROOT / "tools" / "check_roster_structure.py"

    # 1. 正例：合法合成名单 PASS（Python API + CLI 子进程）
    work_ok = _build_full_synthetic_roster_work(tmp_path / "ok")
    res_ok = checker.check_roster_structure(work_ok)
    assert res_ok["status"] == "PASS", res_ok
    c = res_ok["counts"]
    assert c["ecgdmmld_randomized_subjects"] == 22
    assert c["ecgdmmld_roster_subjects"] == 20
    assert c["ecgdmmld_complete_pairs"] == 20
    assert c["ecgdmmld_groups"] == 200
    assert c["ecgdmmld_total_records"] == 600
    assert c["ecgdmmld_unique_records"] == 600
    assert c["ecgcipa_randomized_subjects"] == 10
    assert c["ecgcipa_sequence_counts"] == {
        "Dofetilide->Diltiazem": 5,
        "Diltiazem->Dofetilide": 5,
    }
    assert c["ecgcipa_complete_subjects"] == 10
    assert c["ecgcipa_groups"] == 180
    assert c["ecgcipa_total_records"] == 540
    assert c["ecgcipa_unique_records"] == 540

    proc_ok = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", str(tool_path), str(work_ok)],
        capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN,
    )
    assert proc_ok.returncode == 0, proc_ok.stdout + proc_ok.stderr
    assert "PASS" in proc_ok.stdout

    # 2. 负对照（复审第三节双反例）：回执总数仍为 20/200/600 & 10/180/540，但实际 19 对 + CiPA 10:0
    work_bad = _build_full_synthetic_roster_work(
        tmp_path / "review1_counterexample",
        break_dmm_balance=True,
        cipa_single_seq=True,
    )
    receipt_bad = json.loads(
        (work_bad / "stages" / "roster_receipt.json").read_text(encoding="utf-8")
    )
    assert receipt_bad["trials"]["ecgdmmld"] == {
        "groups": 200, "subjects": 20, "records": 600}
    assert receipt_bad["trials"]["ecgcipa"] == {
        "groups": 180, "subjects": 10, "records": 540}

    res_bad = checker.check_roster_structure(work_bad)
    assert res_bad["status"] == "FAIL"
    assert res_bad["counts"]["ecgdmmld_complete_pairs"] == 19
    assert res_bad["counts"]["ecgcipa_sequence_counts"] == {
        "Dofetilide->Diltiazem": 10}
    proc_bad = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", str(tool_path), str(work_bad)],
        capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN,
    )
    assert proc_bad.returncode != 0
    assert "FAIL" in proc_bad.stdout

    # 3. 单边反例：仅 DMM 19 对、仅 CiPA 10:0、仅 DMM 随机化 21 人、摘要篡改 -> 均 FAIL
    w_only_dmm = _build_full_synthetic_roster_work(
        tmp_path / "only_dmm_bad", break_dmm_balance=True)
    assert checker.check_roster_structure(w_only_dmm)["status"] == "FAIL"

    w_only_cipa = _build_full_synthetic_roster_work(
        tmp_path / "only_cipa_bad", cipa_single_seq=True)
    assert checker.check_roster_structure(w_only_cipa)["status"] == "FAIL"

    w_21 = _build_full_synthetic_roster_work(
        tmp_path / "dmm_21", drop_one_dmm_randomized=True)
    res_21 = checker.check_roster_structure(w_21)
    assert res_21["status"] == "FAIL"
    assert res_21["counts"]["ecgdmmld_randomized_subjects"] == 21

    # 篡改绑定文件后摘要不符 -> FAIL
    w_tamper = _build_full_synthetic_roster_work(tmp_path / "tamper")
    target_csv = w_tamper / "roster" / "randomized_ecgdmmld.csv"
    target_csv.write_bytes(target_csv.read_bytes() + b"\n")
    res_tamper = checker.check_roster_structure(w_tamper)
    assert res_tamper["status"] == "FAIL"
    assert any("sha256" in f.lower() or "摘要" in f for f in res_tamper["failures"])

    # 4. 证明工具不读取任何 QT/RR/结局列（列选择打桩断言 + 毒列注入）
    w_poison = _build_full_synthetic_roster_work(tmp_path / "poison_qt")
    for rel in ("roster/roster_ecgdmmld.csv", "roster/roster_ecgcipa.csv"):
        p = w_poison / rel
        dfp = pd.read_csv(p, dtype=str, keep_default_na=False)
        dfp["QT"] = "POISON_QT_SHOULD_NOT_BE_READ"
        dfp["RR"] = "POISON_RR_SHOULD_NOT_BE_READ"
        dfp["AVAL"] = "POISON_AVAL"
        dfp["AVALC"] = "POISON_AVALC"
        dfp.to_csv(p, index=False)
    # 同步更新回执中的文件哈希以模拟含额外列的文件输入
    rec_p = w_poison / "stages" / "roster_receipt.json"
    rec_obj = json.loads(rec_p.read_text(encoding="utf-8"))
    for rel in ("roster/roster_ecgdmmld.csv", "roster/roster_ecgcipa.csv"):
        rec_obj["artifacts"][rel] = G.sha256_file(w_poison / rel)
    rec_p.write_text(json.dumps(rec_obj, indent=2), encoding="utf-8")

    forbidden = {"QT", "RR", "QTCF", "AVAL", "AVALC", "BASE", "CHG",
                 "PR", "QRS", "DOF", "AGE", "SEX"}
    seen_calls: list[tuple[str, list[str]]] = []
    orig_read_csv = pd.read_csv

    def guarded_read_csv(filepath, *args, **kwargs):
        used = kwargs.get("usecols")
        assert used is not None and len(used) > 0, (
            f"read_csv without explicit usecols on {filepath}"
        )
        used_list = list(used)
        assert set(used_list).isdisjoint(forbidden), (
            f"forbidden outcome columns requested: {set(used_list) & forbidden}"
        )
        seen_calls.append((Path(filepath).name, used_list))
        return orig_read_csv(filepath, *args, **kwargs)

    with patch.object(pd, "read_csv", side_effect=guarded_read_csv), \
            patch.object(Q, "load_qt_clinical",
                         side_effect=AssertionError("qt loader must not run")), \
            patch.object(Q, "_parse_qt_rr_cell",
                         side_effect=AssertionError("qt parser must not run")):
        res_poison = checker.check_roster_structure(w_poison)

    assert res_poison["status"] == "PASS", res_poison
    assert {name for name, _ in seen_calls} == {
        "randomized_ecgdmmld.csv",
        "roster_ecgdmmld.csv",
        "randomized_ecgcipa.csv",
        "roster_ecgcipa.csv",
    }
    # 确认 KNOWN_LIMITATIONS.md 已写入第 3 条 D 类说明与规程
    kl = (ROOT / "analysis" / "KNOWN_LIMITATIONS.md").read_text(encoding="utf-8")
    for tok in ("check_roster_structure.py", "D 类", "roster_receipt.json", "qt_gate"):
        assert tok in kl, f"KNOWN_LIMITATIONS.md missing {tok!r}"
