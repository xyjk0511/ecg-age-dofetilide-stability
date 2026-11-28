"""受试者级完整性与估计量装配（PREREG2.md §3.2、§3.5、§3.6）。

- 一个时间点三条不同记录且三条都过 QC 才完整；任一条失败整点不完整。
- 任一期缺任一规定基线点或窗口点，该受试者不计入完整配对；
  每人记首个失败原因（先名单缺失，再 QC 失败）。
- ECGDMMLD：D_i =（多菲利特期窗口均值−该期晨间基线均值）−
  （安慰剂期窗口均值−该期晨间基线均值），窗口点等权。
- ECGCIPA：D_i =（首日多菲利特期窗口均值−该期基线均值）−
  （首日地尔硫卓期窗口均值−该期基线均值）。
- 文件缺失、哈希不合、治疗映射冲突或程序异常停止试验（TrialStopError），
  与记录 QC 失败分开，不混为排除。

预测值的获取：record_values 为 {record_id: float}，由 age_inference
阶段产出（合成模式由假预测器对合成波形算出）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .roster import (
    E_PREDICTION_MISSING, E_QC_MISSING, E_ROSTER_CONFLICT, TrialStopError,
    baseline_tpts,
)


def make_record_key(trial: str, record_id: str) -> str:
    """跨试验唯一记录键，防止两试验同编号（如 E00001）串用 QC/预测。"""
    return f"{trial}::{record_id}"


def _resolve_record_value(mapping: dict, trial: str, rid: str, *, has_scoped: bool):
    """按 'trial::record_id' 优先查找；仅当映射不含任何带试验前缀键时兼容裸编号。"""
    scoped = make_record_key(trial, rid)
    if scoped in mapping:
        return True, mapping[scoped]
    if not has_scoped and rid in mapping:
        return True, mapping[rid]
    return False, None


def apply_qc(roster, qc_by_record):
    """按记录 QC 结果把三联组标为可/不可用。

    qc_by_record: {record_key: (ok: bool, reason: str)}
    名单里出现但 qc 表里缺失的记录属于程序产物缺失，立即抛 TrialStopError(E_QC_MISSING)。
    """
    has_scoped = any("::" in str(k) for k in qc_by_record)
    ok_map = {}
    fail_reason = {}
    for _, row in roster.iterrows():
        trial = str(row["trial"]) if "trial" in roster.columns else ""
        for rid in row["record_ids"]:
            found, entry = _resolve_record_value(
                qc_by_record, trial, rid, has_scoped=has_scoped)
            if not found or entry is None:
                raise TrialStopError(
                    E_QC_MISSING,
                    f"missing QC result for roster record {rid!r} (trial {trial})")
            ok, reason = entry
            ok_map[(trial, rid)] = bool(ok)
            if not ok:
                fail_reason[(trial, rid)] = reason
    roster = roster.copy()
    has_trial = "trial" in roster.columns
    roster["qc_ok_ids"] = [
        [i for i in row["record_ids"]
         if ok_map.get((str(row["trial"]) if has_trial else "", i), False)]
        for _, row in roster.iterrows()
    ]
    # 三条都过 QC 才完整（§3.5）：不得以两条代三条
    roster["qc_all_ok"] = (
        roster["record_ids"].apply(len) == 3) & \
        (roster["qc_ok_ids"].apply(len) == 3)
    roster["qc_fail_reason"] = [
        next(
            (fail_reason.get((str(row["trial"]) if has_trial else "", i), "qc_fail")
             for i in row["record_ids"]
             if not ok_map.get((str(row["trial"]) if has_trial else "", i), False)),
            "")
        for _, row in roster.iterrows()
    ]
    return roster


def flow_table(roster_qc, tspec, extra_subjects=None,
               checksum_verified_records=None):
    """§3.5 流程表：随机化人数→元数据可配对→应有记录→校验成功→QC 通过→完整人数。

    返回 (flow: dict, person_status: DataFrame[subject, complete, first_fail_reason])。
    - randomized_subjects：取全体随机化受试者（in_roster ∪ extra_subjects）。
    - metadata_pairable_subjects：仅统计在元数据中两期全部基线点与窗口点
      均齐全且每点恰有 3 条候选记录的受试者（不把单期受试者误计为可配对）。
    - 每人首个失败原因按“未进名单 -> 名单缺/数不足 -> 记录 QC 失败”顺序记。
    """
    req = {"baseline": set(baseline_tpts(tspec)),
           "window": {float(t) for t in tspec["window_tpts"]}}
    need_per_point = 3
    in_roster = set(roster_qc["subject"].astype(str).unique()) \
        if not roster_qc.empty else set()
    subjects = sorted(in_roster | {str(s) for s in (extra_subjects or [])})
    rows = []
    n_meta_pairable = 0
    for subj in subjects:
        g = roster_qc[roster_qc["subject"].astype(str) == subj] \
            if not roster_qc.empty else pd.DataFrame()
        meta_reason = ""
        qc_reason = ""
        if g.empty:
            meta_reason = "no target treatment periods in metadata roster"
        else:
            for role in ("active", "comparator"):
                gr = g[g["period_role"] == role]
                if gr.empty:
                    meta_reason = f"{role} period absent from roster"
                    break
                for kind in ("baseline", "window"):
                    for t in sorted(req[kind]):
                        cell = gr[(gr["point_kind"] == kind)
                                  & (gr["tpt"] == t)]
                        if cell.empty:
                            meta_reason = f"{role} missing {kind} point {t}"
                            break
                        row = cell.iloc[0]
                        if int(row["n_records"]) != need_per_point:
                            meta_reason = (
                                f"{role} {kind} point {t}: "
                                f"{int(row['n_records'])} candidate "
                                f"records, need {need_per_point}")
                            break
                        if not qc_reason and not bool(row["qc_all_ok"]):
                            bad = [i for i in row["record_ids"]
                                   if i not in row["qc_ok_ids"]]
                            qc_reason = (
                                f"{role} {kind} point {t}: record QC "
                                f"failed for {sorted(bad)}")
                    if meta_reason:
                        break
                if meta_reason:
                    break
        if not meta_reason:
            n_meta_pairable += 1
        reason = meta_reason or qc_reason
        rows.append({"subject": str(subj), "complete": reason == "",
                     "first_fail_reason": reason})
    status = pd.DataFrame(rows, columns=["subject", "complete",
                                         "first_fail_reason"])
    n_listed = int(roster_qc["record_ids"].apply(len).sum()) \
        if not roster_qc.empty else 0
    n_qc_ok = int(roster_qc["qc_ok_ids"].apply(len).sum()) \
        if not roster_qc.empty else 0
    n_verified = int(checksum_verified_records) \
        if checksum_verified_records is not None else n_listed
    flow = {
        "randomized_subjects": len(subjects),
        "metadata_pairable_subjects": n_meta_pairable,
        "candidate_records": n_listed,
        "checksum_verified_records": n_verified,
        "qc_passed_records": n_qc_ok,
        "qc_failed_records": n_listed - n_qc_ok,
        "complete_subjects": int(status["complete"].sum()),
    }
    return flow, status


def _complete_subject_visits(roster_qc: pd.DataFrame,
                             tspec: dict) -> set[tuple[str, str]]:
    """逐访视判断每个 (subject, visit) 的目标治疗期是否完整（全部规定点均 3 条且过 QC）。"""
    if roster_qc is None or roster_qc.empty:
        return set()
    req = {"baseline": set(baseline_tpts(tspec)),
           "window": {float(t) for t in tspec["window_tpts"]}}
    need_per_point = 3
    df = roster_qc.copy()
    if "visit" not in df.columns:
        if "period_label" in df.columns:
            df["visit"] = df["period_label"].apply(
                lambda x: f"P{int(float(x))}" if str(x).strip().isdigit() else "UNKNOWN"
            )
        else:
            df["visit"] = "UNKNOWN"
    df["subject"] = df["subject"].astype(str).str.strip()
    df["visit"] = df["visit"].astype(str).str.strip()

    # 若合成数据将同一人的 active 与 comparator 两期合并标在同一个 VISIT 标签下，
    # 则该合并标签需两期均齐才算完整；正常一访视一期数据只核对该人该访视对应的目标期。
    merged_visits = set()
    for (_, vis), gv in df.groupby(["subject", "visit"]):
        if set(gv["period_role"].astype(str)) >= {"active", "comparator"}:
            merged_visits.add(vis)

    complete_pairs: set[tuple[str, str]] = set()
    for (subj, vis), gv in df.groupby(["subject", "visit"]):
        if not vis or vis == "NONE":
            continue
        roles_present = {r for r in gv["period_role"].astype(str)
                         if r in ("active", "comparator")}
        if not roles_present:
            continue
        roles_needed = ({"active", "comparator"}
                        if vis in merged_visits else roles_present)
        if not roles_needed.issubset(roles_present):
            continue
        ok_visit = True
        for role in sorted(roles_needed):
            gr = gv[gv["period_role"].astype(str) == role]
            for kind in ("baseline", "window"):
                for t in sorted(req[kind]):
                    cell = gr[(gr["point_kind"] == kind) & (gr["tpt"] == t)]
                    if cell.empty:
                        ok_visit = False
                        break
                    row = cell.iloc[0]
                    if int(row["n_records"]) != need_per_point or not bool(row["qc_all_ok"]):
                        ok_visit = False
                        break
                if not ok_visit:
                    break
            if not ok_visit:
                break
        if ok_visit:
            complete_pairs.add((subj, vis))
    return complete_pairs


def sequence_visit_table(status: pd.DataFrame, randomized_meta: pd.DataFrame,
                         trial: str, roster_qc: pd.DataFrame | None = None,
                         tspec: dict | None = None) -> pd.DataFrame:
    """§3.6 按计划治疗序列和实际访视（P1、P2 等）逐行报告纳入人数与缺失人数。

    提供 roster_qc 与 tspec 时，每个访视的纳入数按该受试者在该访视的目标治疗期
    是否完整单独计数，不沿用整人配对状态；非目标治疗访视不计入目标期纳入。
    """
    cols = ["trial", "planned_sequence", "visit",
            "n_randomized", "n_included", "n_missing"]
    if randomized_meta is None or randomized_meta.empty:
        return pd.DataFrame(columns=cols)
    comp_map = dict(zip(status["subject"].astype(str),
                        status["complete"].astype(bool)))
    per_visit_ok = (
        _complete_subject_visits(roster_qc, tspec)
        if (roster_qc is not None and tspec is not None) else None
    )
    expanded = []
    for _, row in randomized_meta.iterrows():
        subj = str(row["subject"]).strip()
        seq = str(row["planned_sequence"]).strip() or "UNKNOWN"
        raw_vis = str(row["visit"]).strip() or "UNKNOWN"
        for vis in [v.strip() for v in raw_vis.split("|") if v.strip()]:
            expanded.append({
                "subject": subj,
                "planned_sequence": seq,
                "visit": vis,
            })
    if not expanded:
        return pd.DataFrame(columns=cols)
    meta = pd.DataFrame(expanded).drop_duplicates(
        subset=["subject", "planned_sequence", "visit"])
    rows = []
    for seq in sorted(meta["planned_sequence"].unique()):
        g_seq = meta[meta["planned_sequence"] == seq]
        seq_subjs = set(g_seq["subject"])
        n_rand = len(seq_subjs)
        vis_list = sorted(g_seq["visit"].unique())
        if len(vis_list) > 1 and "NONE" in vis_list:
            vis_list = [v for v in vis_list if v != "NONE"]
        for vis in vis_list:
            vis_subjs = set(g_seq[g_seq["visit"] == vis]["subject"])
            if vis == "NONE":
                n_inc = 0
            elif per_visit_ok is not None:
                n_inc = sum(1 for s in vis_subjs if (s, vis) in per_visit_ok)
            else:
                n_inc = sum(1 for s in vis_subjs if comp_map.get(s, False))
            rows.append({
                "trial": trial,
                "planned_sequence": str(seq),
                "visit": str(vis),
                "n_randomized": n_rand,
                "n_included": n_inc,
                "n_missing": n_rand - n_inc,
            })
    return pd.DataFrame(rows, columns=cols)


def person_differences(roster_qc, status, record_values, tspec):
    """对完整受试者算 D_i；返回 ({subject: D_i}, {})。

    条目 11：QC 全部通过的完整受试者若缺少任一记录的预测值（v is None），
    属于程序产物缺失而非信号 QC 失败，立即抛 TrialStopError(E_PREDICTION_MISSING)
    停止试验，确保流程表完整人数与进入统计人数严格一致。
    若预测值存在但为非有限数（NaN/Inf），保留非有限 D_i 交由 stats 判不可估。
    """
    base_set = set(baseline_tpts(tspec))
    win_set = {float(t) for t in tspec["window_tpts"]}
    has_scoped = any("::" in str(k) for k in record_values)
    out = {}
    for _, prow in status.iterrows():
        subj = str(prow["subject"])
        if not prow["complete"]:
            continue
        g = roster_qc[roster_qc["subject"].astype(str) == subj]
        per_mean = {}
        for role in ("active", "comparator"):
            gr = g[g["period_role"] == role]
            vals = {}
            for kind, tpts in (("baseline", base_set), ("window", win_set)):
                pt = []
                for t in sorted(tpts):
                    cell = gr[(gr["point_kind"] == kind) & (gr["tpt"] == t)]
                    row0 = cell.iloc[0]
                    trial_name = str(row0["trial"]) if "trial" in cell.columns else ""
                    ids = row0["record_ids"]
                    vs = []
                    for rid in ids:
                        found, val = _resolve_record_value(
                            record_values, trial_name, rid, has_scoped=has_scoped)
                        if not found or val is None:
                            raise TrialStopError(
                                E_PREDICTION_MISSING,
                                f"missing prediction for QC-passed record "
                                f"{rid!r} (subject {subj}, {role} {kind} {t})")
                        vs.append(float(val))
                    pt.append(float(np.mean(vs)))
                vals[kind] = float(np.mean(pt))
            per_mean[role] = vals["window"] - vals["baseline"]
        out[subj] = per_mean["active"] - per_mean["comparator"]
    return out, {}


def trial_pipeline(roster, qc_by_record, record_values, tspec,
                   extra_subjects=None, checksum_verified_records=None):
    """名单 + 记录 QC + 预测值 -> (flow, status, D dict, extra_missing, roster_qc)。"""
    if not roster.empty and "visit" in roster.columns:
        for (subj, role), gv in roster.groupby(["subject", "period_role"]):
            raw_vis = [("" if pd.isna(v) else str(v).strip())
                       for v in gv["visit"]]
            vis_vals = sorted({v for v in raw_vis
                               if v and v.upper() != "UNKNOWN"})
            if not vis_vals or any((not v) or v.upper() == "UNKNOWN"
                                   for v in raw_vis):
                raise TrialStopError(
                    E_ROSTER_CONFLICT,
                    f"missing or UNKNOWN VISIT for {subj}/{role}")
            if len(vis_vals) > 1:
                raise TrialStopError(
                    E_ROSTER_CONFLICT,
                    f"conflicting VISIT values {vis_vals} across points "
                    f"for {subj}/{role}")
    roster_qc = apply_qc(roster, qc_by_record)
    flow, status = flow_table(
        roster_qc, tspec, extra_subjects=extra_subjects,
        checksum_verified_records=checksum_verified_records)
    d, extra_incomplete = person_differences(roster_qc, status,
                                             record_values, tspec)
    return flow, status, d, extra_incomplete, roster_qc
