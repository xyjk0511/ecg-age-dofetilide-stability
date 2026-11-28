"""qt_gate 阶段：ECGDMMLD 的 QT 操作检验（PREREG2.md §3.7 C4）。

这是唯一允许读 RR、QT 列的阶段，且只对 roster 阶段冻结名单里的
记录读（列白名单用 spec 的 qt_columns）。

口径：每个完整 QT 配对，先在每个规定时间点平均三条 QTcF，再等权
平均窗口点；D_i =（多菲利特期窗口均值−该期晨间基线均值）−
（安慰剂期窗口均值−该期晨间基线均值）。任一点不完整（少于 3 条、
或任一 QT/RR 非有限或 ≤0）即排除该人的 QT 配对，另报 QT 分母，
不据此剔除年龄配对。

输出：解锁（estimated 且下限>0）或暂停。完整 QT 配对少于 2、
零方差、非有限 -> 不可估并暂停（写完成记录，conclusion=pause）。
"""
from __future__ import annotations

import math

import numpy as np

from . import gate as gate_mod
from .gate import GateRejection
from .roster import TrialStopError, read_clinical_csv
from .stats import qt_gate_evaluate, qtcf


def _valid(rr, qt):
    return math.isfinite(rr) and math.isfinite(qt) and rr > 0 and qt > 0


DEFAULT_MISSING_TOKENS = frozenset({"", "NA"})


def _parse_qt_rr_cell(v, col_name: str,
                      missing_tokens: frozenset[str] = DEFAULT_MISSING_TOKENS) -> float:
    """将 QT/RR 单元格转为浮点（合同 G22 解析完整性）：

    - 仅空串、纯空白或规格登记的缺失标记转为 NaN（交由受试者级完整性规则排除该人）；
    - 其他无法解析的非缺失文本（如 '4O0'）立即抛 TrialStopError(E_ROSTER_SCHEMA) 停止阶段。
    """
    if v is None:
        return math.nan
    if isinstance(v, bool):
        raise TrialStopError(
            "E_ROSTER_SCHEMA", f"malformed {col_name} value {v!r}")
    if isinstance(v, (int, float, np.number)):
        return float(v)
    if isinstance(v, str):
        s = v.strip()
        if not s or s in missing_tokens:
            return math.nan
        try:
            val = float(s)
        except ValueError:
            raise TrialStopError(
                "E_ROSTER_SCHEMA",
                f"malformed {col_name} value {v!r}: not a finite number or registered missing token")
        if math.isnan(val):
            raise TrialStopError(
                "E_ROSTER_SCHEMA",
                f"unregistered NaN literal in {col_name}: {v!r}")
        return val
    raise TrialStopError(
        "E_ROSTER_SCHEMA", f"unsupported {col_name} cell type {type(v).__name__}: {v!r}")


def subject_qt_pairs(df, roster, tspec, *, missing_tokens=None):
    """从临床表 QT 列 + 冻结名单算每人 QT 差值。

    返回 (pairs: {subject: D_i}, excluded: {subject: reason}, denominators)。
    名单外记录不读（只对冻结名单中的 EGREFID 取行）。
    """
    subj_c, per_c = tspec["subject_col"], tspec["period_col"]
    tpt_c, rec_c = tspec["tpt_col"], tspec["record_col"]
    active, comp = tspec["periods"]["active"], tspec["periods"]["comparator"]
    base_t = float(tspec["baseline"]["tpt"])
    flag_c, flag_v = tspec["baseline"]["flag_col"], tspec["baseline"]["flag_value"]
    win_tpts = sorted(float(t) for t in tspec["window_tpts"])
    toks = (frozenset(str(x).strip() for x in missing_tokens)
            if missing_tokens is not None else DEFAULT_MISSING_TOKENS)
    # 只保留冻结名单内的记录编号
    allowed = set()
    if not roster.empty:
        for ids in roster["record_ids"]:
            allowed.update(ids)
    df = df[df[rec_c].astype(str).isin(allowed)].copy()
    df[tpt_c] = df[tpt_c].astype(float)
    df["RR"] = df["RR"].map(lambda x: _parse_qt_rr_cell(x, "RR", toks))
    df["QT"] = df["QT"].map(lambda x: _parse_qt_rr_cell(x, "QT", toks))

    if not roster.empty and "visit" in roster.columns:
        for (subj, per_lbl), gvis in roster.groupby(["subject", "period_label"]):
            raw_vis = [
                "" if (v is None or (isinstance(v, float) and math.isnan(v)))
                else str(v).strip()
                for v in gvis["visit"]
            ]
            vis_vals = sorted({v for v in raw_vis
                               if v and v.upper() != "UNKNOWN"})
            if not vis_vals or any((not v) or v.upper() == "UNKNOWN"
                                   for v in raw_vis):
                raise TrialStopError(
                    "E_ROSTER_CONFLICT",
                    f"ecgdmmld: missing or UNKNOWN VISIT for {subj}/{per_lbl}")
            if len(vis_vals) > 1:
                raise TrialStopError(
                    "E_ROSTER_CONFLICT",
                    f"ecgdmmld: conflicting VISIT values {vis_vals} across "
                    f"points for {subj}/{per_lbl}")

    pairs, excluded = {}, {}
    n_cells_total = 0
    n_cells_incomplete = 0
    roster_ids_by_point = {}
    if not roster.empty:
        for _, row in roster.iterrows():
            key = (row["subject"], row["period_label"],
                   row["point_kind"], float(row["tpt"]))
            roster_ids_by_point.setdefault(key, set()).update(
                row["record_ids"])
    subjects = sorted(roster["subject"].unique()) if not roster.empty else []
    for subj in subjects:
        first_reason = ""
        subj_ok = True
        per_means = {}
        for role, per in (("active", active), ("comparator", comp)):
            g = df[(df[subj_c].astype(str) == subj) & (df[per_c] == per)]
            means = {}
            per_ok = True
            for kind, tpts in (("base", [base_t]), ("win", win_tpts)):
                pt_means = []
                kind_ok = True
                for t in tpts:
                    n_cells_total += 1
                    if kind == "base":
                        cell = g[(g[tpt_c] == t) & (g[flag_c] == flag_v)]
                    else:
                        cell = g[g[tpt_c] == t]
                    # 名单冻结的三联才是 QT 配对的来源：只数名单内记录
                    kind_name = "baseline" if kind == "base" else "window"
                    ids = roster_ids_by_point.get(
                        (subj, per, kind_name, t), set())
                    cell = cell[cell[rec_c].astype(str).isin(ids)]
                    if len(cell) != 3:
                        kind_ok = False
                        per_ok = False
                        subj_ok = False
                        n_cells_incomplete += 1
                        if not first_reason:
                            first_reason = (f"{per} {kind} point {t}: "
                                            f"{len(cell)} records, need 3")
                        continue
                    vals = []
                    bad = False
                    for _, r in cell.iterrows():
                        if not _valid(r["RR"], r["QT"]):
                            bad = True
                            break
                        vals.append(qtcf(float(r["RR"]), float(r["QT"])))
                    if bad:
                        kind_ok = False
                        per_ok = False
                        subj_ok = False
                        n_cells_incomplete += 1
                        if not first_reason:
                            first_reason = (f"{per} {kind} point {t}: nonfinite or "
                                            "nonpositive QT/RR")
                        continue
                    pt_means.append(float(np.mean(vals)))
                if kind_ok:
                    means[kind] = float(np.mean(pt_means))
            if per_ok:
                per_means[role] = means["win"] - means["base"]
        if not subj_ok:
            excluded[subj] = first_reason
        else:
            pairs[subj] = per_means["active"] - per_means["comparator"]
    den = {"subjects_with_qt_cells": len(subjects),
           "complete_qt_pairs": len(pairs),
           "excluded_qt_pairs": len(excluded),
           "qt_cells_total": n_cells_total,
           "qt_cells_incomplete": n_cells_incomplete}
    return pairs, excluded, den


def run_qt_gate(df, roster, spec, tspec):
    """执行 QT 闸门并返回完成记录 dict。"""
    need = set(tspec["qt_columns"]) - set(df.columns)
    if need:
        raise TrialStopError("E_ROSTER_SCHEMA",
                             f"qt_gate needs QT columns {sorted(need)}; "
                             "rerun stage qt_gate with --with-qt")
    miss_toks = spec.get("qt_gate", {}).get("missing_tokens", ["", "NA"])
    pairs, excluded, den = subject_qt_pairs(
        df, roster, tspec, missing_tokens=miss_toks)
    res = qt_gate_evaluate(list(pairs.values()), spec)
    conclusion = "unlock" if (res.status == "estimated" and res.unlocked) \
        else "pause"
    receipt = {
        "artifact_type": "qt_gate_receipt",
        "conclusion": conclusion,
        "trials": {
            "ecgdmmld": {
                "status": res.status,
                "unlocked": res.unlocked,
                "n_pairs": res.n_pairs,
                "mean_ms": res.mean,
                "sd_ms": res.sd,
                "se_ms": res.se,
                "ci_low_ms": res.ci_low,
                "ci_high_ms": res.ci_high,
                "reason": res.reason,
                "excluded": excluded,
                "denominators": den,
            },
            "ecgcipa": {"status": "not_applicable",
                        "note": "§3.7：不设同一 QT 方向门槛"},
        },
    }
    return receipt


def load_qt_clinical(grant, path, spec, tspec, *, mode,
                     allowed_record_ids=None):
    """qt_gate 唯一允许读 QT 列的入口（列白名单 spec.qt_columns）。

    若提供 allowed_record_ids，则在解析 RR/QT 之前先过滤，名单外行永不进内存。
    """
    if allowed_record_ids is not None:
        from .roster import read_clinical_csv_filtered
        return read_clinical_csv_filtered(
            grant, path, tspec["qt_columns"],
            allowed_record_ids=allowed_record_ids,
            record_col=tspec["record_col"], mode=mode)
    return read_clinical_csv(grant, path, tspec["qt_columns"], mode=mode)
