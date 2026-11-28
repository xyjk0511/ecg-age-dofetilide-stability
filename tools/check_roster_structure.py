"""只读名单结构核对工具（第 3 条 D 类阶段间操作规程，依据 REVIEW1.md 第三节）。

用途：在单独运行 `roster` 阶段之后、启动 `qt_gate --with-qt` 之前运行，仅读取
`stages/roster_receipt.json` 及回执绑定的 4 张无结局结构 CSV 的结构列，不读取任何
QT/RR 或结局列，也不修改任何文件。

核对项：
1. `stages/roster_receipt.json` 完整性、运行身份及 4 张绑定 CSV 的 SHA-256 摘要；
2. ECGDMMLD：`randomized_ecgdmmld.csv` 22 名随机化受试者；`roster_ecgdmmld.csv` 20 人
   各 2 个目标期（Dofetilide / Placebo）、每期唯一非空访视、每期 1 个基线（-0.5）+
   4 个主窗点（6.5, 7.0, 7.5, 8.0）、每点 3 条不同记录，合计 200 组、600 个不同编号
   （晨间对照不计入此分母）；
3. ECGCIPA：`randomized_ecgcipa.csv` 按人去重后两相反序列（Dofetilide->Diltiazem、
   Diltiazem->Dofetilide）各 5 人；`roster_ecgcipa.csv` 10 人两期（与计划序列一致）、
   每期 9 个规定点（基线 -1.0, -0.5, 0.0 + 主窗 2.0, 2.5, 3.5, 4.5, 5.0, 6.0）、每点
   3 条不同记录，合计 180 组、540 个不同编号。

退出码：全部通过退出 0（PASS），任一项不符或异常退出 1（FAIL）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_BOUND_ARTIFACTS = (
    "roster/randomized_ecgdmmld.csv",
    "roster/roster_ecgdmmld.csv",
    "roster/randomized_ecgcipa.csv",
    "roster/roster_ecgcipa.csv",
)

RANDOMIZED_STRUCTURAL_COLS = ("trial", "subject", "planned_sequence", "visit")
ROSTER_STRUCTURAL_COLS = (
    "trial",
    "subject",
    "period_role",
    "period_label",
    "visit",
    "point_kind",
    "tpt",
    "record_ids",
    "n_records",
)

FORBIDDEN_OUTCOME_COLS = frozenset({
    "RR", "QT", "QTCF", "PR", "QRS", "JTPEAK", "TPEAKTEND", "TPEAKTPEAKP",
    "ERD_30", "LRD_30", "DOF", "LIDO", "MEXI", "MOXI", "MOXI.M2", "DILT",
    "AVAL", "AVALC", "EGSTRESU", "BASE", "CHG", "BASETYPE", "COMP",
    "COMPBASE", "COMPCHG", "CCOMPCHG", "AGE", "SEX", "RACE", "ETHNIC",
})

EXPECTED_DMM_POINTS = frozenset({
    ("baseline", -0.5),
    ("window", 6.5),
    ("window", 7.0),
    ("window", 7.5),
    ("window", 8.0),
})
EXPECTED_DMM_PERIOD_LABELS = {
    "active": "Dofetilide",
    "comparator": "Placebo",
}

EXPECTED_CIPA_POINTS = frozenset({
    ("baseline", -1.0),
    ("baseline", -0.5),
    ("baseline", 0.0),
    ("window", 2.0),
    ("window", 2.5),
    ("window", 3.5),
    ("window", 4.5),
    ("window", 5.0),
    ("window", 6.0),
})
EXPECTED_CIPA_SEQUENCES = {
    "Dofetilide->Diltiazem": ("active", "comparator"),
    "Diltiazem->Dofetilide": ("comparator", "active"),
}
EXPECTED_CIPA_PART2_PREFIX = "2"
MISSING_VISIT_TOKENS_UPPER = frozenset({
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NAN",
    "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NAN", "NONE",
    "UNKNOWN",
})


def _norm_visit(raw) -> str:
    """visit-name comparison key: strip + Unicode NFC.

    Used only for comparisons (same-visit / missing-token checks); the
    original value written into the receipt is unchanged. No case folding.
    """
    s = unicodedata.normalize("NFC", str(raw).strip())
    if not s or s.upper() in MISSING_VISIT_TOKENS_UPPER:
        return ""
    return s


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_structural_csv(path: Path, usecols: tuple[str, ...]) -> pd.DataFrame:
    """严格按结构列白名单读取 CSV，绝不读取任何 QT/RR 或结局列。"""
    overlap = set(usecols) & FORBIDDEN_OUTCOME_COLS
    if overlap:
        raise ValueError(f"forbidden outcome columns requested: {sorted(overlap)}")
    return pd.read_csv(
        path,
        usecols=list(usecols),
        dtype=str,
        keep_default_na=False,
    )


def _resolve_work_root(input_dir: Path) -> Path:
    p = Path(input_dir)
    if (p / "stages" / "roster_receipt.json").is_file():
        return p
    if p.name == "roster" and (p.parent / "stages" / "roster_receipt.json").is_file():
        return p.parent
    return p


def _split_record_ids(raw: str) -> list[str]:
    return [tok.strip() for tok in str(raw).split("|") if tok.strip()]


def _parse_float(raw: str) -> float | None:
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return None


def _parse_int(raw: str) -> int | None:
    try:
        s = str(raw).strip()
        if not s:
            return None
        return int(s)
    except (TypeError, ValueError):
        return None


def check_roster_structure(
    work_dir: str | Path,
    *,
    expected_run_id: str | None = None,
    expected_manifest_sha256: str | None = None,
    expected_code_digest: str | None = None,
) -> dict[str, Any]:
    """只读核对 roster 输出目录结构与摘要，返回结构化核对报告。"""
    work_root = _resolve_work_root(Path(work_dir))
    failures: list[str] = []
    checks: list[dict[str, Any]] = []
    counts: dict[str, Any] = {}
    run_identity: dict[str, Any] = {}
    read_columns: dict[str, list[str]] = {}

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    # 1. 读取并核对 roster_receipt.json 与绑定文件 SHA-256
    receipt_path = work_root / "stages" / "roster_receipt.json"
    if not receipt_path.is_file():
        record("receipt_exists", False, f"missing {receipt_path}")
        return {
            "status": "FAIL",
            "work_dir": str(work_root),
            "run_identity": run_identity,
            "counts": counts,
            "read_columns": read_columns,
            "checks": checks,
            "failures": failures,
        }

    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except Exception as exc:
        record("receipt_json", False, f"invalid JSON in {receipt_path}: {exc}")
        return {
            "status": "FAIL",
            "work_dir": str(work_root),
            "run_identity": run_identity,
            "counts": counts,
            "read_columns": read_columns,
            "checks": checks,
            "failures": failures,
        }

    if not isinstance(receipt, dict):
        record("receipt_json", False, "roster_receipt.json root must be an object")
        return {
            "status": "FAIL",
            "work_dir": str(work_root),
            "run_identity": run_identity,
            "counts": counts,
            "read_columns": read_columns,
            "checks": checks,
            "failures": failures,
        }

    meta_ok = (
        receipt.get("artifact_type") == "roster_receipt"
        and receipt.get("stage") == "roster"
        and receipt.get("committed") is True
    )
    record(
        "receipt_header",
        meta_ok,
        f"artifact_type={receipt.get('artifact_type')!r}, "
        f"stage={receipt.get('stage')!r}, committed={receipt.get('committed')!r}",
    )

    run_identity = {
        "mode": receipt.get("mode", ""),
        "run_id": receipt.get("run_id", ""),
        "input_manifest_sha256": receipt.get("input_manifest_sha256", ""),
        "code_digest": receipt.get("code_digest", ""),
    }
    mode_val = run_identity["mode"]
    id_present = (
        mode_val in ("real", "synthetic")
        and isinstance(run_identity["run_id"], str)
        and bool(run_identity["run_id"].strip())
        and isinstance(run_identity["code_digest"], str)
        and bool(run_identity["code_digest"].strip())
        and isinstance(run_identity["input_manifest_sha256"], str)
        and (
            mode_val == "synthetic"
            or len(run_identity["input_manifest_sha256"].strip()) == 64
        )
    )
    record(
        "receipt_identity",
        id_present,
        f"mode={run_identity['mode']!r}, run_id={run_identity['run_id']!r}",
    )
    if expected_run_id is not None:
        record(
            "expected_run_id",
            run_identity["run_id"] == expected_run_id,
            f"actual={run_identity['run_id']!r} expected={expected_run_id!r}",
        )
    if expected_manifest_sha256 is not None:
        record(
            "expected_manifest_sha256",
            run_identity["input_manifest_sha256"] == expected_manifest_sha256,
            f"actual={run_identity['input_manifest_sha256']!r} "
            f"expected={expected_manifest_sha256!r}",
        )
    if expected_code_digest is not None:
        record(
            "expected_code_digest",
            run_identity["code_digest"] == expected_code_digest,
            f"actual={run_identity['code_digest']!r} expected={expected_code_digest!r}",
        )

    artifacts = receipt.get("artifacts")
    if not isinstance(artifacts, dict):
        record("receipt_artifacts", False, "missing or invalid 'artifacts' dict")
        artifacts = {}

    bound_paths: dict[str, Path] = {}
    hashes_ok = True
    for rel in REQUIRED_BOUND_ARTIFACTS:
        expected_sha = artifacts.get(rel)
        target = work_root / rel
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            hashes_ok = False
            record(f"sha256:{rel}", False, f"missing/invalid digest in receipt for {rel}")
            continue
        if not target.is_file():
            hashes_ok = False
            record(f"sha256:{rel}", False, f"bound file missing: {target}")
            continue
        actual_sha = _sha256_file(target)
        ok = actual_sha == expected_sha
        if not ok:
            hashes_ok = False
        record(
            f"sha256:{rel}",
            ok,
            f"actual={actual_sha[:12]}... expected={expected_sha[:12]}...",
        )
        bound_paths[rel] = target

    # 若回执同时绑定晨间对照表，仅核对其摘要一致性，不计入主分母
    morning_rel = "roster/roster_ecgdmmld_morning.csv"
    if morning_rel in artifacts:
        m_expected = artifacts[morning_rel]
        m_path = work_root / morning_rel
        m_ok = (
            isinstance(m_expected, str)
            and len(m_expected) == 64
            and m_path.is_file()
            and _sha256_file(m_path) == m_expected
        )
        record(
            f"sha256:{morning_rel}",
            m_ok,
            "digest verified (excluded from primary denominator)"
            if m_ok else "digest mismatch or file missing",
        )

    if len(bound_paths) < len(REQUIRED_BOUND_ARTIFACTS):
        return {
            "status": "FAIL",
            "work_dir": str(work_root),
            "run_identity": run_identity,
            "counts": counts,
            "read_columns": read_columns,
            "checks": checks,
            "failures": failures,
        }

    # 读取 4 张无结局结构表（严格列白名单）
    try:
        df_rand_dmm = _read_structural_csv(
            bound_paths["roster/randomized_ecgdmmld.csv"], RANDOMIZED_STRUCTURAL_COLS)
        read_columns["randomized_ecgdmmld.csv"] = list(df_rand_dmm.columns)

        df_ros_dmm = _read_structural_csv(
            bound_paths["roster/roster_ecgdmmld.csv"], ROSTER_STRUCTURAL_COLS)
        read_columns["roster_ecgdmmld.csv"] = list(df_ros_dmm.columns)

        df_rand_cipa = _read_structural_csv(
            bound_paths["roster/randomized_ecgcipa.csv"], RANDOMIZED_STRUCTURAL_COLS)
        read_columns["randomized_ecgcipa.csv"] = list(df_rand_cipa.columns)

        df_ros_cipa = _read_structural_csv(
            bound_paths["roster/roster_ecgcipa.csv"], ROSTER_STRUCTURAL_COLS)
        read_columns["roster_ecgcipa.csv"] = list(df_ros_cipa.columns)
    except Exception as exc:
        record("read_structural_tables", False, f"failed to read structural columns: {exc}")
        return {
            "status": "FAIL",
            "work_dir": str(work_root),
            "run_identity": run_identity,
            "counts": counts,
            "read_columns": read_columns,
            "checks": checks,
            "failures": failures,
        }

    # 2. ECGDMMLD 核对（晨间不计）
    dmm_rand_trial_ok = (df_rand_dmm["trial"].str.strip() == "ecgdmmld").all()
    dmm_rand_subjs = {s.strip() for s in df_rand_dmm["subject"] if s.strip()}
    counts["ecgdmmld_randomized_subjects"] = len(dmm_rand_subjs)
    record(
        "ecgdmmld_randomized_subjects",
        dmm_rand_trial_ok and len(dmm_rand_subjs) == 22,
        f"n={len(dmm_rand_subjs)} (expected 22; trial_ok={bool(dmm_rand_trial_ok)})",
    )

    dmm_ros_trial_ok = (df_ros_dmm["trial"].str.strip() == "ecgdmmld").all()
    dmm_groups = len(df_ros_dmm)
    dmm_ros_subjs = {s.strip() for s in df_ros_dmm["subject"] if s.strip()}
    counts["ecgdmmld_groups"] = dmm_groups
    counts["ecgdmmld_roster_subjects"] = len(dmm_ros_subjs)

    dmm_all_ids: list[str] = []
    dmm_non_triplet_groups = 0
    dmm_bad_visit_periods = 0
    dmm_unexpected_points = 0
    dmm_dup_keys = 0
    dmm_seen_keys: set[tuple[str, str, str, float]] = set()
    dmm_cells_by_subj: dict[str, dict[str, dict[tuple[str, float], tuple[str, list[str], int | None, str]]]] = {}

    for _, row in df_ros_dmm.iterrows():
        subj = row["subject"].strip()
        role = row["period_role"].strip()
        plbl = row["period_label"].strip()
        vis = row["visit"].strip()
        kind = row["point_kind"].strip()
        tpt = _parse_float(row["tpt"])
        ids = _split_record_ids(row["record_ids"])
        nrec = _parse_int(row["n_records"])
        dmm_all_ids.extend(ids)

        if len(ids) != 3 or len(set(ids)) != 3 or nrec != 3:
            dmm_non_triplet_groups += 1
        if tpt is None or (kind, tpt) not in EXPECTED_DMM_POINTS:
            dmm_unexpected_points += 1
            continue
        key = (subj, role, kind, tpt)
        if key in dmm_seen_keys:
            dmm_dup_keys += 1
        dmm_seen_keys.add(key)
        dmm_cells_by_subj.setdefault(subj, {}).setdefault(role, {})[(kind, tpt)] = (
            plbl, ids, nrec, vis
        )

    dmm_complete_pairs = 0
    dmm_same_visit_across_periods = 0
    for subj in sorted(dmm_ros_subjs):
        per_map = dmm_cells_by_subj.get(subj, {})
        if set(per_map.keys()) != {"active", "comparator"}:
            continue
        subj_ok = True
        role_visit: dict[str, str] = {}
        for role, expected_label in EXPECTED_DMM_PERIOD_LABELS.items():
            pts = per_map[role]
            if set(pts.keys()) != EXPECTED_DMM_POINTS:
                subj_ok = False
                break
            visits = set()
            has_invalid_visit = False
            for plbl, ids, nrec, vis in pts.values():
                if plbl != expected_label:
                    subj_ok = False
                if len(ids) != 3 or len(set(ids)) != 3 or nrec != 3:
                    subj_ok = False
                nvis = _norm_visit(vis)
                if not nvis:
                    has_invalid_visit = True
                    subj_ok = False
                visits.add(nvis)
            if has_invalid_visit or len(visits) != 1:
                dmm_bad_visit_periods += 1
                subj_ok = False
            else:
                role_visit[role] = next(iter(visits))
        if (
            "active" in role_visit
            and "comparator" in role_visit
            and role_visit["active"] == role_visit["comparator"]
        ):
            dmm_same_visit_across_periods += 1
            subj_ok = False
        if subj_ok:
            dmm_complete_pairs += 1

    dmm_total_records = len(dmm_all_ids)
    dmm_unique_records = len(set(dmm_all_ids))
    dmm_subset_ok = dmm_ros_subjs.issubset(dmm_rand_subjs)
    counts["ecgdmmld_complete_pairs"] = dmm_complete_pairs
    counts["ecgdmmld_total_records"] = dmm_total_records
    counts["ecgdmmld_unique_records"] = dmm_unique_records
    counts["ecgdmmld_non_triplet_groups"] = dmm_non_triplet_groups
    counts["ecgdmmld_same_visit_across_periods"] = dmm_same_visit_across_periods

    record(
        "ecgdmmld_roster_groups",
        dmm_ros_trial_ok and dmm_groups == 200 and dmm_dup_keys == 0 and dmm_unexpected_points == 0,
        f"groups={dmm_groups} (expected 200; dup_keys={dmm_dup_keys}, "
        f"unexpected_points={dmm_unexpected_points})",
    )
    record(
        "ecgdmmld_complete_pairs",
        dmm_subset_ok and len(dmm_ros_subjs) == 20 and dmm_complete_pairs == 20
        and dmm_non_triplet_groups == 0 and dmm_bad_visit_periods == 0
        and dmm_same_visit_across_periods == 0,
        f"complete_pairs={dmm_complete_pairs}/20, roster_subjects={len(dmm_ros_subjs)}/20, "
        f"non_triplet_groups={dmm_non_triplet_groups}, bad_visit_periods={dmm_bad_visit_periods}, "
        f"same_visit_across_periods={dmm_same_visit_across_periods}, "
        f"all_in_randomized={dmm_subset_ok}",
    )
    record(
        "ecgdmmld_unique_records",
        dmm_total_records == 600 and dmm_unique_records == 600,
        f"total={dmm_total_records}, unique={dmm_unique_records} (expected 600/600)",
    )

    # 3. ECGCIPA 核对
    cipa_rand_trial_ok = (df_rand_cipa["trial"].str.strip() == "ecgcipa").all()
    cipa_seq_by_subj: dict[str, set[str]] = {}
    cipa_rand_visits_by_subj: dict[str, set[str]] = {}
    for _, row in df_rand_cipa.iterrows():
        s = row["subject"].strip()
        seq = row["planned_sequence"].strip()
        vis = row["visit"].strip()
        if s:
            cipa_seq_by_subj.setdefault(s, set()).add(seq)
            cipa_rand_visits_by_subj.setdefault(s, set()).add(vis)

    cipa_seq_conflicts = [s for s, seqs in cipa_seq_by_subj.items() if len(seqs) != 1]
    cipa_seq_counts: dict[str, int] = {}
    for s, seqs in cipa_seq_by_subj.items():
        if len(seqs) == 1:
            seq = next(iter(seqs))
            cipa_seq_counts[seq] = cipa_seq_counts.get(seq, 0) + 1

    counts["ecgcipa_randomized_subjects"] = len(cipa_seq_by_subj)
    counts["ecgcipa_sequence_counts"] = dict(sorted(cipa_seq_counts.items()))

    cipa_seq_ok = (
        cipa_rand_trial_ok
        and len(cipa_seq_by_subj) == 10
        and not cipa_seq_conflicts
        and cipa_seq_counts == {
            "Dofetilide->Diltiazem": 5,
            "Diltiazem->Dofetilide": 5,
        }
    )
    record(
        "ecgcipa_sequences_5_5",
        cipa_seq_ok,
        f"randomized={len(cipa_seq_by_subj)}/10, sequence_counts={cipa_seq_counts}, "
        f"conflicts={cipa_seq_conflicts}",
    )

    cipa_ros_trial_ok = (df_ros_cipa["trial"].str.strip() == "ecgcipa").all()
    cipa_groups = len(df_ros_cipa)
    cipa_ros_subjs = {s.strip() for s in df_ros_cipa["subject"] if s.strip()}
    counts["ecgcipa_groups"] = cipa_groups
    counts["ecgcipa_roster_subjects"] = len(cipa_ros_subjs)

    cipa_non_part2_subjs = sorted(
        s for s in (set(cipa_seq_by_subj.keys()) | cipa_ros_subjs)
        if not s.startswith(EXPECTED_CIPA_PART2_PREFIX)
    )
    counts["ecgcipa_non_part2_subjects"] = cipa_non_part2_subjs
    record(
        "ecgcipa_part2_subjects",
        len(cipa_non_part2_subjs) == 0,
        f"non_part2_subjects={cipa_non_part2_subjs} "
        f"(expected prefix {EXPECTED_CIPA_PART2_PREFIX!r})",
    )

    cipa_all_ids: list[str] = []
    cipa_non_triplet_groups = 0
    cipa_unexpected_points = 0
    cipa_dup_keys = 0
    cipa_period_visit_mismatch = 0
    cipa_seen_keys: set[tuple[str, str, str, float]] = set()
    cipa_cells_by_subj: dict[str, dict[str, dict[tuple[str, float], tuple[str, list[str], int | None, str]]]] = {}

    for _, row in df_ros_cipa.iterrows():
        subj = row["subject"].strip()
        role = row["period_role"].strip()
        plbl = row["period_label"].strip()
        vis = row["visit"].strip()
        kind = row["point_kind"].strip()
        tpt = _parse_float(row["tpt"])
        ids = _split_record_ids(row["record_ids"])
        nrec = _parse_int(row["n_records"])
        cipa_all_ids.extend(ids)

        if len(ids) != 3 or len(set(ids)) != 3 or nrec != 3:
            cipa_non_triplet_groups += 1
        if plbl not in ("1", "2") or _norm_visit(vis) != f"P{plbl}":
            cipa_period_visit_mismatch += 1
        if tpt is None or (kind, tpt) not in EXPECTED_CIPA_POINTS:
            cipa_unexpected_points += 1
            continue
        key = (subj, plbl, kind, tpt)
        if key in cipa_seen_keys:
            cipa_dup_keys += 1
        cipa_seen_keys.add(key)
        cipa_cells_by_subj.setdefault(subj, {}).setdefault(plbl, {})[(kind, tpt)] = (
            role, ids, nrec, vis
        )

    cipa_complete_subjects = 0
    cipa_seq_role_mismatch = 0
    cipa_rand_visit_mismatch = 0
    for subj in sorted(cipa_ros_subjs):
        per_map = cipa_cells_by_subj.get(subj, {})
        if set(per_map.keys()) != {"1", "2"}:
            continue
        seqs = cipa_seq_by_subj.get(subj, set())
        expected_roles = (
            EXPECTED_CIPA_SEQUENCES.get(next(iter(seqs)))
            if len(seqs) == 1 else None
        )
        if expected_roles is None:
            cipa_seq_role_mismatch += 1
            continue
        subj_ok = True
        if cipa_rand_visits_by_subj.get(subj) != {"P1", "P2"}:
            cipa_rand_visit_mismatch += 1
            subj_ok = False
        for plbl, expected_role in (("1", expected_roles[0]), ("2", expected_roles[1])):
            pts = per_map[plbl]
            if set(pts.keys()) != EXPECTED_CIPA_POINTS:
                subj_ok = False
                break
            expected_vis = f"P{plbl}"
            for role, ids, nrec, vis in pts.values():
                if role != expected_role:
                    cipa_seq_role_mismatch += 1
                    subj_ok = False
                if _norm_visit(vis) != expected_vis:
                    subj_ok = False
                if len(ids) != 3 or len(set(ids)) != 3 or nrec != 3:
                    subj_ok = False
        if subj_ok:
            cipa_complete_subjects += 1

    cipa_total_records = len(cipa_all_ids)
    cipa_unique_records = len(set(cipa_all_ids))
    cipa_subset_ok = cipa_ros_subjs.issubset(set(cipa_seq_by_subj.keys()))
    counts["ecgcipa_complete_subjects"] = cipa_complete_subjects
    counts["ecgcipa_total_records"] = cipa_total_records
    counts["ecgcipa_unique_records"] = cipa_unique_records
    counts["ecgcipa_non_triplet_groups"] = cipa_non_triplet_groups
    counts["ecgcipa_period_visit_mismatch"] = cipa_period_visit_mismatch
    counts["ecgcipa_rand_visit_mismatch"] = cipa_rand_visit_mismatch

    record(
        "ecgcipa_roster_groups",
        cipa_ros_trial_ok and cipa_groups == 180 and cipa_dup_keys == 0 and cipa_unexpected_points == 0,
        f"groups={cipa_groups} (expected 180; dup_keys={cipa_dup_keys}, "
        f"unexpected_points={cipa_unexpected_points})",
    )
    record(
        "ecgcipa_period_visit_consistency",
        cipa_period_visit_mismatch == 0 and cipa_rand_visit_mismatch == 0,
        f"roster_period_visit_mismatch={cipa_period_visit_mismatch}, "
        f"randomized_visit_mismatch={cipa_rand_visit_mismatch}",
    )
    record(
        "ecgcipa_complete_subjects",
        cipa_subset_ok and len(cipa_ros_subjs) == 10 and cipa_complete_subjects == 10
        and cipa_non_triplet_groups == 0 and cipa_seq_role_mismatch == 0
        and cipa_period_visit_mismatch == 0 and cipa_rand_visit_mismatch == 0,
        f"complete_subjects={cipa_complete_subjects}/10, roster_subjects={len(cipa_ros_subjs)}/10, "
        f"non_triplet_groups={cipa_non_triplet_groups}, seq_role_mismatch={cipa_seq_role_mismatch}, "
        f"period_visit_mismatch={cipa_period_visit_mismatch}, "
        f"rand_visit_mismatch={cipa_rand_visit_mismatch}, "
        f"all_in_randomized={cipa_subset_ok}",
    )
    record(
        "ecgcipa_unique_records",
        cipa_total_records == 540 and cipa_unique_records == 540,
        f"total={cipa_total_records}, unique={cipa_unique_records} (expected 540/540)",
    )

    # 回执 trials 汇总与实际结构表一致性核对
    trials_raw = receipt.get("trials")
    if not isinstance(trials_raw, dict):
        record(
            "receipt_trials_summary",
            False,
            f"invalid 'trials' field type: expected dict, got {type(trials_raw).__name__}",
        )
    else:
        rec_dmm_ok = trials_raw.get("ecgdmmld") == {"groups": 200, "subjects": 20, "records": 600}
        rec_cipa_ok = trials_raw.get("ecgcipa") == {"groups": 180, "subjects": 10, "records": 540}
        record(
            "receipt_trials_summary",
            rec_dmm_ok and rec_cipa_ok,
            f"ecgdmmld={trials_raw.get('ecgdmmld')}, ecgcipa={trials_raw.get('ecgcipa')}",
        )

    status = "PASS" if (hashes_ok and not failures) else "FAIL"
    return {
        "status": status,
        "work_dir": str(work_root),
        "run_identity": run_identity,
        "counts": counts,
        "read_columns": read_columns,
        "checks": checks,
        "failures": failures,
    }


def _format_report(result: dict[str, Any]) -> str:
    lines = [
        f"STATUS: {result['status']}",
        f"work_dir: {result['work_dir']}",
    ]
    rid = result.get("run_identity") or {}
    if rid:
        lines.append(
            f"run_identity: mode={rid.get('mode')} run_id={rid.get('run_id')} "
            f"manifest_sha256={rid.get('input_manifest_sha256')} "
            f"code_digest={rid.get('code_digest')}"
        )
    lines.append("counts:")
    for k, v in (result.get("counts") or {}).items():
        lines.append(f"  {k}: {v}")
    lines.append("checks:")
    for chk in result.get("checks") or []:
        mark = "PASS" if chk["passed"] else "FAIL"
        lines.append(f"  [{mark}] {chk['check']}: {chk['detail']}")
    if result.get("failures"):
        lines.append("failures:")
        for f in result["failures"]:
            lines.append(f"  - {f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="只读核对 roster 阶段输出目录的回执摘要与无结局名单结构（不读 QT/RR/结局列）。"
    )
    ap.add_argument(
        "work_dir",
        help="roster 阶段的输出工作目录（含 stages/roster_receipt.json 与 roster/*.csv）",
    )
    ap.add_argument("--expected-run-id", default=None, help="可选：核对回执 run_id")
    ap.add_argument("--expected-manifest-sha256", default=None, help="可选：核对回执 input_manifest_sha256")
    ap.add_argument("--expected-code-digest", default=None, help="可选：核对回执 code_digest")
    ap.add_argument("--json", action="store_true", help="以 JSON 格式输出完整核对报告")
    args = ap.parse_args(argv)

    result = check_roster_structure(
        args.work_dir,
        expected_run_id=args.expected_run_id,
        expected_manifest_sha256=args.expected_manifest_sha256,
        expected_code_digest=args.expected_code_digest,
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(_format_report(result))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
