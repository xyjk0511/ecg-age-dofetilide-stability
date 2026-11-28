"""名单选择器：从临床表结构列、RECORDS、发布者 SHA256SUMS 生成无结局名单。

硬约束（任务书）：
- 只许读结构列（编号、治疗、期、日、时间点、重复序号、记录编号、类型标记）。
  实现上用显式列白名单（usecols）；间期列、浓度列、人口学列一律不读。
- 发现重复、跨期冲突、同一编号映射多个文件即停止（TrialStopError）。
- ECGCIPA 排除 DTYPE=AVERAGE 行、ATPT=Baseline 行和 medians/ 路径；
  同一波形的多个 PARAMCD 不增加分母（对结构键+EGREFID 去重）。
- 不插补、不换窗口、不以两条代三条、不以单期代两期。
- 窗口点、基线点、治疗名、列名全部来自规格文件（合同四.1）。

合成模式：由调用者给合成 CSV 路径或 DataFrame。
真实模式：读取入口第一步调用闸门，并核对路径属于放行绑定的输入集合。
"""
from __future__ import annotations

import csv
import io
import math
import re
import unicodedata
from pathlib import Path

import pandas as pd

from . import gate as gate_mod
from .gate import GateRejection


class TrialStopError(Exception):
    """文件缺失、哈希不合、治疗映射冲突或程序异常 -> 停止该试验
    （方案 §3.5；与记录级 QC 失败分开，不得混为排除）。"""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


E_ROSTER_CONFLICT = "E_ROSTER_CONFLICT"     # 重复、跨期冲突、一编号多文件
E_ROSTER_SCHEMA = "E_ROSTER_SCHEMA"         # 结构列缺失或类型不对
E_RECORDS_MAP = "E_RECORDS_MAP"             # 记录编号不在发布者名单/映射冲突
E_CHECKSUM = "E_CHECKSUM"                   # 发布者哈希不合
E_PREDICTION_MISSING = "E_PREDICTION_MISSING"  # QC 通过记录缺预测产物
E_QC_MISSING = "E_QC_MISSING"               # 名单内记录缺 QC 结果


def read_clinical_csv(grant, path, columns, *, mode):
    """读取临床表（读入口，第一步过闸门）。只读白名单列。

    mode="real"：grant 必须来自 request_grant 且路径已绑定；
    mode="synthetic"：只读测试夹具给的合成 CSV 路径。
    columns 为空/缺省一律拒绝（合同一.3）。
    """
    if not columns:
        raise GateRejection(gate_mod.E_MANIFEST_ENTRY,
                            "column whitelist must be a non-empty list")
    # 编号列与访视列从读取起保留原始文本：不做类型推断，
    # 前导零与纯数字值不丢位、不合并（如 "01" 与 "1" 是不同访视）。
    id_cols = {"EGREFID", "RANDID", "USUBJID", "VISIT"}
    dtypes = {c: str for c in columns if c in id_cols}
    if mode == "real":
        if grant is None or getattr(grant, "mode", None) != "real":
            raise GateRejection(gate_mod.E_NO_RELEASE,
                                "real-mode read without a grant")
        bound = gate_mod.check_path_bound(grant, path)
        df = _read_structural_csv(bound, columns, dtypes)
    elif mode == "synthetic":
        df = _read_structural_csv(path, columns, dtypes)
    else:
        raise GateRejection(gate_mod.E_PROVENANCE,
                            f"unknown mode {mode!r}")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise TrialStopError(E_ROSTER_SCHEMA, f"missing columns {missing}")
    return df


def _read_structural_csv(path, columns, id_dtypes):
    """按列分别控制空值与类型推断：

    - 编号列（EGREFID/RANDID/USUBJID）按字符串读且 keep_default_na=False，
      保留空字符串与前导零，不做类型推断；
    - 其余列 keep_default_na=True（缺失值按 pandas 默认识别为 NaN），
      以便排除规则先于数值转换处理空值行。

    实现上只用一次 pd.read_csv（keep_default_na=False + 编号列 dtype=str），
    再把非编号列中 pandas 默认缺失记号恢复为 NaN，保证与
    keep_default_na=True 的语义一致，且不引入第二次 CSV 读取。
    """
    id_set = set(id_dtypes)
    df = pd.read_csv(path, usecols=list(columns), encoding="utf-8-sig",
                     dtype=id_dtypes, keep_default_na=False)
    default_na = _DEFAULT_NA_STRINGS
    for c in df.columns:
        if c in id_set:
            continue
        col = df[c]
        mask = col.isna() | col.astype(str).isin(default_na)
        if mask.any():
            df[c] = col.where(~mask, pd.NA)
    return df[list(columns)]


# pandas 默认 keep_default_na 识别的缺失记号（pandas._libs.parsers.STR_NA_VALUES）。
_DEFAULT_NA_STRINGS = frozenset({
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
    "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None",
    "n/a", "nan", "null",
})

# 访视缺失记号集合（大小写不敏感，覆盖结构读取器认定的全部缺失记号及 UNKNOWN）。
_VISIT_MISSING_UPPER = frozenset(
    s.upper() for s in _DEFAULT_NA_STRINGS
) | {"UNKNOWN"}


def _normalize_visit_token(v) -> str:
    """归一化访视值：先去首尾空白，再按结构读取器缺失记号集合判缺失，缺失统一返回空串。

    非缺失值再按 Unicode NFC 规范化后返回，仅用于比较（同一访视判定与
    写回名单的取值）；大小写不折叠（"P1" 与 "p1" 仍按原规则处理）。
    """
    if pd.isna(v):
        return ""
    s = str(v).strip()
    if not s or s.upper() in _VISIT_MISSING_UPPER:
        return ""
    return unicodedata.normalize("NFC", s)


def _iter_csv_raw_records(fh):
    """按 RFC 4180 双引号配对流式切分原始 CSV 记录，不依赖物理行号换算。"""
    buf = []
    in_quotes = False
    for line in fh:
        buf.append(line)
        if line.count('"') % 2 == 1:
            in_quotes = not in_quotes
        if not in_quotes:
            yield "".join(buf)
            buf.clear()
    if buf:
        raise TrialStopError(E_ROSTER_SCHEMA, "unclosed quote in CSV input")


def _extract_csv_field(raw_rec: str, target_idx: int):
    """只扫描到 target_idx 列并返回该字段文本，后续列（如 RR/QT）不切片不解析。"""
    s = raw_rec.rstrip("\r\n")
    n = len(s)
    pos = 0
    col = 0
    while pos <= n:
        if pos < n and s[pos] == '"':
            pos += 1
            chars = [] if col == target_idx else None
            closed = False
            while pos < n:
                ch = s[pos]
                if ch == '"':
                    if pos + 1 < n and s[pos + 1] == '"':
                        if chars is not None:
                            chars.append('"')
                        pos += 2
                    else:
                        pos += 1
                        closed = True
                        break
                else:
                    if chars is not None:
                        chars.append(ch)
                    pos += 1
            if not closed:
                raise TrialStopError(E_ROSTER_SCHEMA, "malformed quoted field in CSV")
            while pos < n and s[pos] != ",":
                if not s[pos].isspace():
                    raise TrialStopError(E_ROSTER_SCHEMA, "unexpected characters after closing quote")
                pos += 1
            if col == target_idx:
                return "".join(chars)
            if pos == n:
                return None
            pos += 1
            col += 1
        else:
            comma = s.find(",", pos)
            if comma == -1:
                return s[pos:] if col == target_idx else None
            if col == target_idx:
                return s[pos:comma]
            pos = comma + 1
            col += 1
    return None


def read_clinical_csv_filtered(grant, path, columns, *, allowed_record_ids,
                               record_col="EGREFID", mode="synthetic"):
    """按冻结名单记录编号流式预过滤读取临床表（qt_gate 专用，条目 3）。

    在解析任何间期列（RR/QT）之前先按 record_col 值判断是否属于冻结名单，
    不依赖物理行号或 skiprows 换算，自动跳过空行并兼容 \\n / \\r\\n；
    名单外行整条丢弃，其 RR/QT 从未进入任何解析结果。
    """
    if not columns:
        raise GateRejection(gate_mod.E_MANIFEST_ENTRY,
                            "column whitelist must be a non-empty list")
    if record_col not in columns:
        raise TrialStopError(E_ROSTER_SCHEMA,
                             f"record_col {record_col!r} not in columns")
    if mode == "real":
        if grant is None or getattr(grant, "mode", None) != "real":
            raise GateRejection(gate_mod.E_NO_RELEASE,
                                "real-mode read without a grant")
        actual_path = gate_mod.check_path_bound(grant, path)
    elif mode == "synthetic":
        actual_path = Path(path)
    else:
        raise GateRejection(gate_mod.E_PROVENANCE, f"unknown mode {mode!r}")

    allowed = {str(x).strip() for x in allowed_record_ids if str(x).strip()}
    cols = list(columns)

    header_raw = None
    rec_idx = -1
    kept_records = []
    with open(actual_path, "r", encoding="utf-8-sig", newline="") as fh:
        for raw_rec in _iter_csv_raw_records(fh):
            if not raw_rec.strip():
                continue
            if header_raw is None:
                header_raw = raw_rec if raw_rec.endswith(("\n", "\r")) else (raw_rec + "\n")
                header_df = pd.read_csv(io.StringIO(header_raw), nrows=0)
                header = list(header_df.columns)
                missing = [c for c in cols if c not in header]
                if missing:
                    raise TrialStopError(E_ROSTER_SCHEMA, f"missing columns {missing}")
                rec_idx = header.index(record_col)
                if not allowed:
                    return pd.DataFrame(columns=cols)
                continue
            rid = _extract_csv_field(raw_rec, rec_idx)
            if rid is None:
                raise TrialStopError(
                    E_ROSTER_SCHEMA,
                    f"CSV row has fewer fields than column {record_col!r} at index {rec_idx}")
            if rid.strip() in allowed:
                kept_records.append(
                    raw_rec if raw_rec.endswith(("\n", "\r")) else (raw_rec + "\n")
                )

    if header_raw is None:
        raise TrialStopError(E_ROSTER_SCHEMA, f"empty CSV file: {actual_path}")
    if not kept_records:
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(
        io.StringIO(header_raw + "".join(kept_records)),
        usecols=cols, dtype=str, keep_default_na=False, on_bad_lines="error")
    return df[cols]


def _require_columns(df: pd.DataFrame, cols, where: str):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise TrialStopError(E_ROSTER_SCHEMA,
                             f"{where}: missing columns {missing}")


def _as_float(value, where: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise TrialStopError(E_ROSTER_SCHEMA, f"{where}: bad number {value!r}")
    return v


def load_records_table(path, *, mode="synthetic", grant=None):
    """发布者 RECORDS：支持发布者原格式（逐行 'raw/<subject>/<id>' 无表头）
    以及两列 CSV（record_id,relpath）。按 §3.2–3.3 先限定 raw/（排除 medians/），
    再在 raw/ 内严格查重，一编号多文件即停止；原件哈希核验仍由清单闸门完整保留。"""
    if mode == "real":
        bound = gate_mod.check_path_bound(grant, path)
        text = bound.read_text(encoding="utf-8-sig")
    else:
        text = Path(path).read_text(encoding="utf-8-sig")
    lines = [ln.strip() for ln in text.splitlines()
             if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise TrialStopError(E_RECORDS_MAP, "empty RECORDS file")
    first_cols = [c.strip() for c in lines[0].split(",")]
    mapping = {}
    if "record_id" in first_cols and "relpath" in first_cols:
        # 兼容两列 CSV 表头格式；record_id 从读取起保留原始文本
        # （纯数字编号不推断成数值，避免 "10001" -> "10001.0"）。
        import io
        df = pd.read_csv(io.StringIO(text), dtype={"record_id": str},
                         keep_default_na=False)
        _require_columns(df, ["record_id", "relpath"], "records table")
        df = df[["record_id", "relpath"]].astype(str)
        df["record_id"] = df["record_id"].str.strip()
        df["relpath"] = df["relpath"].str.strip().str.replace("\\", "/", regex=False)
        # 先限定 raw/（排除 medians/ 等非原始记录路径），再在 raw/ 内严格查重
        raw_mask = df["relpath"].apply(
            lambda r: r.removeprefix("./").startswith("raw/"))
        df = df[raw_mask]
        if df.empty:
            raise TrialStopError(E_RECORDS_MAP, "no raw/ records in RECORDS file")
        dup = df[df.duplicated("record_id", keep=False)]
        if not dup.empty:
            bad = sorted(dup["record_id"].unique())
            raise TrialStopError(
                E_RECORDS_MAP,
                f"record ids mapped to multiple files: {bad[:10]}")
        for rid, rel in zip(df["record_id"], df["relpath"]):
            mapping[rid] = rel
    else:
        # 发布者原格式：逐行相对路径如 raw/<subject>/<record_id> 与 medians/<subject>/<record_id>
        # 按 §3.2–3.3 先限定 raw/ 再在 raw/ 内严格查重，medians/ 行不参与映射。
        for ln in lines:
            rel = ln.strip().replace("\\", "/").removeprefix("./")
            if "," in rel:
                raise TrialStopError(
                    E_ROSTER_SCHEMA, f"unexpected CSV row in RECORDS: {ln!r}")
            if not rel.startswith("raw/"):
                continue
            rid = rel.rsplit("/", 1)[-1]
            if not rid:
                raise TrialStopError(E_RECORDS_MAP, f"bad RECORDS line {ln!r}")
            if rid in mapping:
                raise TrialStopError(
                    E_RECORDS_MAP,
                    f"record id mapped to multiple files: {rid!r}")
            mapping[rid] = rel
        if not mapping:
            raise TrialStopError(E_RECORDS_MAP, "no raw/ records in RECORDS file")
    return mapping


class Sha256SumsMap(dict):
    """发布者 SHA256SUMS 映射，延迟到核对名单实际引用路径时再对被引用项查重。"""

    def __init__(self):
        super().__init__()
        self.duplicates: set[str] = set()


def load_sha256sums(path, *, mode="synthetic", grant=None):
    """发布者 SHA256SUMS：'sha256  relpath' 每行一条；记录重复键供引用核对阶段查重。"""
    if mode == "real":
        bound = gate_mod.check_path_bound(grant, path)
        text = bound.read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    out = Sha256SumsMap()
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        sha, _, name = line.partition(" ")
        name = name.strip().lstrip("*").removeprefix("./")
        if not sha or not name:
            continue
        if name in out:
            out.duplicates.add(name)
            continue
        out[name] = sha.strip().lower()
    return out


def verify_wavefile_listed(relpaths, sha256sums):
    """名单用到的波形路径必须全部在发布者哈希清单内且不得重复（未引用重复行忽略）。"""
    dups = getattr(sha256sums, "duplicates", ())
    for rel in relpaths:
        if rel in dups:
            raise TrialStopError(E_CHECKSUM,
                                 f"duplicate sha256sums entry {rel!r}")
        if rel not in sha256sums:
            raise TrialStopError(E_CHECKSUM, f"{rel!r} not in SHA256SUMS")


def check_wave_paths(sha256sums):
    """波形路径不得指向 medians/（§3.3；只认 raw/ 原始记录）。"""
    for rel in sha256sums:
        norm = rel.replace("\\", "/").lower()
        if "medians/" in norm or norm.startswith("medians"):
            raise TrialStopError(E_ROSTER_CONFLICT,
                                 f"medians path in checksums: {rel!r}")


def baseline_tpts(tspec) -> list:
    if "baseline" in tspec:
        return [float(tspec["baseline"]["tpt"])]
    return [float(t) for t in tspec["baseline_tpts"]]


def _check_period_single_visit(trial, df, subj_c, per_c):
    """同一受试者、同一目标治疗的全部规定点必须来自同一实际访视，跨访视拼接或访视缺失即停。"""
    if df.empty:
        return
    if "VISIT" not in df.columns:
        raise TrialStopError(
            E_ROSTER_CONFLICT,
            f"{trial}: missing VISIT column; cannot confirm single visit "
            f"per period")
    for (subj, per), g in df.groupby([subj_c, per_c], sort=True):
        raw_vis = [_normalize_visit_token(v) for v in g["VISIT"]]
        vis_vals = sorted({v for v in raw_vis if v})
        if not vis_vals:
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"{trial}: missing VISIT across entire period for {subj}/{per}")
        if len(vis_vals) > 1:
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"{trial}: conflicting VISIT values {vis_vals} across points "
                f"for {subj}/{per}")
        if any(not v for v in raw_vis):
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"{trial}: missing VISIT on some points for {subj}/{per} "
                f"(present: {vis_vals})")


def _check_long_conflicts(trial, df, subj_c, per_c, tpt_c, rec_c):
    """在拆窗口前于全部候选上查重：重复行、同人同期复用、跨期/跨人/跨访视冲突即停止。"""
    if df.empty:
        return
    _check_period_single_visit(trial, df, subj_c, per_c)
    if df.duplicated(subset=[subj_c, per_c, tpt_c, rec_c]).any():
        raise TrialStopError(E_ROSTER_CONFLICT,
                             f"{trial}: duplicated candidate rows")
    non_empty = df[df[rec_c].astype(str).str.strip() != ""]
    # 同一人同一治疗期内（基线、晨间窗口与主窗口任意两点）复用同一条 ECG 即停止
    if non_empty.duplicated(subset=[subj_c, per_c, rec_c]).any():
        bad = sorted(non_empty[non_empty.duplicated(
            subset=[subj_c, per_c, rec_c], keep=False)][rec_c].unique())
        raise TrialStopError(
            E_ROSTER_CONFLICT,
            f"{trial}: record ids reused within same subject-period {bad[:10]}")
    per_of_rec = non_empty.groupby(rec_c)[per_c].nunique()
    cross = per_of_rec[per_of_rec > 1]
    if not cross.empty:
        raise TrialStopError(E_ROSTER_CONFLICT,
                             f"{trial}: record ids in multiple periods "
                             f"{sorted(cross.index)[:10]}")
    subj_of_rec = non_empty.groupby(rec_c)[subj_c].nunique()
    cross_s = subj_of_rec[subj_of_rec > 1]
    if not cross_s.empty:
        raise TrialStopError(E_ROSTER_CONFLICT,
                             f"{trial}: record ids in multiple subjects "
                             f"{sorted(cross_s.index)[:10]}")


def _build_long_triplets(trial, df, subj_c, per_c, tpt_c, rec_c, tspec):
    """从结构列行构造三联组长表（ECGDMMLD 这类一行一记录的表）。

    重复行、同人同期复用同一条 ECG、跨期/跨人冲突、空编号、三联内重复编号即停止。
    """
    active, comp = tspec["periods"]["active"], tspec["periods"]["comparator"]
    base_set = set(baseline_tpts(tspec))
    _check_long_conflicts(trial, df, subj_c, per_c, tpt_c, rec_c)
    has_visit = "VISIT" in df.columns
    rows = []
    for (subj, per, tpt), g in df.groupby([subj_c, per_c, tpt_c], sort=True):
        ids = [x.strip() for x in g[rec_c].astype(str)]
        if any(not i or i.lower() == "nan" for i in ids):
            raise TrialStopError(E_ROSTER_CONFLICT,
                                 f"{trial}: empty record id at "
                                 f"{subj}/{per}/{tpt}")
        if len(ids) != len(set(ids)):
            raise TrialStopError(E_ROSTER_CONFLICT,
                                 f"{trial}: duplicate record id in triplet "
                                 f"{subj}/{per}/{tpt}")
        if not has_visit:
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"{trial}: missing VISIT column at {subj}/{per}/{tpt}")
        raw_g_vis = [_normalize_visit_token(v) for v in g["VISIT"]]
        vis_vals = sorted({v for v in raw_g_vis if v})
        if not vis_vals or any(not v for v in raw_g_vis):
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"{trial}: missing VISIT at {subj}/{per}/{tpt}")
        if len(vis_vals) > 1:
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"{trial}: conflicting VISIT values {vis_vals} at "
                f"{subj}/{per}/{tpt}")
        vis_label = vis_vals[0]
        role = "active" if per == active else "comparator"
        kind = "baseline" if float(tpt) in base_set else "window"
        rows.append({"trial": trial, "subject": str(subj),
                     "period_role": role, "period_label": str(per),
                     "visit": vis_label,
                     "point_kind": kind, "tpt": float(tpt),
                     "record_ids": ids, "n_records": len(ids)})
    if not rows:
        return pd.DataFrame(columns=["trial", "subject", "period_role",
                                     "period_label", "visit", "point_kind",
                                     "tpt", "record_ids", "n_records"])
    return pd.DataFrame(rows)


def _build_dmmld_window(df, tspec, window_tpts, records_map=None):
    subj_c, per_c = tspec["subject_col"], tspec["period_col"]
    tpt_c, rec_c = tspec["tpt_col"], tspec["record_col"]
    flag_c = tspec["baseline"]["flag_col"]
    flag_v = tspec["baseline"]["flag_value"]
    base_t = float(tspec["baseline"]["tpt"])
    active, comp = tspec["periods"]["active"], tspec["periods"]["comparator"]
    win = {float(t) for t in window_tpts}
    _require_columns(df, [rec_c, subj_c, per_c, tpt_c, flag_c],
                     "ecgdmmld clinical")
    sel_all = df[df[per_c].isin([active, comp])].copy()
    sel_all[tpt_c] = sel_all[tpt_c].apply(lambda v: _as_float(v, tpt_c))
    sel_all[rec_c] = sel_all[rec_c].fillna("").astype(str).str.strip()
    sel_all[subj_c] = sel_all[subj_c].astype(str).str.strip()
    # 先在全部候选（基线 + 主窗口 + 晨间窗口）上查重，再按窗口拆表
    all_win = ({float(t) for t in tspec.get("window_tpts", [])}
               | {float(t) for t in tspec.get("morning_window_tpts", [])}
               | win)
    all_in_scope = ((sel_all[tpt_c].isin(sorted(all_win)))
                    | ((sel_all[tpt_c] == base_t) & (sel_all[flag_c] == flag_v)))
    _check_long_conflicts("ecgdmmld", sel_all[all_in_scope],
                          subj_c, per_c, tpt_c, rec_c)
    in_scope = ((sel_all[tpt_c].isin(sorted(win)))
                | ((sel_all[tpt_c] == base_t) & (sel_all[flag_c] == flag_v)))
    sel = sel_all[in_scope]
    roster = _build_long_triplets("ecgdmmld", sel, subj_c, per_c, tpt_c,
                                  rec_c, tspec)
    if records_map is not None and not roster.empty:
        roster["relpaths"] = roster["record_ids"].apply(
            lambda ids: [_map_record(records_map, i, "ecgdmmld") for i in ids])
        _check_records_owner(roster, tspec)
    return roster


def build_roster_ecgdmmld(df, tspec, records_map=None):
    """ECGDMMLD 主窗口名单（§3.2、§3.5）：只取规格指定的两期与主窗口时间点。"""
    return _build_dmmld_window(df, tspec, tspec["window_tpts"], records_map)


def build_roster_ecgdmmld_morning(df, tspec, records_map=None):
    """ECGDMMLD 晨间 1.5–3 小时对照名单（§3.2 末条 / Q2 读法 A，无主裁决权）。"""
    return _build_dmmld_window(df, tspec, tspec["morning_window_tpts"],
                               records_map)


def _map_record(records_map, rec_id, trial):
    if rec_id not in records_map:
        raise TrialStopError(E_RECORDS_MAP,
                             f"{trial}: record {rec_id!r} not in RECORDS")
    rel = records_map[rec_id]
    norm = rel.replace("\\", "/").lower()
    if "medians/" in norm or norm.startswith("medians"):
        raise TrialStopError(
            E_ROSTER_CONFLICT,
            f"{trial}: record {rec_id!r} maps to medians path {rel!r}")
    return rel


def _check_records_owner(roster, tspec):
    """按受试者和记录编号核对完整发布路径，允许本试验的合成占位目录。"""
    tmpl = tspec["records_path_template"]
    placeholders = {"ecgdmmld": "dmm", "ecgcipa": "cipa"}
    for _, row in roster.iterrows():
        subj = str(row["subject"]).strip()
        rels = row.get("relpaths") or []
        ids = row["record_ids"]
        for rid, rel in zip(ids, rels):
            actual = str(rel).replace("\\", "/").removeprefix("./")
            expected = tmpl.format(subject=subj, record=rid)
            placeholder = tmpl.format(subject=placeholders[row["trial"]], record=rid)
            if actual not in (expected, placeholder):
                raise TrialStopError(
                    E_ROSTER_CONFLICT,
                    f"{row['trial']}: record {rid!r} of subject {subj!r} "
                    f"maps to {rel!r}, expected {expected!r}")


def _cipa_label_map(tspec: dict) -> dict[str, str]:
    """读取规格中 ECGCIPA 的版本化发布者标签对照表（缺失时返回空映射）。"""
    plm = tspec.get("publisher_label_map")
    if not plm:
        return {}
    if not isinstance(plm, dict):
        raise TrialStopError(
            E_ROSTER_SCHEMA, "ecgcipa: publisher_label_map must be a dict")
    raw_map = plm.get("map", {})
    if not isinstance(raw_map, dict):
        raise TrialStopError(
            E_ROSTER_SCHEMA, "ecgcipa: publisher_label_map.map must be a dict")
    return {str(k).strip(): str(v).strip() for k, v in raw_map.items()}


def _canonicalize_cipa_label(raw, label_map: dict[str, str]) -> str:
    """先去首尾空白，再按区分大小写精确等值经版本化映射表换成规格期名。"""
    s = "" if pd.isna(raw) else str(raw).strip()
    if not s:
        return ""
    return label_map.get(s, s)


def _parse_cipa_period(v, col_name: str = "APERIOD") -> int:
    """将 ECGCIPA 期号解析为精确整数；非有限数或非整数（如 2.5）立即以 E_ROSTER_SCHEMA 停止。"""
    f = _as_float(v, col_name)
    if not math.isfinite(f) or f != math.trunc(f):
        raise TrialStopError(
            E_ROSTER_SCHEMA,
            f"ecgcipa: non-integer {col_name} value {v!r}")
    return int(f)


_CIPA_ATPT_HRS_RE = re.compile(r"^(-?\d+(?:\.\d+)?)\s+hrs\Z")


def _parse_cipa_atpt_hours(raw, col_name: str = "ATPT") -> float:
    """将 ECGCIPA ATPT 文本严格解析为名义小时数（先去首尾空白，整串匹配 '^-?\\d+(\\.\\d+)?\\s+hrs$'）。"""
    if pd.isna(raw):
        raise TrialStopError(
            E_ROSTER_SCHEMA,
            f"ecgcipa: missing {col_name} value {raw!r}")
    s = str(raw).strip()
    m = _CIPA_ATPT_HRS_RE.match(s)
    if not m:
        raise TrialStopError(
            E_ROSTER_SCHEMA,
            f"ecgcipa: unparseable {col_name} label {raw!r}")
    val = float(m.group(1))
    if not math.isfinite(val):
        raise TrialStopError(
            E_ROSTER_SCHEMA,
            f"ecgcipa: non-finite {col_name} hours {raw!r}")
    return 0.0 if val == 0.0 else val


def _check_cipa_atptn_hours_bijection(
    tptn_vals, hour_vals, tptn_c: str = "ATPTN", tpt_c: str = "ATPT"
) -> None:
    """在同一选择范围内核对 ATPTN 与解析出的名义小时数严格一一对应，并拒绝非有限 ATPTN。"""
    atptn_to_hrs: dict[float, float] = {}
    hrs_to_atptn: dict[float, float] = {}
    for tptn_v, hrs_v in zip(tptn_vals, hour_vals):
        if not math.isfinite(tptn_v):
            raise TrialStopError(
                E_ROSTER_SCHEMA,
                f"ecgcipa: non-finite {tptn_c} value {tptn_v!r}")
        tptn_k = 0.0 if tptn_v == 0.0 else float(tptn_v)
        hrs_k = 0.0 if hrs_v == 0.0 else float(hrs_v)
        if tptn_k in atptn_to_hrs and atptn_to_hrs[tptn_k] != hrs_k:
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"ecgcipa: {tptn_c}={tptn_k:g} maps to multiple nominal hours "
                f"{sorted({atptn_to_hrs[tptn_k], hrs_k})}")
        if hrs_k in hrs_to_atptn and hrs_to_atptn[hrs_k] != tptn_k:
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"ecgcipa: {tpt_c} nominal hour {hrs_k:g} maps to multiple "
                f"{tptn_c} values {sorted({hrs_to_atptn[hrs_k], tptn_k})}")
        atptn_to_hrs[tptn_k] = hrs_k
        hrs_to_atptn[hrs_k] = tptn_k


def _check_cipa_trial_no_mixed_alias(
    raw_labels: set[str], label_map: dict[str, str]
) -> None:
    """启用 publisher_label_map 时，同一 ECGCIPA Part 2 试验内不得并存映射源标签与目标规格期名。"""
    if not label_map:
        return
    for src, dst in label_map.items():
        if src != dst and src in raw_labels and dst in raw_labels:
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"ecgcipa: trial mixes mapped publisher label {src!r} "
                f"and canonical label {dst!r}")


def _cipa_adeg_excluded_mask(df, tspec: dict) -> pd.Series:
    """ECGCIPA ADEG 名单前置排除规则（先于数值转换与逐条期号/治疗核对）：

    与 build_roster_ecgcipa、_validate_cipa_plan_and_adeg_labels 及
    extract_randomized_meta 共用，避免排除条件分叉。满足任一条件即排除：
    1. DTYPE 非空（如 AVERAGE 派生行）；
    2. ATPT 属于规格 exclude_atpt_values（如 Baseline）；
    3. EGREFID 为空（无波形记录）。
    """
    dtype_c = tspec.get("dtype_col", "DTYPE")
    tpt_c = tspec.get("tpt_col", "ATPT")
    rec_c = tspec.get("record_col", "EGREFID")
    excluded_atpt = list(tspec.get("exclude_atpt_values", []))

    mask = pd.Series(False, index=df.index, dtype=bool)
    if dtype_c in df.columns:
        mask |= df[dtype_c].fillna("").astype(str).str.strip() != ""
    if tpt_c in df.columns and excluded_atpt:
        mask |= df[tpt_c].fillna("").astype(str).str.strip().isin(excluded_atpt)
    if rec_c in df.columns:
        mask |= df[rec_c].fillna("").astype(str).str.strip() == ""
    return mask


def _validate_cipa_plan_and_adeg_labels(
    df,
    tspec: dict,
    *,
    label_map: dict[str, str],
    canon_plan: dict[str, dict[str, str]],
    raw_plan: dict[str, dict[str, str]],
) -> None:
    """对 ECGCIPA Part 2 全试验（ADSL + ADEG 所有天/所有受试者）执行统一标签与期号校验：

    1. 全部 Part 2 受试者的 ADSL 计划（TRT01P/TRT02P）经规范化后必须属于规格 periods；
    2. 启用 publisher_label_map 时，Part 2 全试验（ADSL 与 ADEG 所有天、所有受试者）不得同时出现
       映射源标签（如 Diltiazem+Dofetilide）与目标规格期名（如 Diltiazem）；
    3. ADEG 中经与名单构建相同的排除规则（_cipa_adeg_excluded_mask：DTYPE 非空、
       ATPT 属 exclude_atpt_values、EGREFID 为空）排除的行不做期号解析与逐条治疗核对，
       但其非空 TRTA 仍计入第 2 条的全试验混用检查；
    4. ADEG 中未被排除的 Part 2 行，其 APERIOD 不得为空且必须是精确整数，
       禁止截断（如 2.5 立即以 E_ROSTER_SCHEMA 停止）；
    5. ADEG 中未被排除且属于目标期（APERIOD in (1, 2)）的全部 Part 2 记录（含非首日
       APERDAY!=1、非规定时间点、所有重复），其 TRTA 均须经同一规范化并与同人同期计划的
       规范名及原始去空白写法逐条核对一致；表外写法、大小写变体、跨表混用、与计划期序相反
       一律以 E_ROSTER_CONFLICT 停止。
    """
    valid_targets = {
        str(tspec["periods"]["active"]).strip(),
        str(tspec["periods"]["comparator"]).strip(),
    }
    subj_c = tspec["subject_col"]
    per_c = tspec["period_col"]
    prefix = str(tspec["part2_subject_prefix"])

    trial_raw_labels: set[str] = set()
    for subj, periods_map in sorted(canon_plan.items()):
        for plbl in ("1", "2"):
            raw_t = raw_plan[subj][plbl]
            canon_t = periods_map[plbl]
            if raw_t:
                trial_raw_labels.add(raw_t)
            if canon_t not in valid_targets:
                raise TrialStopError(
                    E_ROSTER_CONFLICT,
                    f"ecgcipa: unmapped ADSL treatment {raw_t!r} "
                    f"(mapped {canon_t!r}) for {subj} period {plbl}")

    if df is None or df.empty or subj_c not in df.columns:
        _check_cipa_trial_no_mixed_alias(trial_raw_labels, label_map)
        return

    subj_s = df[subj_c].fillna("").astype(str).str.strip()
    part2_df = df[subj_s.str.startswith(prefix)]
    if part2_df.empty:
        _check_cipa_trial_no_mixed_alias(trial_raw_labels, label_map)
        return

    has_trta = "TRTA" in part2_df.columns
    has_per = per_c in part2_df.columns

    if has_trta:
        for v in part2_df["TRTA"]:
            raw_trta = "" if pd.isna(v) else str(v).strip()
            if raw_trta:
                trial_raw_labels.add(raw_trta)
    _check_cipa_trial_no_mixed_alias(trial_raw_labels, label_map)

    if not has_per:
        return

    # 与名单构建共用完全相同的排除条件（先于期号解析与逐条 TRTA 核对）
    active_part2_df = part2_df[~_cipa_adeg_excluded_mask(part2_df, tspec)]
    for _, r in active_part2_df.iterrows():
        subj = str(r[subj_c]).strip()
        raw_ap = r[per_c]
        if pd.isna(raw_ap) or str(raw_ap).strip() == "":
            raise TrialStopError(
                E_ROSTER_SCHEMA,
                f"ecgcipa: missing {per_c} for {subj}")
        ap_int = _parse_cipa_period(raw_ap, per_c)
        if ap_int not in (1, 2):
            continue
        if not has_trta:
            continue
        plbl = str(ap_int)
        plan_trt = canon_plan.get(subj, {}).get(plbl)
        raw_plan_trt = raw_plan.get(subj, {}).get(plbl)
        if plan_trt is None or raw_plan_trt is None:
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"ecgcipa: no treatment plan for {subj} period {plbl}")
        raw_trta = "" if pd.isna(r["TRTA"]) else str(r["TRTA"]).strip()
        mapped_trta = _canonicalize_cipa_label(raw_trta, label_map)
        if mapped_trta not in valid_targets:
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"ecgcipa: unmapped TRTA {raw_trta!r} (mapped {mapped_trta!r}) "
                f"for {subj} period {plbl}")
        if mapped_trta != plan_trt:
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"ecgcipa: TRTA {raw_trta!r} (mapped {mapped_trta!r}) "
                f"conflicts with plan {raw_plan_trt!r} (mapped {plan_trt!r}) "
                f"for {subj} period {plbl}")
        if raw_trta != raw_plan_trt:
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"ecgcipa: mixed TRTA spelling {raw_trta!r} "
                f"vs ADSL plan {raw_plan_trt!r} for {subj} period {plbl}")


def _build_cipa_plan_maps(
    adsl,
    part2_prefix: str | None = None,
    label_map: dict[str, str] | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """按 USUBJID 核对 CiPA ADSL 治疗计划唯一性，返回 (规范期名映射, 原始去空白映射)。

    传入 part2_prefix 时先按预注册 §3.3 限定为 Part 2 受试者（含首日缺测者），
    Part 1 编号的计划冲突不得阻断合法 Part 2 名单。
    若同一受试者出现多行且原始写法不一致（含混用发布者原串与规格期名），按冲突停止。
    """
    _require_columns(adsl, ["USUBJID", "TRT01P", "TRT02P"], "ecgcipa adsl")
    prefix = None if part2_prefix is None else str(part2_prefix)
    lmap = dict(label_map or {})
    canon_plan: dict[str, dict[str, str]] = {}
    raw_plan: dict[str, dict[str, str]] = {}
    for _, r in adsl.iterrows():
        raw_id = r["USUBJID"]
        if pd.isna(raw_id):
            continue
        subj = str(raw_id).strip()
        if not subj:
            continue
        if prefix is not None and not subj.startswith(prefix):
            continue
        raw_t1 = "" if pd.isna(r["TRT01P"]) else str(r["TRT01P"]).strip()
        raw_t2 = "" if pd.isna(r["TRT02P"]) else str(r["TRT02P"]).strip()
        raw_entry = {"1": raw_t1, "2": raw_t2}
        canon_entry = {
            "1": _canonicalize_cipa_label(raw_t1, lmap),
            "2": _canonicalize_cipa_label(raw_t2, lmap),
        }
        if subj in raw_plan and (raw_plan[subj] != raw_entry
                                 or canon_plan[subj] != canon_entry):
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"ecgcipa: conflicting ADSL treatment plan for {subj!r}: "
                f"{raw_plan[subj]} vs {raw_entry}")
        raw_plan[subj] = raw_entry
        canon_plan[subj] = canon_entry
    return canon_plan, raw_plan


def _build_cipa_plan_map(
    adsl,
    part2_prefix: str | None = None,
    label_map: dict[str, str] | None = None,
) -> dict[str, dict[str, str]]:
    """按 USUBJID 核对 CiPA ADSL 治疗计划唯一性（返回经版本化标签表规范后的规格期名）。"""
    canon_plan, _ = _build_cipa_plan_maps(
        adsl, part2_prefix=part2_prefix, label_map=label_map)
    return canon_plan


def build_roster_ecgcipa(df, adsl, tspec, records_map=None):
    """ECGCIPA Part 2 名单（§3.3）：

    - 只取 Part 2 受试者（前缀按规格）、APERDAY=规格日；
    - DTYPE 必须为空（排除 AVERAGE 等派生行）；ATPT 排除 'Baseline'；
    - 每点 EGREPNUM 1、2、3 各一次；EGREFID 非空且唯一连接 RECORDS（拒绝 medians/）；
    - 原始行完全重复（同结构键+EGREFID+PARAMCD）即停止，不静默去重；
    - 同一波形多个 PARAMCD 不增加分母，但在合并前核对所有 PARAMCD 行的 TRTA 与
      adsl 计划方案一致（任一行冲突即停）；
    - 同一 EGREFID 跨期/跨人/跨点重复即停；
    - 只保留规格的基线点与窗口点（其他名义点不进名单）。
    """
    subj_c, per_c, rec_c = (tspec["subject_col"], tspec["period_col"],
                            tspec["record_col"])
    tpt_c, tptn_c = tspec["tpt_col"], tspec["tpt_num_col"]
    rep_c, dtype_c, day_c = (tspec["replicate_col"], tspec["dtype_col"],
                             tspec["day_col"])
    param_c = tspec["param_col"]
    need = [subj_c, "TRTA", param_c, per_c, tpt_c, tptn_c,
            day_c, rep_c, dtype_c, rec_c]
    _require_columns(df, need, "ecgcipa adeg")
    # 建名单前先限定 Part 2 受试者（含首日缺测者）核对 ADSL 计划唯一性与全试验标签/期号一致性
    label_map = _cipa_label_map(tspec)
    plan, raw_plan = _build_cipa_plan_maps(
        adsl, part2_prefix=tspec["part2_subject_prefix"], label_map=label_map)
    _validate_cipa_plan_and_adeg_labels(
        df, tspec, label_map=label_map, canon_plan=plan, raw_plan=raw_plan)
    base_set = set(baseline_tpts(tspec))
    win_set = {float(t) for t in tspec["window_tpts"]}
    keep_tpts = base_set | win_set
    df = df.copy()
    df[subj_c] = df[subj_c].astype(str).str.strip()
    df[rec_c] = df[rec_c].fillna("").astype(str).str.strip()
    df[dtype_c] = df[dtype_c].fillna("").astype(str).str.strip()
    df[tpt_c] = df[tpt_c].fillna("").astype(str).str.strip()
    df[param_c] = df[param_c].fillna("").astype(str).str.strip()
    sel = df[df[subj_c].str.startswith(tspec["part2_subject_prefix"])].copy()
    sel = sel[~_cipa_adeg_excluded_mask(sel, tspec)]   # DTYPE 非空 / exclude_atpt_values / 空 EGREFID 排除
    # 排除规则先于数值转换：被排除行的空值/非数值不触发 _as_float 报错；期号强制精确整数不截断。
    for c in (tptn_c, day_c):
        sel[c] = sel[c].apply(lambda v: _as_float(v, c))
    sel[per_c] = sel[per_c].apply(lambda v: _parse_cipa_period(v, per_c))
    sel = sel[sel[day_c] == float(tspec["day_value"])].copy()
    # 封存修订 C：ECGCIPA 发布者数据的 ATPTN 是序号，名义小时在 ATPT 文本中。
    # 对未被排除且在 Part 2 第 day_value 天内的行严格解析 ATPT 小时数，并核对 ATPTN↔小时数一一对应。
    tpt_hrs_c = "_cipa_tpt_hours"
    sel[tpt_hrs_c] = sel[tpt_c].apply(lambda v: _parse_cipa_atpt_hours(v, tpt_c))
    _check_cipa_atptn_hours_bijection(
        sel[tptn_c].tolist(), sel[tpt_hrs_c].tolist(), tptn_c, tpt_c)
    sel = sel[sel[tpt_hrs_c].isin(sorted(keep_tpts))]  # 只保留规定点（名义小时）
    # 派生行的 EGREPNUM 为空：只保留规格指定的原始重复序号
    sel = sel[sel[rep_c].apply(
        lambda v: _as_float(v, rep_c) if str(v).strip() != "" else -1.0
    ).isin([float(r) for r in tspec["replicates"]])]

    # 条目 9c：先检查原始行完全重复（同结构键 + EGREFID + PARAMCD），不得静默去重
    raw_key = [subj_c, per_c, tpt_hrs_c, rep_c, rec_c, param_c]
    if sel.duplicated(subset=raw_key).any():
        bad = sorted(sel[sel.duplicated(subset=raw_key, keep=False)][rec_c].unique())
        raise TrialStopError(
            E_ROSTER_CONFLICT,
            f"ecgcipa: duplicate raw rows for same PARAMCD {bad[:10]}")

    # 条目 9d：在合并多 PARAMCD 行之前收集所有行的原始去空白 TRTA，确保后一行冲突或同组混用写法不会被去掉
    raw_trta_by_group = (
        sel.groupby([subj_c, per_c, tpt_hrs_c])["TRTA"]
        .apply(lambda s: {"" if pd.isna(v) else str(v).strip() for v in s})
        .to_dict()
    )

    # 同一波形多个不同 PARAMCD 不增加分母：结构键 + EGREFID 合并
    key = [subj_c, per_c, tpt_hrs_c, rep_c, rec_c]
    sel = sel.drop_duplicates(subset=key)

    # 条目 9a：合并后每条 EGREFID 全局只能出现一次（跨期、跨人、跨点复用即停）
    if sel.duplicated(subset=[rec_c]).any():
        bad = sorted(sel[sel.duplicated(subset=[rec_c], keep=False)][rec_c].unique())
        raise TrialStopError(
            E_ROSTER_CONFLICT,
            f"ecgcipa: EGREFID reused across periods/points/subjects {bad[:10]}")

    grp = sel.groupby([subj_c, per_c, tpt_hrs_c], sort=True)
    rows = []
    for (subj, ap, tpt), g in grp:
        if len(g) != len(set(g[rec_c])):
            raise TrialStopError(E_ROSTER_CONFLICT,
                                 f"ecgcipa: duplicate EGREFID in group "
                                 f"{subj}/{ap}/{tpt}")
        if len(g) != len(set(g[rep_c])):
            raise TrialStopError(E_ROSTER_CONFLICT,
                                 f"ecgcipa: duplicate EGREPNUM in group "
                                 f"{subj}/{ap}/{tpt}")
        g = g.sort_values(rep_c)
        rows.append({"trial": "ecgcipa", "subject": str(subj),
                     "period_label": str(int(ap)),
                     "visit": f"P{int(ap)}",
                     "point_kind": "baseline" if tpt in base_set else "window",
                     "tpt": float(tpt),
                     "record_ids": g[rec_c].tolist(),
                     "n_records": len(g[rec_c]),
                     "replicates": sorted(set(g[rep_c].tolist()))})
    roster = pd.DataFrame(rows)
    if roster.empty:
        return roster
    # 期治疗方案映射（已由 _build_cipa_plan_map 核对唯一性；任一 PARAMCD 行内 TRTA 与之不符即冲突）
    name_of_role = dict(tspec["periods"])

    def _role(row):
        subj = row["subject"]
        plbl = row["period_label"]
        plan_trt = plan.get(subj, {}).get(plbl)
        raw_plan_trt = raw_plan.get(subj, {}).get(plbl)
        if plan_trt is None or raw_plan_trt is None:
            raise TrialStopError(E_ROSTER_CONFLICT,
                                 f"ecgcipa: no treatment plan for "
                                 f"{subj} period {plbl}")
        raw_trtas = raw_trta_by_group.get((subj, int(plbl), row["tpt"]), set())
        if len(raw_trtas) > 1:
            raise TrialStopError(
                E_ROSTER_CONFLICT,
                f"ecgcipa: mixed TRTA labels {sorted(raw_trtas)} in group "
                f"{subj}/{plbl}/{row['tpt']}")
        if raw_trtas:
            mapped_trtas = {
                _canonicalize_cipa_label(t, label_map) for t in raw_trtas
            }
            if mapped_trtas != {plan_trt}:
                raise TrialStopError(
                    E_ROSTER_CONFLICT,
                    f"ecgcipa: TRTA {sorted(raw_trtas)} (mapped {sorted(mapped_trtas)}) "
                    f"conflicts with plan {raw_plan_trt!r} (mapped {plan_trt!r}) for {subj}")
            if raw_trtas != {raw_plan_trt}:
                raise TrialStopError(
                    E_ROSTER_CONFLICT,
                    f"ecgcipa: mixed TRTA spelling {sorted(raw_trtas)} "
                    f"vs ADSL plan {raw_plan_trt!r} for {subj}")
        for role, name in name_of_role.items():
            if plan_trt == name:
                return role
        raise TrialStopError(E_ROSTER_CONFLICT,
                             f"ecgcipa: unmapped treatment {raw_plan_trt!r}")

    roster["period_role"] = roster.apply(_role, axis=1)
    if records_map is not None:
        roster["relpaths"] = roster["record_ids"].apply(
            lambda ids: [_map_record(records_map, i, "ecgcipa") for i in ids])
        _check_records_owner(roster, tspec)
    return roster


def extract_randomized_meta(df, trial, tspec, adsl=None):
    """提取全体随机化受试者及计划治疗序列/目标治疗期实际访视（§3.5、§3.6）。

    只提取属于目标治疗期的访视；仅有非目标治疗记录的访视（如非目标药 P3）不作为目标期访视。
    若某随机化受试者无任何目标期记录，仍以 visit='NONE' 保留该受试者以维持随机化分母。
    """
    rows = []
    target_trts = {str(tspec["periods"]["active"]).strip(),
                   str(tspec["periods"]["comparator"]).strip()}
    if trial == "ecgdmmld":
        subj_c = tspec["subject_col"]
        per_c = tspec["period_col"]
        subjs = sorted(df[subj_c].dropna().astype(str).str.strip().unique())
        for s in subjs:
            g = df[df[subj_c].astype(str).str.strip() == s]
            seq = "|".join(sorted({x for x in g["ARMCD"].dropna().astype(str).str.strip() if x})) \
                if "ARMCD" in g.columns else ""
            g_target = g[g[per_c].astype(str).str.strip().isin(target_trts)] \
                if per_c in g.columns else g
            if g_target.empty:
                visits = ["NONE"]
            else:
                visits = sorted({
                    v for v in (_normalize_visit_token(x) for x in g_target["VISIT"])
                    if v
                }) if "VISIT" in g_target.columns else []
                if not visits:
                    visits = ["UNKNOWN"]
            for vis in visits:
                rows.append({"trial": trial, "subject": s,
                             "planned_sequence": seq or "UNKNOWN",
                             "visit": vis})
    elif trial == "ecgcipa":
        if adsl is not None and not adsl.empty:
            label_map = _cipa_label_map(tspec)
            plan, raw_plan = _build_cipa_plan_maps(
                adsl, part2_prefix=tspec["part2_subject_prefix"],
                label_map=label_map)
            _validate_cipa_plan_and_adeg_labels(
                df, tspec, label_map=label_map, canon_plan=plan, raw_plan=raw_plan)
            part2 = sorted(plan)
            per_c = tspec.get("period_col", "APERIOD")
            for s in part2:
                t1 = plan[s]["1"]
                t2 = plan[s]["2"]
                seq = f"{t1}->{t2}"
                g = df[df["USUBJID"].astype(str).str.strip() == s]
                # 访视清单按“实际发生的目标治疗期访视”枚举，目标期判定
                # 不依赖是否首日，也不因该期仅剩名单排除行（空 EGREFID、
                # DTYPE 非空如 AVERAGE、ATPT 属 exclude_atpt_values）而
                # 丢失；首日与排除过滤只用于名单（build_roster_ecgcipa）
                # 判断该访视是否完整。未排除行已经过前文统一校验；排除行
                # 若带合法精确整数期号 (1/2) 且治疗与同人同期计划一致，
                # 仍可证明该期已发生；排除行上 APERIOD 为空/非法（如 NA、
                # 非整数）或 TRTA 为空/与计划不一致时，既不能证明该期发生，
                # 也不触发停止。只有非目标治疗记录的访视仍不计入。
                vis_set = set()
                if not g.empty and per_c in g.columns:
                    excl_mask = _cipa_adeg_excluded_mask(g, tspec)
                    has_trta = "TRTA" in g.columns
                    for (_, r), is_excl in zip(g.iterrows(), excl_mask.tolist()):
                        raw_ap = r[per_c]
                        if pd.isna(raw_ap) or str(raw_ap).strip() == "":
                            continue
                        if is_excl:
                            try:
                                ap_int = _parse_cipa_period(raw_ap, per_c)
                            except TrialStopError:
                                continue
                        else:
                            ap_int = _parse_cipa_period(raw_ap, per_c)
                        if ap_int not in (1, 2):
                            continue
                        if has_trta:
                            raw_trta = (
                                "" if pd.isna(r["TRTA"]) else str(r["TRTA"]).strip()
                            )
                            canon_trta = _canonicalize_cipa_label(raw_trta, label_map)
                            if is_excl:
                                plbl = str(ap_int)
                                if (not raw_trta
                                        or canon_trta != plan[s][plbl]
                                        or raw_trta != raw_plan[s][plbl]):
                                    continue
                            elif canon_trta not in target_trts:
                                continue
                        vis_set.add(f"P{ap_int}")
                visits = sorted(vis_set)
                if not visits:
                    visits = ["NONE"]
                for vis in visits:
                    rows.append({"trial": trial, "subject": s,
                                 "planned_sequence": seq, "visit": vis})
    return pd.DataFrame(rows, columns=["trial", "subject",
                                       "planned_sequence", "visit"])


def build_roster(trial, df, tspec, adsl=None, records_map=None):
    if trial == "ecgdmmld":
        return build_roster_ecgdmmld(df, tspec, records_map)
    if trial == "ecgcipa":
        if adsl is None:
            raise TrialStopError(E_ROSTER_SCHEMA, "ecgcipa needs adsl")
        return build_roster_ecgcipa(df, adsl, tspec, records_map)
    raise TrialStopError(E_ROSTER_SCHEMA, f"unknown trial {trial!r}")


def completeness_table(roster, tspec):
    """受试者级完整性（§3.2、§3.5 替换文字）：

    一个规定时间点须有三条不同记录；任一期缺任一规定点，该受试者
    不计入完整配对。QC 结果由 apply_qc_to_roster 另行叠加；本表只
    按名单数 3 条。返回每人首个失败原因。
    """
    req = {"baseline": set(baseline_tpts(tspec)),
           "window": {float(t) for t in tspec["window_tpts"]}}
    out = []
    cols = ["subject", "complete", "first_fail_reason"]
    if roster.empty:
        return pd.DataFrame(columns=cols)
    for subj, g in roster.groupby("subject"):
        reason = ""
        for role in ("active", "comparator"):
            gr = g[g["period_role"] == role]
            for kind in ("baseline", "window"):
                for t in sorted(req[kind]):
                    cell = gr[(gr["point_kind"] == kind) & (gr["tpt"] == t)]
                    if cell.empty:
                        reason = (f"{role} period missing {kind} point {t}")
                        break
                    if int(cell.iloc[0]["n_records"]) != 3:
                        reason = (f"{role} {kind} point {t} has "
                                  f"{int(cell.iloc[0]['n_records'])} records, "
                                  "need 3")
                        break
                if reason:
                    break
            if reason:
                break
        out.append({"subject": str(subj), "complete": reason == "",
                    "first_fail_reason": reason})
    return pd.DataFrame(out)
