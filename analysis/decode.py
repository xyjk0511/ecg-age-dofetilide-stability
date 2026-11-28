"""WFDB 头文件/数据解码器（PREREG2.md §3.4）。

自己用 numpy 按 WFDB 头文件规范实现，不依赖 wfdb 包。支持：
- fmt 16：16 位小端 int16，常见单位 mV；
- fmt 32：32 位小端 int32，常见单位 µV。
按头文件核对位宽、增益、零点、单位、导联标签、时长、采样率；
物理值 = (digital − adc_zero) / adc_gain × 单位换算，统一转换为 mV。

头文件语法（WFDB 子集）：
  第一行：record_name n_sig fs sig_len
  后续每导联一行：file_name fmt adc_gain[x units] adc_zero checksum

以下情况立即停止（DecodeError），不按 QC 损耗处理：
  未支持的编码（fmt 不在 {16,32} 或混合格式）、头文件与数据长度不符、
  导联缺失或重复、单位不能换算为 mV、采样率/时长与规格不符、
  数据文件缺失或与清单不符。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import gate as gate_mod
from .gate import GateRejection


class DecodeError(Exception):
    """解码失败：立即停止，不按 QC 损耗处理（§3.4）。"""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


E_DECODE_FMT = "E_DECODE_FMT"          # 未支持编码或混合格式
E_DECODE_HEADER = "E_DECODE_HEADER"    # 头文件结构/字段错误
E_DECODE_LENGTH = "E_DECODE_LENGTH"    # 数据长度与头文件不符
E_DECODE_LEAD = "E_DECODE_LEAD"        # 导联缺失或重复
E_DECODE_UNIT = "E_DECODE_UNIT"        # 单位不能换算为 mV
E_DECODE_SAMPLE = "E_DECODE_SAMPLE"    # 采样率或时长与规格不符
E_DECODE_FILE = "E_DECODE_FILE"        # 数据文件缺失
E_DECODE_NONFINITE = "E_DECODE_NONFINITE"  # 非有限样点（技术门槛）


_SUPPORTED_FMTS = {"16": "<i2", "32": "<i4"}
_FMT_BITS = {"16": 16, "32": 32}
_UNITS_TO_MV = {"mV": 1.0, "uV": 0.001, "µV": 0.001, "V": 1000.0}
_LEAD_RENAME = {"I": "DI", "II": "DII", "III": "DIII"}
_REQUIRED_LEADS = ["DI", "DII", "DIII", "AVR", "AVL", "AVF",
                   "V1", "V2", "V3", "V4", "V5", "V6"]

_GAIN_RE = re.compile(r"^(-?\d+(?:\.\d+)?)\s*(?:\(([^)]*)\))?"
                      r"\s*(?:/(\S+))?\s*$")


def parse_header(text: str, *, expected_fs=None, expected_len=None):
    """解析 WFDB .hea 文本。返回 dict；结构错误抛 DecodeError。"""
    lines = [ln.strip() for ln in text.splitlines()
             if ln.strip() and not ln.startswith("#")]
    if not lines:
        raise DecodeError(E_DECODE_HEADER, "empty header")
    first = lines[0].split()
    if len(first) < 4:
        raise DecodeError(E_DECODE_HEADER, f"bad record line {lines[0]!r}")
    try:
        n_sig = int(first[1])
        fs = float(first[2])
        sig_len = int(first[3])
    except ValueError:
        raise DecodeError(E_DECODE_HEADER, f"bad record line {lines[0]!r}")
    if n_sig <= 0:
        raise DecodeError(E_DECODE_HEADER, f"n_sig {n_sig} <= 0")
    sig_lines = lines[1:1 + n_sig]
    if len(sig_lines) != n_sig:
        raise DecodeError(E_DECODE_HEADER,
                          f"expected {n_sig} signal lines, got {len(sig_lines)}")
    sigs = []
    for ln in sig_lines:
        parts = ln.split()
        # WFDB 规范信号行：
        # file_name fmt adc_gain[(baseline)][/units] adc_resolution adc_zero
        # initial_value checksum block_size description
        if len(parts) < 9:
            # 先判格式/单位等显式错误（兼容短负对照行）
            if len(parts) >= 2 and parts[1] not in _SUPPORTED_FMTS:
                raise DecodeError(E_DECODE_FMT, f"unsupported fmt {parts[1]!r}")
            if len(parts) >= 3:
                m_chk = _GAIN_RE.match(parts[2])
                if m_chk and m_chk.group(3) and m_chk.group(3) not in _UNITS_TO_MV:
                    raise DecodeError(E_DECODE_UNIT, f"unsupported unit {m_chk.group(3)!r}")
            raise DecodeError(E_DECODE_HEADER, f"bad signal line {ln!r}")
        fname, fmt = parts[0], parts[1]
        if fmt not in _SUPPORTED_FMTS:
            raise DecodeError(E_DECODE_FMT, f"unsupported fmt {fmt!r}")
        m = _GAIN_RE.match(parts[2])
        if not m:
            raise DecodeError(E_DECODE_HEADER, f"bad adc_gain {parts[2]!r}")
        gain = float(m.group(1))
        paren_baseline = m.group(2)
        unit = m.group(3) if m.group(3) else "mV"
        if unit not in _UNITS_TO_MV:
            raise DecodeError(E_DECODE_UNIT, f"unsupported unit {unit!r}")
        try:
            adc_res = int(parts[3])
            adc_zero = int(parts[4])
        except ValueError:
            raise DecodeError(
                E_DECODE_HEADER,
                f"bad adc_resolution/adc_zero: {parts[3]!r}/{parts[4]!r}")
        if paren_baseline is not None and paren_baseline.strip() != "":
            try:
                baseline = int(paren_baseline.strip())
            except ValueError:
                raise DecodeError(
                    E_DECODE_HEADER, f"bad baseline {paren_baseline!r}")
        else:
            baseline = adc_zero
        label = parts[8]
        sigs.append({"file": fname, "fmt": fmt, "adc_gain": gain,
                     "adc_resolution": adc_res, "adc_zero": adc_zero,
                     "baseline": baseline, "unit": unit, "label": label})
    fmts = {s["fmt"] for s in sigs}
    if len(fmts) != 1:
        raise DecodeError(E_DECODE_FMT, f"mixed formats {sorted(fmts)}")
    files = {s["file"] for s in sigs}
    if len(files) != 1:
        raise DecodeError(E_DECODE_HEADER,
                          f"multi-file record not supported {sorted(files)}")
    if expected_fs is not None and fs != expected_fs:
        raise DecodeError(E_DECODE_SAMPLE,
                          f"fs {fs} != required {expected_fs}")
    if expected_len is not None and sig_len != expected_len:
        raise DecodeError(E_DECODE_SAMPLE,
                          f"sig_len {sig_len} != required {expected_len}")
    return {"record": first[0], "n_sig": n_sig, "fs": fs,
            "sig_len": sig_len, "data_file": next(iter(files)),
            "fmt": next(iter(fmts)), "sigs": sigs}


def normalize_label(label: str) -> str:
    """I/II/III -> DI/DII/DIII，其余大写（第一阶段方案主预处理第 2 条）。"""
    u = label.upper()
    return _LEAD_RENAME.get(u, u)


def decode_record(header_bytes: bytes, data_bytes: bytes, *,
                  expected_fs=None, expected_len=None,
                  require_all_leads=True):
    """解码一条记录为 (x_mV[n_leads, n], fs, names)。

    x_mV 为物理 mV 值（float64），names 已映射为 DI..V6 标签。
    """
    try:
        text = header_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise DecodeError(E_DECODE_HEADER,
                          "header not strict UTF-8/ASCII")
    h = parse_header(text, expected_fs=expected_fs,
                     expected_len=expected_len)
    dtype = np.dtype(_SUPPORTED_FMTS[h["fmt"]])
    raw = np.frombuffer(data_bytes, dtype=dtype)
    n_expect = h["sig_len"] * h["n_sig"]
    if raw.size != n_expect:
        raise DecodeError(E_DECODE_LENGTH,
                          f"dat has {raw.size} samples, header says {n_expect}")
    digital = raw.reshape(h["sig_len"], h["n_sig"])
    x = np.empty((h["n_sig"], h["sig_len"]), dtype=np.float64)
    names = []
    for j, s in enumerate(h["sigs"]):
        if s["adc_gain"] == 0:
            raise DecodeError(E_DECODE_HEADER, f"zero adc_gain lead {j}")
        factor = _UNITS_TO_MV[s["unit"]]
        x[j] = (digital[:, j].astype(np.float64) - s["baseline"]) \
            / s["adc_gain"] * factor
        names.append(normalize_label(s["label"]))
    if len(names) != len(set(names)):
        raise DecodeError(E_DECODE_LEAD,
                          f"duplicate lead labels {sorted(names)}")
    if require_all_leads:
        if set(names) != set(_REQUIRED_LEADS):
            raise DecodeError(E_DECODE_LEAD,
                              f"required 12 leads missing: "
                              f"have {sorted(names)}")
        x = x[[names.index(l) for l in _REQUIRED_LEADS]]
        names = list(_REQUIRED_LEADS)
    if not np.isfinite(x).all():
        raise DecodeError(E_DECODE_NONFINITE, "nonfinite sample")
    return x, h["fs"], names


def decode_record_path(base, *, expected_fs=None, expected_len=None):
    """按无后缀路径读取 .hea/.dat 并解码。文件缺失抛 DecodeError。"""
    base = Path(base)
    hea = base.with_suffix(".hea")
    dat = base.with_suffix(".dat")
    if not hea.is_file() or not dat.is_file():
        raise DecodeError(E_DECODE_FILE, f"missing {base}.hea/.dat")
    return decode_record(hea.read_bytes(), dat.read_bytes(),
                         expected_fs=expected_fs,
                         expected_len=expected_len)


def signal_qc(x_mV, min_ptp_mV, max_abs_mV):
    """逐记录信号 QC（第一阶段方案“QC 与缺失处理”照抄）：

    全部样点有限（解码时已保证）；每导联峰峰值至少 min_ptp mV；
    绝对幅度不超过 max_abs mV。返回 (ok, reason)。
    """
    if not np.isfinite(x_mV).all():
        return False, "nonfinite_sample"
    ptp = np.ptp(x_mV, axis=1)
    if not np.all(ptp >= min_ptp_mV):
        bad = int(np.argmin(ptp))
        return False, f"flat_lead_{bad}_ptp_{float(ptp[bad]):.6f}"
    mx = float(np.max(np.abs(x_mV)))
    if mx > max_abs_mV:
        return False, f"amplitude_{mx:.4f}_mV_exceeds_{max_abs_mV}"
    return True, ""
