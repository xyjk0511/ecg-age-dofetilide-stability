"""合成数据构造：临床表、RECORDS、SHA256SUMS、WFDB 波形、信任根凭据。

全部确定性的（给定种子/参数即固定），供测试手算预期值。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import gate as gate_mod


def make_wfdb_record(record_name, *, fmt="16", unit="mV", n_sig=12,
                     sig_len=10000, fs=1000.0, leads=None, signal=None,
                     gain=1000.0, zero=0, baseline=None):
    """生成 (header_bytes, data_bytes)，按 WFDB 规范字段顺序写出：
    file_name fmt gain[(baseline)]/unit adc_resolution adc_zero init checksum block lead。

    signal: (n_sig, sig_len) 物理 mV；None 时造确定性正弦叠加。
    fmt '16' -> int16, fmt '32' -> int32；unit 决定数字-物理换算。
    """
    if leads is None:
        leads = ["I", "II", "III", "AVR", "AVL", "AVF",
                 "V1", "V2", "V3", "V4", "V5", "V6"][:n_sig]
    if signal is None:
        t = np.arange(sig_len) / fs
        signal = np.stack([
            0.5 * np.sin(2 * np.pi * 1.2 * t + i * 0.3)
            + 0.05 * np.sin(2 * np.pi * 25 * t + i) for i in range(n_sig)])
    unit_factor = {"mV": 1.0, "uV": 0.001, "µV": 0.001, "V": 1000.0}[unit]
    eff_base = zero if baseline is None else baseline
    digital = np.round(signal.T / unit_factor * gain + eff_base).astype(
        "<i2" if fmt == "16" else "<i4")
    dat = digital.tobytes()
    dat_name = f"{record_name}.dat"
    bits = 16 if fmt == "16" else 32
    head = [f"{record_name} {n_sig} {int(fs) if fs == int(fs) else fs} "
            f"{sig_len}"]
    for i, s in enumerate(leads):
        gstr = f"{gain:g}" if baseline is None else f"{gain:g}({baseline})"
        head.append(f"{dat_name} {fmt} {gstr}/{unit} {bits} {zero} 0 0 0 {s}")
    return ("\n".join(head) + "\n").encode("utf-8"), dat


def dmmld_clinical_rows(subjects, *, rr=1000.0, qt=400.0,
                        qt_active_extra=60.0, jitter=True):
    """ECGDMMLD 合成临床行。每人两期，每点 3 条记录。

    QT：活性期窗口比基线长 qt_active_extra 毫秒（QT 闸门可解锁的
    默认合成设定）。返回 DataFrame（含间期列，供选择器毒值测试）。
    """
    rows = []
    rec = 0
    rng = np.random.default_rng(7)
    jitter_map = {s: float(rng.normal(0, 3.0)) for s in subjects} \
        if jitter else {s: 0.0 for s in subjects}
    for s in subjects:
        for per, per_qt_delta in (("Dofetilide", qt_active_extra),
                                  ("Placebo", 0.0)):
            for tpt, base in ((-0.5, "Y"),) + tuple(
                    (t, "N") for t in (6.5, 7.0, 7.5, 8.0)):
                for k in range(3):
                    rec += 1
                    rows.append({
                        "EGREFID": f"E{rec:05d}", "RANDID": str(s),
                        "SEX": "M", "AGE": 40, "ARMCD": "BE",
                        "VISIT": "P1", "TRTA": per,
                        "DOF": -999.0,   # 浓度列毒值：选择器不得读
                        "TPT": tpt, "BASELINE": base,
                        "RR": rr + jitter_map[s],
                        "QT": qt + (per_qt_delta if tpt > 0 else 0.0)
                              + jitter_map[s],
                        "PR": -999.0, "QRS": -999.0,  # 间期列毒值
                        "JTPEAK": -999.0, "TPEAKTEND": -999.0,
                        "TPEAKTPEAKP": -999.0, "ERD_30": -999.0,
                        "LRD_30": -999.0, "Twave_amplitude": -999.0,
                        "Twave_asymmetry": -999.0,
                        "Twave_flatness": -999.0,
                    })
    return pd.DataFrame(rows)


def cipa_adeg_rows(subjects, seq=("Dofetilide", "Diltiazem")):
    """ECGCIPA adeg 合成行：结构与发布者数据一致——ATPTN 为序号（含缺 4 断档），
    名义小时在 ATPT 文本中。每人两期各一期方案；含 Day 1 基线三点 + 窗口六点
    ×3 重复、Day 1 非目标点（0.5/8.5/14/24 hrs）、第 2 天（APERDAY=2）行、
    各点 DTYPE=AVERAGE 行与 ATPT=Baseline 的 AVERAGE 派生行（均应被排除），
    以及同一波形的多 PARAMCD 行（不应增加分母）。"""
    rows = []
    rec = 0
    day1_tpts = [
        (1, "-1 hrs"),
        (2, "-0.5 hrs"),
        (3, "0 hrs"),
        (5, "0.5 hrs"),     # 非目标点（ATPTN 缺 4 断档）
        (6, "2 hrs"),
        (7, "2.5 hrs"),
        (8, "3.5 hrs"),
        (9, "4.5 hrs"),
        (10, "5 hrs"),
        (11, "6 hrs"),
        (12, "8.5 hrs"),    # 非目标点
        (13, "14 hrs"),     # 非目标点
        (14, "24 hrs"),     # 非目标点
    ]
    day2_tpts = [
        (15, "27.5 hrs"),   # 第 2 天非目标点
        (18, "48 hrs"),     # 第 2 天非目标点
    ]
    for s in subjects:
        for ap, trt in ((1, seq[0]), (2, seq[1])):
            for tptn, tpt in day1_tpts:
                for rep in (1, 2, 3):
                    rec += 1
                    eg = f"C{rec:05d}"
                    for paramcd in ("QTCF", "QT", "RR"):
                        rows.append({
                            "USUBJID": s, "TRTA": trt,
                            "PARAMCD": paramcd, "APERIOD": ap,
                            "ATPT": tpt, "ATPTN": tptn, "APERDAY": 1,
                            "EGREPNUM": rep, "DTYPE": "",
                            "EGREFID": eg,
                            "AVAL": -999.0, "BASE": -999.0, "CHG": -999.0,
                        })
                    rows.append({  # 派生行：应被排除
                        "USUBJID": s, "TRTA": trt, "PARAMCD": "QTCF",
                        "APERIOD": ap, "ATPT": tpt, "ATPTN": tptn,
                        "APERDAY": 1, "EGREPNUM": "", "DTYPE": "AVERAGE",
                        "EGREFID": "", "AVAL": -999.0, "BASE": -999.0,
                        "CHG": -999.0,
                    })
            rows.append({  # ATPT=Baseline 的 AVERAGE 派生行：应被排除
                "USUBJID": s, "TRTA": trt, "PARAMCD": "QTCF",
                "APERIOD": ap, "ATPT": "Baseline", "ATPTN": 0,
                "APERDAY": 1, "EGREPNUM": "", "DTYPE": "AVERAGE",
                "EGREFID": "", "AVAL": -999.0, "BASE": -999.0,
                "CHG": -999.0,
            })
            for tptn, tpt in day2_tpts:
                for rep in (1, 2, 3):
                    rec += 1
                    eg = f"C{rec:05d}"
                    for paramcd in ("QTCF", "QT", "RR"):
                        rows.append({
                            "USUBJID": s, "TRTA": trt,
                            "PARAMCD": paramcd, "APERIOD": ap,
                            "ATPT": tpt, "ATPTN": tptn, "APERDAY": 2,
                            "EGREPNUM": rep, "DTYPE": "",
                            "EGREFID": eg,
                            "AVAL": -999.0, "BASE": -999.0, "CHG": -999.0,
                        })
    return pd.DataFrame(rows)


def cipa_adsl_rows(subjects, seq=("Dofetilide", "Diltiazem")):
    return pd.DataFrame([{"USUBJID": s, "TRT01P": seq[0],
                          "TRT02P": seq[1]} for s in subjects])


def records_and_sums(record_ids, prefix="raw", sig_len=200, fs=200.0,
                     full_ids=None):
    """RECORDS 表 + 对应 SHA256SUMS（合成波形真实摘要）。

    为节省生成时间默认用小波形；full_ids 里的记录生成规格的
    1000 Hz / 10000 点全尺寸波形（解码阶段测试用）。
    """
    rec_rows, waves = [], {}
    full = set(full_ids or [])
    for rid in record_ids:
        rel = f"{prefix}/{rid}"
        if rid in full:
            hea, dat = make_wfdb_record(rid)
        else:
            hea, dat = make_wfdb_record(rid, sig_len=sig_len, fs=fs)
        waves[f"{rel}.hea"] = hea
        waves[f"{rel}.dat"] = dat
        rec_rows.append({"record_id": rid, "relpath": rel})
    records_df = pd.DataFrame(rec_rows)
    sums = "\n".join(
        f"{hashlib.sha256(b).hexdigest()}  {name}"
        for name, b in sorted(waves.items())) + "\n"
    return records_df, waves, sums


def manifest_for_files(file_map, input_root=None):
    """file_map: {role: (filename, path)} -> manifest dict。"""
    inputs = []
    for role, (name, path) in file_map.items():
        p = Path(path)
        inputs.append({"role": role, "file": name,
                       "bytes": p.stat().st_size,
                       "sha256": gate_mod.sha256_file(p)})
    return {"inputs": inputs}
