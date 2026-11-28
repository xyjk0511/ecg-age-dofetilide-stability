"""agy 第 2 轮返工回归测试（TASK_AGY2：只修复审列出的问题）。

每条先在未修复代码上确认失败（TDD RED），再修；均用本文件内手工构造的
合成数据与测试专用信任根，不读真实数据、真实快照或模型权重。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import cli as cli_mod
from analysis import gate as G, reporting, roster as R, stats, summarize, synth
from analysis.spec import load_spec, trial_spec
from conftest import read_json, write_json, write_stub_preprocess

SPEC = load_spec()
T_DMM = trial_spec(SPEC, "ecgdmmld")
T_CIPA = trial_spec(SPEC, "ecgcipa")

CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(
    subprocess, "CREATE_NO_WINDOW") else 0
BOOT = ("import sys,runpy;sys.path.insert(0,r" + repr(str(ROOT)) +
        ");runpy.run_module('%s',run_name=" + repr("__main__") + ")")


def _env():
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT)
    return e


def _run_cli(args, cwd=None):
    cmd = [sys.executable, "-I", "-X", "utf8", "-c",
           BOOT % "analysis.cli"] + args
    return subprocess.run(cmd, cwd=cwd or ROOT, capture_output=True, text=True,
                          encoding="utf-8", creationflags=CREATE_NO_WIN,
                          env=_env())


# ---------- 12. 波形归属：完整相对路径两段核对 ----------

def test_agy2_item12_record_mismatch_rejected():
    """受试者 201 的 C00001 映射到 raw/201/C00002（记录错接）必须拒。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])
    ids = sorted(set(adeg["EGREFID"]) - {""})
    # 第一条记录错接到同受试者不同记录名
    mapping = {rid: f"raw/201/{rid}" for rid in ids}
    mapping[ids[0]] = "raw/201/C00002" if ids[0] != "C00002" else "raw/201/C00001X"
    # 保证错接：直接把首条指到不存在的另一编号
    mapping[ids[0]] = "raw/201/C99999"
    with pytest.raises(R.TrialStopError) as e:
        R.build_roster_ecgcipa(adeg, adsl, T_CIPA, records_map=mapping)
    assert e.value.code == R.E_ROSTER_CONFLICT


def test_agy2_item12_alnum_subject_dir_rejected():
    """受试者段 299A（数字开头的真实编号形态）与行受试者不符必须拒。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])
    ids = sorted(set(adeg["EGREFID"]) - {""})
    mapping = {rid: f"raw/299A/{rid}" for rid in ids}
    with pytest.raises(R.TrialStopError) as e:
        R.build_roster_ecgcipa(adeg, adsl, T_CIPA, records_map=mapping)
    assert e.value.code == R.E_ROSTER_CONFLICT


def test_agy2_item12_extra_dir_level_rejected():
    """多级目录 raw/201/extra/C00001 段数不为二必须拒。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])
    ids = sorted(set(adeg["EGREFID"]) - {""})
    mapping = {rid: f"raw/201/extra/{rid}" for rid in ids}
    with pytest.raises(R.TrialStopError) as e:
        R.build_roster_ecgcipa(adeg, adsl, T_CIPA, records_map=mapping)
    assert e.value.code == R.E_ROSTER_CONFLICT


def test_agy2_item12_subject_dir_mismatch_rejected():
    """raw/299/C00001（纯数字受试者段不符）必须拒。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])
    ids = sorted(set(adeg["EGREFID"]) - {""})
    mapping = {rid: f"raw/299/{rid}" for rid in ids}
    with pytest.raises(R.TrialStopError) as e:
        R.build_roster_ecgcipa(adeg, adsl, T_CIPA, records_map=mapping)
    assert e.value.code == R.E_ROSTER_CONFLICT


def test_agy2_item12_correct_owner_accepted():
    """raw/201/C00001 正确归属被接受；合成占位 raw/cipa 也仍被接受。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])
    ids = sorted(set(adeg["EGREFID"]) - {""})
    ok = R.build_roster_ecgcipa(
        adeg, adsl, T_CIPA,
        records_map={rid: f"raw/201/{rid}" for rid in ids})
    assert not ok.empty
    ok2 = R.build_roster_ecgcipa(
        adeg, adsl, T_CIPA,
        records_map={rid: f"raw/cipa/{rid}" for rid in ids})
    assert not ok2.empty


# ---------- 2. 空值：keep_default_na 只作用于编号列 ----------

def test_agy2_item2_excluded_average_row_empty_atptn_ok(tmp_path):
    """被排除的 DTYPE=AVERAGE 行 ATPTN 为空不得报错，名单与对照一致。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl = synth.cipa_adsl_rows(["201"])
    # 把派生 AVERAGE 行的 ATPTN 置空（该行应被排除，空值不得触发数值转换报错）
    mask = adeg["DTYPE"] == "AVERAGE"
    adeg["ATPTN"] = adeg["ATPTN"].astype(object)
    adeg.loc[mask, "ATPTN"] = ""
    csv_p = tmp_path / "adeg.csv"
    adeg.to_csv(csv_p, index=False)
    read = R.read_clinical_csv(None, csv_p, T_CIPA["structural_columns"],
                               mode="synthetic")
    roster = R.build_roster_ecgcipa(read, adsl, T_CIPA)
    # 对照：正常（ATPTN 非空）名单
    ref = R.build_roster_ecgcipa(synth.cipa_adeg_rows(["201"]), adsl, T_CIPA)
    assert len(roster) == len(ref)
    assert not roster.empty


def test_agy2_item2_id_cols_keep_default_na_preserves_empty(tmp_path):
    """编号列空字符串保留为空（不变成 NaN），其余列空值仍按缺失处理。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adeg["ATPTN"] = adeg["ATPTN"].astype(object)
    adeg.loc[adeg["DTYPE"] == "AVERAGE", "ATPTN"] = ""
    csv_p = tmp_path / "adeg.csv"
    adeg.to_csv(csv_p, index=False)
    read = R.read_clinical_csv(None, csv_p, T_CIPA["structural_columns"],
                               mode="synthetic")
    # EGREFID 是编号列：派生行的空字符串保留为 ""（不是 NaN）
    eg = read.loc[read["DTYPE"] == "AVERAGE", "EGREFID"]
    assert (eg == "").all()
    # ATPTN 非编号列：空串按缺失处理（NaN），不强制保留原文
    atptn = read.loc[read["DTYPE"] == "AVERAGE", "ATPTN"]
    assert atptn.isna().all() or (atptn == "").all()


# ---------- 8. 作者预处理：执行的就是被校验摘要的那份字节 ----------

_PP_TEMPLATE = (
    "def preprocess_ecg(x, fs, names, new_freq=400, new_len=4096,"
    " scale=2.0, use_all_leads=True, remove_baseline=False):\n"
    "    import numpy as np\n"
    "    y = np.asarray(x, dtype=float) * {tag}\n"
    "    return y[:, :new_len], fs, list(names)\n"
)


def test_agy2_item8_executes_verified_bytes_not_stale_pyc(tmp_path):
    """同秒等长改写 + 旧 .pyc 缓存不得执行到旧版本：摘要核对的是新版
    字节，执行的也必须是新版字节（B），而不是加载器缓存的旧版（A）。
    """
    import importlib.util, py_compile, struct
    digests = {"model_source_sha256": "a", "model_config_sha256": "b",
               "model_checkpoint_sha256": "c"}
    pp_dir = tmp_path / "pp"
    pp_f, rr_f, pp_s, rr_s = write_stub_preprocess(pp_dir, digests)
    pp_path = Path(pp_f)

    # 制造“旧版 .pyc 缓存”：对当前替身源码（scale=2.0 -> 首样本 2.0）
    # 显式生成 __pycache__/<mod>.pyc，读取其中记录的 source mtime。
    import numpy as np
    cache = Path(py_compile.compile(str(pp_path), doraise=True))
    src_mtime = struct.unpack("<I", cache.read_bytes()[8:12])[0]

    # 同秒等长改写为“新版本”（默认 scale=3.0 -> 首样本 3.0），把文件
    # mtime 对齐到 .pyc 记录的整数秒，使文件加载器认为缓存有效。等长：
    # 源码中 "scale=2.0" -> "scale=3.0"（同字节长度），函数体 * scale 不变。
    old_src = pp_path.read_text(encoding="utf-8")
    new = old_src.replace("scale=2.0", "scale=3.0", 1)
    assert len(new.encode("utf-8")) == len(old_src.encode("utf-8"))
    pp_path.write_text(new, encoding="utf-8")
    os.utime(pp_path, (src_mtime, src_mtime))
    repro = {
        "lima_validation_max_absolute_error": 0.01,
        "model_artifacts": dict(digests),
        "preprocess_sha256": G.sha256_file(pp_path),
    }
    write_json(rr_f, repro)

    fn, sha = G.load_and_verify_preprocess(
        str(pp_path), rr_f, G.sha256_file(pp_path), digests)
    got = float(fn(np.ones((12, 4096)), 400, [])[0][0][0])
    assert got == 3.0, (
        f"执行的应是新版字节(scale=3.0)，得到 {got}；若为 2.0 说明命中了旧 .pyc 缓存")


# ---------- 5b. 分试验推理：合并不覆盖 + 预处理摘要一致 ----------

def _build_two_trial_fixture(tmp_path):
    """3 名 DMM + 1 名 CiPA 的全尺寸合成输入（同 test_agy1 的 5b 夹具）。"""
    dmm_df = synth.dmmld_clinical_rows(["101", "102", "103"])
    cipa_adeg = synth.cipa_adeg_rows(["201"])
    cipa_adsl = synth.cipa_adsl_rows(["201"])
    inp = tmp_path / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    dmm_csv = inp / "ecgdmmld_clinical.csv"; dmm_df.to_csv(dmm_csv, index=False)
    adeg_csv = inp / "ecgcipa_adeg.csv"; cipa_adeg.to_csv(adeg_csv, index=False)
    adsl_csv = inp / "ecgcipa_adsl.csv"; cipa_adsl.to_csv(adsl_csv, index=False)
    dmm_ids = sorted(set(dmm_df["EGREFID"]) - {""})
    cipa_ids = sorted(set(cipa_adeg["EGREFID"]) - {""})
    t = np.arange(10000) / 1000.0
    sig = np.stack([0.5 * np.sin(2 * np.pi * 1.2 * t + i * 0.3)
                    for i in range(12)])
    def mk(rids, prefix):
        rec_rows, waves = [], {}
        for rid in rids:
            rel = f"{prefix}/{rid}"
            hea, dat = synth.make_wfdb_record(rid, signal=sig)
            waves[f"{rel}.hea"] = hea; waves[f"{rel}.dat"] = dat
            rec_rows.append({"record_id": rid, "relpath": rel})
        sums = "".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n"
                       for n, b in sorted(waves.items()))
        return pd.DataFrame(rec_rows), waves, sums
    dmm_rec, dmm_w, dmm_s = mk(dmm_ids, "raw/dmm")
    cipa_rec, cipa_w, cipa_s = mk(cipa_ids, "raw/cipa")
    dmm_rec_p = inp / "dmm_rec.csv"; dmm_rec.to_csv(dmm_rec_p, index=False)
    cipa_rec_p = inp / "cipa_rec.csv"; cipa_rec.to_csv(cipa_rec_p, index=False)
    dmm_s_p = inp / "dmm_sums.txt"; dmm_s_p.write_text(dmm_s, encoding="utf-8")
    cipa_s_p = inp / "cipa_sums.txt"; cipa_s_p.write_text(cipa_s, encoding="utf-8")
    wave_dir = tmp_path / "waves"
    for rel, b in {**dmm_w, **cipa_w}.items():
        p = wave_dir / rel; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    return {"dmm_csv": dmm_csv, "adeg_csv": adeg_csv, "adsl_csv": adsl_csv,
            "dmm_rec": dmm_rec_p, "cipa_rec": cipa_rec_p,
            "dmm_s": dmm_s_p, "cipa_s": cipa_s_p, "wave_dir": wave_dir}


def _two_trial_base_args(fx, work):
    return ["--synthetic", "--work", str(work),
            "--ecgdmmld-clinical", str(fx["dmm_csv"]),
            "--ecgdmmld-records", str(fx["dmm_rec"]),
            "--ecgdmmld-sha256sums", str(fx["dmm_s"]),
            "--ecgcipa-clinical", str(fx["adeg_csv"]),
            "--ecgcipa-adsl", str(fx["adsl_csv"]),
            "--ecgcipa-records", str(fx["cipa_rec"]),
            "--ecgcipa-sha256sums", str(fx["cipa_s"])]


def _run_through_inference(fx, work):
    """跑 roster -> qt_gate -> age_inference(dmm) -> age_inference(cipa)。"""
    base = _two_trial_base_args(fx, work)
    assert _run_cli(base + ["--stage", "roster"]).returncode == 0
    assert _run_cli(base + ["--stage", "qt_gate", "--with-qt"]).returncode == 0
    p1 = _run_cli(base + ["--stage", "age_inference", "--trials", "ecgdmmld",
                          "--wave-dir", str(fx["wave_dir"])])
    assert p1.returncode == 0, p1.stderr
    p2 = _run_cli(base + ["--stage", "age_inference", "--trials", "ecgcipa",
                          "--wave-dir", str(fx["wave_dir"])])
    assert p2.returncode == 0, p2.stderr
    return base


def test_agy2_item5b_merged_record_values_contains_all_trials(tmp_path):
    """条目 5b 反例1：先 dmm 再 cipa 后，兼容总表 record_values.json 与汇总
    回执必须包含全部已推理试验（合并，不覆盖）。dmm=90 键 + cipa=54 键。"""
    fx = _build_two_trial_fixture(tmp_path)
    work = tmp_path / "work"
    _run_through_inference(fx, work)
    rv = json.loads((work / "stages" / "record_values.json").read_text(
        encoding="utf-8"))
    dmm_keys = {k for k in rv if k.startswith("ecgdmmld::")}
    cipa_keys = {k for k in rv if k.startswith("ecgcipa::")}
    assert len(dmm_keys) == 90, f"dmm keys {len(dmm_keys)}"
    assert len(cipa_keys) == 54, f"cipa keys {len(cipa_keys)}"
    assert len(rv) == 144
    # 汇总回执列出全部已推理试验与合并计数
    rec = json.loads((work / "stages" / "age_inference_receipt.json").read_text(
        encoding="utf-8"))
    assert sorted(rec["trials_executed"]) == ["ecgcipa", "ecgdmmld"]
    assert rec["records_predicted"] == 144


def test_agy2_item5b_mismatched_preprocess_stops_analyze(tmp_path):
    """条目 5b 反例2：两次推理的预处理摘要不同，analyze 合并前必须停。
    （重新批准不同预处理后只重跑 CiPA，不得与旧预处理生成的 DMM 结果合并。）"""
    fx = _build_two_trial_fixture(tmp_path)
    work = tmp_path / "work"
    base = _run_through_inference(fx, work)
    # 篡改 cipa 回执的预处理摘要，模拟“两次推理用了不同已批准预处理”。
    cipa_rec_p = work / "stages" / "age_inference_receipt_ecgcipa.json"
    rec = json.loads(cipa_rec_p.read_text(encoding="utf-8"))
    rec["preprocess_sha256"] = "ff" * 32  # 与 dmm 回执（None/另一值）不一致
    cipa_rec_p.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    p_ana = _run_cli(base + ["--stage", "analyze", "--trials", "all"])
    assert p_ana.returncode != 0
    assert "E_PREPROCESS" in p_ana.stderr


# ---------- 4a/6/13/14. 经生产写表函数取得实际 CSV 的断言 ----------

def _full_analyze_fixture(tmp_path, *, dmm_subjects, cipa_subjects):
    """构造两试验全尺寸合成输入，跑通 roster->qt_gate->age_inference(all)。
    返回 (base_args, work, wave_dir)。所有波形默认同一信号 -> 预测值相同。"""
    dmm_df = synth.dmmld_clinical_rows(dmm_subjects)
    cipa_adeg = synth.cipa_adeg_rows(cipa_subjects)
    cipa_adsl = synth.cipa_adsl_rows(cipa_subjects)
    inp = tmp_path / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    dmm_csv = inp / "ecgdmmld_clinical.csv"; dmm_df.to_csv(dmm_csv, index=False)
    adeg_csv = inp / "ecgcipa_adeg.csv"; cipa_adeg.to_csv(adeg_csv, index=False)
    adsl_csv = inp / "ecgcipa_adsl.csv"; cipa_adsl.to_csv(adsl_csv, index=False)
    dmm_ids = sorted(set(dmm_df["EGREFID"]) - {""})
    cipa_ids = sorted(set(cipa_adeg["EGREFID"]) - {""})
    t = np.arange(10000) / 1000.0
    sig = np.stack([0.5 * np.sin(2 * np.pi * 1.2 * t + i * 0.3)
                    for i in range(12)])
    def mk(rids, prefix):
        rec_rows, waves = [], {}
        for rid in rids:
            rel = f"{prefix}/{rid}"
            hea, dat = synth.make_wfdb_record(rid, signal=sig)
            waves[f"{rel}.hea"] = hea; waves[f"{rel}.dat"] = dat
            rec_rows.append({"record_id": rid, "relpath": rel})
        sums = "".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n"
                       for n, b in sorted(waves.items()))
        return pd.DataFrame(rec_rows), waves, sums
    dmm_rec, dmm_w, dmm_s = mk(dmm_ids, "raw/dmm")
    cipa_rec, cipa_w, cipa_s = mk(cipa_ids, "raw/cipa")
    dmm_rec_p = inp / "dmm_rec.csv"; dmm_rec.to_csv(dmm_rec_p, index=False)
    cipa_rec_p = inp / "cipa_rec.csv"; cipa_rec.to_csv(cipa_rec_p, index=False)
    dmm_s_p = inp / "dmm_sums.txt"; dmm_s_p.write_text(dmm_s, encoding="utf-8")
    cipa_s_p = inp / "cipa_sums.txt"; cipa_s_p.write_text(cipa_s, encoding="utf-8")
    wave_dir = tmp_path / "waves"
    for rel, b in {**dmm_w, **cipa_w}.items():
        p = wave_dir / rel; p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    work = tmp_path / "work"
    base = ["--synthetic", "--work", str(work),
            "--ecgdmmld-clinical", str(dmm_csv),
            "--ecgdmmld-records", str(dmm_rec_p),
            "--ecgdmmld-sha256sums", str(dmm_s_p),
            "--ecgcipa-clinical", str(adeg_csv),
            "--ecgcipa-adsl", str(adsl_csv),
            "--ecgcipa-records", str(cipa_rec_p),
            "--ecgcipa-sha256sums", str(cipa_s_p)]
    assert _run_cli(base + ["--stage", "roster"]).returncode == 0
    assert _run_cli(base + ["--stage", "qt_gate", "--with-qt"]).returncode == 0
    p_inf = _run_cli(base + ["--stage", "age_inference", "--trials", "all",
                             "--wave-dir", str(wave_dir)])
    assert p_inf.returncode == 0, p_inf.stderr
    return base, work


def _rewrite_record_value(work, trial, key, new_value):
    _rewrite_record_values(work, trial, {key: new_value})


def _rewrite_record_values(work, trial, updates):
    """把 record_values_<trial>.json 中 key 的值改写为 new_value（Python 值，
    float('-inf') 等非有限值经 json 默认 allow_nan 序列化为 -Infinity，
    读回仍为 -inf），并同步更新对应分试验/汇总回执中 artifacts 的 sha256，
    使 analyze 的回执核对仍通过。"""
    stage = work / "stages"
    rv_p = stage / f"record_values_{trial}.json"
    rv = json.loads(rv_p.read_text(encoding="utf-8"))
    rv.update(updates)
    rv_p.write_text(json.dumps(rv), encoding="utf-8")
    new_sha = hashlib.sha256(rv_p.read_bytes()).hexdigest()
    rec_p = stage / f"age_inference_receipt_{trial}.json"
    rec = json.loads(rec_p.read_text(encoding="utf-8"))
    rec["artifacts"][f"stages/record_values_{trial}.json"] = new_sha
    rec_p.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    # 汇总回执的 artifacts 同样登记分试验 record_values 的 sha，一并更新，
    # 使 analyze 对汇总回执的工件摘要核对仍通过。
    sum_p = stage / "age_inference_receipt.json"
    srec = json.loads(sum_p.read_text(encoding="utf-8"))
    if f"stages/record_values_{trial}.json" in srec.get("artifacts", {}):
        srec["artifacts"][f"stages/record_values_{trial}.json"] = new_sha
    if "stages/record_values.json" in srec.get("artifacts", {}):
        # 同步兼容总表内容
        merged_p = stage / "record_values.json"
        merged = json.loads(merged_p.read_text(encoding="utf-8"))
        for k in list(merged):
            if k in rv:
                merged[k] = rv[k]
        merged_p.write_text(json.dumps(merged), encoding="utf-8")
        srec["artifacts"]["stages/record_values.json"] = \
            hashlib.sha256(merged_p.read_bytes()).hexdigest()
    sum_p.write_text(json.dumps(srec, ensure_ascii=False), encoding="utf-8")


def test_agy2_item4a_nonfinite_interval_markers_blank_in_csv(tmp_path):
    """条目 4a：裁决表 sign_positive 按均值是否有限生成、crosses_zero 按区间
    两端是否有限生成，不可估时为空——经真实 analyze 写出的 CSV 验证。"""
    # 18 名 DMM 全同波形 -> D 全等(0) 零方差 -> 区间不可估。
    base, work = _full_analyze_fixture(
        tmp_path, dmm_subjects=[str(s) for s in range(101, 119)],
        cipa_subjects=["201"])
    p_ana = _run_cli(base + ["--stage", "analyze", "--trials", "all"])
    assert p_ana.returncode == 0, p_ana.stderr
    adj = pd.read_csv(work / "analyze" / "adjudication.csv")
    dmm = adj[adj["trial"] == "ecgdmmld"].iloc[0]
    assert float(dmm["mean_years"]) == 0.0
    # 零方差 -> ci 不可估 -> crosses_zero 空；mean 有限(0) -> sign_positive=False
    assert pd.isna(dmm["crosses_zero"]) or str(dmm["crosses_zero"]).strip() == ""
    assert str(dmm["sign_positive"]).strip() in ("False", "false")


def test_agy2_item6_cipa_short_complete_reports_missing(tmp_path):
    """条目 6：CiPA 9 完整配对、可估时写 “9/10 完整，缺 1 对”。"""
    base, work = _full_analyze_fixture(
        tmp_path, dmm_subjects=["101", "102", "103"],
        cipa_subjects=[str(s) for s in range(201, 210)])  # 9 人
    # 使 D 不全等（非零方差、区间可估）：每受试者 P1(active) 记录值改为 i+1。
    # D_i = (window-baseline)_active - (window-baseline)_comparator；全同波形
    # 时两侧 window=baseline -> D=0 全等。故只改 active 的 window 记录值，
    # 使每人 window-baseline 不同。
    roster_c = pd.read_csv(work / "roster" / "roster_ecgcipa.csv",
                           dtype=str, keep_default_na=False)
    updates = {}
    for i, subj in enumerate(sorted(roster_c["subject"].unique())):
        act = roster_c[(roster_c["subject"] == subj)
                       & (roster_c["period_role"] == "active")
                       & (roster_c["point_kind"] == "window")]
        for ids in act["record_ids"]:
            for rid in str(ids).split("|"):
                if rid:
                    updates[f"ecgcipa::{rid}"] = float(i + 1) * 10.0
    _rewrite_record_values(work, "ecgcipa", updates)
    p_ana = _run_cli(base + ["--stage", "analyze", "--trials", "all"])
    assert p_ana.returncode == 0, p_ana.stderr
    stat = pd.read_csv(work / "analyze" / "statistics.csv")
    rep = stat.loc[stat["trial"] == "ecgcipa", "small_sample_report"].iloc[0]
    assert rep == "9/10 完整，缺 1 对"


def test_agy2_item6_cipa_zero_variance_still_reports_missing(tmp_path):
    """条目 6 反例：CiPA 9 完整配对但差值零方差时，仍须写缺 1 对并附不可估说明。"""
    base, work = _full_analyze_fixture(
        tmp_path, dmm_subjects=["101", "102", "103"],
        cipa_subjects=[str(s) for s in range(201, 210)])  # 9 人，全同波形->D 全等
    # D 全等零方差：把 CiPA 全部预测改为同一个数（例 2.0），使 D 全为 0。
    rv = json.loads((work / "stages" / "record_values_ecgcipa.json")
                    .read_text(encoding="utf-8"))
    _rewrite_record_values(work, "ecgcipa", {k: 2.0 for k in rv})
    p_ana = _run_cli(base + ["--stage", "analyze", "--trials", "all"])
    assert p_ana.returncode == 0, p_ana.stderr
    stat = pd.read_csv(work / "analyze" / "statistics.csv")
    rep = stat.loc[stat["trial"] == "ecgcipa", "small_sample_report"].iloc[0]
    assert "缺 1 对" in rep and "9/10" in rep, rep
    assert "方差为零" in rep, rep


def test_agy2_item13_nonfinite_diff_threshold_blank_in_csv(tmp_path):
    """条目 13：D 含 -inf 时个体表 exceeds_external_reference_7p2 为空，
    经真实 analyze 写出的 CSV 验证。"""
    base, work = _full_analyze_fixture(
        tmp_path, dmm_subjects=["101", "102", "103"],
        cipa_subjects=["201"])
    # 把 ecgdmmld 一条记录值改为 -inf（活性侧记录 -> D=-inf）。
    rv = json.loads((work / "stages" / "record_values_ecgdmmld.json")
                    .read_text(encoding="utf-8"))
    act_key = sorted(k for k in rv if "E000" in k)[0]
    _rewrite_record_value(work, "ecgdmmld", act_key, float("-inf"))
    p_ana = _run_cli(base + ["--stage", "analyze", "--trials", "all"])
    assert p_ana.returncode == 0, p_ana.stderr
    ind = pd.read_csv(work / "analyze" / "individual_differences.csv")
    inf_rows = ind[ind["D_years"].astype(str).str.contains("inf")]
    assert len(inf_rows) >= 1
    for _, r in inf_rows.iterrows():
        assert pd.isna(r["exceeds_external_reference_7p2"]) or \
            str(r["exceeds_external_reference_7p2"]).strip() == ""


def test_agy2_item14_qt_conclusion_per_trial_in_csv(tmp_path):
    """条目 14：qt_gate.csv 中 ECGDMMLD 行写自身 unlock/pause、
    CiPA 行写 not_applicable——经真实 analyze 写出的 CSV 验证。"""
    base, work = _full_analyze_fixture(
        tmp_path, dmm_subjects=["101", "102", "103"],
        cipa_subjects=["201"])
    p_ana = _run_cli(base + ["--stage", "analyze", "--trials", "all"])
    assert p_ana.returncode == 0, p_ana.stderr
    qtg = pd.read_csv(work / "analyze" / "qt_gate.csv").set_index("trial")
    assert qtg.loc["ecgdmmld", "conclusion"] in ("unlock", "pause")
    assert qtg.loc["ecgcipa", "conclusion"] == "not_applicable"


# ---------- 11. subject_status_*.csv 共享列定义 ----------

def test_agy2_item11_subject_status_template_matches_written(tmp_path):
    """条目 11：subject_status_*.csv 模板表头与合成 analyze 实写表头一致
    （共享列定义）。"""
    base, work = _full_analyze_fixture(
        tmp_path, dmm_subjects=["101", "102", "103"],
        cipa_subjects=["201"])
    p_ana = _run_cli(base + ["--stage", "analyze", "--trials", "all"])
    assert p_ana.returncode == 0, p_ana.stderr
    tpl_dir = ROOT / "analysis" / "blank_templates"
    shared = reporting.TABLE_COLUMNS["subject_status.csv"]
    for trial in ("ecgdmmld", "ecgcipa"):
        tpl_header = (tpl_dir / f"subject_status_{trial}.csv") \
            .read_text(encoding="utf-8").splitlines()[0]
        written_header = (work / "analyze" / f"subject_status_{trial}.csv") \
            .read_text(encoding="utf-8").splitlines()[0]
        assert tpl_header == written_header == ",".join(shared)
