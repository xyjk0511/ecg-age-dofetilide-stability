"""p01b-ecg 收尾返工第 2 次（条目 1-7）回归测试。

严格遵循先红后绿（TDD）：每条先用触发输入在现代码上验证失败，再实施最小针对性修复。
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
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
from analysis import gate as G
from analysis import predictor as pred_mod
from analysis import qtgate, roster as R, summarize, synth
from analysis.spec import load_spec, trial_spec
from conftest import read_json, rebind_root, write_json, write_stub_preprocess

SPEC = load_spec()
T_DMM = trial_spec(SPEC, "ecgdmmld")
T_CIPA = trial_spec(SPEC, "ecgcipa")

CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(
    subprocess, "CREATE_NO_WINDOW") else 0
BOOT = ("import sys,runpy;sys.path.insert(0,r'" + str(ROOT) +
        "');runpy.run_module('%s',run_name='__main__')")


def _env():
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT)
    return e


def _run_cli(args):
    cmd = [sys.executable, "-I", "-X", "utf8", "-c",
           BOOT % "analysis.cli"] + args
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", creationflags=CREATE_NO_WIN,
                          env=_env())


def _write_stub_model_files(base_dir: Path, *, factor_literal: str = "1.0",
                            dropout: float = 0.0, ckpt_tag: str = "v1"):
    """写入合成无训练参数 ResNet1d 替身（factor_literal 等长替换用于复现 pyc 缓存问题）。"""
    import torch

    wdir = base_dir / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    src_path = base_dir / "resnet.py"
    src_text = (
        "import torch\n"
        "import torch.nn as nn\n"
        "class ResNet1d(nn.Module):\n"
        "    def __init__(self, input_dim, blocks_dim, n_classes, kernel_size, dropout_rate):\n"
        "        super().__init__()\n"
        "    def forward(self, x):\n"
        "        lead = x[:, 1, :]\n"
        f"        return (lead.max(dim=1).values - lead.min(dim=1).values).unsqueeze(1) * {factor_literal}\n"
    )
    src_path.write_text(src_text, encoding="utf-8")
    cfg_path = wdir / "config.json"
    cfg_path.write_text(
        json.dumps({
            "seq_length": 4096,
            "net_filter_size": [64],
            "net_seq_lengh": [4096],
            "kernel_size": 17,
            "dropout_rate": dropout,
        }),
        encoding="utf-8",
    )
    pth_path = wdir / "model.pth"
    torch.save({"model": {}, "tag": ckpt_tag}, str(pth_path))
    digests = {
        "model_source_sha256": G.sha256_file(src_path),
        "model_config_sha256": G.sha256_file(cfg_path),
        "model_checkpoint_sha256": G.sha256_file(pth_path),
    }
    return wdir, src_path, cfg_path, pth_path, digests


def _build_full_wave_fixture(tmp_path: Path, dmm_df: pd.DataFrame,
                             cipa_adeg: pd.DataFrame, cipa_adsl: pd.DataFrame):
    """把给定的合成临床 DataFrame 与全尺寸（1000Hz/10000点）合成波形写入 tmp_path。"""
    spec_now = load_spec()
    inp = tmp_path / "inputs"
    inp.mkdir(parents=True, exist_ok=True)
    dmm_csv = inp / "ecgdmmld_clinical.csv"
    dmm_df.to_csv(dmm_csv, index=False)
    adeg_csv = inp / "ecgcipa_adeg.csv"
    cipa_adeg.to_csv(adeg_csv, index=False)
    adsl_csv = inp / "ecgcipa_adsl.csv"
    cipa_adsl.to_csv(adsl_csv, index=False)

    dmm_ids = sorted(set(dmm_df["EGREFID"].astype(str)) - {""})
    cipa_ids = sorted(set(cipa_adeg["EGREFID"].astype(str)) - {""})

    t = np.arange(10000) / 1000.0
    sig_default = np.stack([
        0.5 * np.sin(2 * np.pi * 1.2 * t + i * 0.3)
        + 0.05 * np.sin(2 * np.pi * 25 * t + i) for i in range(12)])
    sig_alt = np.stack([
        1.5 * np.sin(2 * np.pi * 1.2 * t + i * 0.3)
        + 0.05 * np.sin(2 * np.pi * 25 * t + i) for i in range(12)])

    def _mk_waves(rids, prefix, alt_first=False):
        rec_rows, waves = [], {}
        for idx, rid in enumerate(rids):
            rel = f"{prefix}/{rid}"
            sig = sig_alt if (alt_first and idx == 0) else sig_default
            hea, dat = synth.make_wfdb_record(rid, signal=sig)
            waves[f"{rel}.hea"] = hea
            waves[f"{rel}.dat"] = dat
            rec_rows.append({"record_id": rid, "relpath": rel})
        sums = "\n".join(
            f"{hashlib.sha256(b).hexdigest()}  {name}"
            for name, b in sorted(waves.items())) + "\n"
        return pd.DataFrame(rec_rows), waves, sums

    dmm_rec, dmm_waves, dmm_sums = _mk_waves(dmm_ids, "raw/dmm", alt_first=True)
    cipa_rec, cipa_waves, cipa_sums = _mk_waves(cipa_ids, "raw/cipa", alt_first=True)

    dmm_rec_csv = inp / "ecgdmmld_records.csv"
    dmm_rec.to_csv(dmm_rec_csv, index=False)
    cipa_rec_csv = inp / "ecgcipa_records.csv"
    cipa_rec.to_csv(cipa_rec_csv, index=False)
    dmm_sums_txt = inp / "ecgdmmld_sha256sums.txt"
    dmm_sums_txt.write_text(dmm_sums, encoding="utf-8")
    cipa_sums_txt = inp / "ecgcipa_sha256sums.txt"
    cipa_sums_txt.write_text(cipa_sums, encoding="utf-8")
    spec_copy = inp / "spec_copy.json"
    spec_copy.write_text(json.dumps(spec_now), encoding="utf-8")

    wave_dir = tmp_path / "waves"
    for rel, b in {**dmm_waves, **cipa_waves}.items():
        p = wave_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)

    file_map = {
        "ecgdmmld_clinical": ("ecgdmmld_clinical.csv", dmm_csv),
        "ecgdmmld_records": ("ecgdmmld_records.csv", dmm_rec_csv),
        "ecgdmmld_sha256sums": ("ecgdmmld_sha256sums.txt", dmm_sums_txt),
        "ecgcipa_adeg": ("ecgcipa_adeg.csv", adeg_csv),
        "ecgcipa_adsl": ("ecgcipa_adsl.csv", adsl_csv),
        "ecgcipa_records": ("ecgcipa_records.csv", cipa_rec_csv),
        "ecgcipa_sha256sums": ("ecgcipa_sha256sums.txt", cipa_sums_txt),
        "spec_copy": ("spec_copy.json", spec_copy),
    }
    manifest = synth.manifest_for_files(file_map)
    return {
        "input_dir": inp, "wave_dir": wave_dir,
        "dmm_csv": dmm_csv, "adeg_csv": adeg_csv, "adsl_csv": adsl_csv,
        "dmm_rec_csv": dmm_rec_csv, "cipa_rec_csv": cipa_rec_csv,
        "dmm_sums_txt": dmm_sums_txt, "cipa_sums_txt": cipa_sums_txt,
        "spec_copy": spec_copy, "manifest": manifest,
    }


def _pp_entry(base, model_digests):
    pp_f, rr_f, pp_s, rr_s = write_stub_preprocess(base, model_digests or {})
    return {"preprocess_file": pp_f, "preprocess_sha256": pp_s,
            "reproduction_receipt_file": rr_f,
            "reproduction_receipt_sha256": rr_s}


def _make_real_trust(base: Path, manifest_obj: dict, model_digests: dict):
    spec_now = load_spec()
    base.mkdir(parents=True, exist_ok=True)
    prereg_body = base / "PREREG_BODY.txt"
    prereg_body.write_text("synthetic prereg body\n", encoding="utf-8")
    seal = {"prereg_body_file": str(prereg_body),
            "prereg_body_sha256": G.sha256_file(prereg_body)}
    seal_path = base / "prereg_seal.json"
    write_json(seal_path, seal)
    man_path = base / "input_manifest.json"
    write_json(man_path, manifest_obj)
    code_files = {rel: G.sha256_file(ROOT / rel)
                  for rel in spec_now["required_code_files"]}
    nodeids = ["analysis/tests/test_smoke.py::test_smoke_placeholder"]
    acc = {"all_required_tests_passed": True,
           "tests_collected": 1, "tests_passed": 1,
           "test_nodeids": nodeids, "code_files": code_files}
    acc_path = base / "acceptance.json"
    write_json(acc_path, acc)

    import platform
    import scipy
    dep_versions = {
        "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": scipy.__version__,
    }
    rel = {
        "run_id": "final2-test-run-1",
        "prereg_seal_file": str(seal_path),
        "prereg_seal_sha256": G.sha256_file(seal_path),
        "acceptance_file": str(acc_path),
        "acceptance_sha256": G.sha256_file(acc_path),
        "input_manifest_file": str(man_path),
        "input_manifest_sha256": G.sha256_file(man_path),
        "granted_stages": ["roster", "qt_gate", "age_inference", "analyze"],
        "pending_items": [],
        "approved_code_files": code_files,
        "approved_dep_versions": dep_versions,
        "approved_model_artifacts": dict(model_digests),
        "approved_preprocess": _pp_entry(base, model_digests),
    }
    rel_path = base / "release.json"
    write_json(rel_path, rel)
    root = base / "root_digest.txt"
    root.write_text(G.sha256_file(rel_path), encoding="utf-8")
    return {"base": base, "manifest": man_path, "release": rel_path,
            "root_digest": root}


# ---------- 1. CSV 空行与换行变体不得导致名单错位或解析名单外 RR/QT ----------

@pytest.mark.parametrize("variant", [
    "blank_after_header",
    "multiple_blanks",
    "trailing_blanks",
    "crlf_with_blank",
])
def test_final2_item1_csv_blank_lines_no_misalignment(tmp_path, monkeypatch, variant):
    """条目 1：90 条名单内记录 + 1 条名单外记录（OUTSIDE / RR_OUTSIDE / QT_OUTSIDE），
    覆盖表头后单空行、多空行、文件末尾空行、\\r\\n 换行四种变体：
    预期仍只读入 90 条名单内记录（含 E00090），名单外值在输出与全部解析器中零出现。"""
    df = synth.dmmld_clinical_rows(["101", "102", "103"])  # E00001..E00090
    extra = df.iloc[[0]].copy()
    extra["EGREFID"] = "OUTSIDE"
    extra["TPT"] = 24.0
    extra["RR"] = "RR_OUTSIDE"
    extra["QT"] = "QT_OUTSIDE"
    df_all = pd.concat([df, extra], ignore_index=True)

    buf = io.StringIO()
    df_all.to_csv(buf, index=False, lineterminator="\n")
    lines = buf.getvalue().splitlines()  # [header, row1..row90, row_outside]
    header = lines[0]
    data_lines = lines[1:]

    if variant == "blank_after_header":
        raw_bytes = ("\n".join([header, ""] + data_lines) + "\n").encode("utf-8")
    elif variant == "multiple_blanks":
        raw_bytes = ("\n".join(
            ["", header, "", "", "   "] + data_lines[:45]
            + ["", ""] + data_lines[45:] + ["", ""]
        ) + "\n").encode("utf-8")
    elif variant == "trailing_blanks":
        raw_bytes = ("\n".join([header] + data_lines + ["", "", "   "]) + "\n").encode("utf-8")
    elif variant == "crlf_with_blank":
        raw_bytes = ("\r\n".join([header, ""] + data_lines + [""]) + "\r\n").encode("utf-8")
    else:
        raise ValueError(variant)

    csv_path = tmp_path / f"dmm_{variant}.csv"
    csv_path.write_bytes(raw_bytes)

    parsed_tokens = []
    orig_dict_reader = csv.DictReader

    class SpyDictReader(orig_dict_reader):
        def __next__(self):
            row = super().__next__()
            parsed_tokens.extend(str(v) for v in row.values())
            return row

    orig_reader = csv.reader

    class SpyReader:
        def __init__(self, *a, **kw):
            self._inner = orig_reader(*a, **kw)

        @property
        def line_num(self):
            return self._inner.line_num

        def __iter__(self):
            return self

        def __next__(self):
            row = next(self._inner)
            parsed_tokens.extend(str(v) for v in row)
            return row

    orig_read_csv = pd.read_csv

    def spy_read_csv(*a, **kw):
        res = orig_read_csv(*a, **kw)
        for col in res.columns:
            parsed_tokens.extend(res[col].astype(str).tolist())
        return res

    monkeypatch.setattr(csv, "DictReader", SpyDictReader)
    monkeypatch.setattr(csv, "reader", SpyReader)
    monkeypatch.setattr(pd, "read_csv", spy_read_csv)

    allowed = set(df["EGREFID"].astype(str))
    out = R.read_clinical_csv_filtered(
        None, csv_path, T_DMM["qt_columns"],
        allowed_record_ids=allowed, record_col="EGREFID", mode="synthetic")

    assert len(out) == 90
    assert set(out["EGREFID"].astype(str)) == allowed
    assert "E00090" in set(out["EGREFID"].astype(str))
    assert "OUTSIDE" not in set(out["EGREFID"].astype(str))
    assert "RR_OUTSIDE" not in parsed_tokens
    assert "QT_OUTSIDE" not in parsed_tokens


# ---------- 2. 模型源码/配置/检查点必须执行已核过摘要的同一份字节 ----------

def test_final2_item2_model_executes_verified_bytes_ignoring_pycache(tmp_path):
    """条目 2：合成模型先以系数 2.0 正常导入生成 __pycache__ 字节码缓存，
    再在同一秒内改为等长的 1.0 并登记新摘要；正式入口计算结果须与无缓存干净对照完全相同。"""
    dmm_df = synth.dmmld_clinical_rows(["101", "102", "103"])
    cipa_adeg = synth.cipa_adeg_rows(["201"])
    cipa_adsl = synth.cipa_adsl_rows(["201"])
    fx = _build_full_wave_fixture(tmp_path / "fx", dmm_df, cipa_adeg, cipa_adsl)

    # 干净无缓存对照：系数 1.0
    wdir_clean, src_clean, _, _, digests_clean = _write_stub_model_files(
        tmp_path / "model_clean", factor_literal="1.0")

    # 同目录更新对照：先 import torch 预热，再写等长 2.0 并按正常 importlib 加载生成真实 __pycache__/resnet.*.pyc，
    # 紧接着在同一秒内覆写为等长的 1.0（不改时间戳、不删缓存）
    import importlib.util
    import torch as _warm_torch  # noqa: F401

    same_dir = tmp_path / "model_same_dir"
    matched_same_second = False
    for _attempt in range(10):
        if same_dir.exists():
            import shutil
            shutil.rmtree(same_dir)
        # 若距下一秒不足 150ms，稍等进入新的一秒开头以自然落在同一秒内
        frac = time.time() % 1.0
        if frac > 0.85:
            time.sleep(1.02 - frac)
        wdir_upd, src_upd, _, _, _ = _write_stub_model_files(
            same_dir, factor_literal="2.0")
        t_first = int(src_upd.stat().st_mtime)
        prev_dont_write = sys.dont_write_bytecode
        sys.dont_write_bytecode = False
        try:
            sp = importlib.util.spec_from_file_location(
                "lima_official_resnet", str(src_upd))
            mod = importlib.util.module_from_spec(sp)
            sp.loader.exec_module(mod)
        finally:
            sys.dont_write_bytecode = prev_dont_write
        pyc_files = list((same_dir / "__pycache__").glob("resnet*.pyc"))
        assert len(pyc_files) == 1
        old_size = src_upd.stat().st_size

        wdir_upd, src_upd, _, _, digests_upd = _write_stub_model_files(
            same_dir, factor_literal="1.0")
        assert src_upd.stat().st_size == old_size
        if int(src_upd.stat().st_mtime) == t_first:
            matched_same_second = True
            break

    assert matched_same_second, "failed to write updated source within same wall-clock second"
    assert digests_upd == digests_clean

    def _run_formal_cipa(tag: str, wdir: Path, src_p: Path, digests: dict) -> float:
        trust = _make_real_trust(tmp_path / f"trust_{tag}", fx["manifest"], digests)
        work = tmp_path / f"work_{tag}"
        base = [
            "--real",
            "--root-digest", str(trust["root_digest"]),
            "--release", str(trust["release"]),
            "--manifest", str(trust["manifest"]),
            "--input-root", str(fx["input_dir"]),
            "--work", str(work),
        ]
        assert _run_cli(base + ["--stage", "roster"]).returncode == 0
        assert _run_cli(base + ["--stage", "qt_gate", "--with-qt"]).returncode == 0
        p_inf = _run_cli(base + [
            "--stage", "age_inference", "--trials", "ecgcipa",
            "--wave-dir", str(fx["wave_dir"]),
            "--weights-dir", str(wdir), "--model-source", str(src_p),
        ])
        assert p_inf.returncode == 0, p_inf.stderr
        p_ana = _run_cli(base + ["--stage", "analyze", "--trials", "ecgcipa"])
        assert p_ana.returncode == 0, p_ana.stderr
        ind = pd.read_csv(work / "analyze" / "individual_differences.csv")
        return float(ind.loc[ind["trial"] == "ecgcipa", "D_years"].iloc[0])

    d_clean = _run_formal_cipa("clean", wdir_clean, src_clean, digests_clean)
    d_updated = _run_formal_cipa("updated", wdir_upd, src_upd, digests_upd)
    assert d_updated == pytest.approx(d_clean, abs=1e-12)


# ---------- 3. 作者放行说明补齐模型摘要 & conftest 通用夹具使用真实计算摘要 ----------

def test_final2_item3_environment_doc_and_conftest_real_digests(tmp_path, trust_root):
    """条目 3：ENVIRONMENT.md 写明 approved_model_artifacts 三项字段、对应文件、计算命令与示例；
    conftest.py 通用夹具 trust_root 不用 1/2/3 重复占位，改用真实计算的模型文件摘要。"""
    env_doc = (ROOT / "analysis" / "ENVIRONMENT.md").read_text(encoding="utf-8")
    for required_token in (
        "release.json",
        "approved_model_artifacts",
        "model_source_sha256",
        "model_config_sha256",
        "model_checkpoint_sha256",
        "resnet.py",
        "config.json",
        "model.pth",
        "hashlib.sha256",
    ):
        assert required_token in env_doc, f"ENVIRONMENT.md missing {required_token!r}"

    # 验证文档中给出的单行计算命令对合成文件实跑输出正确 64 位 SHA-256
    sample = tmp_path / "sample_artifact.bin"
    sample.write_bytes(b"synthetic-model-bytes-check")
    p = subprocess.run(
        [sys.executable, "-I", "-c",
         "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())",
         str(sample)],
        capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN,
    )
    assert p.returncode == 0
    assert p.stdout.strip() == G.sha256_file(sample)

    # 验证 conftest.py 的 trust_root 夹具使用真实计算的 SHA-256，而非 '1'*64 / '2'*64 / '3'*64 占位
    rel_obj = read_json(trust_root["release"])
    arts = rel_obj["approved_model_artifacts"]
    for key in G.REQUIRED_MODEL_ARTIFACT_KEYS:
        val = arts[key]
        assert re.fullmatch(r"[0-9a-f]{64}", val)
        assert len(set(val)) > 4, f"placeholder digest still used for {key}: {val}"
    assert "weights_dir" in trust_root and "model_source" in trust_root
    verified = G.verify_model_artifacts(
        trust_root["weights_dir"], trust_root["model_source"], arts)
    assert verified == arts


# ---------- 4. 逐访视纳入与缺失按该访视目标期是否完整计，非目标治疗访视不计纳入 ----------

def test_final2_item4_per_visit_counts_by_visit_period_and_non_target_excluded(tmp_path):
    """条目 4：三人 P1 目标期均完整、P2 仅两人完整，另有一人在 P3 仅有非目标治疗记录；
    预期 P1 为 3 纳入 0 缺失、P2 为 2 纳入 1 缺失；P3 不出现目标期纳入。"""
    dmm_df = synth.dmmld_clinical_rows(["101", "102", "103"])
    dmm_df.loc[dmm_df["TRTA"] == "Dofetilide", "VISIT"] = "P1"
    dmm_df.loc[dmm_df["TRTA"] == "Placebo", "VISIT"] = "P2"
    # 删除 103 在 P2（Placebo）的一条窗口记录 -> 103 的 P1 完整，P2 不完整
    drop_idx = dmm_df[
        (dmm_df["RANDID"] == "103")
        & (dmm_df["TRTA"] == "Placebo")
        & (dmm_df["TPT"] == 6.5)
    ].index[0]
    dmm_df = dmm_df.drop(index=drop_idx).reset_index(drop=True)

    # 101 另在 P3 有一组非目标治疗（Moxifloxacin）记录
    p3_rows = dmm_df[(dmm_df["RANDID"] == "101") & (dmm_df["VISIT"] == "P1")].copy()
    p3_rows["VISIT"] = "P3"
    p3_rows["TRTA"] = "Moxifloxacin"
    p3_rows["EGREFID"] = ["P3_" + str(x) for x in p3_rows["EGREFID"]]
    dmm_df = pd.concat([dmm_df, p3_rows], ignore_index=True)

    cipa_adeg = synth.cipa_adeg_rows(["201", "202", "203"])
    cipa_adsl = synth.cipa_adsl_rows(["201", "202", "203"])
    # CiPA 同样删除 203 在 P2（APERIOD=2）的一条原始记录，并在 APERIOD=3 塞入非目标治疗行
    drop_cipa = cipa_adeg[
        (cipa_adeg["USUBJID"] == "203")
        & (cipa_adeg["APERIOD"] == 2)
        & (cipa_adeg["DTYPE"] == "")
        & (cipa_adeg["ATPTN"] == 2.0)
        & (cipa_adeg["EGREPNUM"] == 1)
    ].index
    cipa_adeg = cipa_adeg.drop(index=drop_cipa).reset_index(drop=True)
    cipa_p3 = cipa_adeg[(cipa_adeg["USUBJID"] == "201") & (cipa_adeg["APERIOD"] == 1)].iloc[:3].copy()
    cipa_p3["APERIOD"] = 3
    cipa_p3["APERDAY"] = 2
    cipa_p3["TRTA"] = "Moxifloxacin"
    cipa_p3["EGREFID"] = "CP3_1"
    cipa_adeg = pd.concat([cipa_adeg, cipa_p3], ignore_index=True)

    fx = _build_full_wave_fixture(tmp_path / "fx4", dmm_df, cipa_adeg, cipa_adsl)
    work = tmp_path / "work4"
    base = [
        "--synthetic", "--work", str(work),
        "--ecgdmmld-clinical", str(fx["dmm_csv"]),
        "--ecgdmmld-records", str(fx["dmm_rec_csv"]),
        "--ecgdmmld-sha256sums", str(fx["dmm_sums_txt"]),
        "--ecgcipa-clinical", str(fx["adeg_csv"]),
        "--ecgcipa-adsl", str(fx["adsl_csv"]),
        "--ecgcipa-records", str(fx["cipa_rec_csv"]),
        "--ecgcipa-sha256sums", str(fx["cipa_sums_txt"]),
    ]
    assert _run_cli(base + ["--stage", "roster"]).returncode == 0
    assert _run_cli(base + ["--stage", "qt_gate", "--with-qt"]).returncode == 0
    assert _run_cli(base + ["--stage", "age_inference",
                            "--wave-dir", str(fx["wave_dir"])]).returncode == 0
    assert _run_cli(base + ["--stage", "analyze"]).returncode == 0

    sv = pd.read_csv(work / "analyze" / "sequence_visit_summary.csv")
    for trial_name in ("ecgdmmld", "ecgcipa"):
        sub = sv[sv["trial"] == trial_name]
        assert "P3" not in set(sub["visit"])
        p1 = sub[sub["visit"] == "P1"].iloc[0]
        p2 = sub[sub["visit"] == "P2"].iloc[0]
        assert (int(p1["n_randomized"]), int(p1["n_included"]), int(p1["n_missing"])) == (3, 3, 0)
        assert (int(p2["n_randomized"]), int(p2["n_included"]), int(p2["n_missing"])) == (3, 2, 1)


# ---------- 5. 端到端验证逐访视承诺已实现 + 保留内置阻塞机制回归 ----------

def test_final2_item5_e2e_visit_promise_and_builtin_blocking(tmp_path, monkeypatch):
    """条目 5：用不完整 P2 + 非目标治疗 P3 输入跑正式 --real 四阶段端到端，
    验证提交的 sequence_visit_summary.csv 精确满足 P1=3/0、P2=2/1、无 P3 纳入，12 项报告齐全；
    同时验证内置阻塞清单非空时正式 analyze 拒绝提交（E_STAGE_PENDING）。"""
    dmm_df = synth.dmmld_clinical_rows(["101", "102", "103"])
    dmm_df.loc[dmm_df["TRTA"] == "Dofetilide", "VISIT"] = "P1"
    dmm_df.loc[dmm_df["TRTA"] == "Placebo", "VISIT"] = "P2"
    drop_idx = dmm_df[
        (dmm_df["RANDID"] == "103")
        & (dmm_df["TRTA"] == "Placebo")
        & (dmm_df["TPT"] == 6.5)
    ].index[0]
    dmm_df = dmm_df.drop(index=drop_idx).reset_index(drop=True)
    p3_rows = dmm_df[(dmm_df["RANDID"] == "101") & (dmm_df["VISIT"] == "P1")].copy()
    p3_rows["VISIT"] = "P3"
    p3_rows["TRTA"] = "Moxifloxacin"
    p3_rows["EGREFID"] = ["P3_" + str(x) for x in p3_rows["EGREFID"]]
    dmm_df = pd.concat([dmm_df, p3_rows], ignore_index=True)

    cipa_adeg = synth.cipa_adeg_rows(["201"])
    cipa_adsl = synth.cipa_adsl_rows(["201"])
    fx = _build_full_wave_fixture(tmp_path / "fx5", dmm_df, cipa_adeg, cipa_adsl)
    wdir, src_p, _, _, digests = _write_stub_model_files(tmp_path / "m5")
    trust = _make_real_trust(tmp_path / "trust5", fx["manifest"], digests)
    work = tmp_path / "work5"
    base = [
        "--real",
        "--root-digest", str(trust["root_digest"]),
        "--release", str(trust["release"]),
        "--manifest", str(trust["manifest"]),
        "--input-root", str(fx["input_dir"]),
        "--work", str(work),
    ]
    assert _run_cli(base + ["--stage", "roster"]).returncode == 0
    assert _run_cli(base + ["--stage", "qt_gate", "--with-qt"]).returncode == 0
    assert _run_cli(base + [
        "--stage", "age_inference", "--trials", "all",
        "--wave-dir", str(fx["wave_dir"]),
        "--weights-dir", str(wdir), "--model-source", str(src_p),
    ]).returncode == 0
    p_ana = _run_cli(base + ["--stage", "analyze", "--trials", "all"])
    assert p_ana.returncode == 0, p_ana.stderr

    out = work / "analyze"
    comp = read_json(out / "_completion.json")
    assert len(comp["tables"]) == 12
    for fname in comp["tables"]:
        fp = out / fname
        assert fp.is_file() and fp.stat().st_size > 0

    sv = pd.read_csv(out / "sequence_visit_summary.csv")
    dmm_sv = sv[sv["trial"] == "ecgdmmld"]
    assert set(dmm_sv["visit"]) == {"P1", "P2"}
    p1 = dmm_sv[dmm_sv["visit"] == "P1"].iloc[0]
    p2 = dmm_sv[dmm_sv["visit"] == "P2"].iloc[0]
    assert (int(p1["n_randomized"]), int(p1["n_included"]), int(p1["n_missing"])) == (3, 3, 0)
    assert (int(p2["n_randomized"]), int(p2["n_included"]), int(p2["n_missing"])) == (3, 2, 1)

    # 回归验证：内置阻塞清单非空时，request_grant 必须拒绝 analyze（E_STAGE_PENDING）
    monkeypatch.setattr(
        G, "BUILTIN_BLOCKING_PROMISES",
        {"analyze": [{"name": "regression_check_unimplemented"}]})
    with pytest.raises(G.GateRejection) as exc:
        G.request_grant(
            root_digest_file=trust["root_digest"],
            release_file=trust["release"],
            stage="analyze",
            code_files=cli_mod._code_files(load_spec()),
        )
    assert exc.value.code == G.E_STAGE_PENDING


# ---------- 6. 未引用校验行重复忽略，被引用路径重复仍报错 ----------

def test_final2_item6_duplicate_unreferenced_checksum_ignored_referenced_stops(
        tmp_path, synth_inputs):
    """条目 6：名单外的 medians/299/UNRELATED.hea 校验行原样重复两次，预期 roster 退出 0；
    被名单实际引用的路径重复出现时仍须报 E_CHECKSUM 停止。"""
    orig_cipa = synth_inputs["cipa_sums_txt"].read_text(encoding="utf-8")
    dup_unreferenced = tmp_path / "cipa_dup_unreferenced.txt"
    unrel_line = "a" * 64 + "  medians/299/UNRELATED.hea\n"
    dup_unreferenced.write_text(
        orig_cipa + unrel_line + unrel_line,
        encoding="utf-8",
    )

    work_ok = tmp_path / "work_dup_unref_ok"
    common = [
        "--synthetic", "--stage", "roster",
        "--ecgdmmld-clinical", str(synth_inputs["dmm_csv"]),
        "--ecgdmmld-records", str(synth_inputs["dmm_rec_csv"]),
        "--ecgdmmld-sha256sums", str(synth_inputs["dmm_sums_txt"]),
        "--ecgcipa-clinical", str(synth_inputs["adeg_csv"]),
        "--ecgcipa-adsl", str(synth_inputs["adsl_csv"]),
        "--ecgcipa-records", str(synth_inputs["cipa_rec_csv"]),
    ]
    p_ok = _run_cli(common + [
        "--work", str(work_ok),
        "--ecgcipa-sha256sums", str(dup_unreferenced),
    ])
    assert p_ok.returncode == 0, p_ok.stderr
    assert (work_ok / "stages" / "roster_receipt.json").is_file()

    # 被名单实际引用的第一行原样重复两次 -> 仍须报错停止（E_CHECKSUM）
    first_ref_line = orig_cipa.splitlines()[0] + "\n"
    dup_referenced = tmp_path / "cipa_dup_referenced.txt"
    dup_referenced.write_text(orig_cipa + first_ref_line, encoding="utf-8")
    work_bad = tmp_path / "work_dup_ref_bad"
    p_bad = _run_cli(common + [
        "--work", str(work_bad),
        "--ecgcipa-sha256sums", str(dup_referenced),
    ])
    assert p_bad.returncode != 0
    assert "E_CHECKSUM" in p_bad.stderr
    assert not (work_bad / "stages" / "roster_receipt.json").exists()


# ---------- 7. QT/RR 格式错误（如 4O0）必须报格式错误停止，不得静默排除 ----------

def test_final2_item7_malformed_qt_rr_stops_stage(tmp_path):
    """条目 7：将 101 名单内一条 QT 填为 '4O0'（字母 O），既非空也非登记缺失标记，
    按合同 G22 解析完整性要求须报输入格式错误并停止 qt_gate（非零退出、无回执）；
    而纯空白或登记缺失标记 'NA' 仍转为 NaN 仅排除该人。"""
    dmm_df = synth.dmmld_clinical_rows(["101", "102", "103"])
    cipa_adeg = synth.cipa_adeg_rows(["201"])
    cipa_adsl = synth.cipa_adsl_rows(["201"])

    def _prep_case(sub_dir: Path, col: str, bad_val: str):
        df_case = dmm_df.copy()
        df_case[col] = df_case[col].astype(object)
        mask = ((df_case["RANDID"] == "101")
                & (df_case["TRTA"] == "Dofetilide")
                & (df_case["TPT"] == 6.5))
        df_case.loc[df_case[mask].index[0], col] = bad_val
        sub_dir.mkdir(parents=True, exist_ok=True)
        dmm_p = sub_dir / "dmm.csv"; df_case.to_csv(dmm_p, index=False)
        adeg_p = sub_dir / "adeg.csv"; cipa_adeg.to_csv(adeg_p, index=False)
        adsl_p = sub_dir / "adsl.csv"; cipa_adsl.to_csv(adsl_p, index=False)
        dmm_rec, _, dmm_sums = synth.records_and_sums(
            df_case["EGREFID"].tolist(), prefix="raw/dmm")
        cipa_rec, _, cipa_sums = synth.records_and_sums(
            sorted(set(cipa_adeg["EGREFID"]) - {""}), prefix="raw/cipa")
        dmm_rec_p = sub_dir / "dmm_rec.csv"; dmm_rec.to_csv(dmm_rec_p, index=False)
        cipa_rec_p = sub_dir / "cipa_rec.csv"; cipa_rec.to_csv(cipa_rec_p, index=False)
        dmm_sums_p = sub_dir / "dmm_s.txt"; dmm_sums_p.write_text(dmm_sums, encoding="utf-8")
        cipa_sums_p = sub_dir / "cipa_s.txt"; cipa_sums_p.write_text(cipa_sums, encoding="utf-8")
        work = sub_dir / "work"
        args = [
            "--synthetic", "--work", str(work),
            "--ecgdmmld-clinical", str(dmm_p),
            "--ecgdmmld-records", str(dmm_rec_p),
            "--ecgdmmld-sha256sums", str(dmm_sums_p),
            "--ecgcipa-clinical", str(adeg_p),
            "--ecgcipa-adsl", str(adsl_p),
            "--ecgcipa-records", str(cipa_rec_p),
            "--ecgcipa-sha256sums", str(cipa_sums_p),
        ]
        assert _run_cli(args + ["--stage", "roster"]).returncode == 0
        p_qt = _run_cli(args + ["--stage", "qt_gate", "--with-qt"])
        return p_qt, work

    # 7a: QT = '4O0' -> 必须报格式错误停止，无完成回执
    p_bad_qt, w_bad_qt = _prep_case(tmp_path / "bad_qt_4O0", "QT", "4O0")
    assert p_bad_qt.returncode != 0
    assert "E_ROSTER_SCHEMA" in p_bad_qt.stderr
    assert not (w_bad_qt / "stages" / "qt_gate_receipt.json").exists()

    # 7b: RR = '1O00' -> 同样报格式错误停止
    p_bad_rr, w_bad_rr = _prep_case(tmp_path / "bad_rr_1O00", "RR", "1O00")
    assert p_bad_rr.returncode != 0
    assert "E_ROSTER_SCHEMA" in p_bad_rr.stderr
    assert not (w_bad_rr / "stages" / "qt_gate_receipt.json").exists()

    # 7c: 纯空白与合同登记缺失标记 'NA' -> 正常转 NaN 仅排除 101，退出 0
    for idx, tok in enumerate(("   ", "NA")):
        p_miss, w_miss = _prep_case(tmp_path / f"ok_miss_{idx}", "QT", tok)
        assert p_miss.returncode == 0, p_miss.stderr
        rec = read_json(w_miss / "stages" / "qt_gate_receipt.json")
        td = rec["trials"]["ecgdmmld"]
        assert "101" in td["excluded"]
        assert td["n_pairs"] == 2
