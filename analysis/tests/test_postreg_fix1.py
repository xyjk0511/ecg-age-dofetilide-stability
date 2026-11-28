"""登记后第 1 轮修复回归测试（对应 DEEPREVIEW.md 条目 1、2、4、5、6、7、8、9）。

全部夹具均在测试内动态生成（不依赖 work/ 或固定盘符路径），
每条均含正例与负对照。条目 3 因与既有 216 项冻结测试中的 13 项
--real 小样本/单序列测试存在硬冲突而按要求停下，详见交付报告。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import gate as G
from analysis import qtgate as Q
from analysis import roster as R
from analysis import summarize, synth
from analysis.spec import load_spec, trial_spec
from conftest import read_json, rebind_root, write_json

SPEC = load_spec()
ROLES = SPEC["inputs"]["roles"]
NAMES = SPEC["inputs"]["manifest_entry_filenames"]
T_DMM = trial_spec(SPEC, "ecgdmmld")
T_CIPA = trial_spec(SPEC, "ecgcipa")

CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(
    subprocess, "CREATE_NO_WINDOW") else 0

BOOT = (
    "import sys,runpy;sys.path.insert(0,"
    + repr(str(ROOT))
    + ");runpy.run_module(%r,run_name='__main__')"
)


def _run_module(module: str, argv: list[str], *, cwd: Path = ROOT):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    cmd = [sys.executable, "-I", "-B", "-X", "utf8", "-c", BOOT % module, *argv]
    return subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN, env=env,
    )


def _make_sealed_manifest(native_manifest: dict) -> dict:
    """按封存 data/input_manifest.json 的同结构（entries[].filename + source_path）构造合成清单。"""
    entries = []
    for item in native_manifest["inputs"]:
        role = item["role"]
        entry = {
            "role": role,
            "source_path": f"synthetic_raw/{role}/{item['file']}",
            "filename": item["file"],
            "bytes": item["bytes"],
            "sha256": item["sha256"],
            "note": f"synthetic sealed entry for {role}",
        }
        if role == "ecgcipa_adeg":
            entry["is_symlink"] = True
            entry["symlink_target"] = f"virtual_target/{item['file']}"
        entries.append(entry)
    return {
        "_comment": "synthetic manifest matching sealed data/input_manifest.json schema",
        "entries": entries,
    }


# ---------- 条目 1（CRITICAL/C）：封存清单格式（entries[].filename + source_path）适配 ----------

def test_postreg_item1_sealed_manifest_positive_and_cli_real(
        tmp_path, trust_root, synth_inputs):
    """正例：与封存清单同结构的 entries[].filename 清单经适配绑定全部 8 项角色并跑通 --real roster。"""
    sealed = _make_sealed_manifest(synth_inputs["manifest"])

    # 1a. 登记的适配器将每项绑定到角色、来源、运行文件名、大小和摘要
    adapted = G.adapt_sealed_manifest(sealed)
    assert adapted["manifest_format"] == "sealed_entries"
    assert len(adapted["inputs"]) == len(ROLES)
    by_role = {e["role"]: e for e in adapted["inputs"]}
    for orig in sealed["entries"]:
        got = by_role[orig["role"]]
        assert got["role"] == orig["role"]
        assert got["source_path"] == orig["source_path"]
        assert got["file"] == orig["filename"]
        assert got["filename"] == orig["filename"]
        assert got["bytes"] == orig["bytes"]
        assert got["sha256"] == orig["sha256"]

    # 1b. 用封存格式清单重签隔离信任根，bind_inputs 与正式 CLI --real roster 均通过
    man_path = trust_root["base"] / "sealed_input_manifest.json"
    write_json(man_path, sealed)
    rel = read_json(trust_root["release"])
    rel["input_manifest_file"] = str(man_path)
    rel["input_manifest_sha256"] = G.sha256_file(man_path)
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)

    grant = G.request_grant(
        root_digest_file=trust_root["root_digest"],
        release_file=trust_root["release"],
        stage="roster",
        code_files=[{"relpath": r, "path": ROOT / r}
                    for r in SPEC["required_code_files"]],
    )
    bound = G.bind_inputs(
        grant, sealed, synth_inputs["input_dir"], ROLES, expected_names=NAMES)
    assert set(bound.binding.entries) == set(ROLES)
    for orig in sealed["entries"]:
        rec = bound.binding.entries[orig["role"]]
        assert rec["source_path"] == orig["source_path"]
        assert rec["filename"] == orig["filename"]
        assert rec["bytes"] == orig["bytes"]
        assert rec["sha256"] == orig["sha256"].lower()

    work = tmp_path / "work_sealed"
    p = _run_module("analysis.cli", [
        "--real", "--stage", "roster",
        "--root-digest", str(trust_root["root_digest"]),
        "--release", str(trust_root["release"]),
        "--manifest", str(man_path),
        "--input-root", str(synth_inputs["input_dir"]),
        "--work", str(work),
    ])
    assert p.returncode == 0, p.stderr
    assert (work / "stages" / "roster_receipt.json").is_file()


def test_postreg_item1_sealed_manifest_negative_controls(synth_inputs):
    """负对照：封存清单缺 source_path、文件名冲突、哈希/字节不符、双键混用、缺角色、路径越界一律拒绝。"""
    sealed = _make_sealed_manifest(synth_inputs["manifest"])

    # 负对照 1：缺少 source_path
    m_nosrc = json.loads(json.dumps(sealed))
    del m_nosrc["entries"][0]["source_path"]
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(m_nosrc, synth_inputs["input_dir"], ROLES,
                            expected_names=NAMES)
    assert e.value.code == G.E_MANIFEST_ENTRY

    # 负对照 2：filename 与规格基本文件名冲突
    m_badname = json.loads(json.dumps(sealed))
    m_badname["entries"][0]["filename"] = "wrong_name.csv"
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(m_badname, synth_inputs["input_dir"], ROLES,
                            expected_names=NAMES)
    assert e.value.code == G.E_MANIFEST_ENTRY

    # 负对照 3：sha256 与实际文件不一致 -> E_MANIFEST_INPUT
    m_badsha = json.loads(json.dumps(sealed))
    m_badsha["entries"][0]["sha256"] = "0" * 64
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(m_badsha, synth_inputs["input_dir"], ROLES,
                            expected_names=NAMES)
    assert e.value.code == G.E_MANIFEST_INPUT

    # 负对照 4：bytes 与实际文件不一致 -> E_MANIFEST_INPUT
    m_badbytes = json.loads(json.dumps(sealed))
    m_badbytes["entries"][0]["bytes"] += 7
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(m_badbytes, synth_inputs["input_dir"], ROLES,
                            expected_names=NAMES)
    assert e.value.code == G.E_MANIFEST_INPUT

    # 负对照 5：同时含 inputs 与 entries（歧义清单）-> E_MANIFEST_ENTRY
    m_both = {"inputs": synth_inputs["manifest"]["inputs"],
              "entries": sealed["entries"]}
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(m_both, synth_inputs["input_dir"], ROLES,
                            expected_names=NAMES)
    assert e.value.code == G.E_MANIFEST_ENTRY

    # 负对照 6：缺少一个角色 -> E_MANIFEST_INPUT
    m_short = json.loads(json.dumps(sealed))
    m_short["entries"] = m_short["entries"][:-1]
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(m_short, synth_inputs["input_dir"], ROLES,
                            expected_names=NAMES)
    assert e.value.code == G.E_MANIFEST_INPUT

    # 负对照 7：source_path 含 .. 越界 -> E_MANIFEST_PATH
    m_escape = json.loads(json.dumps(sealed))
    m_escape["entries"][0]["source_path"] = "../escape/secret.csv"
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(m_escape, synth_inputs["input_dir"], ROLES,
                            expected_names=NAMES)
    assert e.value.code == G.E_MANIFEST_PATH

    # 负对照 8：重复 source_path -> E_MANIFEST_ENTRY
    m_dupsrc = json.loads(json.dumps(sealed))
    m_dupsrc["entries"][1]["source_path"] = m_dupsrc["entries"][0]["source_path"]
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(m_dupsrc, synth_inputs["input_dir"], ROLES,
                            expected_names=NAMES)
    assert e.value.code == G.E_MANIFEST_ENTRY


# ---------- 条目 2（CRITICAL/C）：发布者 RECORDS 同编号含 raw/ 与 medians/ ----------

def test_postreg_item2_records_raw_and_medians_positive_and_hash_preserved(
        tmp_path, trust_root, synth_inputs):
    """正例：发布者 RECORDS 同时含 raw/ 与 medians/（两种顺序）时，
    先限定 raw/ 再严格查重，medians/ 不进映射；同时保留对 RECORDS 原件完整字节的哈希核验。"""
    dmm_df = synth.dmmld_clinical_rows(["101", "102"])
    dmm_ids = dmm_df["EGREFID"].tolist()
    dmm_raw = [f"raw/{r['RANDID']}/{r['EGREFID']}" for _, r in dmm_df.iterrows()]
    dmm_med = [p.replace("raw/", "medians/", 1) for p in dmm_raw]

    # ECGDMMLD：raw/ 在前，medians/ 在后
    dmm_rec_p = tmp_path / "dmm_RECORDS"
    dmm_rec_p.write_text("\n".join(dmm_raw + dmm_med) + "\n", encoding="utf-8")
    m_dmm = R.load_records_table(dmm_rec_p)
    assert len(m_dmm) == len(dmm_ids)
    assert all(v.startswith("raw/") for v in m_dmm.values())
    r_dmm = R.build_roster_ecgdmmld(dmm_df, T_DMM, records_map=m_dmm)
    assert len(r_dmm) == 20

    # ECGCIPA：medians/ 在前，raw/ 在后
    cipa_adeg = synth.cipa_adeg_rows(["201", "202"])
    cipa_adsl = synth.cipa_adsl_rows(["201", "202"])
    cipa_pairs = (cipa_adeg[cipa_adeg["EGREFID"] != ""]
                  [["USUBJID", "EGREFID"]].drop_duplicates())
    cipa_raw = [f"raw/{r['USUBJID']}/{r['EGREFID']}" for _, r in cipa_pairs.iterrows()]
    cipa_med = [p.replace("raw/", "medians/", 1) for p in cipa_raw]
    cipa_rec_p = tmp_path / "cipa_RECORDS"
    cipa_rec_p.write_text("\n".join(cipa_med + cipa_raw) + "\n", encoding="utf-8")
    m_cipa = R.load_records_table(cipa_rec_p)
    assert len(m_cipa) == len(cipa_raw)
    assert all(v.startswith("raw/") for v in m_cipa.values())
    r_cipa = R.build_roster_ecgcipa(cipa_adeg, cipa_adsl, T_CIPA, records_map=m_cipa)
    assert len(r_cipa) == 36

    # 两列 CSV 同样先限定 raw/ 排除 medians/
    csv_p = tmp_path / "records_both.csv"
    csv_p.write_text(
        "record_id,relpath\nE00001,medians/101/E00001\nE00001,raw/101/E00001\n",
        encoding="utf-8",
    )
    assert R.load_records_table(csv_p) == {"E00001": "raw/101/E00001"}

    # 原件哈希核验保留：在输入目录放入含 medians/ 行的 RECORDS，改动 medians/ 行即触发清单哈希拒绝
    rec_file = synth_inputs["dmm_rec_csv"]
    orig_lines = [f"raw/dmm/{i}" for i in synth_inputs["dmm_rec_csv"].read_text(
        encoding="utf-8").splitlines()[1:] if i]
    orig_ids = [ln.split(",")[0].split("/")[-1] for ln in orig_lines]
    pub_raw = [f"raw/dmm/{rid}" for rid in orig_ids]
    pub_med = [f"medians/dmm/{rid}" for rid in orig_ids]
    rec_file.write_text("\n".join(pub_raw + pub_med) + "\n", encoding="utf-8")

    man = json.loads(json.dumps(synth_inputs["manifest"]))
    for e in man["inputs"]:
        if e["role"] == "ecgdmmld_records":
            e["bytes"] = rec_file.stat().st_size
            e["sha256"] = G.sha256_file(rec_file)
    # 未篡改通过
    out = G.validate_manifest(man, synth_inputs["input_dir"], ROLES,
                              expected_names=NAMES)
    assert "ecgdmmld_records" in out
    # 篡改 medians/ 行的一个字符（不改 raw/ 行）必须被哈希核验拒绝
    tampered = rec_file.read_text(encoding="utf-8").replace(
        "medians/dmm/", "medians/dmX/", 1)
    rec_file.write_text(tampered, encoding="utf-8")
    with pytest.raises(G.GateRejection) as err:
        G.validate_manifest(man, synth_inputs["input_dir"], ROLES,
                            expected_names=NAMES)
    assert err.value.code == G.E_MANIFEST_INPUT


def test_postreg_item2_records_raw_duplicates_and_medians_only_stop(tmp_path):
    """负对照：raw/ 内一编号多文件、raw/ 内重复行、或仅有 medians/ 行必须报 E_RECORDS_MAP 停止。"""
    # 负对照 1：同编号在 raw/ 下映射两个目录（同时带 medians/）
    p_dup = tmp_path / "dup_raw"
    p_dup.write_text(
        "medians/101/E00001\nraw/101/E00001\nraw/102/E00001\n",
        encoding="utf-8",
    )
    with pytest.raises(R.TrialStopError) as e1:
        R.load_records_table(p_dup)
    assert e1.value.code == R.E_RECORDS_MAP

    # 负对照 2：raw/ 内完全重复行
    p_same = tmp_path / "dup_same_raw"
    p_same.write_text(
        "raw/101/E00001\nraw/101/E00001\n", encoding="utf-8",
    )
    with pytest.raises(R.TrialStopError) as e2:
        R.load_records_table(p_same)
    assert e2.value.code == R.E_RECORDS_MAP

    # 负对照 3：仅有 medians/ 无 raw/
    p_med_only = tmp_path / "med_only"
    p_med_only.write_text("medians/101/E00001\n", encoding="utf-8")
    with pytest.raises(R.TrialStopError) as e3:
        R.load_records_table(p_med_only)
    assert e3.value.code == R.E_RECORDS_MAP

    # 负对照 4：两列 CSV 在 raw/ 内重复
    p_csv_dup = tmp_path / "dup_raw.csv"
    p_csv_dup.write_text(
        "record_id,relpath\nE00001,raw/101/E00001\nE00001,raw/102/E00001\n",
        encoding="utf-8",
    )
    with pytest.raises(R.TrialStopError) as e4:
        R.load_records_table(p_csv_dup)
    assert e4.value.code == R.E_RECORDS_MAP


# ---------- 条目 4（HIGH/A/B）：ECGDMMLD 不同访视拼成同一期 ----------

def test_postreg_item4_dmmld_cross_visit_in_same_period_stops():
    """深审反例：同人同目标治疗前四点标 P1、末点标 P3，建名单必须停止，不得进入 QT/年龄计算；
    统一为同一访视 P1 后正常解锁。"""
    d = synth.dmmld_clinical_rows(["101", "102"])
    d["VISIT"] = "P2"
    d.loc[(d["TRTA"] == "Dofetilide") & (d["TPT"] < 8.0), "VISIT"] = "P1"
    d.loc[(d["TRTA"] == "Dofetilide") & (d["TPT"] == 8.0), "VISIT"] = "P3"

    # 负对照 1：主窗口跨访视拼接 -> E_ROSTER_CONFLICT
    with pytest.raises(R.TrialStopError) as e1:
        R.build_roster_ecgdmmld(d, T_DMM)
    assert e1.value.code == R.E_ROSTER_CONFLICT

    # 负对照 2：同人同治疗的某点 VISIT 为空而其余点为 P1 -> E_ROSTER_CONFLICT
    d_blank = synth.dmmld_clinical_rows(["101", "102"])
    d_blank["VISIT"] = "P2"
    d_blank.loc[d_blank["TRTA"] == "Dofetilide", "VISIT"] = "P1"
    d_blank.loc[(d_blank["TRTA"] == "Dofetilide") & (d_blank["TPT"] == 8.0),
                "VISIT"] = ""
    with pytest.raises(R.TrialStopError) as e2:
        R.build_roster_ecgdmmld(d_blank, T_DMM)
    assert e2.value.code == R.E_ROSTER_CONFLICT

    # 负对照 3：晨间窗口与基线跨访视拼接 -> E_ROSTER_CONFLICT
    d_morn_base = synth.dmmld_clinical_rows(["101"])
    d_morn_base["VISIT"] = np.where(d_morn_base["TRTA"] == "Placebo", "P2", "P1")
    morn = d_morn_base[d_morn_base["TPT"] > 0].copy()
    morn["EGREFID"] = "M" + morn["EGREFID"]
    morn["TPT"] = morn["TPT"].map({6.5: 1.5, 7.0: 2.0, 7.5: 2.5, 8.0: 3.0})
    morn.loc[(morn["TRTA"] == "Dofetilide") & (morn["TPT"] == 3.0), "VISIT"] = "P3"
    d_with_morn = pd.concat([d_morn_base, morn], ignore_index=True)
    with pytest.raises(R.TrialStopError) as e3:
        R.build_roster_ecgdmmld_morning(d_with_morn, T_DMM)
    assert e3.value.code == R.E_ROSTER_CONFLICT

    # 正例：统一为同一访视 P1（Dofetilide）与 P2（Placebo）-> 通过并解锁 QT
    d_ok = d.copy()
    d_ok.loc[d_ok["TRTA"] == "Dofetilide", "VISIT"] = "P1"
    r_ok = R.build_roster_ecgdmmld(d_ok, T_DMM)
    assert set(r_ok.loc[r_ok["period_role"] == "active", "visit"]) == {"P1"}
    assert set(r_ok.loc[r_ok["period_role"] == "comparator", "visit"]) == {"P2"}
    qt_rec = Q.run_qt_gate(d_ok[T_DMM["qt_columns"]], r_ok, SPEC, T_DMM)
    assert qt_rec["conclusion"] == "unlock"
    assert qt_rec["trials"]["ecgdmmld"]["n_pairs"] == 2

    # 负对照 4（纵深防御）：直接向 qtgate / summarize 传入跨访视 roster 也必须拒绝
    r_tampered = r_ok.copy()
    mask = (r_tampered["period_role"] == "active") & (r_tampered["tpt"] == 8.0)
    r_tampered.loc[mask, "visit"] = "P3"
    with pytest.raises(R.TrialStopError) as e4:
        Q.subject_qt_pairs(d_ok[T_DMM["qt_columns"]], r_tampered, T_DMM)
    assert e4.value.code == R.E_ROSTER_CONFLICT
    qc_ok = {rid: (True, "") for ids in r_tampered["record_ids"] for rid in ids}
    vals = {rid: 40.0 for rid in qc_ok}
    with pytest.raises(R.TrialStopError) as e5:
        summarize.trial_pipeline(r_tampered, qc_ok, vals, T_DMM)
    assert e5.value.code == R.E_ROSTER_CONFLICT


# ---------- 条目 5（HIGH/A）：CiPA ADSL 计划冲突 ----------

def test_postreg_item5_cipa_conflicting_adsl_stops_both_tables():
    """深审反例：ADSL 中同一 USUBJID 有两条相冲突计划时，名单与序列表均必须停止；
    计划唯一时两表一致。"""
    adeg = synth.cipa_adeg_rows(["201"])
    adsl_good = synth.cipa_adsl_rows(["201"], ("Dofetilide", "Diltiazem"))
    adsl_bad = pd.concat(
        [synth.cipa_adsl_rows(["201"], ("Diltiazem", "Dofetilide")), adsl_good],
        ignore_index=True,
    )

    # 负对照 1：build_roster_ecgcipa 停止
    with pytest.raises(R.TrialStopError) as e1:
        R.build_roster_ecgcipa(adeg, adsl_bad, T_CIPA)
    assert e1.value.code == R.E_ROSTER_CONFLICT

    # 负对照 2：extract_randomized_meta 同样停止
    with pytest.raises(R.TrialStopError) as e2:
        R.extract_randomized_meta(adeg, "ecgcipa", T_CIPA, adsl=adsl_bad)
    assert e2.value.code == R.E_ROSTER_CONFLICT

    # 负对照 3：即使 adeg 过滤后为空，ADSL 冲突依然先停止
    adeg_empty_day1 = adeg.copy()
    adeg_empty_day1["APERDAY"] = 2
    with pytest.raises(R.TrialStopError) as e3:
        R.build_roster_ecgcipa(adeg_empty_day1, adsl_bad, T_CIPA)
    assert e3.value.code == R.E_ROSTER_CONFLICT

    # 正例：两受试者各自计划唯一且两序列对称 -> 名单与序列表一致
    adeg_2 = synth.cipa_adeg_rows(["201", "202"])
    adsl_2 = synth.cipa_adsl_rows(["201", "202"])
    flip = {"Dofetilide": "Diltiazem", "Diltiazem": "Dofetilide"}
    adeg_2.loc[adeg_2["USUBJID"] == "202", "TRTA"] = (
        adeg_2.loc[adeg_2["USUBJID"] == "202", "TRTA"].map(flip))
    for col in ("TRT01P", "TRT02P"):
        adsl_2.loc[adsl_2["USUBJID"] == "202", col] = (
            adsl_2.loc[adsl_2["USUBJID"] == "202", col].map(flip))
    r = R.build_roster_ecgcipa(adeg_2, adsl_2, T_CIPA)
    meta = R.extract_randomized_meta(adeg_2, "ecgcipa", T_CIPA, adsl=adsl_2)
    r_201 = dict(r[r["subject"] == "201"][["period_label", "period_role"]]
                 .drop_duplicates().values)
    r_202 = dict(r[r["subject"] == "202"][["period_label", "period_role"]]
                 .drop_duplicates().values)
    assert r_201 == {"1": "active", "2": "comparator"}
    assert r_202 == {"1": "comparator", "2": "active"}
    seq_by_subj = dict(meta[["subject", "planned_sequence"]]
                       .drop_duplicates().values)
    assert seq_by_subj == {
        "201": "Dofetilide->Diltiazem",
        "202": "Diltiazem->Dofetilide",
    }


# ---------- 条目 6（MEDIUM/C）：封存正文相对路径按封存回执目录解析 ----------

def test_postreg_item6_relative_prereg_body_resolved_from_seal_dir(
        tmp_path, trust_root, monkeypatch):
    """正例：prereg_seal.json 写相对路径 PREREG2.md，从另一工作目录（如代码目录）启动仍能解析；
    负对照：只在工作目录放诱饵文件而封存目录缺失、或封存目录正文哈希不符均报 E_SEAL_BODY。"""
    seal_dir = trust_root["seal"].parent
    body = seal_dir / "PREREG2.md"
    body.write_text("synthetic prereg body next to seal\n", encoding="utf-8")
    seal = {
        "prereg_body_file": "PREREG2.md",
        "prereg_body_sha256": G.sha256_file(body),
    }
    write_json(trust_root["seal"], seal)
    rel = read_json(trust_root["release"])
    rel["prereg_seal_sha256"] = G.sha256_file(trust_root["seal"])
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)

    other_cwd = tmp_path / "code_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    kw = {
        "root_digest_file": trust_root["root_digest"],
        "release_file": trust_root["release"],
        "stage": "roster",
        "code_files": [{"relpath": r, "path": ROOT / r}
                       for r in SPEC["required_code_files"]],
    }
    # 正例：从不含 PREREG2.md 的目录启动通过
    g = G.request_grant(**kw)
    assert g.mode == "real"

    # 负对照 1：删掉封存目录的 PREREG2.md，仅在当前工作目录放同内容诱饵 -> 必须拒绝 E_SEAL_BODY
    (other_cwd / "PREREG2.md").write_bytes(body.read_bytes())
    body.unlink()
    with pytest.raises(G.GateRejection) as e1:
        G.request_grant(**kw)
    assert e1.value.code == G.E_SEAL_BODY

    # 负对照 2：恢复封存目录正文但篡改内容 -> E_SEAL_BODY
    body.write_text("tampered body\n", encoding="utf-8")
    with pytest.raises(G.GateRejection) as e2:
        G.request_grant(**kw)
    assert e2.value.code == G.E_SEAL_BODY


# ---------- 条目 7（MEDIUM/C）：CiPA 全部信号 QC 失败保留零完整病例报告 ----------

def test_postreg_item7_cipa_all_qc_failed_commits_zero_complete_report(tmp_path):
    """正例：CiPA 全部候选记录哈希正确、可解码但全为平线（信号 QC 全败）时，
    age_inference 与 analyze 均退出 0，提交分母与不可估状态；
    负对照：名单为空（0 条记录被检查/未执行推理）仍以 E_STAGE 拒绝。"""
    inp = tmp_path / "inputs"
    inp.mkdir()
    wdir = tmp_path / "waves"
    wdir.mkdir()

    dmm_df = synth.dmmld_clinical_rows(["101", "102", "103"])
    cipa_adeg = synth.cipa_adeg_rows(["201", "202"])
    cipa_adsl = synth.cipa_adsl_rows(["201", "202"])
    flip = {"Dofetilide": "Diltiazem", "Diltiazem": "Dofetilide"}
    cipa_adeg.loc[cipa_adeg["USUBJID"] == "202", "TRTA"] = (
        cipa_adeg.loc[cipa_adeg["USUBJID"] == "202", "TRTA"].map(flip))
    for col in ("TRT01P", "TRT02P"):
        cipa_adsl.loc[cipa_adsl["USUBJID"] == "202", col] = (
            cipa_adsl.loc[cipa_adsl["USUBJID"] == "202", col].map(flip))

    dmm_csv = inp / "ecgdmmld_clinical.csv"
    adeg_csv = inp / "ecgcipa_adeg.csv"
    adsl_csv = inp / "ecgcipa_adsl.csv"
    dmm_df.to_csv(dmm_csv, index=False)
    cipa_adeg.to_csv(adeg_csv, index=False)
    cipa_adsl.to_csv(adsl_csv, index=False)

    # ECGDMMLD 正常记录/哈希
    dmm_ids = dmm_df["EGREFID"].tolist()
    dmm_rec, _, dmm_sums = synth.records_and_sums(dmm_ids, prefix="raw/dmm")
    dmm_rec_csv = inp / "ecgdmmld_records.csv"
    dmm_rec.to_csv(dmm_rec_csv, index=False)
    dmm_sums_txt = inp / "ecgdmmld_sha256sums.txt"
    dmm_sums_txt.write_text(dmm_sums, encoding="utf-8")

    # ECGCIPA：全部 108 条为哈希正确、1000Hz/10000点、int32/µV 全零平线（必触发 flat signal QC 失败）
    flat = np.zeros((12, 10000), dtype=float)
    cipa_pairs = (cipa_adeg[cipa_adeg["EGREFID"] != ""]
                  [["USUBJID", "EGREFID"]].drop_duplicates())
    cipa_rec_lines = []
    cipa_sum_lines = []
    for _, row in cipa_pairs.iterrows():
        subj, rid = str(row["USUBJID"]), str(row["EGREFID"])
        rel = f"raw/{subj}/{rid}"
        cipa_rec_lines.append(rel)
        hea, dat = synth.make_wfdb_record(
            rid, fmt="32", unit="µV", gain=1.0, sig_len=10000, fs=1000.0,
            signal=flat)
        dest = wdir / "raw" / subj
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{rid}.hea").write_bytes(hea)
        (dest / f"{rid}.dat").write_bytes(dat)
        cipa_sum_lines.append(f"{G.sha256_file(dest / (rid + '.hea'))}  {rel}.hea")
        cipa_sum_lines.append(f"{G.sha256_file(dest / (rid + '.dat'))}  {rel}.dat")

    cipa_rec_p = inp / "ecgcipa_records.csv"
    cipa_rec_p.write_text("\n".join(cipa_rec_lines) + "\n", encoding="utf-8")
    cipa_sums_p = inp / "ecgcipa_sha256sums.txt"
    cipa_sums_p.write_text("\n".join(cipa_sum_lines) + "\n", encoding="utf-8")

    work = tmp_path / "work"
    base = [
        "--synthetic", "--work", str(work),
        "--ecgdmmld-clinical", str(dmm_csv),
        "--ecgdmmld-records", str(dmm_rec_csv),
        "--ecgdmmld-sha256sums", str(dmm_sums_txt),
        "--ecgcipa-clinical", str(adeg_csv),
        "--ecgcipa-adsl", str(adsl_csv),
        "--ecgcipa-records", str(cipa_rec_p),
        "--ecgcipa-sha256sums", str(cipa_sums_p),
    ]
    assert _run_module("analysis.cli", [*base, "--stage", "roster"]).returncode == 0
    assert _run_module("analysis.cli", [*base, "--stage", "qt_gate", "--with-qt"]).returncode == 0

    # 正例：全部 108 条 QC 失败 -> age_inference 退出 0 并提交回执
    p_inf = _run_module("analysis.cli", [
        *base, "--stage", "age_inference", "--trials", "ecgcipa",
        "--wave-dir", str(wdir),
    ])
    assert p_inf.returncode == 0, p_inf.stderr
    rec_cipa = read_json(work / "stages" / "age_inference_receipt_ecgcipa.json")
    assert rec_cipa["committed"] is True
    assert rec_cipa["records_predicted"] == 0
    assert rec_cipa["records_checked"] == 108
    assert read_json(work / "stages" / "record_values_ecgcipa.json") == {}

    # analyze 提交零完整病例报告（分母 + 不可估状态）
    p_ana = _run_module("analysis.cli", [*base, "--stage", "analyze", "--trials", "ecgcipa"])
    assert p_ana.returncode == 0, p_ana.stderr
    flow = pd.read_csv(work / "analyze" / "flow_table.csv")
    flow_map = dict(zip(flow["step"], flow["n"]))
    assert flow_map["randomized_subjects"] == 2
    assert flow_map["candidate_records"] == 108
    assert flow_map["checksum_verified_records"] == 108
    assert flow_map["qc_passed_records"] == 0
    assert flow_map["complete_subjects"] == 0
    st = pd.read_csv(work / "analyze" / "statistics.csv")
    row = st[st["trial"] == "ecgcipa"].iloc[0]
    assert int(row["n"]) == 0
    assert bool(row["estimable"]) is False
    assert row["halfwidth_le_2yr"] == "不可估"
    assert (work / "analyze" / "individual_differences_ecgcipa.png").stat().st_size > 0

    # 负对照：名单为空（0 条记录被检查 / 未执行推理）-> 仍以 E_STAGE 拒绝
    work_empty = tmp_path / "work_empty"
    empty_adeg = cipa_adeg.copy()
    empty_adeg["APERDAY"] = 2
    empty_adeg_csv = inp / "ecgcipa_adeg_empty.csv"
    empty_adeg.to_csv(empty_adeg_csv, index=False)
    base_empty = [
        "--synthetic", "--work", str(work_empty),
        "--ecgdmmld-clinical", str(dmm_csv),
        "--ecgdmmld-records", str(dmm_rec_csv),
        "--ecgdmmld-sha256sums", str(dmm_sums_txt),
        "--ecgcipa-clinical", str(empty_adeg_csv),
        "--ecgcipa-adsl", str(adsl_csv),
        "--ecgcipa-records", str(cipa_rec_p),
        "--ecgcipa-sha256sums", str(cipa_sums_p),
    ]
    assert _run_module("analysis.cli", [*base_empty, "--stage", "roster"]).returncode == 0
    assert _run_module("analysis.cli", [*base_empty, "--stage", "qt_gate", "--with-qt"]).returncode == 0
    p_zero = _run_module("analysis.cli", [
        *base_empty, "--stage", "age_inference", "--trials", "ecgcipa",
        "--wave-dir", str(wdir),
    ])
    assert p_zero.returncode == 10
    assert G.E_STAGE in p_zero.stderr
    assert not (work_empty / "stages" / "age_inference_receipt_ecgcipa.json").exists()


# ---------- 条目 8（MEDIUM/A）：QT 回执独立统计全部规定点并另存首个排除原因 ----------

def test_postreg_item8_qt_receipt_counts_all_cells_and_keeps_first_reason():
    """深审反例：2 人共 20 个规定点，其中 1 人两处无效 QT；
    回执须报 qt_cells_total=20、qt_cells_incomplete=2，同时保留首个失败原因。"""
    d = synth.dmmld_clinical_rows(["101", "102"])
    r = R.build_roster_ecgdmmld(d, T_DMM)

    # 情形 1：101 的活性期基线 (-0.5) 与末窗口点 (8.0) 均置无效 QT=0
    d2 = d.copy()
    d2.loc[(d2["RANDID"] == "101") & (d2["TRTA"] == "Dofetilide")
           & (d2["TPT"].isin([-0.5, 8.0])), "QT"] = 0.0
    q = Q.run_qt_gate(d2[T_DMM["qt_columns"]], r, SPEC, T_DMM)
    dmm = q["trials"]["ecgdmmld"]
    den = dmm["denominators"]
    assert den["subjects_with_qt_cells"] == 2
    assert den["complete_qt_pairs"] == 1
    assert den["excluded_qt_pairs"] == 1
    assert den["qt_cells_total"] == 20
    assert den["qt_cells_incomplete"] == 2
    assert "-0.5" in dmm["excluded"]["101"]
    assert "Dofetilide" in dmm["excluded"]["101"]

    # 情形 2：同一人在活性期和安慰剂期各有不完整点（缺一条 + 非正 QT）-> 跨期全部计数，保留首个原因
    d3 = d.copy()
    drop_idx = d3[(d3["RANDID"] == "101") & (d3["TRTA"] == "Dofetilide")
                  & (d3["TPT"] == 6.5)].index[0]
    d3 = d3.drop(index=drop_idx)
    d3.loc[(d3["RANDID"] == "101") & (d3["TRTA"] == "Placebo")
           & (d3["TPT"] == 7.5), "RR"] = -10.0
    q3 = Q.run_qt_gate(d3[T_DMM["qt_columns"]], r, SPEC, T_DMM)
    den3 = q3["trials"]["ecgdmmld"]["denominators"]
    assert den3["qt_cells_total"] == 20
    assert den3["qt_cells_incomplete"] == 2
    assert "Dofetilide win point 6.5" in q3["trials"]["ecgdmmld"]["excluded"]["101"]

    # 正对照：2 人全部点有效 -> qt_cells_total=20、qt_cells_incomplete=0
    q_ok = Q.run_qt_gate(d[T_DMM["qt_columns"]], r, SPEC, T_DMM)
    den_ok = q_ok["trials"]["ecgdmmld"]["denominators"]
    assert den_ok["qt_cells_total"] == 20
    assert den_ok["qt_cells_incomplete"] == 0
    assert den_ok["complete_qt_pairs"] == 2
    assert q_ok["trials"]["ecgdmmld"]["excluded"] == {}


# ---------- 条目 9（C）：验收文档示例补齐 --code-files 及生成方式 ----------

def test_postreg_item9_acceptance_docs_include_code_files_command(tmp_path):
    """正例：acceptance.py 文档串与 ENVIRONMENT.md 均含可直接运行的 --code-files 完整命令及生成方式；
    按文档方式生成 --code-files 后可成功签发，省略 --code-files 仍退出 8。"""
    import analysis.acceptance as acc_mod

    doc = acc_mod.__doc__ or ""
    assert "--code-files" in doc
    env_doc = (ROOT / "analysis" / "ENVIRONMENT.md").read_text(encoding="utf-8")
    for token in ("analysis.acceptance", "--required-tests", "--junitxml",
                  "--out", "--code-files", "required_code_files"):
        assert token in env_doc, f"ENVIRONMENT.md missing {token!r}"

    # 用合成 junit 与按 spec.required_code_files 生成的 --code-files 实跑验收签发器
    nodeid = "analysis/tests/test_smoke.py::test_smoke_placeholder"
    req_p = tmp_path / "required.json"
    write_json(req_p, {"nodeids": [nodeid]})
    junit_p = tmp_path / "junit.xml"
    junit_p.write_text(
        '<?xml version="1.0"?><testsuite tests="1">'
        '<testcase classname="analysis/tests/test_smoke.py" '
        'name="test_smoke_placeholder"/></testsuite>',
        encoding="utf-8",
    )
    out_p = tmp_path / "acceptance.json"
    code_files_arg = ";".join(
        f"{rel}={G.sha256_file(ROOT / rel)}" for rel in SPEC["required_code_files"]
    )

    # 负对照：省略 --code-files 退出 8
    p_bad = _run_module("analysis.acceptance", [
        "--required-tests", str(req_p), "--junitxml", str(junit_p),
        "--out", str(out_p),
    ])
    assert p_bad.returncode == 8
    assert "E_CODE_FILES" in p_bad.stderr
    assert not out_p.exists()

    # 正例：传入 --code-files 退出 0 并写出验收记录
    p_ok = _run_module("analysis.acceptance", [
        "--required-tests", str(req_p), "--junitxml", str(junit_p),
        "--out", str(out_p), "--code-files", code_files_arg,
    ])
    assert p_ok.returncode == 0, p_ok.stderr
    acc = read_json(out_p)
    assert acc["all_required_tests_passed"] is True
    assert set(acc["code_files"]) == set(SPEC["required_code_files"])
