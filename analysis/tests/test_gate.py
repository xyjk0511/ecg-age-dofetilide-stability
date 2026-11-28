"""闸门拒绝测试（合同第九节 9.1 G 类条目，写法照 9.2）。

每条拒绝情形一个测试：除目标条件外其余前提都有效；配正向控制——
只修复目标条件就能成功到达受保护边界。断言结构化错误码。
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import gate as G
from analysis.spec import load_spec
from conftest import (grant_kwargs, read_json, rebind_root, write_json,
                      DMM_SUBJECTS)
from analysis import synth, roster as R

SPEC = load_spec()
ROLES = SPEC["inputs"]["roles"]
NAMES = SPEC["inputs"]["manifest_entry_filenames"]


def _bind(trust_root, synth_inputs):
    g = G.request_grant(**grant_kwargs(trust_root, SPEC))
    return G.bind_inputs(g, trust_root["manifest_obj"],
                         synth_inputs["input_dir"], ROLES,
                         expected_names=NAMES)


def test_positive_control_full_chain_grants(trust_root):
    g = G.request_grant(**grant_kwargs(trust_root, SPEC))
    assert g.mode == "real" and g.stage == "roster"


def test_positive_all_stages_granted(trust_root):
    for st in SPEC["stages"]:
        g = G.request_grant(**grant_kwargs(trust_root, SPEC, stage=st))
        assert g.stage == st


# ---------- G1：入口直调无凭据 / 自造凭据 ----------

def test_g1_entry_without_grant_rejected(synth_inputs):
    with pytest.raises(G.GateRejection) as e:
        R.read_clinical_csv(
            None, synth_inputs["dmm_csv"],
            SPEC["trials"]["ecgdmmld"]["structural_columns"], mode="real")
    assert e.value.code == G.E_NO_RELEASE


def test_g1_synthetic_grant_cannot_read_real(synth_inputs):
    g = G.synthetic_grant()
    with pytest.raises(G.GateRejection):
        R.read_clinical_csv(
            g, synth_inputs["dmm_csv"],
            SPEC["trials"]["ecgdmmld"]["structural_columns"], mode="real")


def test_g1_caller_supplied_credentials_rejected(trust_root):
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC),
                        caller_credentials={"verified": True})
    assert e.value.code == G.E_CALLER_FLAG


def test_g1_write_entry_without_grant_rejected(tmp_path):
    from analysis.reporting import write_results
    with pytest.raises(G.GateRejection) as e:
        write_results(None, {"t.csv": pd.DataFrame({"a": [1]})},
                      {"synthetic": False}, tmp_path / "out", mode="real")
    assert e.value.code == G.E_NO_RELEASE


# ---------- G2：只有真实模式开关，没有放行记录 ----------

def test_g2_switch_only_no_release(tmp_path):
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(root_digest_file=tmp_path / "no_root.txt",
                        release_file=tmp_path / "no_release.json",
                        stage="roster", code_files=[])
    assert e.value.code == G.E_NO_RELEASE


# ---------- G3：引用链边断开 ----------

def test_g3_root_digest_mismatch(trust_root):
    trust_root["root_digest"].write_text("0" * 64, encoding="utf-8")
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC))
    assert e.value.code == G.E_ROOT_MISMATCH


def test_g3_release_tampered_after_root(trust_root):
    rel = read_json(trust_root["release"])
    rel["run_id"] = "tampered"
    write_json(trust_root["release"], rel)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC))
    assert e.value.code == G.E_ROOT_MISMATCH


def test_g3_seal_hash_mismatch(trust_root):
    rel = read_json(trust_root["release"])
    rel["prereg_seal_sha256"] = "0" * 64
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC))
    assert e.value.code == G.E_SEAL_HASH


def test_g3_prereg_body_mismatch(trust_root):
    seal = read_json(trust_root["seal"])
    seal["prereg_body_sha256"] = "0" * 64
    write_json(trust_root["seal"], seal)
    rel = read_json(trust_root["release"])
    rel["prereg_seal_sha256"] = G.sha256_file(trust_root["seal"])
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC))
    assert e.value.code == G.E_SEAL_BODY


# ---------- G4：验收记录缺失或被整体替换 ----------

def test_g4_no_acceptance_record(trust_root):
    rel = read_json(trust_root["release"])
    rel["acceptance_file"] = str(trust_root["base"] / "none.json")
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC))
    assert e.value.code == G.E_NO_ACCEPTANCE


def test_g4_acceptance_swapped_self_consistent(trust_root):
    acc = read_json(trust_root["acceptance"])
    acc["tests_collected"] = 1
    acc["test_nodeids"] = ["x::y"]
    write_json(trust_root["acceptance"], acc)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC))
    assert e.value.code == G.E_ACC_HASH


def test_g4_acceptance_self_served_digest_rejected(trust_root):
    acc = read_json(trust_root["acceptance"])
    acc["acceptance_sha256"] = "f" * 64
    write_json(trust_root["acceptance"], acc)
    rel = read_json(trust_root["release"])
    rel["acceptance_sha256"] = G.sha256_file(trust_root["acceptance"])
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC))
    assert e.value.code == G.E_ACC_SELF_SERVED


# ---------- G5：代码集合/依赖版本 ----------

def test_g5_code_file_hash_mismatch(trust_root):
    rel = read_json(trust_root["release"])
    k = next(iter(rel["approved_code_files"]))
    rel["approved_code_files"][k] = "0" * 64
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC))
    assert e.value.code == G.E_CODE_SET


def test_g5_code_file_added(trust_root, tmp_path):
    extra = tmp_path / "analysis" / "sneaky.py"
    extra.parent.mkdir(parents=True)
    extra.write_text("x=1\n")
    kw = grant_kwargs(trust_root, SPEC)
    kw["code_files"] = kw["code_files"] + [
        {"relpath": "analysis/sneaky.py", "path": extra}]
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**kw)
    assert e.value.code == G.E_CODE_SET


def test_g5_code_file_missing(trust_root):
    kw = grant_kwargs(trust_root, SPEC)
    kw["code_files"] = kw["code_files"][:-1]
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**kw)
    assert e.value.code == G.E_CODE_SET


def test_g5_dep_version_mismatch(trust_root):
    rel = read_json(trust_root["release"])
    rel["approved_dep_versions"] = {"python": "0.0.0", "numpy": "9.9.9"}
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    kw = grant_kwargs(trust_root, SPEC)
    kw["dep_versions"] = {"python": "3.12.10", "numpy": "2.3.5"}
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**kw)
    assert e.value.code == G.E_DEP_VERSION


# ---------- G6：验收字段类型 ----------

def test_g6_acceptance_bool_as_string_rejected(trust_root):
    acc = read_json(trust_root["acceptance"])
    acc["all_required_tests_passed"] = "true"
    write_json(trust_root["acceptance"], acc)
    rel = read_json(trust_root["release"])
    rel["acceptance_sha256"] = G.sha256_file(trust_root["acceptance"])
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC))
    assert e.value.code == G.E_BAD_FIELD


def test_g6_acceptance_zero_zero_rejected(trust_root):
    acc = read_json(trust_root["acceptance"])
    acc["tests_collected"] = 0
    acc["tests_passed"] = 0
    write_json(trust_root["acceptance"], acc)
    rel = read_json(trust_root["release"])
    rel["acceptance_sha256"] = G.sha256_file(trust_root["acceptance"])
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC))
    assert e.value.code == G.E_BAD_FIELD


def test_g6_empty_nodeid_list_rejected(trust_root):
    acc = read_json(trust_root["acceptance"])
    acc["test_nodeids"] = []
    write_json(trust_root["acceptance"], acc)
    rel = read_json(trust_root["release"])
    rel["acceptance_sha256"] = G.sha256_file(trust_root["acceptance"])
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC))
    assert e.value.code == G.E_BAD_FIELD


# ---------- G7/G8：输入清单 ----------

def test_g7_manifest_empty_rejected(synth_inputs):
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest({"inputs": []}, synth_inputs["input_dir"],
                            ROLES)
    assert e.value.code == G.E_MANIFEST_ENTRY


def test_g7_manifest_dict_not_list_rejected(synth_inputs):
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest({"inputs": {}}, synth_inputs["input_dir"],
                            ROLES)
    assert e.value.code == G.E_MANIFEST_ENTRY


def test_g7_manifest_missing_file(tmp_path):
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(
            {"inputs": [{"role": "ecgdmmld_clinical",
                         "file": "ecgdmmld_clinical.csv",
                         "bytes": 10, "sha256": "abc"}]},
            tmp_path, ["ecgdmmld_clinical"], expected_names=NAMES)
    assert e.value.code == G.E_MANIFEST_INPUT


def test_g8_manifest_wrong_hash(synth_inputs):
    man = dict(synth_inputs["manifest"])
    man["inputs"] = [dict(e) for e in man["inputs"]]
    man["inputs"][0]["sha256"] = "0" * 64
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(man, synth_inputs["input_dir"], ROLES,
                            expected_names=NAMES)
    assert e.value.code == G.E_MANIFEST_INPUT


def test_g8_manifest_empty_hash(synth_inputs):
    man = dict(synth_inputs["manifest"])
    man["inputs"] = [dict(e) for e in man["inputs"]]
    man["inputs"][0]["sha256"] = ""
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(man, synth_inputs["input_dir"], None)
    assert e.value.code == G.E_MANIFEST_ENTRY


def test_g8_manifest_byte_count_wrong(synth_inputs):
    man = dict(synth_inputs["manifest"])
    man["inputs"] = [dict(e) for e in man["inputs"]]
    man["inputs"][0]["bytes"] += 1
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(man, synth_inputs["input_dir"], None)
    assert e.value.code == G.E_MANIFEST_INPUT


def test_g8_manifest_extra_entry(synth_inputs):
    man = dict(synth_inputs["manifest"])
    man["inputs"] = [dict(e) for e in man["inputs"]]
    dup = dict(man["inputs"][0])
    dup["role"] = "ghost"
    dup["file"] = "ghost.csv"
    man["inputs"].append(dup)
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(man, synth_inputs["input_dir"], ROLES,
                            expected_names=NAMES)
    assert e.value.code in (G.E_MANIFEST_ENTRY, G.E_MANIFEST_INPUT)


def test_g8_manifest_dotdot_rejected(synth_inputs):
    man = dict(synth_inputs["manifest"])
    man["inputs"] = [dict(e) for e in man["inputs"]]
    man["inputs"][0]["file"] = "../escape/x.csv"
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(man, synth_inputs["input_dir"], None)
    assert e.value.code == G.E_MANIFEST_PATH


def test_g8_manifest_role_filename_conflict(synth_inputs):
    man = dict(synth_inputs["manifest"])
    man["inputs"] = [dict(e) for e in man["inputs"]]
    man["inputs"][0]["file"] = "renamed.csv"
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(man, synth_inputs["input_dir"], None,
                            expected_names=NAMES)
    assert e.value.code == G.E_MANIFEST_ENTRY


# ---------- G10：真实模式下规格覆盖 ----------

def test_g10_spec_override_in_real_mode(trust_root):
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC),
                        spec_overrides={"min_complete_subjects": 17})
    assert e.value.code == G.E_SPEC_OVERRIDE


# ---------- G11/G12：输出端 ----------

def test_g11_synthetic_output_cannot_be_formal(tmp_path, trust_root):
    from analysis.reporting import write_results
    g = G.request_grant(**grant_kwargs(trust_root, SPEC))
    df = pd.DataFrame({"a": [1], "synthetic_data": [True]})
    with pytest.raises(G.GateRejection) as e:
        write_results(g, {"t.csv": df}, {"synthetic": True},
                      tmp_path / "out", mode="real")
    assert e.value.code == G.E_PROVENANCE


def test_g12_formal_dir_preexisting_file(tmp_path, trust_root):
    from analysis.reporting import write_results
    g = G.request_grant(**grant_kwargs(trust_root, SPEC))
    out = tmp_path / "formal"
    out.mkdir()
    (out / "stale.csv").write_text("old", encoding="utf-8")
    (out / ".hidden").write_text("h", encoding="utf-8")
    with pytest.raises(G.GateRejection) as e:
        write_results(g, {"t.csv": pd.DataFrame({"a": [1]})},
                      {"synthetic": False}, out, mode="real")
    assert e.value.code == G.E_OUTPUT_DIRTY
    assert not (out / "t.csv").exists()


# ---------- G15：路径 A 核对、解析路径 B ----------

def test_g15_parse_different_path_than_verified(trust_root, synth_inputs):
    g = _bind(trust_root, synth_inputs)
    other = synth_inputs["input_dir"] / "dmm_copy.csv"
    other.write_bytes(synth_inputs["dmm_csv"].read_bytes())
    with pytest.raises(G.GateRejection) as e:
        R.read_clinical_csv(
            g, other,
            SPEC["trials"]["ecgdmmld"]["structural_columns"], mode="real")
    assert e.value.code == G.E_PATH_BINDING


def test_g15_correct_bound_path_passes(trust_root, synth_inputs):
    g = _bind(trust_root, synth_inputs)
    df = R.read_clinical_csv(
        g, g.binding.path_for("ecgdmmld_clinical"),
        SPEC["trials"]["ecgdmmld"]["structural_columns"], mode="real")
    assert len(df) == 600


# ---------- 阶段 ----------

def test_stage_not_granted(trust_root):
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC, stage="bogus"))
    assert e.value.code == G.E_STAGE


def test_stage_blocked_by_pending_item(trust_root):
    rel = read_json(trust_root["release"])
    rel["pending_items"] = [{"name": "作者待定事项",
                             "blocks_stage": "analyze"}]
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**grant_kwargs(trust_root, SPEC, stage="analyze"))
    assert e.value.code == G.E_STAGE_PENDING


def test_age_inference_without_qt_unlock_rejected(tmp_path):
    """没有 qt_gate 解锁记录时 age_inference 拒绝（G17 阶段顺序）。"""
    from analysis.reporting import read_stage_receipt
    stage_dir = tmp_path / "stages"
    stage_dir.mkdir(parents=True)
    with pytest.raises(G.GateRejection) as e:
        G.check_qt_unlock(read_stage_receipt(stage_dir, "qt_gate_receipt"))
    assert e.value.code == G.E_QT_UNLOCK


# ---------- 列集缺省拒绝（合同一.3） ----------

def test_read_all_columns_default_rejected(synth_inputs):
    with pytest.raises(G.GateRejection) as e:
        R.read_clinical_csv(None, synth_inputs["dmm_csv"], None,
                            mode="synthetic")
    assert e.value.code == G.E_MANIFEST_ENTRY
    with pytest.raises(G.GateRejection):
        R.read_clinical_csv(None, synth_inputs["dmm_csv"], [],
                            mode="synthetic")


# ---------- G18/G22：精确集合与解析完整性 ----------

def test_manifest_role_missing_rejected(synth_inputs):
    man = dict(synth_inputs["manifest"])
    man["inputs"] = man["inputs"][:-1]
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(man, synth_inputs["input_dir"], ROLES,
                            expected_names=NAMES)
    assert e.value.code == G.E_MANIFEST_INPUT
