"""闸门拒绝测试（合同第九节 9.1 G 类条目，写法照 9.2）。

每条拒绝情形一个测试：除目标条件外其余前提都有效；配正向控制——
只修复目标条件就能成功到达受保护边界（授予 Grant）。断言结构化
错误码，不靠匹配报错文字。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import gate as G
from analysis.spec import load_spec
from conftest import read_json, rebind_root, write_json

SPEC = load_spec()


def _grant_kwargs(tr, stage="primary"):
    return dict(root_digest_file=tr["root_digest"],
                release_file=tr["release"], stage=stage,
                code_files=[{"relpath": r, "path": ROOT / r}
                            for r in SPEC["required_code_files"]])


def test_positive_control_full_chain_grants(trust_root):
    """正向控制：完整引用链 -> 放行。"""
    g = G.request_grant(**_grant_kwargs(trust_root))
    assert g.mode == "real" and g.stage == "primary"


# ---------- G1：入口直调无凭据 / 自造凭据 ----------

def test_g1_entry_without_grant_rejected(synth_frames):
    from analysis.loader import read_role_table
    with pytest.raises(G.GateRejection) as e:
        read_role_table(None, role="demo_j", path="whatever.xpt",
                        columns=SPEC["columns"]["demo_j"], mode="real")
    assert e.value.code == G.E_NO_RELEASE


def test_g1_caller_supplied_credentials_rejected(trust_root):
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**_grant_kwargs(trust_root),
                        caller_credentials={"verified": True})
    assert e.value.code == G.E_CALLER_FLAG


def test_g1_write_entry_without_grant_rejected(tmp_path):
    from analysis.reporting import write_results
    import pandas as pd
    with pytest.raises(G.GateRejection) as e:
        write_results(None, {"t.csv": pd.DataFrame({"a": [1]})},
                      {"synthetic": False}, tmp_path / "out", mode="real")
    assert e.value.code == G.E_NO_RELEASE


# ---------- G2：只有真实模式开关，没有放行记录 ----------

def test_g2_switch_only_no_release(tmp_path):
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(
            root_digest_file=tmp_path / "no_root.txt",
            release_file=tmp_path / "no_release.json",
            stage="primary", code_files=[])
    assert e.value.code == G.E_NO_RELEASE


# ---------- G3：引用链边断开 ----------

def test_g3_root_digest_mismatch(trust_root):
    trust_root["root_digest"].write_text("0" * 64, encoding="utf-8")
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**_grant_kwargs(trust_root))
    assert e.value.code == G.E_ROOT_MISMATCH


def test_g3_release_tampered_after_root(trust_root):
    rel = read_json(trust_root["release"])
    rel["run_id"] = "tampered"
    write_json(trust_root["release"], rel)  # 不重算根摘要
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**_grant_kwargs(trust_root))
    assert e.value.code == G.E_ROOT_MISMATCH


def test_g3_seal_hash_mismatch(trust_root):
    rel = read_json(trust_root["release"])
    rel["prereg_seal_sha256"] = "0" * 64
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**_grant_kwargs(trust_root))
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
        G.request_grant(**_grant_kwargs(trust_root))
    assert e.value.code == G.E_SEAL_BODY


def test_g3_seal_missing(trust_root):
    rel = read_json(trust_root["release"])
    rel["prereg_seal_file"] = str(trust_root["base"] / "gone.json")
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**_grant_kwargs(trust_root))
    assert e.value.code == G.E_SEAL_MISSING


# ---------- G4：验收记录缺失或被整体替换 ----------

def test_g4_no_acceptance_record(trust_root):
    rel = read_json(trust_root["release"])
    rel["acceptance_file"] = str(trust_root["base"] / "none.json")
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**_grant_kwargs(trust_root))
    assert e.value.code == G.E_NO_ACCEPTANCE


def test_g4_acceptance_swapped_self_consistent(trust_root, tmp_path):
    """验收记录与代码换成另一套自洽的，放行记录摘要不变 -> 拒绝。"""
    acc = read_json(trust_root["acceptance"])
    acc["tests_collected"] = 1
    acc["test_nodeids"] = ["x::y"]
    write_json(trust_root["acceptance"], acc)
    # 放行记录中的 acceptance_sha256 不更新
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**_grant_kwargs(trust_root))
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
        G.request_grant(**_grant_kwargs(trust_root))
    assert e.value.code == G.E_ACC_SELF_SERVED


# ---------- G5：代码集合/依赖版本 ----------

def test_g5_code_file_hash_mismatch(trust_root):
    rel = read_json(trust_root["release"])
    k = next(iter(rel["approved_code_files"]))
    rel["approved_code_files"][k] = "0" * 64
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**_grant_kwargs(trust_root))
    assert e.value.code == G.E_CODE_SET


def test_g5_code_file_added(trust_root, tmp_path):
    extra = tmp_path / "analysis" / "sneaky.py"
    extra.parent.mkdir(parents=True)
    extra.write_text("x=1\n")
    kw = _grant_kwargs(trust_root)
    kw["code_files"] = kw["code_files"] + [
        {"relpath": "analysis/sneaky.py", "path": extra}]
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**kw)
    assert e.value.code == G.E_CODE_SET


def test_g5_code_file_missing(trust_root):
    kw = _grant_kwargs(trust_root)
    kw["code_files"] = kw["code_files"][:-1]
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**kw)
    assert e.value.code == G.E_CODE_SET


def test_g5_dep_version_mismatch(trust_root):
    rel = read_json(trust_root["release"])
    rel["approved_dep_versions"] = {"python": "0.0.0", "numpy": "9.9.9"}
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    kw = _grant_kwargs(trust_root)
    kw["dep_versions"] = {"python": "3.12.10", "numpy": "2.3.5"}
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**kw)
    assert e.value.code == G.E_DEP_VERSION


# ---------- G6：验收字段类型 ----------

def test_g6_acceptance_bool_as_string_rejected(trust_root):
    acc = read_json(trust_root["acceptance"])
    acc["all_required_tests_passed"] = "true"   # 字符串，不是 JSON 布尔
    write_json(trust_root["acceptance"], acc)
    rel = read_json(trust_root["release"])
    rel["acceptance_sha256"] = G.sha256_file(trust_root["acceptance"])
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**_grant_kwargs(trust_root))
    assert e.value.code == G.E_BAD_FIELD


def test_g6_acceptance_passed_less_than_collected(trust_root):
    acc = read_json(trust_root["acceptance"])
    acc["tests_collected"] = 5
    acc["tests_passed"] = 4
    write_json(trust_root["acceptance"], acc)
    rel = read_json(trust_root["release"])
    rel["acceptance_sha256"] = G.sha256_file(trust_root["acceptance"])
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**_grant_kwargs(trust_root))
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
        G.request_grant(**_grant_kwargs(trust_root))
    assert e.value.code == G.E_BAD_FIELD


# ---------- G7/G8：输入清单 ----------

def test_g7_manifest_empty_rejected(trust_root):
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest({"inputs": []}, trust_root["input_dir"],
                            ["demo_j", "bpx_j", "bpqo_j", "bpq_j"])
    assert e.value.code == G.E_MANIFEST_ENTRY


def test_g7_manifest_missing_file(tmp_path):
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(
            {"inputs": [{"role": "demo_j", "file": "demo_j.xpt",
                         "bytes": 10, "sha256": "abc"}]},
            tmp_path, ["demo_j"])
    assert e.value.code == G.E_MANIFEST_INPUT


def test_g8_manifest_wrong_hash(trust_root):
    man = read_json(trust_root["manifest"])
    man["inputs"][0]["sha256"] = "0" * 64
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(man, trust_root["input_dir"],
                            ["demo_j", "bpx_j", "bpqo_j", "bpq_j"])
    assert e.value.code == G.E_MANIFEST_INPUT


def test_g8_manifest_empty_hash(trust_root):
    man = read_json(trust_root["manifest"])
    man["inputs"][0]["sha256"] = ""
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(man, trust_root["input_dir"], None)
    assert e.value.code == G.E_MANIFEST_ENTRY


def test_g8_manifest_missing_sha_key(trust_root):
    man = read_json(trust_root["manifest"])
    del man["inputs"][0]["sha256"]
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(man, trust_root["input_dir"], None)
    assert e.value.code == G.E_MANIFEST_ENTRY


def test_g8_manifest_byte_count_wrong(trust_root):
    man = read_json(trust_root["manifest"])
    man["inputs"][0]["bytes"] += 1
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(man, trust_root["input_dir"], None)
    assert e.value.code == G.E_MANIFEST_INPUT


def test_g8_manifest_extra_entry(trust_root):
    man = read_json(trust_root["manifest"])
    dup = dict(man["inputs"][0])
    dup["role"] = "ghost"
    dup["file"] = "ghost.xpt"
    man["inputs"].append(dup)
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(man, trust_root["input_dir"],
                            ["demo_j", "bpx_j", "bpqo_j", "bpq_j"])
    assert e.value.code in (G.E_MANIFEST_ENTRY, G.E_MANIFEST_INPUT)


def test_g8_manifest_dotdot_rejected(trust_root):
    man = read_json(trust_root["manifest"])
    man["inputs"][0]["file"] = "../escape/demo_j.xpt"
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(man, trust_root["input_dir"], None)
    assert e.value.code == G.E_MANIFEST_PATH


def test_g8_manifest_role_filename_conflict(trust_root):
    man = read_json(trust_root["manifest"])
    man["inputs"][0]["file"] = "renamed.xpt"
    with pytest.raises(G.GateRejection) as e:
        G.validate_manifest(man, trust_root["input_dir"], None)
    assert e.value.code == G.E_MANIFEST_ENTRY


# ---------- G10：真实模式下规格覆盖 ----------

def test_g10_spec_override_in_real_mode(trust_root):
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**_grant_kwargs(trust_root),
                        spec_overrides={"trigger": 140})
    assert e.value.code == G.E_SPEC_OVERRIDE


# ---------- G11/G12：输出端 ----------

def test_g11_synthetic_output_cannot_be_formal(tmp_path, trust_root):
    from analysis.reporting import write_results
    import pandas as pd
    g = G.request_grant(**_grant_kwargs(trust_root))
    df = pd.DataFrame({"a": [1], "synthetic_data": [True]})
    with pytest.raises(G.GateRejection) as e:
        write_results(g, {"t.csv": df},
                      {"synthetic": True}, tmp_path / "out", mode="real")
    assert e.value.code == G.E_PROVENANCE


def test_g12_formal_dir_preexisting_file(tmp_path, trust_root):
    from analysis.reporting import write_results
    import pandas as pd
    g = G.request_grant(**_grant_kwargs(trust_root))
    out = tmp_path / "formal"
    out.mkdir()
    (out / "stale.csv").write_text("old", encoding="utf-8")
    (out / ".hidden").write_text("h", encoding="utf-8")
    with pytest.raises(G.GateRejection) as e:
        write_results(g, {"t.csv": pd.DataFrame({"a": [1]})},
                      {"synthetic": False}, out, mode="real")
    assert e.value.code == G.E_OUTPUT_DIRTY
    # 未产生正式提交
    assert not (out / "t.csv").exists()


# ---------- G15：路径 A 核对、解析路径 B ----------

def test_g15_parse_different_path_than_verified(trust_root):
    from analysis.loader import read_role_table
    g = G.request_grant(**_grant_kwargs(trust_root))
    bound = G.bind_inputs(g, trust_root["manifest_obj"],
                          trust_root["input_dir"],
                          ["demo_j", "bpx_j", "bpqo_j", "bpq_j"])
    g.binding = bound.binding
    # 核对通过的是绑定路径 A，解析的必须是另一条路径 B（G15）
    other = trust_root["input_dir"] / "demo_j_copy.xpt"
    other.write_bytes(
        (trust_root["input_dir"] / "demo_j.xpt").read_bytes())
    with pytest.raises(G.GateRejection) as e:
        read_role_table(g, role="demo_j", path=str(other),
                        columns=SPEC["columns"]["demo_j"], mode="real")
    assert e.value.code == G.E_PATH_BINDING


def test_g15_correct_bound_path_passes(trust_root):
    """正向控制：解析已绑定的同一路径通过。"""
    from analysis.loader import read_role_table
    g = G.request_grant(**_grant_kwargs(trust_root))
    bound = G.bind_inputs(g, trust_root["manifest_obj"],
                          trust_root["input_dir"],
                          ["demo_j", "bpx_j", "bpqo_j", "bpq_j"])
    g.binding = bound.binding
    df = read_role_table(g, role="demo_j",
                         path=bound.binding.path_for("demo_j"),
                         columns=SPEC["columns"]["demo_j"], mode="real")
    assert len(df) == 60


# ---------- 阶段 ----------

def test_stage_not_granted(trust_root):
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**_grant_kwargs(trust_root, stage="bogus"))
    assert e.value.code in (G.E_STAGE,)


def test_stage_blocked_by_pending_item(trust_root):
    rel = read_json(trust_root["release"])
    rel["pending_items"] = [{"name": "作者待定事项",
                             "blocks_stage": "sensitivity"}]
    write_json(trust_root["release"], rel)
    rebind_root(trust_root)
    with pytest.raises(G.GateRejection) as e:
        G.request_grant(**_grant_kwargs(trust_root, stage="sensitivity"))
    assert e.value.code == G.E_STAGE_PENDING


# ---------- 列集缺省拒绝（合同一.3） ----------

def test_read_all_columns_default_rejected(trust_root):
    from analysis.loader import read_role_table
    with pytest.raises(G.GateRejection) as e:
        read_role_table(None, role="demo_j",
                        path=trust_root["input_dir"] / "demo_j.xpt",
                        columns=None, mode="synthetic")
    assert e.value.code == G.E_MANIFEST_ENTRY
    with pytest.raises(G.GateRejection):
        read_role_table(None, role="demo_j",
                        path=trust_root["input_dir"] / "demo_j.xpt",
                        columns=[], mode="synthetic")


# ---------- 解析完整性（G22） ----------

def test_g22_missing_column_rejected(synth_frames):
    from analysis.loader import load_input_frames
    bad = {k: v.copy() for k, v in synth_frames.items()}
    bad["demo_j"] = bad["demo_j"].drop(columns=["RIDAGEYR"])
    with pytest.raises(G.GateRejection) as e:
        load_input_frames(None, mode="synthetic", synthetic_frames=bad)
    assert e.value.code == G.E_MANIFEST_INPUT


def test_g22_extra_column_rejected(synth_frames):
    from analysis.loader import load_input_frames
    bad = {k: v.copy() for k, v in synth_frames.items()}
    bad["bpq_j"]["GHOST"] = 1.0
    with pytest.raises(G.GateRejection) as e:
        load_input_frames(None, mode="synthetic", synthetic_frames=bad)
    assert e.value.code == G.E_MANIFEST_INPUT


def test_g22_duplicate_key_rejected(synth_frames):
    from analysis.loader import load_input_frames
    bad = {k: v.copy() for k, v in synth_frames.items()}
    bad["demo_j"].loc[1, "SEQN"] = bad["demo_j"].loc[0, "SEQN"]
    with pytest.raises(G.GateRejection) as e:
        load_input_frames(None, mode="synthetic", synthetic_frames=bad)
    assert e.value.code == G.E_MANIFEST_INPUT
