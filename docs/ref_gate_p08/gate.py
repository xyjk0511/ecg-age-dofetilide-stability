"""放行闸门：GATE_CONTRACT.md 第二节的完整引用链。

真实模式默认拒绝；任何一环缺失、为空、不一致、字段类型不对，
或由调用者自报，一律抛 GateRejection（结构化错误码），退出码见 cli.py。

闸门只验证到控制文件为止；输入文件逐项完整性核对在读取阶段进行
（GATE_CONTRACT 第三节三段式：凭据预检 -> 逐项核对 -> 用同一份对象分析）。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# 结构化错误码（断言用，不靠匹配中文报错文字）
E_NO_RELEASE = "E_NO_RELEASE"            # G2：只给开关没有放行记录
E_ROOT_MISMATCH = "E_ROOT_MISMATCH"      # G3：放行记录摘要不等于根摘要
E_SEAL_MISSING = "E_SEAL_MISSING"        # G3：缺预注册封存
E_SEAL_HASH = "E_SEAL_HASH"              # G3：封存摘要与放行记录不符
E_SEAL_BODY = "E_SEAL_BODY"              # G3：封存登记的正文摘要不等于正文实测
E_NO_ACCEPTANCE = "E_NO_ACCEPTANCE"      # G4：缺验收记录
E_ACC_HASH = "E_ACC_HASH"                # G4：验收记录摘要与放行记录不符
E_ACC_SELF_SERVED = "E_ACC_SELF_SERVED"  # G4：验收记录自报摘要
E_NO_MANIFEST = "E_NO_MANIFEST"          # G7：缺冻结输入清单
E_MANIFEST_HASH = "E_MANIFEST_HASH"      # G8：清单摘要与放行记录不符
E_CODE_SET = "E_CODE_SET"                # G5：执行文件集合与获准集合不精确相等
E_DEP_VERSION = "E_DEP_VERSION"          # G5：解释器或依赖版本与记录不符
E_STAGE = "E_STAGE"                      # 请求阶段不在获准阶段内
E_STAGE_PENDING = "E_STAGE_PENDING"      # 阶段涉及未完成项/待作者决定
E_BAD_FIELD = "E_BAD_FIELD"              # 布尔/计数字段类型不对或字段缺失
E_SPEC_OVERRIDE = "E_SPEC_OVERRIDE"      # G10：真实模式下给了规格覆盖
E_CALLER_FLAG = "E_CALLER_FLAG"          # 调用者自报的放行凭据
E_MANIFEST_ENTRY = "E_MANIFEST_ENTRY"    # 清单项结构错误
E_MANIFEST_INPUT = "E_MANIFEST_INPUT"    # 输入与清单不符（多/少/重/哈希/字节）
E_MANIFEST_PATH = "E_MANIFEST_PATH"      # 清单含 .. 或绝对路径
E_PATH_BINDING = "E_PATH_BINDING"        # G15：解析的路径不是已核对路径
E_OUTPUT_DIRTY = "E_OUTPUT_DIRTY"        # G12：正式输出目录有预先存在的文件
E_PROVENANCE = "E_PROVENANCE"            # 工件缺标记/标记未知/合成标成正式
E_NOT_COMMITTED = "E_NOT_COMMITTED"      # 正式提交前未完成完整性验证


class GateRejection(Exception):
    """授权或完整性失败：终止正式运行（合同第六节第一类失败）。"""

    def __init__(self, code: str, detail: str = ""):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


def _fail(code: str, detail: str) -> "GateRejection":
    return GateRejection(code, detail)


def sha256_file(path: os.PathLike) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: os.PathLike, code: str) -> dict:
    p = Path(path)
    if not p.is_file():
        raise _fail(code, f"missing file: {p}")
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise _fail(code, f"unreadable JSON {p}: {exc}")
    if not isinstance(obj, dict) or not obj:
        raise _fail(code, f"not a non-empty JSON object: {p}")
    return obj


def _req_str(obj: dict, key: str, code: str) -> str:
    v = obj.get(key)
    if not isinstance(v, str) or not v:
        raise _fail(code if v is None else E_BAD_FIELD,
                    f"field {key!r} must be a non-empty string, got {v!r}")
    return v


def _req_bool_true(obj: dict, key: str) -> None:
    v = obj.get(key)
    if v is not True:  # JSON 布尔 true；字符串 "true"/"false"、1、缺省都拒绝
        raise _fail(E_BAD_FIELD,
                    f"field {key!r} must be JSON boolean true, got {v!r}")


def _req_int(obj: dict, key: str) -> int:
    v = obj.get(key)
    if not isinstance(v, int) or isinstance(v, bool):
        raise _fail(E_BAD_FIELD,
                    f"field {key!r} must be a non-boolean integer, got {v!r}")
    return v


@dataclass
class InputBinding:
    """一次放行绑定的输入集合；读取入口只准打开这里登记过的路径。"""
    role_to_path: dict  # role -> absolute normalized path
    path_set: frozenset

    def path_for(self, role: str) -> Path:
        p = self.role_to_path.get(role)
        if p is None:
            raise _fail(E_MANIFEST_ENTRY, f"role {role!r} not in manifest")
        return Path(p)


@dataclass
class Grant:
    """放行函数给出的凭据：模式标记、阶段、绑定输入。"""
    mode: str                 # "synthetic" | "real"
    stage: str
    run_id: str
    binding: Optional[InputBinding]  # 合成模式下可为 None（输入由测试夹具给）
    spec_overrides_allowed: bool


# ---- 清单规范化与输入逐项核对（合同第三节第 2 条）----

def _norm_rel(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise _fail(E_MANIFEST_ENTRY, f"bad manifest name {name!r}")
    if os.path.isabs(name) or (len(name) > 1 and name[1] == ":"):
        raise _fail(E_MANIFEST_PATH, f"absolute path in manifest: {name!r}")
    parts = []
    for seg in name.replace("\\", "/").split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            raise _fail(E_MANIFEST_PATH, f"'..' in manifest: {name!r}")
        parts.append(seg.lower())  # Windows 不区分大小写，先规范化再比
    if not parts:
        raise _fail(E_MANIFEST_ENTRY, f"empty name in manifest: {name!r}")
    return "/".join(parts)


def validate_manifest(manifest: dict, input_root: os.PathLike,
                      expected_roles=None, expected_names=None) -> dict:
    """核对冻结输入清单结构并逐项核对输入文件。

    返回 {role: absolute path}。清单项结构错误、文件多/少/重/哈希空或
    不符、字节数 0 或类型不对，都拒绝。
    """
    entries = manifest.get("inputs")
    if not isinstance(entries, list) or not entries:
        raise _fail(E_MANIFEST_ENTRY, "manifest 'inputs' must be a non-empty list")
    roles = {}
    seen_norm = set()
    out = {}
    root = Path(input_root)
    for i, e in enumerate(entries):
        if not isinstance(e, dict):
            raise _fail(E_MANIFEST_ENTRY, f"manifest entry {i} not an object")
        role = e.get("role")
        if not isinstance(role, str) or not role:
            raise _fail(E_MANIFEST_ENTRY, f"manifest entry {i} bad role {role!r}")
        if role in roles:
            raise _fail(E_MANIFEST_ENTRY, f"duplicate role {role!r}")
        name = e.get("file")
        norm = _norm_rel(name)
        if norm in seen_norm:
            raise _fail(E_MANIFEST_ENTRY, f"duplicate file {name!r}")
        seen_norm.add(norm)
        # 同一编号对应两个文件名 / 编号与文件名矛盾：角色-文件名映射
        # 来自规格（不来自清单自报，合同四.1）
        declared_base = norm.rsplit("/", 1)[-1]
        expected_base = expected_names.get(role) if expected_names else \
            f"{role.lower()}.xpt"
        if declared_base != expected_base:
            raise _fail(E_MANIFEST_ENTRY,
                        f"role {role!r} conflicts with file name {name!r}")
        sha = e.get("sha256")
        if "sha256" not in e or not isinstance(sha, str) or not sha:
            raise _fail(E_MANIFEST_ENTRY, f"entry {role!r} missing/empty sha256")
        nbytes = e.get("bytes")
        if not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes <= 0:
            raise _fail(E_MANIFEST_ENTRY, f"entry {role!r} bad bytes {nbytes!r}")
        path = root.joinpath(*norm.split("/"))
        if not path.is_file():
            raise _fail(E_MANIFEST_INPUT, f"input missing: {name!r}")
        actual_size = path.stat().st_size
        if actual_size != nbytes:
            raise _fail(E_MANIFEST_INPUT,
                        f"{name!r} bytes expected {nbytes} got {actual_size}")
        actual_sha = sha256_file(path)
        if actual_sha.lower() != sha.lower():
            raise _fail(E_MANIFEST_INPUT,
                        f"{name!r} sha256 expected {sha} got {actual_sha}")
        roles[role] = str(path.resolve())
        out[role] = str(path.resolve())
    if expected_roles is not None:
        want = set(expected_roles)
        got = set(out)
        if got != want:
            raise _fail(E_MANIFEST_INPUT,
                        f"manifest roles {sorted(got)} != required {sorted(want)}")
    return out


# ---- 放行函数（唯一的一个；不得另设变体）----

def request_grant(*, root_digest_file, release_file, stage,
                  code_files, dep_versions=None, spec_overrides=None,
                  caller_credentials=None, _synthetic=False):
    """唯一放行入口。返回 Grant；任一边断开抛 GateRejection。

    参数：
      root_digest_file: 根摘要文件（修复目录之外由作者保存；测试用测试专用根）
      release_file:     放行记录 release.json
      stage:            请求的阶段名
      code_files:       当前执行文件集合（相对放行记录登记的同一基目录的路径）
      dep_versions:     实际解释器与依赖版本 {name: version}
      spec_overrides:   真实模式下必须为 None 或 {}（G10）
      caller_credentials: 调用者自报凭据；必须 None，否则拒绝（合同一.2）
    """
    if caller_credentials is not None:
        raise _fail(E_CALLER_FLAG, "caller-supplied credentials are not a grant")
    if spec_overrides:
        raise _fail(E_SPEC_OVERRIDE,
                    "spec overrides are only valid in synthetic mode")

    rel_path = Path(release_file)
    if not rel_path.is_file():
        raise _fail(E_NO_RELEASE, f"no release record at {rel_path}")
    release = _load_json(rel_path, E_NO_RELEASE)

    # 边 1：放行记录实测摘要 == 根摘要
    root_path = Path(root_digest_file)
    if not root_path.is_file():
        raise _fail(E_NO_RELEASE, f"no root digest at {root_path}")
    root_digest = root_path.read_text(encoding="utf-8").strip()
    if not root_digest:
        raise _fail(E_NO_RELEASE, "empty root digest")
    if sha256_file(rel_path) != root_digest:
        raise _fail(E_ROOT_MISMATCH, "release file sha256 != root digest")

    # 边 2：放行记录登记的封存摘要 == prereg_seal.json 实测；
    #       封存登记的正文摘要 == 预注册正文实测
    seal_path = _req_str(release, "prereg_seal_file", E_SEAL_MISSING)
    seal = _load_json(seal_path, E_SEAL_MISSING)
    declared_seal = _req_str(release, "prereg_seal_sha256", E_SEAL_HASH)
    if sha256_file(seal_path) != declared_seal:
        raise _fail(E_SEAL_HASH, "prereg_seal.json sha256 mismatch")
    body_path = _req_str(seal, "prereg_body_file", E_SEAL_BODY)
    declared_body = _req_str(seal, "prereg_body_sha256", E_SEAL_BODY)
    if sha256_file(body_path) != declared_body:
        raise _fail(E_SEAL_BODY, "prereg body sha256 mismatch")

    # 边 3：放行记录登记的验收记录摘要 == 验收记录实测；
    #       验收记录不得自报摘要
    acc_path = _req_str(release, "acceptance_file", E_NO_ACCEPTANCE)
    if "acceptance_sha256" not in release:
        raise _fail(E_ACC_HASH, "release lacks acceptance_sha256")
    acc = _load_json(acc_path, E_NO_ACCEPTANCE)
    if "acceptance_sha256" in acc or "self_sha256" in acc:
        raise _fail(E_ACC_SELF_SERVED,
                    "acceptance record must not carry its own digest")
    declared_acc = _req_str(release, "acceptance_sha256", E_ACC_HASH)
    if sha256_file(acc_path) != declared_acc:
        raise _fail(E_ACC_HASH, "acceptance record sha256 mismatch")

    # 验收记录字段类型与语义（合同二.5 与 G6）
    _req_bool_true(acc, "all_required_tests_passed")
    n_collected = _req_int(acc, "tests_collected")
    n_passed = _req_int(acc, "tests_passed")
    if n_collected <= 0 or n_passed < n_collected:
        raise _fail(E_BAD_FIELD,
                    f"acceptance counts invalid: collected={n_collected} "
                    f"passed={n_passed}")
    nodeids = acc.get("test_nodeids")
    if not isinstance(nodeids, list) or not nodeids or \
            not all(isinstance(x, str) and x for x in nodeids):
        raise _fail(E_BAD_FIELD, "acceptance test_nodeids must be non-empty list")
    if len(set(nodeids)) != len(nodeids):
        raise _fail(E_BAD_FIELD, "duplicate nodeids in acceptance record")

    # 边 4：放行记录登记的清单摘要 == 清单实测（清单结构在读取阶段核对）
    man_path = _req_str(release, "input_manifest_file", E_NO_MANIFEST)
    declared_man = _req_str(release, "input_manifest_sha256", E_MANIFEST_HASH)
    if sha256_file(man_path) != declared_man:
        raise _fail(E_MANIFEST_HASH, "input manifest sha256 mismatch")

    # 边 5a：执行文件集合精确相等（新增、删除、重复、替换都拒绝）
    approved = release.get("approved_code_files")
    if not isinstance(approved, dict) or not approved:
        raise _fail(E_CODE_SET, "release lacks approved_code_files map")
    approved_names = list(approved.keys())
    if len(set(approved_names)) != len(approved_names):
        raise _fail(E_CODE_SET, "duplicate approved file names")
    actual = {}
    for f in code_files:
        key = _norm_rel(str(f["relpath"]))
        if key in actual:
            raise _fail(E_CODE_SET, f"duplicate executed file {key!r}")
        actual[key] = sha256_file(f["path"])
    approved_norm = {}
    for name, sha in approved.items():
        k = _norm_rel(name)
        if k in approved_norm:
            raise _fail(E_CODE_SET, f"duplicate approved name {name!r}")
        if not isinstance(sha, str) or not sha:
            raise _fail(E_CODE_SET, f"empty approved sha for {name!r}")
        approved_norm[k] = sha
    if set(actual) != set(approved_norm):
        raise _fail(E_CODE_SET,
                    f"executed set {sorted(actual)} != approved set "
                    f"{sorted(approved_norm)}")
    for k, sha in approved_norm.items():
        if actual[k] != sha:
            raise _fail(E_CODE_SET, f"code file {k!r} sha256 mismatch")

    # 边 5b：解释器与关键依赖实际版本与记录相符
    if dep_versions is not None:
        approved_deps = release.get("approved_dep_versions")
        if not isinstance(approved_deps, dict) or not approved_deps:
            raise _fail(E_DEP_VERSION, "release lacks approved_dep_versions")
        for name, want in approved_deps.items():
            if not isinstance(want, str) or not want:
                raise _fail(E_DEP_VERSION, f"bad approved version for {name!r}")
            got = dep_versions.get(name)
            if got != want:
                raise _fail(E_DEP_VERSION,
                            f"dependency {name!r} expected {want!r} got {got!r}")
        extra = set(dep_versions) - set(approved_deps)
        if extra:
            raise _fail(E_DEP_VERSION, f"unapproved dependency entries {sorted(extra)}")

    # 边 6：阶段在获准阶段内，且不触及未完成项
    stages = release.get("granted_stages")
    if not isinstance(stages, list) or not all(isinstance(s, str) and s for s in stages):
        raise _fail(E_STAGE, "release lacks granted_stages list")
    if stage not in stages:
        raise _fail(E_STAGE, f"stage {stage!r} not granted")
    pending = release.get("pending_items")
    if not isinstance(pending, list):
        raise _fail(E_BAD_FIELD, "release pending_items must be a list")
    for item in pending:
        if isinstance(item, dict) and item.get("blocks_stage") == stage:
            raise _fail(E_STAGE_PENDING,
                        f"stage {stage!r} blocked by pending item "
                        f"{item.get('name')!r}")

    return Grant(mode="real", stage=stage,
                 run_id=_req_str(release, "run_id", E_BAD_FIELD),
                 binding=None, spec_overrides_allowed=False)


def synthetic_grant(*, stage="synthetic-test"):
    """合成模式凭据：只能读测试夹具给的合成对象，不能写正式目录。"""
    return Grant(mode="synthetic", stage=stage, run_id="synthetic",
                 binding=None, spec_overrides_allowed=True)


def bind_inputs(grant: Grant, manifest: dict, input_root, expected_roles) -> Grant:
    """凭据预检通过后第二步：逐项核对输入，产出绑定路径集合。"""
    if grant.mode != "real":
        raise _fail(E_CALLER_FLAG, "bind_inputs only applies to real mode")
    names = None
    try:
        from .spec import load_spec
        names = load_spec()["inputs"]["manifest_entry_filenames"]
    except Exception:
        pass
    mapping = validate_manifest(manifest, input_root, expected_roles,
                                expected_names=names)
    return Grant(mode=grant.mode, stage=grant.stage, run_id=grant.run_id,
                 binding=InputBinding(mapping, frozenset(mapping.values())),
                 spec_overrides_allowed=False)
