"""放行闸门：GATE_CONTRACT.md（v2）第二节的完整引用链。

移植自 docs/ref_gate_p08/gate.py，只改项目专有部分（阶段名、入口、
输入清单角色）。真实模式默认拒绝；任何一环缺失、为空、不一致、
字段类型不对，或由调用者自报，一律抛 GateRejection（结构化错误码）。

闸门只验证到控制文件为止；输入文件逐项完整性核对在读取阶段进行
（合同第三节三段式：凭据预检 -> 逐项核对 -> 用同一份对象分析）。
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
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
E_PROVENANCE = "E_PROVENANCE"            # 工件缺标记/标记未知/合成标成正式/轮次不符
E_NOT_COMMITTED = "E_NOT_COMMITTED"      # 正式提交前未完成完整性验证
E_QT_UNLOCK = "E_QT_UNLOCK"              # 年龄推理缺 qt_gate 记录或 ECGDMMLD 未解锁
E_MODEL_UNAVAILABLE = "E_MODEL_UNAVAILABLE"  # 真实模型权重/源码/依赖缺失
E_MODEL_HASH = "E_MODEL_HASH"            # 真实模型源码/配置/检查点摘要缺失或不符

REQUIRED_MODEL_ARTIFACT_KEYS = (
    "model_source_sha256",
    "model_config_sha256",
    "model_checkpoint_sha256",
)

# 程序自带的未实现方案承诺阻塞清单（条目 16）：
# 凡列入此清单的阶段，在正式放行时自动以 E_STAGE_PENDING 拒绝，
# 不依赖放行记录 pending_items 显式写 blocks_stage。
# 当前方案承诺（含流程表、逐访视纳入与缺失、晨间 1.5-3h 对照、个体差值分布图、
# QT 操作检验、三档裁决与 ±2 年精度栏）均已实现，为空。
BUILTIN_BLOCKING_PROMISES: dict[str, list[dict]] = {
    "roster": [],
    "qt_gate": [],
    "age_inference": [],
    "analyze": [],
}


def hash_code_files(code_files_map: dict) -> str:
    canonical = json.dumps(
        {str(k).lower(): str(v).lower() for k, v in sorted(code_files_map.items())},
        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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
    entries: dict = field(default_factory=dict)  # role -> 封存角色/来源/文件名/大小/摘要

    def path_for(self, role: str) -> Path:
        p = self.role_to_path.get(role)
        if p is None:
            raise _fail(E_MANIFEST_ENTRY, f"role {role!r} not in manifest")
        return Path(p)


@dataclass
class Grant:
    """放行函数给出的凭据：模式标记、阶段、身份与绑定输入。"""
    mode: str                 # "synthetic" | "real"
    stage: str
    run_id: str
    binding: Optional[InputBinding]  # 合成模式下可为 None（输入由测试夹具给）
    spec_overrides_allowed: bool
    input_manifest_file: str = ""
    input_manifest_sha256: str = ""
    code_files_sha256: dict = field(default_factory=dict)
    code_digest: str = ""
    approved_model_artifacts: dict = field(default_factory=dict)
    approved_preprocess: dict = field(default_factory=dict)


def _validate_model_artifacts_map(obj) -> dict:
    """核对放行记录中模型源码/配置/检查点三项 SHA-256 摘要结构。"""
    if not isinstance(obj, dict) or not obj:
        raise _fail(E_MODEL_HASH,
                    "release lacks approved_model_artifacts map")
    out = {}
    for k in REQUIRED_MODEL_ARTIFACT_KEYS:
        v = obj.get(k)
        if not isinstance(v, str) or not v.strip():
            raise _fail(E_MODEL_HASH,
                        f"approved_model_artifacts missing/empty {k!r}")
        out[k] = v.strip().lower()
    extra = set(obj) - set(REQUIRED_MODEL_ARTIFACT_KEYS)
    if extra:
        raise _fail(E_MODEL_HASH,
                    f"unexpected keys in approved_model_artifacts: {sorted(extra)}")
    return out


def load_and_verify_model_bytes(weights_dir, model_source,
                                approved_model_artifacts: Optional[dict] = None):
    """一次性读入模型源码、配置与检查点字节并核对 SHA-256，返回同一份已核验字节供编译加载。"""
    approved = (
        _validate_model_artifacts_map(approved_model_artifacts)
        if approved_model_artifacts is not None else None
    )
    if not weights_dir or not Path(weights_dir).is_dir():
        raise _fail(E_MODEL_UNAVAILABLE,
                    f"Lima weights_dir unavailable: {weights_dir!r}")
    # 三项路径先 resolve 成绝对路径：模型源码编译时的 __file__ 必须是
    # 绝对路径（Path(__file__).as_uri() 等对相对路径报错），且读取与核验
    # 针对同一个真实文件。
    folder = Path(weights_dir).resolve()
    cfg_path = folder / "config.json"
    pth_path = folder / "model.pth"
    if not cfg_path.is_file() or not pth_path.is_file():
        raise _fail(E_MODEL_UNAVAILABLE,
                    f"missing config.json or model.pth in {folder}")
    src_path = Path(model_source) if model_source else (
        folder.parent.parent / "source" / "resnet.py")
    src_path = src_path.resolve()
    if not src_path.is_file():
        raise _fail(E_MODEL_UNAVAILABLE,
                    f"missing Lima resnet.py source at {src_path}")

    src_bytes = src_path.read_bytes()
    cfg_bytes = cfg_path.read_bytes()
    pth_bytes = pth_path.read_bytes()

    actual = {
        "model_source_sha256": hashlib.sha256(src_bytes).hexdigest().lower(),
        "model_config_sha256": hashlib.sha256(cfg_bytes).hexdigest().lower(),
        "model_checkpoint_sha256": hashlib.sha256(pth_bytes).hexdigest().lower(),
    }
    if approved is not None:
        for k in REQUIRED_MODEL_ARTIFACT_KEYS:
            if actual[k] != approved[k]:
                raise _fail(
                    E_MODEL_HASH,
                    f"{k} mismatch: expected {approved[k]} got {actual[k]}")
    return actual, src_path, src_bytes, cfg_bytes, pth_bytes


def verify_model_artifacts(weights_dir, model_source,
                           approved_model_artifacts: dict) -> dict:
    """正式加载模型前逐项核对源码、配置与检查点的 SHA-256，不一致即拒绝。"""
    approved = _validate_model_artifacts_map(approved_model_artifacts)
    actual, _, _, _, _ = load_and_verify_model_bytes(
        weights_dir, model_source, approved)
    return actual


E_PREPROCESS = "E_PREPROCESS"          # 作者预处理/复现回执绑定失败


def load_and_verify_preprocess(preprocess_path,
                               reproduction_path,
                               approved_preprocess_sha256: str,
                               model_artifacts: dict,
                               max_abs_error: float = 0.02):
    """条目 8：加载经摘要绑定的固定版作者预处理，并核对复现回执。

    - preprocess_path：作者固定版 ``ecgprep/preprocess.py`` 源文件，
      其 SHA-256 必须等于放行清单里绑定的 ``approved_preprocess_sha256``；
    - reproduction_path：作者标准答案检查复现回执 JSON，必须登记
      ``lima_validation_max_absolute_error`` 且 < ``max_abs_error``，
      并绑定当前模型三项摘要与预处理摘要；
    - 缺失、摘要不符、回执未绑定当前模型/预处理或误差超门槛，一律
      ``GateRejection(E_PREPROCESS)`` 暂停（不退回本地重实现）。

    返回 (preprocess_module_callable, preprocess_sha256)。
    """
    if not isinstance(approved_preprocess_sha256, str) or \
            not approved_preprocess_sha256.strip():
        raise _fail(E_PREPROCESS,
                    "release lacks approved_preprocess_sha256")
    want = approved_preprocess_sha256.strip().lower()
    pp = Path(preprocess_path) if preprocess_path else None
    if pp is None or not pp.is_file():
        raise _fail(E_PREPROCESS,
                    f"missing author preprocess.py at {preprocess_path!r}")
    actual = hashlib.sha256(pp.read_bytes()).hexdigest().lower()
    if actual != want:
        raise _fail(E_PREPROCESS,
                    f"preprocess.py sha256 expected {want} got {actual}")

    if reproduction_path is None or not Path(reproduction_path).is_file():
        raise _fail(E_PREPROCESS,
                    f"missing reproduction receipt at {reproduction_path!r}")
    repro = _load_json(reproduction_path, E_PREPROCESS)
    err = repro.get("lima_validation_max_absolute_error")
    if not isinstance(err, (int, float)) or isinstance(err, bool) \
            or not (float(err) < float(max_abs_error)):
        raise _fail(E_PREPROCESS,
                    f"author golden-output reproduction failed or missing: "
                    f"max_abs_error={err!r} (threshold {max_abs_error})")
    # 回执须绑定当前模型三项摘要与预处理摘要（任一不符即拒）。
    bound = repro.get("model_artifacts")
    if bound != dict(model_artifacts or {}):
        raise _fail(E_PREPROCESS,
                    "reproduction receipt model_artifacts != current model")
    bound_pp = repro.get("preprocess_sha256")
    if not isinstance(bound_pp, str) or bound_pp.strip().lower() != actual:
        raise _fail(E_PREPROCESS,
                    "reproduction receipt preprocess_sha256 != loaded preprocess")

    # 执行的代码必须就是被校验摘要的那份字节：不经文件加载器、不用 .pyc
    # 缓存。读入字节核对摘要后，用同一份字节 compile + exec 到新模块对象，
    # 规避“摘要核对后同秒等长改写 + 旧缓存”导致执行到旧版本。
    src_bytes = pp.read_bytes()
    if hashlib.sha256(src_bytes).hexdigest().lower() != actual:
        raise _fail(E_PREPROCESS,
                    "preprocess.py changed after digest verification")
    import types
    code_obj = compile(src_bytes, str(pp), "exec", dont_inherit=True)
    module = types.ModuleType("author_ecgprep_preprocess")
    module.__file__ = str(pp)
    exec(code_obj, module.__dict__)
    fn = getattr(module, "preprocess_ecg", None)
    if not callable(fn):
        raise _fail(E_PREPROCESS,
                    "author preprocess.py lacks callable preprocess_ecg")
    return fn, actual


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


def adapt_sealed_manifest(manifest: dict) -> dict:
    """登记的封存清单读取适配器（不改原封存清单）。

    同时支持：
    - 封存格式：entries[].{role, source_path, filename, bytes, sha256}
    - 既有原生格式：inputs[].{role, file, bytes, sha256}

    对封存格式逐项绑定封存角色、来源路径、运行文件名、字节数和 SHA-256，
    并严格核对字段完整性与无歧义性，不一致即抛 GateRejection。
    """
    if not isinstance(manifest, dict):
        raise _fail(E_MANIFEST_ENTRY, "manifest must be a JSON object")
    has_inputs = "inputs" in manifest
    has_entries = "entries" in manifest
    if has_inputs and has_entries:
        raise _fail(E_MANIFEST_ENTRY,
                    "manifest cannot contain both 'inputs' and 'entries'")
    if has_entries:
        raw_entries = manifest.get("entries")
        if not isinstance(raw_entries, list) or not raw_entries:
            raise _fail(E_MANIFEST_ENTRY,
                        "sealed manifest 'entries' must be a non-empty list")
        adapted = []
        seen_roles = set()
        seen_files = set()
        seen_sources = set()
        for i, e in enumerate(raw_entries):
            if not isinstance(e, dict):
                raise _fail(E_MANIFEST_ENTRY,
                            f"sealed manifest entry {i} not an object")
            role = e.get("role")
            if not isinstance(role, str) or not role.strip():
                raise _fail(E_MANIFEST_ENTRY,
                            f"sealed manifest entry {i} bad role {role!r}")
            if role in seen_roles:
                raise _fail(E_MANIFEST_ENTRY, f"duplicate role {role!r}")
            seen_roles.add(role)

            filename = e.get("filename")
            if not isinstance(filename, str) or not filename.strip():
                raise _fail(E_MANIFEST_ENTRY,
                            f"sealed manifest entry {role!r} missing/empty filename")
            if "file" in e and e.get("file") != filename:
                raise _fail(E_MANIFEST_ENTRY,
                            f"sealed manifest entry {role!r} conflicts between "
                            f"filename {filename!r} and file {e.get('file')!r}")
            norm_file = _norm_rel(filename)
            if norm_file in seen_files:
                raise _fail(E_MANIFEST_ENTRY, f"duplicate file {filename!r}")
            seen_files.add(norm_file)

            source_path = e.get("source_path")
            if not isinstance(source_path, str) or not source_path.strip():
                raise _fail(E_MANIFEST_ENTRY,
                            f"sealed manifest entry {role!r} missing/empty source_path")
            norm_src = _norm_rel(source_path)
            if norm_src in seen_sources:
                raise _fail(E_MANIFEST_ENTRY,
                            f"duplicate source_path {source_path!r}")
            seen_sources.add(norm_src)

            sha = e.get("sha256")
            if "sha256" not in e or not isinstance(sha, str) or not sha:
                raise _fail(E_MANIFEST_ENTRY,
                            f"entry {role!r} missing/empty sha256")
            nbytes = e.get("bytes")
            if not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes <= 0:
                raise _fail(E_MANIFEST_ENTRY,
                            f"entry {role!r} bad bytes {nbytes!r}")

            adapted.append({
                "role": role,
                "source_path": source_path,
                "file": filename,
                "filename": filename,
                "bytes": nbytes,
                "sha256": sha,
            })
        return {
            "manifest_format": "sealed_entries",
            "inputs": adapted,
        }

    entries = manifest.get("inputs")
    if not isinstance(entries, list) or not entries:
        raise _fail(E_MANIFEST_ENTRY, "manifest 'inputs' must be a non-empty list")
    return {
        "manifest_format": "native_inputs",
        "inputs": entries,
    }


def _validate_manifest_records(manifest: dict, input_root: os.PathLike,
                               expected_roles=None, expected_names=None):
    """核对冻结输入清单（原生 inputs[] 或封存 entries[]）并逐项核对输入文件。

    返回 (role_to_path, bound_entries)。
    """
    normalized = adapt_sealed_manifest(manifest)
    entries = normalized["inputs"]
    manifest_format = normalized["manifest_format"]
    roles = {}
    bound_entries = {}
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
            f"{role.lower()}.csv"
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
        resolved = str(path.resolve())
        roles[role] = resolved
        out[role] = resolved
        bound_entries[role] = {
            "role": role,
            "source_path": e.get("source_path", name),
            "filename": name,
            "bytes": nbytes,
            "sha256": sha.lower(),
            "resolved_path": resolved,
            "manifest_format": manifest_format,
        }
    if expected_roles is not None:
        want = set(expected_roles)
        got = set(out)
        if got != want:
            raise _fail(E_MANIFEST_INPUT,
                        f"manifest roles {sorted(got)} != required {sorted(want)}")
    return out, bound_entries


def validate_manifest(manifest: dict, input_root: os.PathLike,
                      expected_roles=None, expected_names=None) -> dict:
    """核对冻结输入清单结构并逐项核对输入文件。

    返回 {role: absolute path}。清单项结构错误、文件多/少/重/哈希空或
    不符、字节数 0 或类型不对，都拒绝。
    """
    out, _ = _validate_manifest_records(
        manifest, input_root, expected_roles=expected_roles,
        expected_names=expected_names)
    return out


# ---- 放行函数（唯一的一个；不得另设变体）----

def request_grant(*, root_digest_file, release_file, stage,
                  code_files, dep_versions=None, spec_overrides=None,
                  caller_credentials=None, _synthetic=False):
    """唯一放行入口。返回 Grant；任一边断开抛 GateRejection。"""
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
    body_fp = Path(body_path)
    if not body_fp.is_absolute():
        body_fp = Path(seal_path).resolve().parent / body_fp
    if not body_fp.is_file():
        raise _fail(E_SEAL_BODY, f"missing prereg body file: {body_path}")
    if sha256_file(body_fp) != declared_body:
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

    # 边 4：放行记录登记的清单摘要 == 清单实测（清单不存在时结构化拒绝）
    man_path = _req_str(release, "input_manifest_file", E_NO_MANIFEST)
    declared_man = _req_str(release, "input_manifest_sha256", E_MANIFEST_HASH)
    if not Path(man_path).is_file():
        raise _fail(E_NO_MANIFEST, f"missing input manifest: {man_path}")
    if sha256_file(man_path) != declared_man:
        raise _fail(E_MANIFEST_HASH, "input manifest sha256 mismatch")

    # 边 5a：执行文件集合精确相等（新增、删除、重复、替换都拒绝），
    # 且验收记录所测 code_files 必须与放行批准集合精确相等（条目 14）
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
        fp = Path(f["path"])
        if not fp.is_file():
            raise _fail(E_CODE_SET, f"missing executed file {fp}")
        actual[key] = sha256_file(fp)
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

    acc_code = acc.get("code_files")
    if not isinstance(acc_code, dict) or not acc_code:
        raise _fail(E_CODE_SET, "acceptance record lacks non-empty code_files")
    acc_code_norm = {}
    for name, sha in acc_code.items():
        k = _norm_rel(name)
        if not isinstance(sha, str) or not sha:
            raise _fail(E_CODE_SET, f"empty acceptance sha for {name!r}")
        acc_code_norm[k] = sha
    if acc_code_norm != approved_norm:
        raise _fail(E_CODE_SET,
                    "acceptance code_files != approved_code_files")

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

    # 边 6：阶段在获准阶段内，且不触及未完成项（含程序自带阻塞清单，条目 16）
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
    for item in BUILTIN_BLOCKING_PROMISES.get(stage, []):
        raise _fail(E_STAGE_PENDING,
                    f"stage {stage!r} blocked by unimplemented promise "
                    f"{item.get('name')!r}")

    # 边 7：模型源码/配置/检查点摘要绑定（age_inference 必需，其他阶段若提供也校验）
    raw_model_arts = release.get("approved_model_artifacts")
    if stage == "age_inference":
        approved_model = _validate_model_artifacts_map(raw_model_arts)
    elif raw_model_arts is not None:
        approved_model = _validate_model_artifacts_map(raw_model_arts)
    else:
        approved_model = {}

    # 边 8：作者预处理源码与复现回执摘要绑定（age_inference 必需，条目 8）。
    # approved_preprocess 记录两文件的批准路径与摘要：
    #   preprocess_file / preprocess_sha256
    #   reproduction_receipt_file / reproduction_receipt_sha256
    approved_pp = release.get("approved_preprocess")
    if stage == "age_inference":
        if not isinstance(approved_pp, dict) or not approved_pp:
            raise _fail(E_PREPROCESS,
                        "release lacks approved_preprocess map")
        for k in ("preprocess_file", "preprocess_sha256",
                  "reproduction_receipt_file",
                  "reproduction_receipt_sha256"):
            v = approved_pp.get(k)
            if not isinstance(v, str) or not v.strip():
                raise _fail(E_PREPROCESS,
                            f"approved_preprocess missing/empty {k!r}")
    elif approved_pp is not None and not isinstance(approved_pp, dict):
        raise _fail(E_PREPROCESS, "approved_preprocess must be a map")

    return Grant(
        mode="real",
        stage=stage,
        run_id=_req_str(release, "run_id", E_BAD_FIELD),
        binding=None,
        spec_overrides_allowed=False,
        input_manifest_file=str(Path(man_path).resolve()),
        input_manifest_sha256=declared_man,
        code_files_sha256=dict(actual),
        code_digest=hash_code_files(actual),
        approved_model_artifacts=approved_model,
        approved_preprocess=dict(approved_pp or {}),
    )


def synthetic_grant(*, stage="synthetic-test"):
    """合成模式凭据：只能读测试夹具给的合成对象，不能写正式目录。"""
    return Grant(mode="synthetic", stage=stage, run_id="synthetic",
                 binding=None, spec_overrides_allowed=True)


def bind_inputs(grant: Grant, manifest: dict, input_root, expected_roles,
                expected_names=None) -> Grant:
    """凭据预检通过后第二步：逐项核对输入，产出绑定路径集合。"""
    if grant.mode != "real":
        raise _fail(E_CALLER_FLAG, "bind_inputs only applies to real mode")
    mapping, bound_entries = _validate_manifest_records(
        manifest, input_root, expected_roles, expected_names=expected_names)
    return Grant(
        mode=grant.mode,
        stage=grant.stage,
        run_id=grant.run_id,
        binding=InputBinding(mapping, frozenset(mapping.values()),
                             entries=bound_entries),
        spec_overrides_allowed=False,
        input_manifest_file=grant.input_manifest_file,
        input_manifest_sha256=grant.input_manifest_sha256,
        code_files_sha256=dict(grant.code_files_sha256),
        code_digest=grant.code_digest,
        approved_model_artifacts=dict(grant.approved_model_artifacts),
        approved_preprocess=dict(grant.approved_preprocess),
    )


def check_path_bound(grant: Grant, path) -> Path:
    """读取入口核对实际传入路径属于放行绑定的输入集合（合同三.3）。"""
    p = str(Path(path).resolve())
    if grant is None or grant.binding is None or p not in grant.binding.path_set:
        raise _fail(E_PATH_BINDING,
                    f"path {path!r} is not in the granted input binding")
    return Path(p)


def check_stage_receipt(receipt: Optional[dict], *, expected_type: str,
                        mode: str, run_id: str,
                        expected_manifest_sha: str = "",
                        expected_code_digest: str = "",
                        stage_dir: Optional[os.PathLike] = None,
                        work_dir: Optional[os.PathLike] = None,
                        missing_code: str = E_STAGE) -> dict:
    """核对上游阶段回执存在、已提交且来自同一次运行（条目 3、6）。"""
    if not isinstance(receipt, dict) or not receipt:
        raise _fail(missing_code, f"missing {expected_type}")
    if receipt.get("artifact_type") != expected_type:
        raise _fail(E_PROVENANCE,
                    f"artifact_type {receipt.get('artifact_type')!r} != {expected_type!r}")
    if receipt.get("committed") is not True:
        raise _fail(E_PROVENANCE, f"{expected_type} not committed")
    if receipt.get("mode") != mode:
        raise _fail(E_PROVENANCE,
                    f"{expected_type} mode {receipt.get('mode')!r} != {mode!r}")
    if receipt.get("run_id") != run_id:
        raise _fail(E_PROVENANCE,
                    f"{expected_type} run_id {receipt.get('run_id')!r} != {run_id!r}")
    if expected_manifest_sha and \
            receipt.get("input_manifest_sha256") != expected_manifest_sha:
        raise _fail(E_PROVENANCE,
                    f"{expected_type} input_manifest_sha256 mismatch")
    if expected_code_digest and \
            receipt.get("code_digest") != expected_code_digest:
        raise _fail(E_PROVENANCE,
                    f"{expected_type} code_digest mismatch")
    # 核对上游回执摘要链
    if stage_dir is not None:
        up = receipt.get("upstream_receipts") or {}
        if not isinstance(up, dict):
            raise _fail(E_PROVENANCE, f"{expected_type} bad upstream_receipts")
        for up_type, up_sha in up.items():
            up_path = Path(stage_dir) / f"{up_type}.json"
            if not up_path.is_file():
                raise _fail(E_PROVENANCE,
                            f"missing upstream receipt {up_type} referenced by {expected_type}")
            if sha256_file(up_path) != up_sha:
                raise _fail(E_PROVENANCE,
                            f"upstream receipt {up_type} sha256 mismatch")
    # 核对回执登记的工件实测摘要
    if work_dir is not None:
        arts = receipt.get("artifacts") or {}
        if not isinstance(arts, dict):
            raise _fail(E_PROVENANCE, f"{expected_type} bad artifacts")
        for rel, sha in arts.items():
            ap = Path(work_dir) / rel
            if not ap.is_file():
                raise _fail(E_PROVENANCE,
                            f"missing artifact {rel!r} referenced by {expected_type}")
            if sha256_file(ap) != sha:
                raise _fail(E_PROVENANCE,
                            f"artifact {rel!r} sha256 mismatch")
    return receipt


def check_qt_unlock(receipt: dict, *, require_ecgdmmld_unlock: bool = True) -> None:
    """qt_gate 完成记录核对（§3.7 口径更正）：

    - 总是核对 qt_gate 完成记录存在且结构合法（结论为 unlock 或 pause）。
    - require_ecgdmmld_unlock=True 时，另要求 ECGDMMLD 结论为 unlock；
      ECGDMMLD 的有效 pause 不阻止 ECGCIPA（require_ecgdmmld_unlock=False）。
    """
    if not isinstance(receipt, dict) or not receipt:
        raise _fail(E_QT_UNLOCK, "missing qt_gate completion record")
    if receipt.get("artifact_type") != "qt_gate_receipt":
        raise _fail(E_QT_UNLOCK,
                    f"artifact_type {receipt.get('artifact_type')!r} "
                    "!= 'qt_gate_receipt'")
    conclusion = receipt.get("conclusion")
    if conclusion not in ("unlock", "pause"):
        raise _fail(E_QT_UNLOCK,
                    f"qt_gate conclusion {conclusion!r} not in ('unlock', 'pause')")
    trials = receipt.get("trials")
    if not isinstance(trials, dict) or "ecgdmmld" not in trials:
        raise _fail(E_QT_UNLOCK, "qt_gate receipt lacks ecgdmmld result")
    d = trials["ecgdmmld"]
    if not require_ecgdmmld_unlock:
        return
    if conclusion != "unlock":
        raise _fail(E_QT_UNLOCK,
                    f"qt_gate conclusion {conclusion!r} != 'unlock'")
    if d.get("status") != "estimated" or d.get("unlocked") is not True:
        raise _fail(E_QT_UNLOCK,
                    f"ecgdmmld qt_gate status {d.get('status')!r} "
                    f"unlocked {d.get('unlocked')!r} != unlock")
