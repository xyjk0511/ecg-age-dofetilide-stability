"""唯一正式入口：roster -> qt_gate -> age_inference -> analyze。

默认只跑合成数据（隔离启动方式：从项目根目录解释器以 -I 运行，
经 runpy.run_module 调起模块；这是已验证可用的方式，见
analysis/tests/test_fix1_regressions.py 的启动命令）：
    python -I -X utf8 -c "import sys,runpy;sys.path.insert(0,<项目根>);runpy.run_module('analysis.cli',run_name='__main__')" --synthetic --stage roster --work <dir>

真实模式每一阶段各自要求闸门合同第二节的完整引用链；任何一环
缺失、不匹配或由调用者自报，一律 GateRejection + 非零退出码，
不产生任何结果文件：
    python -I -X utf8 -c "import sys,runpy;sys.path.insert(0,<项目根>);runpy.run_module('analysis.cli',run_name='__main__')" --real --stage roster \
        --root-digest <根摘要文件> --release release.json \
        --manifest input_manifest.json --input-root <dir> --work <dir>

阶段链与口径（PREREG2.md §3.7 修订）：
- roster：只读结构列 + RECORDS + 发布者 SHA256SUMS，冻结名单与随机化元数据。
- qt_gate：先核对本轮 roster 回执，仅对冻结名单内记录预过滤读取 RR/QT。
- age_inference：核对本轮 roster 与 qt_gate 回执；仅 ECGDMMLD 另要求
  qt_gate 解锁（ECGDMMLD 有效暂停不阻止 ECGCIPA）；真实模式只许使用
  LimaPredictor 且逐波形核对发布者哈希，禁止降级合成预测器。
- analyze：核对本轮全套上游回执及 record_values.json 摘要，先查输出目录、
  暂存全部表与个体差值分布图，最后原子提交。
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path

import pandas as pd

from . import gate as gate_mod
from . import qtgate as qtgate_mod
from . import reporting, roster as roster_mod, summarize
from .spec import load_spec, trial_spec

STAGES = ["roster", "qt_gate", "age_inference", "analyze"]
TRIAL_CHOICES = ["all", "ecgdmmld", "ecgcipa"]


def _dep_versions():
    import numpy, pandas, scipy
    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
    }


def _code_files(spec):
    base = Path(__file__).resolve().parent.parent
    return [{"relpath": rel, "path": base / rel}
            for rel in spec["required_code_files"]]


def _norm_path(p) -> str:
    return str(Path(p).resolve()).lower()


def _current_code_digest(spec) -> str:
    cf = {f["relpath"]: gate_mod.sha256_file(f["path"])
          for f in _code_files(spec)}
    return gate_mod.hash_code_files(cf)


def _run_identity(grant, spec, mode: str) -> tuple[str, str, str]:
    """返回本轮运行的 (run_id, manifest_sha, code_digest)。"""
    if mode == "real":
        return grant.run_id, grant.input_manifest_sha256, grant.code_digest
    return "synthetic", "", _current_code_digest(spec)


def _real_grant(args, spec):
    if not args.release or not args.root_digest:
        raise gate_mod.GateRejection(
            gate_mod.E_NO_RELEASE,
            "--real requires --release and --root-digest")
    grant = gate_mod.request_grant(
        root_digest_file=args.root_digest,
        release_file=args.release,
        stage=args.stage,
        code_files=_code_files(spec),
        dep_versions=_dep_versions(),
        spec_overrides=args.spec_override or None)
    if not args.manifest:
        raise gate_mod.GateRejection(
            gate_mod.E_NO_MANIFEST, "--real requires --manifest")
    # 条目 5：命令行 --manifest 必须与放行记录批准清单为同一份文件（路径与摘要均一致）
    cli_man = Path(args.manifest)
    if not cli_man.is_file():
        raise gate_mod.GateRejection(
            gate_mod.E_NO_MANIFEST, f"manifest not found: {cli_man}")
    if _norm_path(cli_man) != _norm_path(grant.input_manifest_file):
        raise gate_mod.GateRejection(
            gate_mod.E_MANIFEST_HASH,
            f"CLI --manifest {cli_man} differs from release-approved "
            f"{grant.input_manifest_file}")
    if gate_mod.sha256_file(cli_man) != grant.input_manifest_sha256:
        raise gate_mod.GateRejection(
            gate_mod.E_MANIFEST_HASH,
            "manifest sha256 changed after precheck")
    manifest = gate_mod._load_json(cli_man, gate_mod.E_NO_MANIFEST)
    names = spec["inputs"]["manifest_entry_filenames"]
    return gate_mod.bind_inputs(grant, manifest, args.input_root,
                                spec["inputs"]["roles"], expected_names=names)


def _clinical_for_trial(grant, spec, trial, *, mode, args):
    """读临床表结构列（白名单）；qt_gate 读 QT 列另走 read_clinical_csv_filtered。"""
    tspec = trial_spec(spec, trial)
    cols = tspec["structural_columns"]
    if mode == "real":
        role = {"ecgdmmld": "ecgdmmld_clinical",
                "ecgcipa": "ecgcipa_adeg"}[trial]
        path = grant.binding.path_for(role)
        return roster_mod.read_clinical_csv(grant, path, cols, mode="real")
    path = getattr(args, f"{trial}_clinical", None)
    if path is None:
        raise gate_mod.GateRejection(
            gate_mod.E_MANIFEST_INPUT,
            f"synthetic mode needs --{trial}-clinical")
    return roster_mod.read_clinical_csv(None, path, cols, mode="synthetic")


def _records_map(grant, trial, *, mode, args):
    role = f"{trial}_records"
    if mode == "real":
        return roster_mod.load_records_table(
            grant.binding.path_for(role), mode="real", grant=grant)
    path = getattr(args, f"{trial}_records", None)
    if path is None:
        return None
    return roster_mod.load_records_table(path)


def _sums_map(grant, trial, *, mode, args):
    role = f"{trial}_sha256sums"
    if mode == "real":
        return roster_mod.load_sha256sums(
            grant.binding.path_for(role), mode="real", grant=grant)
    path = getattr(args, f"{trial}_sha256sums", None)
    if path is None:
        return None
    return roster_mod.load_sha256sums(path)


def _verify_roster_against_sums(roster_df, sums_map, trial: str):
    """核对候选实际引用的波形路径不含 medians/ 且 .hea/.dat 均在发布者 SHA256SUMS 内；
    校验表中不对应任何候选的无关条目忽略。"""
    if sums_map is None:
        return
    if roster_df.empty or "relpaths" not in roster_df.columns:
        return
    needed = []
    for rels in roster_df["relpaths"]:
        for rel in rels:
            needed.append(f"{rel}.hea")
            needed.append(f"{rel}.dat")
    roster_mod.check_wave_paths(needed)
    roster_mod.verify_wavefile_listed(needed, sums_map)


def _load_roster(grant, spec, *, mode, args):
    """名单阶段调用：两试验按结构列白名单 + RECORDS + SHA256SUMS 建名单。"""
    rosters = {}
    morning_rosters = {}
    rand_meta = {}
    sums_all = {}

    dmm_tspec = trial_spec(spec, "ecgdmmld")
    dmm = _clinical_for_trial(grant, spec, "ecgdmmld", mode=mode, args=args)
    rec = _records_map(grant, "ecgdmmld", mode=mode, args=args)
    sums = _sums_map(grant, "ecgdmmld", mode=mode, args=args)
    rosters["ecgdmmld"] = roster_mod.build_roster_ecgdmmld(
        dmm, dmm_tspec, records_map=rec)
    morning_rosters["ecgdmmld"] = roster_mod.build_roster_ecgdmmld_morning(
        dmm, dmm_tspec, records_map=rec)
    rand_meta["ecgdmmld"] = roster_mod.extract_randomized_meta(
        dmm, "ecgdmmld", dmm_tspec)
    _verify_roster_against_sums(rosters["ecgdmmld"], sums, "ecgdmmld")
    _verify_roster_against_sums(morning_rosters["ecgdmmld"], sums, "ecgdmmld")
    sums_all["ecgdmmld"] = sums

    cipa_tspec = trial_spec(spec, "ecgcipa")
    adeg = _clinical_for_trial(grant, spec, "ecgcipa", mode=mode, args=args)
    if mode == "real":
        adsl_path = grant.binding.path_for("ecgcipa_adsl")
        adsl = roster_mod.read_clinical_csv(
            grant, adsl_path, cipa_tspec["adsl_columns"], mode="real")
    else:
        if getattr(args, "ecgcipa_adsl", None) is None:
            raise gate_mod.GateRejection(
                gate_mod.E_MANIFEST_INPUT,
                "synthetic mode needs --ecgcipa-adsl")
        # 条目 18：合成模式 ADSL 同样强制白名单列读取
        adsl = roster_mod.read_clinical_csv(
            None, args.ecgcipa_adsl, cipa_tspec["adsl_columns"],
            mode="synthetic")
    rec2 = _records_map(grant, "ecgcipa", mode=mode, args=args)
    sums2 = _sums_map(grant, "ecgcipa", mode=mode, args=args)
    rosters["ecgcipa"] = roster_mod.build_roster_ecgcipa(
        adeg, adsl, cipa_tspec, records_map=rec2)
    rand_meta["ecgcipa"] = roster_mod.extract_randomized_meta(
        adeg, "ecgcipa", cipa_tspec, adsl=adsl)
    # 条目 10：CiPA 发布者校验表同样参与名单核对，缺记录即拒绝输出名单
    _verify_roster_against_sums(rosters["ecgcipa"], sums2, "ecgcipa")
    sums_all["ecgcipa"] = sums2

    return rosters, sums_all, morning_rosters, rand_meta


def _flatten_roster(r: pd.DataFrame) -> pd.DataFrame:
    flat = r.copy()
    if flat.empty:
        return pd.DataFrame(columns=[
            "trial", "subject", "period_role", "period_label", "visit",
            "point_kind", "tpt", "record_ids", "n_records",
            "relpaths", "replicates"])
    flat["record_ids"] = flat["record_ids"].apply(
        lambda x: "|".join(x) if isinstance(x, list) else str(x))
    flat["relpaths"] = flat.get("relpaths", pd.Series(
        [""] * len(flat), index=flat.index)).apply(
        lambda x: "|".join(x) if isinstance(x, list) else str(x))
    flat["replicates"] = flat.get("replicates", pd.Series(
        [""] * len(flat), index=flat.index)).apply(
        lambda x: "|".join(str(i) for i in x) if isinstance(x, list) else str(x))
    return flat


def _unflatten_roster(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"subject": str, "period_label": str, "visit": str},
                     keep_default_na=False)
    if df.empty:
        df["record_ids"] = []
        df["relpaths"] = []
        return df
    df["tpt"] = df["tpt"].astype(float)
    df["n_records"] = df["n_records"].astype(int)
    df["record_ids"] = df["record_ids"].apply(
        lambda s: [x for x in str(s).split("|") if x])
    if "relpaths" in df.columns:
        df["relpaths"] = df["relpaths"].apply(
            lambda s: [x for x in str(s).split("|") if x])
    return df


def _do_roster(grant, spec, args, *, mode):
    rosters, _, morning_rosters, rand_meta = _load_roster(
        grant, spec, mode=mode, args=args)
    out = Path(args.work)
    tables = {}
    for trial, r in rosters.items():
        tables[f"roster_{trial}.csv"] = _flatten_roster(r)
        tables[f"randomized_{trial}.csv"] = rand_meta[trial]
    tables["roster_ecgdmmld_morning.csv"] = _flatten_roster(
        morning_rosters["ecgdmmld"])

    run_id, man_sha, code_digest = _run_identity(grant, spec, mode)
    meta = {"stage": "roster", "synthetic": mode == "synthetic",
            "run_id": run_id}
    reporting.write_results(grant, tables, meta, out / "roster", mode=mode)

    artifacts = {}
    for fname in sorted(tables):
        rel = f"roster/{fname}"
        artifacts[rel] = gate_mod.sha256_file(out / rel)

    reporting.write_stage_receipt(out / "stages", {
        "artifact_type": "roster_receipt",
        "stage": "roster",
        "committed": True,
        "mode": mode,
        "run_id": run_id,
        "input_manifest_sha256": man_sha,
        "code_digest": code_digest,
        "upstream_receipts": {},
        "artifacts": artifacts,
        "trials": {t: {"groups": int(len(r)),
                       "subjects": int(r["subject"].nunique())
                       if not r.empty else 0,
                       "records": int(r["record_ids"].apply(len).sum())
                       if not r.empty else 0}
                   for t, r in rosters.items()},
    })
    return rosters


def _verify_roster_receipt(work: Path, grant, spec, mode: str) -> tuple[dict, str]:
    stage_dir = work / "stages"
    run_id, man_sha, code_digest = _run_identity(grant, spec, mode)
    rec = reporting.read_stage_receipt(stage_dir, "roster_receipt")
    gate_mod.check_stage_receipt(
        rec, expected_type="roster_receipt",
        mode=mode, run_id=run_id,
        expected_manifest_sha=man_sha,
        expected_code_digest=code_digest,
        stage_dir=stage_dir, work_dir=work,
        missing_code=gate_mod.E_STAGE)
    rec_sha = gate_mod.sha256_file(stage_dir / "roster_receipt.json")
    return rec, rec_sha


def _do_qt_gate(grant, spec, args, *, mode):
    """条目 3：先核对本轮冻结 roster 回执，读之前按名单记录编号过滤 RR/QT，不重选名单。"""
    work = Path(args.work)
    stage_dir = work / "stages"
    _, roster_rec_sha = _verify_roster_receipt(work, grant, spec, mode)

    frozen_roster = _unflatten_roster(work / "roster" / "roster_ecgdmmld.csv")
    allowed_ids = {rid for ids in frozen_roster["record_ids"] for rid in ids}

    tspec = trial_spec(spec, "ecgdmmld")
    if not getattr(args, "with_qt", False):
        raise roster_mod.TrialStopError(
            "E_ROSTER_SCHEMA",
            "qt_gate requires --with-qt to read RR/QT columns for frozen roster")
    if mode == "real":
        clin_path = grant.binding.path_for("ecgdmmld_clinical")
    else:
        if not getattr(args, "ecgdmmld_clinical", None):
            raise gate_mod.GateRejection(
                gate_mod.E_MANIFEST_INPUT,
                "synthetic qt_gate needs --ecgdmmld-clinical")
        clin_path = Path(args.ecgdmmld_clinical)

    df_qt = qtgate_mod.load_qt_clinical(
        grant, clin_path, spec, tspec, mode=mode,
        allowed_record_ids=allowed_ids)
    receipt = qtgate_mod.run_qt_gate(df_qt, frozen_roster, spec, tspec)

    run_id, man_sha, code_digest = _run_identity(grant, spec, mode)
    receipt.update({
        "stage": "qt_gate",
        "committed": True,
        "mode": mode,
        "run_id": run_id,
        "input_manifest_sha256": man_sha,
        "code_digest": code_digest,
        "upstream_receipts": {"roster_receipt": roster_rec_sha},
        "artifacts": {},
    })
    reporting.write_stage_receipt(stage_dir, receipt)
    return receipt


def _selected_trials(args) -> list[str]:
    t = getattr(args, "trials", "all") or "all"
    if t == "all":
        return ["ecgdmmld", "ecgcipa"]
    return [t]


def _check_trial_inference(rec, trial, *, mode, identity, upstream, grant, work):
    """先核对分试验回执与当前放行条件，再打开该回执绑定的唯一预测文件。"""
    run_id, manifest_sha, code_digest = identity
    gate_mod.check_stage_receipt(
        rec, expected_type=f"age_inference_receipt_{trial}", mode=mode,
        run_id=run_id, expected_manifest_sha=manifest_sha,
        expected_code_digest=code_digest)
    if (rec.get("trial") != trial or rec.get("input_manifest_sha256") != manifest_sha
            or rec.get("upstream_receipts") != upstream):
        raise gate_mod.GateRejection(gate_mod.E_PROVENANCE,
                                     f"{trial}: trial or upstream identity mismatch")
    if trial == "ecgdmmld" and rec.get("qt_ecgdmmld_unlocked") is not True:
        raise gate_mod.GateRejection(gate_mod.E_QT_UNLOCK,
                                     "ECGDMMLD inference receipt lacks QT unlock")
    expected_model = expected_pp = None
    if mode == "real":
        expected_model = grant.approved_model_artifacts
        expected_pp = grant.approved_preprocess.get("preprocess_sha256")
        if not expected_model:
            raise gate_mod.GateRejection(gate_mod.E_MODEL_HASH, "missing approved model")
        if not isinstance(expected_pp, str) or not expected_pp.strip():
            raise gate_mod.GateRejection(gate_mod.E_PREPROCESS, "missing approved preprocess")
        expected_pp = expected_pp.strip().lower()
    if "model_artifacts" not in rec or rec["model_artifacts"] != expected_model:
        raise gate_mod.GateRejection(gate_mod.E_MODEL_HASH,
                                     f"{trial}: model_artifacts mismatch")
    if "preprocess_sha256" not in rec or rec["preprocess_sha256"] != expected_pp:
        raise gate_mod.GateRejection(gate_mod.E_PREPROCESS,
                                     f"{trial}: preprocess_sha256 mismatch")
    rel = f"stages/record_values_{trial}.json"
    artifacts = rec.get("artifacts")
    path = work / rel
    if (not isinstance(artifacts, dict) or set(artifacts) != {rel}
            or not path.is_file() or gate_mod.sha256_file(path) != artifacts[rel]):
        raise gate_mod.GateRejection(gate_mod.E_PROVENANCE,
                                     f"{trial}: missing or mismatched {rel}")


def _resolve_wave_paths(wave_dir: Path, rid: str, relpath: str):
    """优先按发布者相对路径 wave_dir/<relpath>.hea/.dat 定位，兼容扁平 wave_dir/<rid>."""
    if relpath:
        p1 = wave_dir / relpath
        if p1.with_suffix(".hea").is_file() and p1.with_suffix(".dat").is_file():
            return p1.with_suffix(".hea"), p1.with_suffix(".dat")
    p2 = wave_dir / rid
    return p2.with_suffix(".hea"), p2.with_suffix(".dat")


def _do_age_inference(grant, spec, args, *, mode):
    """核对同一次运行的 roster 与 qt_gate 完成记录；
    口径更正：只有 ECGDMMLD 另要求 QT 解锁，ECGDMMLD 有效暂停不阻止 ECGCIPA。
    条目 4：真实模式只允许使用 LimaPredictor，缺权重/波形/预测数为 0 即拒且不写回执；
    打开波形前先按发布者 SHA256SUMS 逐文件核对哈希。
    """
    work = Path(args.work)
    stage_dir = work / "stages"
    identity = _run_identity(grant, spec, mode)
    run_id, man_sha, code_digest = identity

    # 先核对 qt_gate 完成记录存在且结构合法（缺则 E_QT_UNLOCK）
    qt_receipt = reporting.read_stage_receipt(stage_dir, "qt_gate_receipt")
    if qt_receipt is None:
        raise gate_mod.GateRejection(
            gate_mod.E_QT_UNLOCK, "missing qt_gate completion record")
    gate_mod.check_stage_receipt(
        qt_receipt, expected_type="qt_gate_receipt",
        mode=mode, run_id=run_id,
        expected_manifest_sha=man_sha,
        expected_code_digest=code_digest,
        stage_dir=stage_dir, work_dir=work,
        missing_code=gate_mod.E_QT_UNLOCK)
    _, roster_rec_sha = _verify_roster_receipt(work, grant, spec, mode)
    qt_rec_sha = gate_mod.sha256_file(stage_dir / "qt_gate_receipt.json")
    upstream = {"roster_receipt": roster_rec_sha, "qt_gate_receipt": qt_rec_sha}

    want_trials = _selected_trials(args)
    dmm_qt = qt_receipt.get("trials", {}).get("ecgdmmld", {})
    qt_unlocked = (qt_receipt.get("conclusion") == "unlock"
                   and dmm_qt.get("status") == "estimated" and dmm_qt.get("unlocked") is True)
    if "ecgdmmld" in want_trials:
        gate_mod.check_qt_unlock(qt_receipt, require_ecgdmmld_unlock=True)
    else:
        # 仅 ECGCIPA：要求有效 qt_gate 回执存在且属本轮，不要求 ECGDMMLD 解锁
        gate_mod.check_qt_unlock(qt_receipt, require_ecgdmmld_unlock=False)

    # 真实模式禁用合成预测器，必须先核对模型三项摘要再加载真实 LimaPredictor
    from .decode import DecodeError, decode_record, signal_qc
    from .predictor import (LimaPredictor, PredictorUnavailable,
                            SyntheticFeaturePredictor, preprocess_lima)
    verified_model = None
    author_pp_sha = None
    if mode == "real":
        bundle = gate_mod.load_and_verify_model_bytes(
            getattr(args, "weights_dir", None),
            getattr(args, "model_source", None),
            grant.approved_model_artifacts)
        verified_model = bundle[0]
        try:
            pred = LimaPredictor(
                weights_dir=getattr(args, "weights_dir", None),
                model_source=getattr(args, "model_source", None),
                expected_hashes=grant.approved_model_artifacts,
                preverified_bundle=bundle)
        except PredictorUnavailable as exc:
            raise gate_mod.GateRejection(
                gate_mod.E_MODEL_UNAVAILABLE, str(exc))
        # 条目 8：首次年龄推理前，加载经摘要绑定的固定版作者预处理并调用；
        # 核对复现回执与当前模型及预处理一致且通过 <0.02 门槛；
        # 缺失或不通过一律暂停（不退回本地重实现）。两文件路径与摘要
        # 来自放行清单 approved_preprocess（release 批准集合）。
        ap = grant.approved_preprocess
        preprocess_path = ap["preprocess_file"]
        reproduction_path = ap["reproduction_receipt_file"]
        author_preprocess, author_pp_sha = gate_mod.load_and_verify_preprocess(
            preprocess_path, reproduction_path,
            ap["preprocess_sha256"],
            grant.approved_model_artifacts)
        # 复现回执文件本身也经摘要绑定。
        repro_sha = gate_mod.sha256_file(reproduction_path)
        if repro_sha.lower() != ap["reproduction_receipt_sha256"].lower():
            raise gate_mod.GateRejection(
                gate_mod.E_PREPROCESS,
                "reproduction receipt sha256 != approved_preprocess binding")
    else:
        pred = SyntheticFeaturePredictor()

    wave_dir = getattr(args, "wave_dir", None)
    if not wave_dir or not Path(wave_dir).is_dir():
        raise gate_mod.GateRejection(
            gate_mod.E_MANIFEST_INPUT,
            f"age_inference requires existing --wave-dir, got {wave_dir!r}")
    wdir = Path(wave_dir)

    # 从冻结 roster 文件读取待推理记录（不重新选名单）
    rosters_to_run = {}
    for trial in want_trials:
        rosters_to_run[trial] = _unflatten_roster(
            work / "roster" / f"roster_{trial}.csv")
    if "ecgdmmld" in want_trials:
        morn_path = work / "roster" / "roster_ecgdmmld_morning.csv"
        if morn_path.is_file():
            rosters_to_run["ecgdmmld_morning"] = _unflatten_roster(morn_path)

    sums_by_trial = {
        "ecgdmmld": _sums_map(grant, "ecgdmmld", mode=mode, args=args),
        "ecgcipa": _sums_map(grant, "ecgcipa", mode=mode, args=args),
    }

    dec = spec["decoder"]
    values, qc = {}, {}
    verified_counts = {t: 0 for t in want_trials}
    seen_keys = set()

    for key, r in rosters_to_run.items():
        base_trial = "ecgdmmld" if key.startswith("ecgdmmld") else key
        sums_map = sums_by_trial.get(base_trial)
        if mode == "real" and not sums_map:
            raise roster_mod.TrialStopError(
                roster_mod.E_CHECKSUM, f"missing SHA256SUMS for {base_trial}")
        for _, row in r.iterrows():
            ids = row["record_ids"]
            rels = row["relpaths"] if "relpaths" in row and row["relpaths"] else [""] * len(ids)
            for rid, rel in zip(ids, rels):
                rec_key = summarize.make_record_key(base_trial, rid)
                if rec_key in seen_keys:
                    continue
                seen_keys.add(rec_key)
                hea_p, dat_p = _resolve_wave_paths(wdir, rid, rel)
                if not hea_p.is_file() or not dat_p.is_file():
                    raise roster_mod.TrialStopError(
                        "E_DECODE_FILE",
                        f"missing wave files for {rid}: {hea_p} / {dat_p}")
                # 打开/解码前逐文件核对发布者 SHA256SUMS
                if sums_map is not None and rel:
                    dups = getattr(sums_map, "duplicates", ())
                    for ext, fp in (("hea", hea_p), ("dat", dat_p)):
                        entry = f"{rel}.{ext}"
                        if entry in dups:
                            raise roster_mod.TrialStopError(
                                roster_mod.E_CHECKSUM,
                                f"duplicate sha256sums entry {entry!r}")
                        if entry not in sums_map:
                            raise roster_mod.TrialStopError(
                                roster_mod.E_CHECKSUM,
                                f"{entry!r} not in publisher SHA256SUMS")
                        actual_sha = gate_mod.sha256_file(fp)
                        if actual_sha.lower() != sums_map[entry].lower():
                            raise roster_mod.TrialStopError(
                                roster_mod.E_CHECKSUM,
                                f"wave checksum mismatch for {entry}: "
                                f"expected {sums_map[entry]} got {actual_sha}")
                if base_trial in verified_counts and key == base_trial:
                    verified_counts[base_trial] += 1
                try:
                    x, fs, names = decode_record(
                        hea_p.read_bytes(), dat_p.read_bytes(),
                        expected_fs=dec["required_fs"],
                        expected_len=dec["required_sig_len"])
                    ok, reason = signal_qc(
                        x, spec["signal_qc"]["min_ptp_mV"],
                        spec["signal_qc"]["max_abs_mV"])
                    if ok:
                        if mode == "real":
                            # 条目 8：正式路径直接调用经摘要核过的作者预处理
                            # （固定版 ecgprep/preprocess.py::preprocess_ecg），
                            # 不退回本地重实现。
                            pp = spec["preprocessing"]
                            y, _, _ = author_preprocess(
                                x, int(fs), list(names),
                                new_freq=int(pp["new_freq"]),
                                new_len=int(pp["new_len"]),
                                scale=float(pp["scale"]),
                                use_all_leads=bool(pp.get("use_all_leads", True)),
                                remove_baseline=bool(pp.get("remove_baseline", False)))
                        else:
                            y = preprocess_lima(x, fs, names, spec)
                        values[rec_key] = float(pred.predict(y))
                    qc[rec_key] = (ok, reason)
                except DecodeError as de:
                    raise roster_mod.TrialStopError(de.code, de.detail)

    # 区分“全部已检查但信号 QC 失败”（保留零完整病例报告）与“未执行推理（0 条被检查）”
    if len(qc) == 0:
        raise gate_mod.GateRejection(
            gate_mod.E_STAGE,
            "age_inference checked 0 records; refusing to commit")
    if len(values) == 0 and any(ok for ok, _ in qc.values()):
        raise gate_mod.GateRejection(
            gate_mod.E_STAGE,
            "age_inference produced 0 predicted records despite QC-passing inputs")

    # 条目 5b：按试验分别保存预测、QC 和回执，分试验推理不互相覆盖。
    per_trial = {t: {"values": {}, "qc": {}} for t in want_trials}
    for rec_key, v in values.items():
        t = rec_key.split("::", 1)[0]
        if t in per_trial:
            per_trial[t]["values"][rec_key] = v
    for rec_key, entry in qc.items():
        t = rec_key.split("::", 1)[0]
        if t in per_trial:
            per_trial[t]["qc"][rec_key] = entry
    for t in want_trials:
        if len(per_trial[t]["qc"]) == 0:
            raise gate_mod.GateRejection(
                gate_mod.E_STAGE,
                f"age_inference checked 0 records for {t!r}; refusing to commit")
    stage_dir.mkdir(parents=True, exist_ok=True)
    # 替换任一分表前撤销旧的汇总提交。只有本轮全部核对通过才重新提交。
    (stage_dir / "age_inference_receipt.json").unlink(missing_ok=True)
    for t in want_trials:
        rv_path = stage_dir / f"record_values_{t}.json"
        rv_path.write_text(json.dumps(
            per_trial[t]["values"], indent=1, ensure_ascii=False),
            encoding="utf-8")
        rv_sha = gate_mod.sha256_file(rv_path)
        receipt = {
            "artifact_type": f"age_inference_receipt_{t}",
            "stage": "age_inference",
            "committed": True,
            "mode": mode,
            "run_id": run_id,
            "input_manifest_sha256": man_sha,
            "code_digest": code_digest,
            "preprocess_sha256": author_pp_sha,
            "upstream_receipts": upstream,
            "artifacts": {f"stages/record_values_{t}.json": rv_sha},
            "trials_executed": want_trials,
            "trial": t,
            "qt_ecgdmmld_unlocked": qt_unlocked,
            "predictor": type(pred).__name__,
            "model_artifacts": verified_model,
            "records_checked": len(per_trial[t]["qc"]),
            "records_predicted": len(per_trial[t]["values"]),
            "checksum_verified_records": verified_counts,
            "qc": {k: {"ok": v[0], "reason": v[1]}
                   for k, v in per_trial[t]["qc"].items()},
        }
        reporting.write_stage_receipt(stage_dir, receipt)

    # 兼容字段：合并全部已推理试验的 record_values.json 与汇总回执
    # （供既有下游/审计按原名读取；analyze 仍逐试验校验一致）。
    # 合并 = 本轮各试验 + 磁盘上已存在的其它试验 record_values（不覆盖：
    # 同一 record 键只在值冲突时报错）。
    merged_values, merged_qc, merged_verified, artifacts = {}, {}, {}, {}
    executed = []
    for t in spec["trials"]:
        if t == "ecgdmmld" and not qt_unlocked:
            continue
        rv_other = stage_dir / f"record_values_{t}.json"
        rec_other = reporting.read_stage_receipt(
            stage_dir, f"age_inference_receipt_{t}")
        if t not in want_trials and rec_other is None and not rv_other.is_file():
            continue
        _check_trial_inference(rec_other, t, mode=mode, identity=identity,
                               upstream=upstream, grant=grant, work=work)
        artifacts.update(rec_other["artifacts"])
        for k, v in json.loads(rv_other.read_text(encoding="utf-8")).items():
            if k in merged_values and merged_values[k] != v:
                raise roster_mod.TrialStopError(
                    roster_mod.E_ROSTER_CONFLICT,
                    f"record_values key {k!r} conflicts across trials")
            merged_values[k] = v
        for k, v in (rec_other.get("qc") or {}).items():
            merged_qc[k] = (v["ok"], v["reason"])
        merged_verified[t] = rec_other["checksum_verified_records"][t]
        executed.append(t)
    merged_rv = stage_dir / "record_values.json"
    merged_rv.write_text(json.dumps(
        merged_values, indent=1, ensure_ascii=False), encoding="utf-8")
    artifacts["stages/record_values.json"] = gate_mod.sha256_file(merged_rv)
    summary_receipt = {
        "artifact_type": "age_inference_receipt",
        "stage": "age_inference",
        "committed": True,
        "mode": mode,
        "run_id": run_id,
        "input_manifest_sha256": man_sha,
        "code_digest": code_digest,
        "preprocess_sha256": author_pp_sha,
        "upstream_receipts": upstream,
        "artifacts": artifacts,
        "trials_executed": executed,
        "qt_ecgdmmld_unlocked": qt_unlocked,
        "predictor": type(pred).__name__,
        "model_artifacts": verified_model,
        "records_checked": len(merged_qc),
        "records_predicted": len(merged_values),
        "checksum_verified_records": merged_verified,
        "qc": {k: {"ok": v[0], "reason": v[1]} for k, v in merged_qc.items()},
    }
    reporting.write_stage_receipt(stage_dir, summary_receipt)
    return {"trials_executed": want_trials}


def _do_analyze(grant, spec, args, *, mode):
    """核对同轮全部上游回执及 record_values.json 摘要；
    条目 15：先查输出目录干净、全部表（含 subject_status_*.csv、
    sequence_visit_summary.csv、morning_window_control.csv）与
    个体差值分布图 PNG 一并暂存后原子提交，拒绝路径 0 残留。
    """
    work = Path(args.work)
    stage_dir = work / "stages"
    out_dir = work / "analyze"
    identity = _run_identity(grant, spec, mode)
    run_id, man_sha, code_digest = identity

    # 先查正式输出目录干净，避免任何提前落盘（条目 15）
    if mode == "real":
        reporting._check_out_dir_clean(out_dir)

    want_trials = _selected_trials(args)
    qt_receipt = reporting.read_stage_receipt(stage_dir, "qt_gate_receipt")
    if qt_receipt is None:
        raise gate_mod.GateRejection(
            gate_mod.E_QT_UNLOCK, "missing qt_gate completion record")
    gate_mod.check_stage_receipt(
        qt_receipt, expected_type="qt_gate_receipt",
        mode=mode, run_id=run_id,
        expected_manifest_sha=man_sha,
        expected_code_digest=code_digest,
        stage_dir=stage_dir, work_dir=work,
        missing_code=gate_mod.E_QT_UNLOCK)
    gate_mod.check_qt_unlock(
        qt_receipt, require_ecgdmmld_unlock=("ecgdmmld" in want_trials))

    # 条目 5b：核对汇总回执属于本轮，再按试验分别读取回执与
    # record_values，校验各试验运行身份、上游摘要、模型一致后汇总。
    summary_inf = reporting.read_stage_receipt(
        stage_dir, "age_inference_receipt")
    if summary_inf is None:
        raise gate_mod.GateRejection(
            gate_mod.E_STAGE, "missing age_inference completion record")
    gate_mod.check_stage_receipt(
        summary_inf, expected_type="age_inference_receipt",
        mode=mode, run_id=run_id,
        expected_manifest_sha=man_sha,
        expected_code_digest=code_digest,
        stage_dir=stage_dir, work_dir=work,
        missing_code=gate_mod.E_STAGE)
    inf_by_trial = {}
    _, roster_sha = _verify_roster_receipt(work, grant, spec, mode)
    upstream = {"roster_receipt": roster_sha, "qt_gate_receipt": gate_mod.sha256_file(
        stage_dir / "qt_gate_receipt.json")}
    for t in want_trials:
        rec = reporting.read_stage_receipt(
            stage_dir, f"age_inference_receipt_{t}")
        if rec is None:
            raise gate_mod.GateRejection(
                gate_mod.E_STAGE,
                f"missing age_inference completion record for {t!r}")
        _check_trial_inference(rec, t, mode=mode, identity=identity,
                               upstream=upstream, grant=grant, work=work)
        inf_by_trial[t] = rec

    # 合并各试验的预测、QC 与校验计数；缺失任一 record_values 即拒绝。
    values = {}
    qc = {}
    ver_map = {}
    for t in want_trials:
        inf = inf_by_trial[t]
        rv_path = stage_dir / f"record_values_{t}.json"
        if not rv_path.is_file():
            raise gate_mod.GateRejection(
                gate_mod.E_PROVENANCE,
                f"missing record_values_{t}.json at {rv_path}")
        for k, v in json.loads(rv_path.read_text(encoding="utf-8")).items():
            values[k] = v
        for k, v in inf.get("qc", {}).items():
            qc[k] = (v["ok"], v["reason"])
        vm = inf.get("checksum_verified_records")
        if not isinstance(vm, dict) or t not in vm:
            raise gate_mod.GateRejection(
                gate_mod.E_PROVENANCE,
                f"age_inference_receipt_{t} lacks checksum_verified_records for {t!r}")
        ver_map[t] = vm[t]

    from .stats import summarize_paired, summarize_precision

    tables = {}
    plot_callbacks = {}
    rows = []
    ind_rows = []
    flow_rows = []
    qc_rows = []
    seq_visit_dfs = []
    morning_rows = []

    for trial in want_trials:
        tspec = trial_spec(spec, trial)
        r = _unflatten_roster(work / "roster" / f"roster_{trial}.csv")
        rand_p = work / "roster" / f"randomized_{trial}.csv"
        rand_meta = pd.read_csv(rand_p, dtype=str) if rand_p.is_file() \
            else pd.DataFrame(columns=["trial", "subject",
                                       "planned_sequence", "visit"])
        all_subjs = sorted(rand_meta["subject"].dropna().astype(str).unique()) \
            if not rand_meta.empty else None

        flow, status, d, _, roster_qc = summarize.trial_pipeline(
            r, qc, values, tspec,
            extra_subjects=all_subjs,
            checksum_verified_records=ver_map.get(trial))
        s = summarize_paired(list(d.values()), spec,
                             min_n=tspec.get("min_complete_subjects", 18),
                             margin=tspec.get("margin_years", 5.0))
        # 条目 6：CiPA 单独生成描述性提示，读 min_complete_descriptive；
        # 不套 ECGDMMLD 的 18 人提示与主裁决提示。n=0/1、零方差、非有限
        # 的原有可估性说明由 summarize_paired 保留，这里只覆盖通用 2–17 人文本。
        if trial == "ecgcipa":
            min_desc = int(tspec.get("min_complete_descriptive", 10))
            # 少于 min_desc 对时无论区间能否估计都标明缺失数；
            # 不可估说明另外附上。
            if s.n < min_desc:
                miss = f"{s.n}/{min_desc} 完整，缺 {min_desc - s.n} 对"
                if s.estimable and not s.fail_reasons:
                    s.small_sample_report = miss
                elif s.small_sample_report:
                    s.small_sample_report = (
                        f"{miss}；{s.small_sample_report}")
                else:
                    s.small_sample_report = miss
            elif s.estimable and not s.fail_reasons:
                s.small_sample_report = f"{s.n}/{min_desc} 完整"
        hw, hw2, _ = summarize_precision(list(d.values()), spec)
        rows.append({"trial": trial, "contrast": "paired_D", "n": s.n,
                     "mean_years": s.mean, "sd_years": s.sd,
                     "se_years": s.se, "ci95_low_years": s.ci_low,
                     "ci95_high_years": s.ci_high,
                     "loo_mean_min_years": s.loo_min,
                     "loo_mean_max_years": s.loo_max,
                     "estimable": s.estimable,
                     "small_sample_report": s.small_sample_report,
                     "decision": s.decision if trial == "ecgdmmld" else "",
                     "halfwidth_years": hw, "halfwidth_le_2yr": hw2})
        for step, n in (("randomized_subjects", flow["randomized_subjects"]),
                        ("metadata_pairable_subjects",
                         flow["metadata_pairable_subjects"]),
                        ("candidate_records", flow["candidate_records"]),
                        ("checksum_verified_records",
                         flow["checksum_verified_records"]),
                        ("qc_passed_records", flow["qc_passed_records"]),
                        ("complete_subjects", flow["complete_subjects"])):
            flow_rows.append({"trial": trial, "step": step, "n": n,
                              "unit": "subjects" if "subjects" in step
                              else "records", "note": ""})
        qc_rows.append({"trial": trial,
                        "candidate_records": flow["candidate_records"],
                        "qc_passed": flow["qc_passed_records"],
                        "qc_failed": flow["qc_failed_records"],
                        "qc_failure_rate": (
                            flow["qc_failed_records"]
                            / flow["candidate_records"]
                            if flow["candidate_records"] else "")})
        for subj, dv in d.items():
            ind_rows.append({"trial": trial, "subject": subj,
                             "D_years": dv,
                             "exceeds_external_reference_7p2":
                                 (abs(dv) > 7.2) if math.isfinite(dv) else pd.NA})
        # 条目 15：subject_status_*.csv 放进 tables 随暂存目录原子提交；
        # 正式写表与空白模板共用同一份列定义。
        tables[f"subject_status_{trial}.csv"] = status.reindex(
            columns=reporting.TABLE_COLUMNS["subject_status.csv"])
        seq_visit_dfs.append(
            summarize.sequence_visit_table(
                status, rand_meta, trial, roster_qc=roster_qc, tspec=tspec))
        # 条目 20：§3.8 个体差值分布图 PNG 放进暂存目录原子提交
        d_snapshot = dict(d)
        t_name = trial
        plot_callbacks[f"individual_differences_{trial}.png"] = (
            lambda p, dm=d_snapshot, tn=t_name:
            reporting.render_individual_diff_plot(dm, tn, p))

        # 条目 20：ECGDMMLD 晨间 1.5–3h 时窗对照（同管线单列输出，无主裁决权）
        if trial == "ecgdmmld":
            morn_p = work / "roster" / "roster_ecgdmmld_morning.csv"
            if morn_p.is_file():
                r_morn = _unflatten_roster(morn_p)
                if not r_morn.empty:
                    morn_spec = dict(tspec,
                                     window_tpts=tspec["morning_window_tpts"])
                    _, _, d_morn, _, _ = summarize.trial_pipeline(
                        r_morn, qc, values, morn_spec,
                        extra_subjects=all_subjs)
                    sm = summarize_paired(list(d_morn.values()), spec,
                                          min_n=tspec.get("min_complete_subjects", 18),
                                          margin=tspec.get("margin_years", 5.0))
                    morning_rows.append({
                        "trial": "ecgdmmld",
                        "contrast": "morning_1p5_to_3h_paired_D",
                        "n": sm.n, "mean_years": sm.mean, "sd_years": sm.sd,
                        "se_years": sm.se, "ci95_low_years": sm.ci_low,
                        "ci95_high_years": sm.ci_high,
                        "note": "time-window control only; no primary adjudication authority",
                    })
                else:
                    morning_rows.append({
                        "trial": "ecgdmmld",
                        "contrast": "morning_1p5_to_3h_paired_D",
                        "n": 0, "mean_years": "", "sd_years": "",
                        "se_years": "", "ci95_low_years": "",
                        "ci95_high_years": "",
                        "note": "no morning window (1.5-3h) records in input",
                    })

    stat_df = pd.DataFrame(rows)
    # 条目 11：正式表与空白模板共用列定义（列名、列序一致）。
    stat_df = stat_df.reindex(
        columns=reporting.TABLE_COLUMNS["statistics.csv"])
    tables["statistics.csv"] = stat_df
    adj = stat_df.copy()
    # 条目 4a：不可估时标记留空（可空布尔），不写 False。
    mean_fin = adj["mean_years"].apply(
        lambda v: isinstance(v, (int, float)) and math.isfinite(v))
    adj["sign_positive"] = pd.array(
        [(v > 0) if f else pd.NA for v, f in zip(adj["mean_years"], mean_fin)],
        dtype="boolean")
    ci_fin = adj["ci95_low_years"].apply(
        lambda v: isinstance(v, (int, float)) and math.isfinite(v)) & \
        adj["ci95_high_years"].apply(
            lambda v: isinstance(v, (int, float)) and math.isfinite(v))
    adj["crosses_zero"] = pd.array(
        [(lo < 0 < hi) if f else pd.NA
         for lo, hi, f in zip(adj["ci95_low_years"], adj["ci95_high_years"], ci_fin)],
        dtype="boolean")
    tables["adjudication.csv"] = adj.reindex(
        columns=reporting.TABLE_COLUMNS["adjudication.csv"])
    tables["individual_differences.csv"] = pd.DataFrame(
        ind_rows).reindex(
        columns=reporting.TABLE_COLUMNS["individual_differences.csv"])
    tables["flow_table.csv"] = pd.DataFrame(flow_rows).reindex(
        columns=reporting.TABLE_COLUMNS["flow_table.csv"])
    tables["qc_summary.csv"] = pd.DataFrame(qc_rows).reindex(
        columns=reporting.TABLE_COLUMNS["qc_summary.csv"])
    tables["sequence_visit_summary.csv"] = (
        pd.concat(seq_visit_dfs, ignore_index=True)
        if seq_visit_dfs else pd.DataFrame(
            columns=reporting.TABLE_COLUMNS["sequence_visit_summary.csv"])
    ).reindex(columns=reporting.TABLE_COLUMNS["sequence_visit_summary.csv"])
    tables["morning_window_control.csv"] = pd.DataFrame(
        morning_rows).reindex(
        columns=reporting.TABLE_COLUMNS["morning_window_control.csv"])
    # QT 操作检验表（§3.7）
    qt_rows = []
    if qt_receipt and "trials" in qt_receipt:
        for trial, td in qt_receipt["trials"].items():
            # 条目 14：结论列按试验写各自口径——ECGDMMLD 写自身 unlock/pause；
            # CiPA 无方向门槛，按冻结设计写 not_applicable，不复制顶层结论。
            if trial == "ecgdmmld":
                concl = ("unlock" if td.get("unlocked") is True else "pause")
            else:
                concl = "not_applicable"
            qt_rows.append({
                "trial": trial, "n_pairs": td.get("n_pairs"),
                "mean_ms": td.get("mean_ms"), "sd_ms": td.get("sd_ms"),
                "se_ms": td.get("se_ms"), "ci95_low_ms": td.get("ci_low_ms"),
                "ci95_high_ms": td.get("ci_high_ms"),
                "status": td.get("status"), "unlocked": td.get("unlocked"),
                "conclusion": concl})
    tables["qt_gate.csv"] = pd.DataFrame(qt_rows).reindex(
        columns=reporting.TABLE_COLUMNS["qt_gate.csv"])
    meta = {"stage": "analyze", "synthetic": mode == "synthetic",
            "run_id": run_id}
    if mode == "real":
        meta["model_artifacts"] = grant.approved_model_artifacts
    reporting.write_results(grant, tables, meta, out_dir, mode=mode,
                            plot_callbacks=plot_callbacks)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="analysis.cli")
    ap.add_argument("--synthetic", action="store_true",
                    help="只跑合成数据（默认）")
    ap.add_argument("--real", action="store_true",
                    help="请求真实模式（需要完整放行链）")
    ap.add_argument("--stage", required=True, choices=STAGES)
    ap.add_argument("--work", required=True,
                    help="工作/输出目录（各阶段完成记录与子目录）")
    ap.add_argument("--trials", default="all", choices=TRIAL_CHOICES,
                    help="目标试验：all / ecgdmmld / ecgcipa")
    ap.add_argument("--root-digest")
    ap.add_argument("--release")
    ap.add_argument("--manifest")
    ap.add_argument("--input-root")
    ap.add_argument("--weights-dir", default=None,
                    help="真实 Lima 权重目录（含 config.json 与 model.pth）")
    ap.add_argument("--model-source", default=None,
                    help="真实 Lima resnet.py 路径")
    ap.add_argument("--spec-override", action="append", default=[])
    ap.add_argument("--emit-blank-templates", action="store_true")
    # 合成输入路径（真实模式一律用绑定清单，不用这些）
    ap.add_argument("--ecgdmmld-clinical")
    ap.add_argument("--ecgdmmld-records")
    ap.add_argument("--ecgdmmld-sha256sums")
    ap.add_argument("--ecgcipa-clinical")
    ap.add_argument("--ecgcipa-adsl")
    ap.add_argument("--ecgcipa-records")
    ap.add_argument("--ecgcipa-sha256sums")
    ap.add_argument("--wave-dir")
    ap.add_argument("--with-qt", action="store_true",
                    help="qt_gate 阶段读 RR/QT 列（只对冻结名单记录）")
    args = ap.parse_args(argv)
    spec = load_spec()
    mode = "real" if args.real else "synthetic"
    try:
        if args.real and args.emit_blank_templates:
            raise gate_mod.GateRejection(
                gate_mod.E_SPEC_OVERRIDE,
                "--emit-blank-templates is forbidden in --real mode")
        grant = None
        if args.real:
            grant = _real_grant(args, spec)
        if args.emit_blank_templates:
            reporting.blank_templates(spec, Path(args.work) / "blank")
            print(f"blank templates written to {args.work}/blank")
            return 0
        if args.stage == "roster":
            _do_roster(grant, spec, args, mode=mode)
        elif args.stage == "qt_gate":
            _do_qt_gate(grant, spec, args, mode=mode)
        elif args.stage == "age_inference":
            _do_age_inference(grant, spec, args, mode=mode)
        elif args.stage == "analyze":
            _do_analyze(grant, spec, args, mode=mode)
    except gate_mod.GateRejection as e:
        print(f"GATE_REJECTED {e.code}: {e.detail}", file=sys.stderr)
        return 10
    except roster_mod.TrialStopError as e:
        print(f"TRIAL_STOP {e.code}: {e.detail}", file=sys.stderr)
        return 11
    print(f"stage {args.stage} done ({mode})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
