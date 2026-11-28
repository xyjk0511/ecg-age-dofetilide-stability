"""唯一正式入口：一个命令从四份 XPT 到结果表。

默认只跑合成数据：
    python -I -m analysis.cli --synthetic --out analysis/results

真实数据模式必须同时满足闸门合同第二节的完整引用链；任何一环缺失、
不匹配或由调用者自报，一律 GateRejection + 非零退出码，不产生任何
结果文件：
    python -I -m analysis.cli --real \
        --root-digest <修复目录外的根摘要文件> \
        --release release.json \
        --manifest data/input_manifest.json \
        --input-root data/raw \
        --stage primary \
        --out results_formal

--real 开关本身只表示"请求真实模式"，不构成放行（合同一.2）。
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

from . import gate as gate_mod
from .estimate import run_full_analysis
from .loader import load_input_frames
from .reporting import blank_templates, tables_from_results, write_results
from .spec import load_spec
from .synth import make_frames, person_with_readings

STAGES = ["primary", "secondary", "sensitivity"]


def _dep_versions():
    import numpy, pandas, scipy, pyreadstat
    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "pyreadstat": pyreadstat.__version__,
    }


def _code_files():
    spec = load_spec()
    base = Path(__file__).resolve().parent.parent
    return [{"relpath": rel, "path": base / rel}
            for rel in spec["required_code_files"]]


def _synthetic_demo_frames(spec):
    """默认合成演示集：小规模、全部入域、两协议读数相同。"""
    import numpy as np
    rng = np.random.default_rng(20261124)
    rows = []
    seqn = 900000
    for i in range(60):
        strata = 126 + (i % 4)
        psu = 1 + ((i // 4) % 2)
        rd = (120.0 + (i % 9), 75.0, 118.0, 76.0, 122.0, 74.0)
        rows.append(person_with_readings(
            seqn + i, rd, rd, rng, strata=strata, psu=psu))
    return make_frames(rows, spec)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="analysis.cli")
    ap.add_argument("--synthetic", action="store_true",
                    help="只跑合成数据（默认）")
    ap.add_argument("--real", action="store_true",
                    help="请求真实模式（需要完整放行链）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--root-digest")
    ap.add_argument("--release")
    ap.add_argument("--manifest")
    ap.add_argument("--input-root")
    ap.add_argument("--stage", default="primary", choices=STAGES)
    ap.add_argument("--spec-override", action="append", default=[],
                    help="仅合成模式有效；真实模式给了即拒绝（G10）")
    ap.add_argument("--emit-blank-templates", action="store_true")
    args = ap.parse_args(argv)
    spec = load_spec()

    if args.emit_blank_templates:
        out = blank_templates(spec, Path(args.out or "analysis/results_blank"))
        print(f"blank templates written to {out}")
        return 0

    if args.real:
        # 真实模式：完整引用链，一环断即拒绝。调用者自报凭据无效。
        try:
            if not args.release or not args.root_digest:
                raise gate_mod.GateRejection(
                    gate_mod.E_NO_RELEASE,
                    "--real requires --release and --root-digest")
            grant = gate_mod.request_grant(
                root_digest_file=args.root_digest,
                release_file=args.release,
                stage=args.stage,
                code_files=_code_files(),
                dep_versions=_dep_versions(),
                spec_overrides=args.spec_override or None)
            manifest = json.loads(
                Path(args.manifest).read_text(encoding="utf-8")) \
                if args.manifest else None
            if manifest is None:
                raise gate_mod.GateRejection(
                    gate_mod.E_NO_MANIFEST, "--real requires --manifest")
            merged = load_input_frames(
                grant, spec=spec, mode="real", manifest=manifest,
                input_root=args.input_root)
        except gate_mod.GateRejection as e:
            # 授权失败：非零退出码，不产生任何结果文件（合同六.1/2）
            print(f"GATE_REJECTED {e.code}: {e.detail}", file=sys.stderr)
            return 10
        results = run_full_analysis(merged, spec)
        tables, meta = tables_from_results(results, spec, synthetic=False)
        meta["run_id"] = grant.run_id
        out_dir = Path(args.out or spec["outputs"]["formal_dir"])
        try:
            write_results(grant, tables, meta, out_dir, mode="real")
        except gate_mod.GateRejection as e:
            print(f"GATE_REJECTED {e.code}: {e.detail}", file=sys.stderr)
            return 10
        main = results["main"]
        print(f"formal results committed to {out_dir}")
        print(f"delta={main.point_pp!r}pp CI=[{main.L!r},{main.U!r}] "
              f"decision={main.decision} status={main.status}")
        return 0

    # 合成模式（默认路径）：只读合成数据，输出带合成标记
    frames = _synthetic_demo_frames(spec)
    merged = load_input_frames(None, spec=spec, mode="synthetic",
                               synthetic_frames=frames)
    results = run_full_analysis(merged, spec)
    tables, meta = tables_from_results(results, spec, synthetic=True)
    meta["synthetic"] = True
    out_dir = Path(args.out or spec["outputs"]["result_tables_dir"])
    write_results(None, tables, meta, out_dir, mode="synthetic")
    main = results["main"]
    print(f"synthetic results written to {out_dir}")
    print(f"delta={main.point_pp!r}pp decision={main.decision} "
          f"status={main.status} disagree_n={main.disagree_n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
