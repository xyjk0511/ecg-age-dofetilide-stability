"""测试共用夹具：合成输入 + 测试专用信任根与放行链。

全部测试只用本模块生成的合成数据与凭据；不依赖项目里的真实文件
（合同七：隔离副本里所有列都来自合成数据）。从删掉缓存产物的干净
状态跑——每个夹具在 tmp_path 里重建全套凭据与输入。

python -I 下当前目录不在 sys.path，这里把仓库根加进去，
使 analysis 包可被测试模块导入。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _imports():
    from analysis.spec import load_spec
    from analysis.synth import (make_frames, manifest_for_dir,
                                person_with_readings, write_synthetic_xpt)
    from analysis.gate import sha256_file
    return load_spec, make_frames, manifest_for_dir, \
        person_with_readings, write_synthetic_xpt, sha256_file


(load_spec, make_frames, manifest_for_dir, person_with_readings,
 write_synthetic_xpt, sha256_file) = _imports()


@pytest.fixture()
def spec():
    return load_spec()


def _demo_rows(n=60, seed=20261124):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        strata = 126 + (i % 4)
        psu = 1 + ((i // 4) % 2)
        rd = (120.0 + (i % 9), 75.0, 118.0, 76.0, 122.0, 74.0)
        rows.append(person_with_readings(900000 + i, rd, rd, rng,
                                         strata=strata, psu=psu))
    return rows


@pytest.fixture()
def synth_frames(spec):
    return make_frames(_demo_rows(), spec)


@pytest.fixture()
def synth_xpt_dir(tmp_path, synth_frames, spec):
    d = tmp_path / "synth_xpt"
    paths = write_synthetic_xpt(synth_frames, d, spec)
    return {"dir": d, "paths": paths}


def _write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False),
                          encoding="utf-8")


@pytest.fixture()
def trust_root(tmp_path, spec, synth_xpt_dir):
    """测试专用信任根：prereg_seal.json、acceptance.json、
    input_manifest.json、release.json、root_digest.txt 全部在
    tmp_path 内的合成隔离根里（合同五.5：测试凭据只对纯合成隔离根
    有效）。返回 dict 含全部路径，变异时改副本后重算受影响摘要。"""
    base = tmp_path / "trust"
    base.mkdir()

    prereg_body = base / "PREREG_BODY.txt"
    prereg_body.write_text("synthetic prereg body for tests\n",
                           encoding="utf-8")
    seal = {"prereg_body_file": str(prereg_body),
            "prereg_body_sha256": sha256_file(prereg_body)}
    seal_path = base / "prereg_seal.json"
    _write_json(seal_path, seal)

    manifest = manifest_for_dir(synth_xpt_dir["paths"], spec)
    man_path = base / "input_manifest.json"
    _write_json(man_path, manifest)

    code_files = {}
    for rel in spec["required_code_files"]:
        code_files[rel] = sha256_file(ROOT / rel)
    nodeids = ["analysis/tests/test_smoke.py::test_required_list_placeholder"]
    acc = {"all_required_tests_passed": True,
           "tests_collected": len(nodeids), "tests_passed": len(nodeids),
           "test_nodeids": nodeids, "code_files": code_files}
    acc_path = base / "acceptance.json"
    _write_json(acc_path, acc)

    import platform
    import numpy, pandas, scipy, pyreadstat
    dep_versions = {
        "python": platform.python_version(),
        "numpy": numpy.__version__, "pandas": pandas.__version__,
        "scipy": scipy.__version__, "pyreadstat": pyreadstat.__version__}

    rel = {
        "run_id": "test-run-1",
        "prereg_seal_file": str(seal_path),
        "prereg_seal_sha256": sha256_file(seal_path),
        "acceptance_file": str(acc_path),
        "acceptance_sha256": sha256_file(acc_path),
        "input_manifest_file": str(man_path),
        "input_manifest_sha256": sha256_file(man_path),
        "granted_stages": ["primary", "secondary", "sensitivity"],
        "pending_items": [],
        "approved_code_files": code_files,
        "approved_dep_versions": dep_versions,
    }
    rel_path = base / "release.json"
    _write_json(rel_path, rel)
    root = base / "root_digest.txt"
    root.write_text(sha256_file(rel_path), encoding="utf-8")

    return {
        "base": base, "seal": seal_path, "prereg_body": prereg_body,
        "manifest": man_path, "manifest_obj": manifest,
        "acceptance": acc_path, "release": rel_path,
        "root_digest": root, "input_dir": synth_xpt_dir["dir"],
        "code_files": code_files,
    }


def rebind_root(trust_root):
    """放行记录内容改动后重算根摘要（模拟"引用链自洽的另一套"）。"""
    trust_root["root_digest"].write_text(
        sha256_file(trust_root["release"]), encoding="utf-8")


def write_json(path, obj):
    _write_json(path, obj)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
