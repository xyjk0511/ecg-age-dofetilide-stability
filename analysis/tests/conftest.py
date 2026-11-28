"""测试共用夹具：合成输入 + 测试专用信任根与放行链。

全部测试只用本模块生成的合成数据与凭据；不依赖任何真实文件
（合同七：隔离副本里所有数据都来自合成）。每个夹具在 tmp_path
里重建全套凭据与输入，不因缓存存在而跳过重建。

python -I 下当前目录不在 sys.path，这里把仓库根加进去。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.gate import sha256_file
from analysis.spec import load_spec
from analysis import synth

SPEC = load_spec()


@pytest.fixture()
def spec():
    return load_spec()


def _write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False),
                          encoding="utf-8")


def write_json(path, obj):
    _write_json(path, obj)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------- 合成临床数据 ----------

DMM_SUBJECTS = [str(s) for s in range(101, 121)]   # 20 人
CIPA_SUBJECTS = [str(s) for s in range(201, 211)]  # Part2 10 人


@pytest.fixture()
def dmm_clinical():
    return synth.dmmld_clinical_rows(DMM_SUBJECTS)


@pytest.fixture()
def cipa_adeg():
    return synth.cipa_adeg_rows(CIPA_SUBJECTS)


@pytest.fixture()
def cipa_adsl():
    return synth.cipa_adsl_rows(CIPA_SUBJECTS)


@pytest.fixture()
def synth_inputs(tmp_path, dmm_clinical, cipa_adeg, cipa_adsl, spec):
    """把合成输入落到 tmp_path，并建输入清单 + 信任根。"""
    inp = tmp_path / "inputs"
    inp.mkdir()
    dmm_csv = inp / "ecgdmmld_clinical.csv"
    dmm_clinical.to_csv(dmm_csv, index=False)
    adeg_csv = inp / "ecgcipa_adeg.csv"
    cipa_adeg.to_csv(adeg_csv, index=False)
    adsl_csv = inp / "ecgcipa_adsl.csv"
    cipa_adsl.to_csv(adsl_csv, index=False)

    dmm_ids = dmm_clinical["EGREFID"].tolist()
    cipa_ids = sorted(set(cipa_adeg["EGREFID"]) - {""})
    dmm_rec, dmm_waves, dmm_sums = synth.records_and_sums(
        dmm_ids, prefix="raw/dmm")
    cipa_rec, cipa_waves, cipa_sums = synth.records_and_sums(
        cipa_ids, prefix="raw/cipa")
    dmm_rec_csv = inp / "ecgdmmld_records.csv"
    dmm_rec.to_csv(dmm_rec_csv, index=False)
    cipa_rec_csv = inp / "ecgcipa_records.csv"
    cipa_rec.to_csv(cipa_rec_csv, index=False)
    dmm_sums_txt = inp / "ecgdmmld_sha256sums.txt"
    dmm_sums_txt.write_text(dmm_sums, encoding="utf-8")
    cipa_sums_txt = inp / "ecgcipa_sha256sums.txt"
    cipa_sums_txt.write_text(cipa_sums, encoding="utf-8")
    spec_copy = inp / "spec_copy.json"
    spec_copy.write_text(json.dumps(spec), encoding="utf-8")

    wave_dir = tmp_path / "waves"
    wave_dir.mkdir()
    for name, b in {**dmm_waves, **cipa_waves}.items():
        (wave_dir / Path(name).name).write_bytes(b)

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
    return {"input_dir": inp, "wave_dir": wave_dir,
            "dmm_csv": dmm_csv, "adeg_csv": adeg_csv, "adsl_csv": adsl_csv,
            "dmm_rec_csv": dmm_rec_csv, "cipa_rec_csv": cipa_rec_csv,
            "dmm_sums_txt": dmm_sums_txt, "cipa_sums_txt": cipa_sums_txt,
            "spec_copy": spec_copy, "manifest": manifest,
            "dmm_waves": dmm_waves, "cipa_waves": cipa_waves}


@pytest.fixture()
def trust_root(tmp_path, synth_inputs, spec):
    """测试专用信任根（合同五.5：只对纯合成隔离根有效）。"""
    base = tmp_path / "trust"
    base.mkdir()
    prereg_body = base / "PREREG_BODY.txt"
    prereg_body.write_text("synthetic prereg body for tests\n",
                           encoding="utf-8")
    seal = {"prereg_body_file": str(prereg_body),
            "prereg_body_sha256": sha256_file(prereg_body)}
    seal_path = base / "prereg_seal.json"
    _write_json(seal_path, seal)
    man_path = base / "input_manifest.json"
    _write_json(man_path, synth_inputs["manifest"])

    code_files = {rel: sha256_file(ROOT / rel)
                  for rel in spec["required_code_files"]}
    nodeids = ["analysis/tests/test_smoke.py::test_smoke_placeholder"]
    acc = {"all_required_tests_passed": True,
           "tests_collected": len(nodeids),
           "tests_passed": len(nodeids),
           "test_nodeids": nodeids,
           "code_files": code_files}
    acc_path = base / "acceptance.json"
    _write_json(acc_path, acc)

    # 构造测试专用的无训练参数合成模型替身文件，并真实计算三项 SHA-256（不用 1/2/3 重复占位）
    stub_dir = base / "stub_model"
    weights_dir = stub_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    model_source = stub_dir / "resnet.py"
    model_source.write_text(
        "import torch\n"
        "import torch.nn as nn\n"
        "class ResNet1d(nn.Module):\n"
        "    def __init__(self, input_dim, blocks_dim, n_classes, kernel_size, dropout_rate):\n"
        "        super().__init__()\n"
        "    def forward(self, x):\n"
        "        lead = x[:, 1, :]\n"
        "        return (lead.max(dim=1).values - lead.min(dim=1).values).unsqueeze(1)\n",
        encoding="utf-8",
    )
    cfg_path = weights_dir / "config.json"
    cfg_path.write_text(
        json.dumps({
            "seq_length": 4096,
            "net_filter_size": [64],
            "net_seq_lengh": [4096],
            "kernel_size": 17,
            "dropout_rate": 0.0,
        }),
        encoding="utf-8",
    )
    pth_path = weights_dir / "model.pth"
    import importlib.util as _ilu
    if _ilu.find_spec("torch") is not None:
        import torch
        torch.save({"model": {}, "tag": "conftest-synthetic-stub"}, str(pth_path))
    else:
        pth_path.write_bytes(b"synthetic-checkpoint-stub-v1\n")

    model_artifacts = {
        "model_source_sha256": sha256_file(model_source),
        "model_config_sha256": sha256_file(cfg_path),
        "model_checkpoint_sha256": sha256_file(pth_path),
    }

    # 条目 8：测试用替身作者预处理（固定版 preprocess_ecg）与复现回执。
    pp_path = base / "author" / "preprocess.py"
    pp_path.parent.mkdir(parents=True, exist_ok=True)
    pp_path.write_text(
        "def preprocess_ecg(x, fs, names, new_freq=400, new_len=4096,"
        " scale=2.0, use_all_leads=True, remove_baseline=False):\n"
        "    import numpy as np\n"
        "    y = np.asarray(x, dtype=float) * scale\n"
        "    return y[:, :new_len], fs, list(names)\n",
        encoding="utf-8")
    repro = {
        "lima_validation_max_absolute_error": 0.01,
        "model_artifacts": dict(model_artifacts),
        "preprocess_sha256": sha256_file(pp_path),
    }
    repro_path = base / "author" / "model_reproduction.json"
    _write_json(repro_path, repro)

    import platform
    import numpy, pandas, scipy
    dep_versions = {
        "python": platform.python_version(),
        "numpy": numpy.__version__, "pandas": pandas.__version__,
        "scipy": scipy.__version__}
    rel = {
        "run_id": "test-run-1",
        "prereg_seal_file": str(seal_path),
        "prereg_seal_sha256": sha256_file(seal_path),
        "acceptance_file": str(acc_path),
        "acceptance_sha256": sha256_file(acc_path),
        "input_manifest_file": str(man_path),
        "input_manifest_sha256": sha256_file(man_path),
        "granted_stages": ["roster", "qt_gate", "age_inference", "analyze"],
        "pending_items": [],
        "approved_code_files": code_files,
        "approved_dep_versions": dep_versions,
        "approved_model_artifacts": model_artifacts,
        "approved_preprocess": {
            "preprocess_file": str(pp_path),
            "preprocess_sha256": sha256_file(pp_path),
            "reproduction_receipt_file": str(repro_path),
            "reproduction_receipt_sha256": sha256_file(repro_path),
        },
    }
    rel_path = base / "release.json"
    _write_json(rel_path, rel)
    root = base / "root_digest.txt"
    root.write_text(sha256_file(rel_path), encoding="utf-8")
    return {"base": base, "seal": seal_path, "prereg_body": prereg_body,
            "manifest": man_path, "manifest_obj": synth_inputs["manifest"],
            "acceptance": acc_path, "release": rel_path,
            "root_digest": root, "code_files": code_files,
            "weights_dir": weights_dir, "model_source": model_source,
            "model_artifacts": model_artifacts}


def write_stub_preprocess(base, model_artifacts, *, err=0.01):
    """条目 8：写测试用替身作者 preprocess.py 与复现回执，
    返回 (preprocess_file, reproduction_file, preprocess_sha, repro_sha)。
    替身 preprocess_ecg 输出 (y, fs, names)，与作者接口签名一致。"""
    base = Path(base)
    pp_path = base / "author" / "preprocess.py"
    pp_path.parent.mkdir(parents=True, exist_ok=True)
    pp_path.write_text(
        "def preprocess_ecg(x, fs, names, new_freq=400, new_len=4096,"
        " scale=2.0, use_all_leads=True, remove_baseline=False):\n"
        "    import numpy as np\n"
        "    y = np.asarray(x, dtype=float) * scale\n"
        "    return y[:, :new_len], fs, list(names)\n",
        encoding="utf-8")
    repro = {
        "lima_validation_max_absolute_error": float(err),
        "model_artifacts": dict(model_artifacts or {}),
        "preprocess_sha256": sha256_file(pp_path),
    }
    repro_path = base / "author" / "model_reproduction.json"
    _write_json(repro_path, repro)
    return (str(pp_path), str(repro_path),
            sha256_file(pp_path), sha256_file(repro_path))


def rebind_root(trust_root):
    """放行记录内容改动后重算根摘要（模拟“自洽的另一套”）。"""
    trust_root["root_digest"].write_text(
        sha256_file(trust_root["release"]), encoding="utf-8")


def grant_kwargs(trust_root, spec, stage="roster"):
    return dict(root_digest_file=trust_root["root_digest"],
                release_file=trust_root["release"], stage=stage,
                code_files=[{"relpath": r, "path": ROOT / r}
                            for r in spec["required_code_files"]])
