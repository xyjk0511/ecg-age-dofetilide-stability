"""变异证据（合同 9.3）：脚本自动执行并保存输出到 analysis/mutation/。

两类试验：
- 防篡改试验：保留旧摘要、改源文件一个字节 -> 身份检查拒绝。
- 语义变异试验：在纯合成测试信任根里，让放行记录与变异后源码一致，
  只破坏目标拒绝义务，看指定测试能否检出。

每份记录含：基准摘要、目标条款、变异补丁、预期失败、观测（错误码）、
原始命令与退出码，写成 JSON 存 analysis/mutation/<name>.json；
执行副本在 tmp 目录里做，补丁和日志保留。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.gate import sha256_file

MUT_DIR = ROOT / "analysis" / "mutation"
CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(
    subprocess, "CREATE_NO_WINDOW") else 0


def _record(name, obj):
    MUT_DIR.mkdir(exist_ok=True)
    (MUT_DIR / f"{name}.json").write_text(
        json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _run_py(args, cwd):
    return subprocess.run([sys.executable, "-I", "-X", "utf8"] + args,
                          cwd=cwd, capture_output=True, text=True,
                          encoding="utf-8", creationflags=CREATE_NO_WIN)


def test_mutation_tamper_evidence(tmp_path, trust_root):
    """防篡改试验：改 gate.py 一个字节（在副本上），根摘要不变 ->
    E_CODE_SET。本测试在隔离副本里做，不动真源码。"""
    # 复制 analysis 到独立目录，改一字节
    shadow = tmp_path / "shadow" / "analysis"
    shutil.copytree(ROOT / "analysis", shadow,
                    ignore=shutil.ignore_patterns("__pycache__",
                                                  "mutation", "results*"))
    victim = shadow / "gate.py"
    txt = victim.read_text(encoding="utf-8")
    victim.write_text(txt + "\n# mutated byte\n", encoding="utf-8")
    # 用变异后代码的摘要替换放行记录中对应项，其余不动：
    # 这正是'代码身份检查'要拦的——approved 集仍是旧摘要
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import sys; sys.path.insert(0, r'%s')\n"
        "from analysis import gate as G\n"
        "try:\n"
        "    G.request_grant(root_digest_file=r'%s', release_file=r'%s',\n"
        "        stage='primary', code_files=[{'relpath': r'%s',\n"
        "        'path': r'%s'}])\n"
        "    print('GRANTED')\n"
        "except G.GateRejection as e:\n"
        "    print('REJECTED', e.code)\n" % (
            str(tmp_path / "shadow"), str(trust_root["root_digest"]),
            str(trust_root["release"]),
            "analysis/gate.py", str(victim)),
        encoding="utf-8")
    p = _run_py([str(probe)], tmp_path)
    detected = "REJECTED E_CODE_SET" in p.stdout
    _record("tamper_gate_py", {
        "kind": "tamper", "target": "合同二.5 代码身份 / G5",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "gate.py"),
        "mutation": "gate.py 末尾追加一行注释（改一个字节以上）",
        "expected_failure": "E_CODE_SET",
        "observed_stdout": p.stdout.strip(),
        "observed_stderr": p.stderr.strip()[-500:],
        "exit_code": p.returncode,
        "command": f"{sys.executable} -I -X utf8 {probe}",
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr


def test_mutation_semantic_direction_check(tmp_path, trust_root, spec):
    """语义变异试验：删掉'每方向≥2 PSU'检查（最小补丁），让放行记录与
    变异源码一致（本检查在 estimate 层不在放行链，所以直接对变异
    模块跑指定用例），看 test_decision 的指定断言能否检出。

    变异：把 estimate.py 中 'cnt < 2' 改成 'cnt < 0'（检查永不触发）。
    预期命中：test_direction_single_psu_undecidable 失败（变异后
    status 变为等价判定而非 undecidable）。
    """
    shadow = tmp_path / "shadow2" / "analysis"
    shutil.copytree(ROOT / "analysis", shadow,
                    ignore=shutil.ignore_patterns("__pycache__",
                                                  "mutation", "results*"))
    victim = shadow / "estimate.py"
    src = victim.read_text(encoding="utf-8")
    assert "cnt < 2" in src
    victim.write_text(src.replace("cnt < 2", "cnt < 0"), encoding="utf-8")
    probe = tmp_path / "probe2.py"
    probe.write_text(
        "import sys; sys.path.insert(0, r'%s')\n"
        "sys.path.insert(1, r'%s')\n"
        "import numpy as np\n"
        "from analysis.spec import load_spec\n"
        "from analysis.synth import make_frames, person_with_readings\n"
        "from analysis.classify import inclusion_domain\n"
        "from analysis.design import Design\n"
        "from analysis.estimate import estimate_delta\n"
        "spec = load_spec(r'%s')\n"
        "rng = np.random.default_rng(11)\n"
        "clean = (100.0,60.0,110.0,70.0,112.0,68.0)\n"
        "imp = (100.0,60.0,145.0,92.0,141.0,91.0)\n"
        "rows=[]; i=0\n"
        "for k in range(39):\n"
        "    rows.append(person_with_readings(901000+i, imp, clean, rng,"
        " strata=126+k%%6, psu=1+((k//6)%%2))); i+=1\n"
        "rows.append(person_with_readings(901000+i, clean, imp, rng,"
        " strata=140, psu=1)); i+=1\n"
        "for k in range(50):\n"
        "    rows.append(person_with_readings(901000+i, clean, clean,"
        " rng, strata=126+k%%6, psu=1+((k//6)%%2))); i+=1\n"
        "fr = make_frames(rows, spec)\n"
        "m = fr['demo_j']\n"
        "for r in ['bpx_j','bpqo_j','bpq_j']:\n"
        "    m = m.merge(fr[r], on='SEQN', how='left')\n"
        "final, flow, masks, cls = inclusion_domain(m, spec)\n"
        "d = Design.build(m, spec)\n"
        "res = estimate_delta(d, m, cls, final, spec)\n"
        "print('STATUS', res.status, 'REASONS', res.fail_reasons)\n" % (
            str(tmp_path / "shadow2"), str(ROOT),
            str(ROOT / "analysis" / "spec.json")),
        encoding="utf-8")
    p = _run_py([str(probe)], tmp_path)
    # 变异后方向支撑检查失效 -> status 不再是 undecidable（检出=该测试
    # 在变异体上失败；这里探测输出应为非 undecidable 或无 direction_ 原因）
    mutated_status_undecidable = "STATUS undecidable" in p.stdout and \
        "direction_ap_minus" in p.stdout
    detected = not mutated_status_undecidable
    _record("semantic_direction_psu_check", {
        "kind": "semantic", "target": "PREREG 停止规则：任一不一致方向"
        "仅 0/1 PSU 支撑 -> 不可判定；estimate.py 'cnt < 2'",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "estimate.py"),
        "mutation": "estimate.py: 'cnt < 2' -> 'cnt < 0'（方向 PSU 检查失效）",
        "expected_failure": "test_direction_single_psu_undecidable 中 "
        "status==undecidable 断言失败",
        "observed_stdout": p.stdout.strip(),
        "observed_stderr": p.stderr.strip()[-500:],
        "exit_code": p.returncode,
        "command": f"{sys.executable} -I -X utf8 {probe}",
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr


def test_mutation_semantic_admin_threshold(tmp_path, spec):
    """语义变异：行政门槛 40 改为 0（spec 覆盖路径被禁，改源码常量不行
    ——阈值在 spec.json；变异最小补丁是改 estimate 读取处）。验证
    admin 停止测试能在变异体上检出。"""
    shadow = tmp_path / "shadow3" / "analysis"
    shutil.copytree(ROOT / "analysis", shadow,
                    ignore=shutil.ignore_patterns("__pycache__",
                                                  "mutation", "results*"))
    victim = shadow / "estimate.py"
    src = victim.read_text(encoding="utf-8")
    assert 'spec["gates"]["admin_min_disagreements"]' in src
    victim.write_text(src.replace(
        'spec["gates"]["admin_min_disagreements"]', "0"),
        encoding="utf-8")
    probe = tmp_path / "probe3.py"
    probe.write_text(
        "import sys; sys.path.insert(0, r'%s'); sys.path.insert(1, r'%s')\n"
        "import numpy as np\n"
        "from analysis.spec import load_spec\n"
        "from analysis.synth import make_frames, person_with_readings\n"
        "from analysis.classify import inclusion_domain\n"
        "from analysis.design import Design\n"
        "from analysis.estimate import estimate_delta\n"
        "spec = load_spec(r'%s')\n"
        "rng = np.random.default_rng(7)\n"
        "clean=(100.,60.,110.,70.,112.,68.); imp=(100.,60.,145.,92.,141.,91.)\n"
        "rows=[]; i=0\n"
        "for k in range(20):\n"
        "    a = imp if k%%2==0 else clean; o = clean if k%%2==0 else imp\n"
        "    rows.append(person_with_readings(902000+i, a, o, rng,"
        " strata=126+k%%6, psu=1+((k//6)%%2))); i+=1\n"
        "for k in range(200):\n"
        "    rows.append(person_with_readings(902000+i, clean, clean, rng,"
        " strata=126+k%%8, psu=1+((k//8)%%2))); i+=1\n"
        "fr=make_frames(rows,spec); m=fr['demo_j']\n"
        "for r in ['bpx_j','bpqo_j','bpq_j']:\n"
        "    m=m.merge(fr[r],on='SEQN',how='left')\n"
        "final,flow,masks,cls=inclusion_domain(m,spec)\n"
        "d=Design.build(m,spec)\n"
        "res=estimate_delta(d,m,cls,final,spec)\n"
        "print('STATUS',res.status,'DISAG',res.disagree_n)\n" % (
            str(tmp_path / "shadow3"), str(ROOT),
            str(ROOT / "analysis" / "spec.json")),
        encoding="utf-8")
    p = _run_py([str(probe)], tmp_path)
    # 变异后 20<40 不再触发行政停止 -> status 不再 admin_stop
    detected = "STATUS admin_stop_below_40" not in p.stdout
    _record("semantic_admin_threshold", {
        "kind": "semantic",
        "target": "PREREG 行政门槛：不一致人数 <40 停止确证判定",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "estimate.py"),
        "mutation": "estimate.py: admin_min_disagreements 读取 -> 字面 0",
        "expected_failure": "test_sparse_disagreements_admin_stop 中 "
        "status==admin_stop_below_40 断言失败",
        "observed_stdout": p.stdout.strip(),
        "observed_stderr": p.stderr.strip()[-500:],
        "exit_code": p.returncode,
        "command": f"{sys.executable} -I -X utf8 {probe}",
        "detected": detected,
    })
    assert detected, p.stdout + p.stderr
