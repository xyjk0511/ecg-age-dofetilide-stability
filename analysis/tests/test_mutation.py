"""变异证据（合同 9.3 / TASK_FIX1.md 条目 17）：脚本自动执行并保存输出到
work/mutation-evidence/。

两类试验：
- 防篡改试验（tamper_gate_py）：保留旧摘要、改副本 gate.py 一个字节 -> E_CODE_SET。
- 语义变异试验（6 项）：在独立影子副本打补丁，先核对替换命中次数 >= 1，
  再直接运行被指定的真实 pytest 测试并解析 JUnit XML：
  - 只有 actual_hits >= 1、pytest 退出码 == 1、JUnit XML 解析成功、
    errors == 0、failures >= 1 且目标断言函数出现在 <failure> 中，才登记为
    verdict="detected"；
  - 退出码 == 0 且 0 failures/errors 记为 "undetected"；
  - 补丁未命中、退出码 == 2、存在 <error> 或无 JUnit XML 一律记为 "invalid"。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.gate import sha256_file

MUT_DIR = ROOT / "work" / "mutation-evidence"
CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(
    subprocess, "CREATE_NO_WINDOW") else 0


def _shadow(tmp_path: Path, name: str) -> Path:
    sh_root = tmp_path / name
    shutil.copytree(ROOT / "analysis", sh_root / "analysis",
                    ignore=shutil.ignore_patterns(
                        "__pycache__", "mutation", "results*"))
    return sh_root


def _parse_junit(xml_path: Path) -> dict:
    if not xml_path.is_file():
        return {"parsed": False, "tests": 0, "failures": 0,
                "errors": 0, "skipped": 0, "failed_cases": [],
                "error_cases": []}
    try:
        root = ET.parse(xml_path).getroot()
    except Exception as exc:
        return {"parsed": False, "parse_error": str(exc),
                "tests": 0, "failures": 0, "errors": 0, "skipped": 0,
                "failed_cases": [], "error_cases": []}
    tests = failures = errors = skipped = 0
    failed_cases, error_cases = [], []
    for tc in root.iter("testcase"):
        tests += 1
        cls = tc.get("classname") or ""
        name = tc.get("name") or ""
        label = f"{cls}::{name}" if cls else name
        if tc.find("error") is not None:
            errors += 1
            error_cases.append(label)
        elif tc.find("failure") is not None:
            failures += 1
            failed_cases.append(label)
        elif tc.find("skipped") is not None:
            skipped += 1
    return {
        "parsed": True, "tests": tests, "failures": failures,
        "errors": errors, "skipped": skipped,
        "failed_cases": failed_cases, "error_cases": error_cases,
    }


def _record(name: str, obj: dict) -> None:
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    (MUT_DIR / f"{name}.json").write_text(
        json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _run_semantic(tmp_path: Path, *, name: str, rel_victim: str,
                  patches: list[tuple[str, str]], target_test: str,
                  target_clause: str, mutation_desc: str,
                  expected_failure: str) -> dict:
    sh_root = _shadow(tmp_path, name)
    victim = sh_root / rel_victim
    baseline_sha = sha256_file(ROOT / rel_victim)

    src = victim.read_text(encoding="utf-8")
    hit_counts = []
    for old, new in patches:
        c = src.count(old)
        hit_counts.append(c)
        if c >= 1:
            src = src.replace(old, new, 1)
    all_hit = all(c >= 1 for c in hit_counts)
    total_hits = sum(hit_counts)
    if all_hit:
        victim.write_text(src, encoding="utf-8")

    MUT_DIR.mkdir(parents=True, exist_ok=True)
    junit_path = MUT_DIR / f"{name}.junit.xml"
    if junit_path.exists():
        junit_path.unlink()

    boot = (f"import sys,runpy;sys.path.insert(0,r'{sh_root}');"
            "runpy.run_module('pytest',run_name='__main__')")
    cmd = [
        sys.executable, "-I", "-X", "utf8", "-c", boot,
        target_test, "-q", "-p", "no:cacheprovider",
        f"--junitxml={junit_path}",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(sh_root)

    if not all_hit:
        rec = {
            "kind": "semantic", "name": name, "target": target_clause,
            "target_test": target_test, "baseline_sha256": baseline_sha,
            "actual_hits": total_hits, "patch_hits": hit_counts,
            "mutation": mutation_desc, "expected_failure": expected_failure,
            "command": " ".join(cmd), "exit_code": None,
            "junit": {"parsed": False},
            "observed_stdout": "",
            "observed_stderr": f"patch anchor missed: {hit_counts}",
            "verdict": "invalid", "detected": False,
        }
        _record(name, rec)
        return rec

    p = subprocess.run(cmd, cwd=sh_root, capture_output=True, text=True,
                       encoding="utf-8", creationflags=CREATE_NO_WIN, env=env)
    j = _parse_junit(junit_path)
    target_func = target_test.split("::")[-1]
    target_failed = any(target_func in c for c in j.get("failed_cases", []))

    if (all_hit and p.returncode == 1 and j["parsed"]
            and j["errors"] == 0 and j["failures"] >= 1 and target_failed):
        verdict = "detected"
    elif p.returncode == 0 and j["parsed"] and j["failures"] == 0 and j["errors"] == 0:
        verdict = "undetected"
    else:
        verdict = "invalid"

    rec = {
        "kind": "semantic", "name": name, "target": target_clause,
        "target_test": target_test, "baseline_sha256": baseline_sha,
        "actual_hits": total_hits, "patch_hits": hit_counts,
        "mutation": mutation_desc, "expected_failure": expected_failure,
        "command": " ".join(cmd), "exit_code": p.returncode,
        "junit": j,
        "observed_stdout": p.stdout.strip()[-1000:],
        "observed_stderr": p.stderr.strip()[-500:],
        "verdict": verdict, "detected": verdict == "detected",
    }
    _record(name, rec)
    return rec


def test_mutation_tamper_gate(tmp_path, trust_root):
    """防篡改：改 gate.py 一个字节（副本），根摘要不变 -> E_CODE_SET。"""
    sh_root = _shadow(tmp_path, "tamper_gate_py")
    victim = sh_root / "analysis" / "gate.py"
    victim.write_text(victim.read_text(encoding="utf-8") + "\n# mutated byte\n",
                      encoding="utf-8")
    probe = tmp_path / "probe.py"
    probe.write_text(
        f"import sys; sys.path.insert(0, r'{sh_root}')\n"
        "from analysis import gate as G\n"
        "try:\n"
        f"    G.request_grant(root_digest_file=r'{trust_root['root_digest']}',\n"
        f"        release_file=r'{trust_root['release']}',\n"
        f"        stage='roster', code_files=[{{'relpath': 'analysis/gate.py', 'path': r'{victim}'}}])\n"
        "    print('GRANTED')\n"
        "except G.GateRejection as e:\n"
        "    print('REJECTED', e.code)\n",
        encoding="utf-8")
    p = subprocess.run([sys.executable, "-I", "-X", "utf8", str(probe)],
                       cwd=sh_root, capture_output=True, text=True,
                       encoding="utf-8", creationflags=CREATE_NO_WIN)
    detected = p.returncode == 0 and "REJECTED E_CODE_SET" in p.stdout
    verdict = "tamper_verified" if detected else "invalid"
    _record("tamper_gate_py", {
        "kind": "tamper", "name": "tamper_gate_py",
        "target": "合同二.5 代码身份 / G5",
        "baseline_sha256": sha256_file(ROOT / "analysis" / "gate.py"),
        "actual_hits": 1,
        "mutation": "gate.py 末尾追加一行注释",
        "expected_failure": "E_CODE_SET",
        "observed_stdout": p.stdout.strip(),
        "observed_stderr": p.stderr.strip()[-500:],
        "exit_code": p.returncode,
        "command": f"{sys.executable} -I -X utf8 {probe}",
        "verdict": verdict, "detected": detected,
    })
    assert verdict == "tamper_verified", p.stdout + p.stderr


def test_mutation_min_subjects_18_to_17(tmp_path):
    """语义变异 1：最少人数 18 -> 17。"""
    rec = _run_semantic(
        tmp_path,
        name="semantic_min_subjects_18_to_17",
        rel_victim="analysis/stats.py",
        patches=[("s.adjudicable = s.n >= min_n", "s.adjudicable = s.n >= 17")],
        target_test="analysis/tests/test_stats.py::test_n17_undecidable_n18_adjudicable",
        target_clause="§3.5 最少人数 18（进入区间判定的门槛）",
        mutation_desc="stats.py: 's.adjudicable = s.n >= min_n' -> '>= 17'",
        expected_failure="test_n17_undecidable_n18_adjudicable 断言 failure（n=17 变异后 adjudicable=True）",
    )
    assert rec["verdict"] == "detected", rec


def test_mutation_strict_inequality(tmp_path):
    """语义变异 2：把“支持”的严格不等号改成非严格（L>=-5 且 U<=5）。"""
    rec = _run_semantic(
        tmp_path,
        name="semantic_strict_inequality",
        rel_victim="analysis/stats.py",
        patches=[("if L > -margin and U < margin:", "if L >= -margin and U <= margin:")],
        target_test="analysis/tests/test_stats.py::test_three_way_boundaries",
        target_clause="§四 三档判定：L>-5 且 U<5 才支持（严格不等号）",
        mutation_desc="stats.py decide_three_way: 'L > -margin and U < margin' -> '>= / <='",
        expected_failure="test_three_way_boundaries 断言 failure（L=-5.0 触边误判支持）",
    )
    assert rec["verdict"] == "detected", rec


def test_mutation_reverse_contrast(tmp_path):
    """语义变异 3：把对比方向反过来（comparator - active）。"""
    rec = _run_semantic(
        tmp_path,
        name="semantic_reverse_contrast",
        rel_victim="analysis/summarize.py",
        patches=[('per_mean["active"] - per_mean["comparator"]',
                  'per_mean["comparator"] - per_mean["active"]')],
        target_test="analysis/tests/test_pipeline.py::test_flow_and_differences_known_answer",
        target_clause="§3.2 估计量方向：active−comparator（多菲利特−安慰剂）",
        mutation_desc="summarize.py person_differences: active-comparator -> comparator-active",
        expected_failure="test_flow_and_differences_known_answer 断言 failure（D=-3.0 != +3.0）",
    )
    assert rec["verdict"] == "detected", rec


def test_mutation_two_of_three(tmp_path):
    """语义变异 4：允许三联两条代算（>=2 而非 ==3）。"""
    rec = _run_semantic(
        tmp_path,
        name="semantic_two_of_three",
        rel_victim="analysis/summarize.py",
        patches=[
            ('if int(row["n_records"]) != need_per_point:',
             'if int(row["n_records"]) < 2:'),
            ('roster["record_ids"].apply(len) == 3',
             'roster["record_ids"].apply(len) >= 2'),
            ('roster["qc_ok_ids"].apply(len) == 3',
             'roster["qc_ok_ids"].apply(len) >= 2'),
        ],
        target_test="analysis/tests/test_pipeline.py::test_first_fail_reason_recorded",
        target_clause="§3.5 一个时间点须三条不同记录（不得以两条代三条）",
        mutation_desc="summarize.py flow_table/apply_qc: 3 条门槛降为 2 条",
        expected_failure="test_first_fail_reason_recorded 断言 failure（缺一条的 101 误判 complete=True）",
    )
    assert rec["verdict"] == "detected", rec


def test_mutation_drop_qt_unlock_check(tmp_path):
    """语义变异 5：去掉 age_inference 对 QT 完成记录/解锁的检查。"""
    rec = _run_semantic(
        tmp_path,
        name="semantic_drop_qt_unlock",
        rel_victim="analysis/cli.py",
        patches=[(
            '    if qt_receipt is None:\n'
            '        raise gate_mod.GateRejection(\n'
            '            gate_mod.E_QT_UNLOCK, "missing qt_gate completion record")',
            '    if qt_receipt is None:\n'
            '        qt_receipt = {"artifact_type": "qt_gate_receipt", "conclusion": "unlock", "committed": True, "mode": mode, "run_id": run_id, "input_manifest_sha256": man_sha, "code_digest": code_digest, "upstream_receipts": {}, "artifacts": {}, "trials": {"ecgdmmld": {"status": "estimated", "unlocked": True}}}'
        )],
        target_test="analysis/tests/test_cli_real_e2e.py::test_real_age_inference_without_qt_receipt_rejected",
        target_clause="§3.7/§六：age_inference 须核对 qt_gate 完成记录",
        mutation_desc="cli.py _do_age_inference: 缺失 qt_gate_receipt 时伪造解锁通过",
        expected_failure="test_real_age_inference_without_qt_receipt_rejected 断言 failure（不再报 E_QT_UNLOCK）",
    )
    assert rec["verdict"] == "detected", rec


def test_mutation_selector_reads_intervals(tmp_path):
    """语义变异 6：选择器读入间期列（structural_columns -> qt_columns）。"""
    rec = _run_semantic(
        tmp_path,
        name="semantic_selector_intervals",
        rel_victim="analysis/cli.py",
        patches=[('    cols = tspec["structural_columns"]',
                  '    cols = tspec["qt_columns"]')],
        target_test="analysis/tests/test_fix1_regressions.py::test_fix1_item18_selector_cli_never_reads_interval_columns",
        target_clause="任务书：名单选择器只读结构列（白名单），不得读间期列",
        mutation_desc="cli.py _clinical_for_trial: structural_columns -> qt_columns",
        expected_failure="test_fix1_item18_selector_cli_never_reads_interval_columns 断言 failure（观察器捕获 RR/QT 列）",
    )
    assert rec["verdict"] == "detected", rec
