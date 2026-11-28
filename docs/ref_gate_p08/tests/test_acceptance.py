"""验收签发器测试（合同二：验收记录签发要求 + G6/G16）。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CREATE_NO_WIN = subprocess.CREATE_NO_WINDOW if hasattr(
    subprocess, "CREATE_NO_WINDOW") else 0


BOOT = ("import sys,runpy;sys.path.insert(0,r'" + str(ROOT) +
        "');runpy.run_module('%s',run_name='__main__')")


def _env():
    """-I 子进程不继承父 sys.path；显式给仓库根。"""
    import os
    e = dict(os.environ)
    e["PYTHONPATH"] = str(ROOT)
    return e

JUNIT_OK = """<?xml version="1.0"?>
<testsuite tests="2">
  <testcase classname="analysis/tests/test_a.py" name="test_one"/>
  <testcase classname="analysis/tests/test_a.py" name="test_two"/>
</testsuite>"""

JUNIT_SKIP = """<?xml version="1.0"?>
<testsuite tests="2">
  <testcase classname="analysis/tests/test_a.py" name="test_one"/>
  <testcase classname="analysis/tests/test_a.py" name="test_two">
    <skipped message="x"/>
  </testcase>
</testsuite>"""

JUNIT_FAIL = """<?xml version="1.0"?>
<testsuite tests="2">
  <testcase classname="analysis/tests/test_a.py" name="test_one"/>
  <testcase classname="analysis/tests/test_a.py" name="test_two">
    <failure message="boom"/>
  </testcase>
</testsuite>"""


def _req(tmp_path, ids):
    p = tmp_path / "required.json"
    p.write_text(json.dumps({"nodeids": ids}), encoding="utf-8")
    return p


def _run(req, junit, out):
    return subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-c", BOOT % "analysis.acceptance",
         "--required-tests", str(req), "--junitxml", str(junit),
         "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN, env=_env())


def test_acceptance_positive(tmp_path):
    ids = ["analysis/tests/test_a.py::test_one",
           "analysis/tests/test_a.py::test_two"]
    req = _req(tmp_path, ids)
    j = tmp_path / "j.xml"
    j.write_text(JUNIT_OK, encoding="utf-8")
    out = tmp_path / "acc.json"
    p = _run(req, j, out)
    assert p.returncode == 0, p.stderr
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["all_required_tests_passed"] is True
    assert rec["tests_collected"] == 2


def test_acceptance_nodeid_set_mismatch(tmp_path):
    req = _req(tmp_path, ["analysis/tests/test_a.py::test_one",
                          "analysis/tests/test_a.py::test_other"])
    j = tmp_path / "j.xml"
    j.write_text(JUNIT_OK, encoding="utf-8")
    out = tmp_path / "acc.json"
    p = _run(req, j, out)
    assert p.returncode == 5
    assert not out.exists()


def test_acceptance_skip_refused(tmp_path):
    ids = ["analysis/tests/test_a.py::test_one",
           "analysis/tests/test_a.py::test_two"]
    req = _req(tmp_path, ids)
    j = tmp_path / "j.xml"
    j.write_text(JUNIT_SKIP, encoding="utf-8")
    out = tmp_path / "acc.json"
    p = _run(req, j, out)
    assert p.returncode == 6
    assert not out.exists()


def test_acceptance_failure_refused(tmp_path):
    ids = ["analysis/tests/test_a.py::test_one",
           "analysis/tests/test_a.py::test_two"]
    req = _req(tmp_path, ids)
    j = tmp_path / "j.xml"
    j.write_text(JUNIT_FAIL, encoding="utf-8")
    out = tmp_path / "acc.json"
    p = _run(req, j, out)
    assert p.returncode == 7
    assert not out.exists()


def test_acceptance_empty_required_list(tmp_path):
    req = _req(tmp_path, [])
    j = tmp_path / "j.xml"
    j.write_text(JUNIT_OK, encoding="utf-8")
    p = _run(req, j, tmp_path / "acc.json")
    assert p.returncode == 3
