"""验收记录签发器（合同第二节“验收记录的签发要求”）。

对照独立冻结的必需测试清单（在修复目录之外、不由当次收集临时生成）
核对实际收集并执行的 nodeid 集合；只有精确相等且全部通过才签发。
测试目录为空、0 个测试、通过数小于收集数、出现未预先批准的
skip/xfail/deselect，都以非零码退出、不写记录。

用法（隔离启动方式：从代码根目录经 runpy.run_module 调起，与现有测试一致；
必须传非空 --code-files，格式为分号分隔的 relpath=sha256 对）：
  $codeFiles = python -I -X utf8 -c "import hashlib,json,pathlib; spec=json.loads(pathlib.Path('analysis/spec.json').read_text(encoding='utf-8')); print(';'.join(f'{r}={hashlib.sha256(pathlib.Path(r).read_bytes()).hexdigest()}' for r in spec['required_code_files']))"
  python -I -X utf8 -c "import sys,runpy;sys.path.insert(0,'.');runpy.run_module('analysis.acceptance',run_name='__main__')" `
      --required-tests <修复目录外的必需测试清单.json> `
      --junitxml <pytest 产出的 junit.xml> `
      --out <acceptance.json> `
      --code-files "$codeFiles"
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def _canonical_nodeid(nodeid: str) -> str:
    s = (nodeid or "").strip().replace("\\", "/")
    if "::" not in s:
        return s
    head, rest = s.split("::", 1)
    if head.endswith(".py") or "/" in head:
        return f"{head}::{rest}"
    parts = [p for p in head.split(".") if p]
    if not parts:
        return s
    for i in range(len(parts), 0, -1):
        cand = Path(*parts[:i]).with_suffix(".py")
        if (ROOT / cand).is_file():
            mod = cand.as_posix()
            cls_tail = "::".join(parts[i:])
            return f"{mod}::{cls_tail}::{rest}" if cls_tail else f"{mod}::{rest}"
    if len(parts) >= 2 and parts[-1][:1].isupper():
        mod = "/".join(parts[:-1]) + ".py"
        return f"{mod}::{parts[-1]}::{rest}"
    return "/".join(parts) + ".py::" + rest


def _nodeids_from_junit(path):
    tree = ET.parse(path)
    ids = []
    for tc in tree.getroot().iter("testcase"):
        cls = tc.get("classname") or ""
        name = tc.get("name") or ""
        if not name:
            continue
        raw_node = f"{cls}::{name}" if cls else name
        node = _canonical_nodeid(raw_node)
        skipped = tc.find("skipped")
        failed = tc.find("failure") is not None or \
            tc.find("error") is not None
        ids.append({"nodeid": node,
                    "outcome": "skipped" if skipped is not None
                    else ("failed" if failed else "passed")})
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--required-tests", required=True)
    ap.add_argument("--junitxml", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--code-files", default="",
                    help="分号分隔的 relpath=sha256 对（非空）；写入验收记录")
    a = ap.parse_args(argv)

    req_path = Path(a.required_tests)
    if not req_path.is_file():
        print("E_REQUIRED_LIST: missing required-test list", file=sys.stderr)
        return 3
    required = json.loads(req_path.read_text(encoding="utf-8"))
    req_ids = required.get("nodeids")
    if not isinstance(req_ids, list) or not req_ids or \
            not all(isinstance(x, str) and x for x in req_ids):
        print("E_REQUIRED_LIST: empty nodeids", file=sys.stderr)
        return 3
    req_ids = [_canonical_nodeid(x) for x in req_ids]
    if len(set(req_ids)) != len(req_ids):
        print("E_REQUIRED_LIST: duplicate nodeids", file=sys.stderr)
        return 3

    ran = _nodeids_from_junit(a.junitxml)
    ran_ids = [r["nodeid"] for r in ran]
    if not ran_ids:
        print("E_COLLECT: zero tests collected", file=sys.stderr)
        return 4
    if len(set(ran_ids)) != len(ran_ids):
        print("E_COLLECT: duplicate nodeids executed", file=sys.stderr)
        return 4
    if set(ran_ids) != set(req_ids):
        print("E_NODEID_SET: executed set != required set\n"
              f"  missing: {sorted(set(req_ids) - set(ran_ids))}\n"
              f"  extra:   {sorted(set(ran_ids) - set(req_ids))}",
              file=sys.stderr)
        return 5
    skipped = [r["nodeid"] for r in ran if r["outcome"] == "skipped"]
    failed = [r["nodeid"] for r in ran if r["outcome"] == "failed"]
    if skipped:
        print(f"E_SKIPPED: {skipped}", file=sys.stderr)
        return 6
    if failed:
        print(f"E_FAILED: {failed}", file=sys.stderr)
        return 7

    code_files = {}
    if a.code_files:
        for pair in a.code_files.split(";"):
            pair = pair.strip()
            if not pair:
                continue
            rel, sep, sha = pair.partition("=")
            rel, sha = rel.strip(), sha.strip()
            if not sep or not rel or not sha:
                print(f"E_CODE_FILES: malformed entry {pair!r}", file=sys.stderr)
                return 8
            code_files[rel] = sha
    if not code_files:
        print("E_CODE_FILES: non-empty --code-files required", file=sys.stderr)
        return 8

    record = {
        "all_required_tests_passed": True,
        "tests_collected": len(ran_ids),
        "tests_passed": sum(1 for r in ran if r["outcome"] == "passed"),
        "test_nodeids": sorted(ran_ids),
        "code_files": code_files,
        "junit_xml": str(Path(a.junitxml).resolve()),
    }
    Path(a.out).write_text(json.dumps(record, indent=1, ensure_ascii=False),
                           encoding="utf-8")
    print(f"acceptance issued: {a.out} ({len(ran_ids)} tests)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
