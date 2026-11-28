"""验收记录签发器（合同第二节"验收记录的签发要求"）。

对照独立冻结的必需测试清单（在修复目录之外、不由当次收集临时生成）
核对实际收集并执行的 nodeid 集合；只有精确相等且全部通过才签发。
测试目录为空、0 个测试、通过数小于收集数、出现未预先批准的
skip/xfail/deselect，都以非零码退出、不写记录。

本脚本自身也登记在入口清单，受闸门代码集合核对保护；它只负责签发
验收记录，不持有放行权。
用法：
  python -I -m analysis.acceptance \
      --required-tests <修复目录外的必需测试清单.json> \
      --junitxml <pytest 产出的 junit.xml> \
      --out <acceptance.json>
"""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def _nodeids_from_junit(path):
    tree = ET.parse(path)
    ids = []
    for tc in tree.getroot().iter("testcase"):
        cls = tc.get("classname") or ""
        name = tc.get("name") or ""
        if not name:
            continue
        node = f"{cls}::{name}" if cls else name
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
                    help="分号分隔的 relpath=sha256 对；写入验收记录")
    a = ap.parse_args(argv)

    req_path = Path(a.required_tests)
    if not req_path.is_file():
        print("E_REQUIRED_LIST: missing required-test list", file=sys.stderr)
        return 3
    required = json.loads(req_path.read_text(encoding="utf-8"))
    req_ids = required.get("nodeids")
    if not isinstance(req_ids, list) or not req_ids:
        print("E_REQUIRED_LIST: empty nodeids", file=sys.stderr)
        return 3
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
            rel, _, sha = pair.partition("=")
            code_files[rel] = sha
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
