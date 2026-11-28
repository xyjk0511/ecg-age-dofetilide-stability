"""生成必需测试清单（冻结用）：收集全部 nodeid 写成 JSON。

用法（在仓库根）：
    python -I -X utf8 analysis/make_required_tests.py --out <修复目录外的路径>/required_tests.json

清单生成后由作者放到修复目录之外冻结；acceptance.py 对照它核对
实际执行的 nodeid 集合（不由验收脚本当次临时生成）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    p = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", "-c", BOOT % "pytest",
         "analysis/tests", "--collect-only", "-q"],
        cwd=root, capture_output=True, text=True, encoding="utf-8",
        creationflags=CREATE_NO_WIN, env=_env())
    if p.returncode != 0:
        print(p.stderr, file=sys.stderr)
        return p.returncode
    ids = [l.strip() for l in p.stdout.splitlines()
           if "::" in l and not l.startswith("<")]
    ids = sorted(set(ids))
    Path(a.out).write_text(
        json.dumps({"nodeids": ids}, indent=1, ensure_ascii=False),
        encoding="utf-8")
    print(f"{len(ids)} nodeids -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
