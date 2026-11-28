"""最小健全性测试：保证必需测试清单夹具可运行。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_smoke_placeholder():
    from analysis.spec import load_spec
    spec = load_spec()
    assert spec["trials"]["ecgdmmld"]["min_complete_subjects"] == 18
    assert spec["trials"]["ecgdmmld"]["window_tpts"] == [6.5, 7.0, 7.5, 8.0]
    assert spec["qt_gate"]["min_pairs"] == 2
