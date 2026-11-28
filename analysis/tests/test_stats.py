"""统计与裁决测试（§3.6、§3.5 小样本、§四、§3.7、§二公式）。

全部预期写死：t 分位数用 scipy 独立复算；三档裁决逐边界。
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.spec import load_spec
from analysis.stats import (decide_three_way, qt_gate_evaluate, qtcf,
                            summarize_paired, summarize_precision)

SPEC = load_spec()


def _hand(d):
    d = np.asarray(d, float)
    n = len(d)
    mean = d.mean()
    sd = d.std(ddof=1)
    se = sd / math.sqrt(n)
    t = float(scipy_stats.t.ppf(0.975, n - 1))
    return mean, sd, se, mean - t * se, mean + t * se


def test_numeric_summary_hand_computed():
    rng = np.random.default_rng(1)
    d = rng.normal(1.0, 2.0, 20)
    s = summarize_paired(d, SPEC)
    mean, sd, se, L, U = _hand(d)
    assert s.n == 20
    assert s.mean == pytest.approx(mean)
    assert s.sd == pytest.approx(sd)
    assert s.se == pytest.approx(se)
    assert s.ci_low == pytest.approx(L)
    assert s.ci_high == pytest.approx(U)
    assert s.adjudicable and s.estimable
    # 逐人删一
    loo = [(d.sum() - x) / (len(d) - 1) for x in d]
    assert s.loo_min == pytest.approx(min(loo))
    assert s.loo_max == pytest.approx(max(loo))


def test_three_way_boundaries():
    assert decide_three_way(-4.9999, 4.9999, 5.0) == "支持"
    assert decide_three_way(-5.0, 4.0, 5.0) == "不可判定"   # L恰=-5: 触边
    assert decide_three_way(5.0, 6.0, 5.0) == "不支持"      # L恰=5
    assert decide_three_way(-7.0, -5.0, 5.0) == "不支持"    # U恰=-5
    assert decide_three_way(-6.0, 6.0, 5.0) == "不可判定"   # 跨界
    assert decide_three_way(-6.0, 4.0, 5.0) == "不可判定"   # L<=-5 未全出
    assert decide_three_way(4.0, 6.0, 5.0) == "不可判定"    # U>=5 未全出
    assert decide_three_way(5.0, 7.0, 5.0) == "不支持"
    assert decide_three_way(-7.0, -5.000001, 5.0) == "不支持"


def test_n17_undecidable_n18_adjudicable():
    d17 = [0.1] * 16 + [0.2]  # 非零方差且 n=17 < 18 -> 必须不可判定且不可裁决
    s17 = summarize_paired(d17, SPEC)
    assert s17.n == 17 and s17.estimable and not s17.adjudicable
    assert s17.decision == "不可判定"
    d18 = [0.1] * 17 + [0.2]
    s18 = summarize_paired(d18, SPEC)
    assert s18.n == 18 and s18.adjudicable and s18.decision == "支持"


def test_zero_variance_undecidable():
    s = summarize_paired([1.0] * 20, SPEC)
    assert s.decision == "不可判定"
    assert "zero_variance" in s.fail_reasons


def test_nonfinite_undecidable():
    s = summarize_paired([1.0] * 19 + [float("inf")], SPEC)
    # 非有限被剔除后 n=19 且方差为零 -> 不可判定
    assert s.decision == "不可判定"
    assert "nonfinite_difference" in s.fail_reasons or \
        "zero_variance" in s.fail_reasons


def test_small_sample_reports():
    s0 = summarize_paired([], SPEC)
    assert s0.n == 0 and s0.decision == "不可判定"
    assert "n=0" in s0.small_sample_report
    s1 = summarize_paired([2.5], SPEC)
    assert s1.n == 1 and s1.mean == pytest.approx(2.5)
    assert math.isnan(s1.sd) and s1.decision == "不可判定"
    s2 = summarize_paired([1.0, 3.0], SPEC)
    assert s2.n == 2 and s2.estimable and s2.decision == "不可判定"


def test_support_and_not_support_via_ci():
    # 支持：区间完全在 (-5,5)
    s = summarize_paired(np.random.default_rng(2).normal(0.0, 0.5, 20),
                         SPEC)
    if s.ci_low > -5 and s.ci_high < 5:
        assert s.decision == "支持"
    # 不支持：区间完全在界外
    s2 = summarize_paired([7.0 + i * 0.1 for i in range(20)], SPEC)
    assert s2.decision == "不支持"
    s3 = summarize_paired([-7.0 - i * 0.1 for i in range(20)], SPEC)
    assert s3.decision == "不支持"


def test_precision_column():
    hw, verdict, ok = summarize_precision([0.0, 0.1, 0.2, 0.15], SPEC)
    assert ok and verdict in ("是", "否")
    hw1, v1, ok1 = summarize_precision([0.5], SPEC)
    assert v1 == "不可估" and not ok1 and math.isnan(hw1)
    hwz, vz, okz = summarize_precision([1.0] * 5, SPEC)
    assert vz == "不可估" and not okz


def test_qtcf_known_answer():
    # QT=400ms, RR=1000ms -> QTcF = 400/(1)^(1/3) = 400
    assert qtcf(1000.0, 400.0) == pytest.approx(400.0)
    # QT=400ms, RR=8000ms -> 400/(8)^(1/3) = 400/2 = 200
    assert qtcf(8000.0, 400.0) == pytest.approx(200.0)
    # QT=450ms, RR=125ms -> 450/(0.125)^(1/3) = 450/0.5 = 900
    assert qtcf(125.0, 450.0) == pytest.approx(900.0)


def test_qt_gate_unlock_pause():
    # 下限大于零 -> 解锁
    r = qt_gate_evaluate([60.0, 65.0, 55.0], SPEC)
    assert r.status == "estimated" and r.unlocked is True
    # 条目 19：下限精确等于 0.0 -> 暂停（严格 L>0 才解锁；改 L>=0 必变红）
    d_zero_ci = [1.4841377117503303, 2.4841377117503303, 3.4841377117503303]
    r2 = qt_gate_evaluate(d_zero_ci, SPEC)
    assert r2.status == "estimated"
    assert r2.ci_low == 0.0
    assert r2.unlocked is False
    # 下限<0
    r3 = qt_gate_evaluate([-5.0, 5.0, 0.0], SPEC)
    assert r3.unlocked is False


def test_qt_gate_not_estimable():
    r = qt_gate_evaluate([60.0], SPEC)
    assert r.status == "not_estimable" and r.unlocked is False
    r0 = qt_gate_evaluate([], SPEC)
    assert r0.status == "not_estimable"
    rz = qt_gate_evaluate([60.0, 60.0, 60.0], SPEC)
    assert rz.status == "not_estimable" and rz.reason == "zero_variance"
