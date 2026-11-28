"""统计与裁决（PREREG2.md §3.6、§3.5 小样本、§四 判定规则）。

- 各人等权：n、mean(D)、s_D（分母 n−1）、SE、双侧 95% Student t 区间
  mean(D) ± t(n−1, 0.975)·s_D/√n；逐人删一均值范围。
- 先判可估性（完整人数 ≥18 且方差非零、结果有限），再按三档判定：
    L > −5 且 U < 5 → "支持"；
    L ≥ 5 或 U ≤ −5 → "不支持"；
    其余（含触边而未完全落在单侧界外）→ "不可判定"。
- 小样本可估性（§3.5）：0 人只报流程与分母；1 人报差值与均值，
  SD/SE/区间记不可估；2–17 人报完整病例统计量。以上主裁决均为不可判定。
- ECGCIPA ±2 年精度栏（§四 最后一条）：完整配对不足两个、样本方差
  为零或不可估、区间非有限时，半宽及“半宽≤2 年”均填“不可估”。

裁决常量全部从 spec 取（合同四.1）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats as scipy_stats


@dataclass
class TrialSummary:
    n: int = 0
    estimable: bool = False           # 可报告统计量（n≥2、方差>0、有限）
    adjudicable: bool = False         # 可进入区间判定（n≥min_n 且可估）
    mean: float = math.nan
    sd: float = math.nan
    se: float = math.nan
    ci_low: float = math.nan
    ci_high: float = math.nan
    loo_min: float = math.nan         # 逐人删一均值范围
    loo_max: float = math.nan
    decision: str = "不可判定"          # 支持 / 不支持 / 不可判定
    halfwidth: float = math.nan       # ECGCIPA 精度栏
    halfwidth_le_2yr: str = "不可估"   # 是 / 否 / 不可估
    small_sample_report: str = ""
    fail_reasons: list = field(default_factory=list)


def _all_equal(d: np.ndarray) -> bool:
    """精确零方差判定：所有元素完全相等（不靠浮点 sd == 0）。"""
    return len(d) >= 2 and bool(np.all(d == d[0]))


def _t_interval(d, ci_level):
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1))
    se = sd / math.sqrt(n)
    tcrit = float(scipy_stats.t.ppf(ci_level, n - 1))
    return mean, sd, se, mean - tcrit * se, mean + tcrit * se


def _loo_range(d):
    """逐人删一（leave-one-out）均值范围（§3.6）。"""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 2:
        return math.nan, math.nan
    loo = np.array([(np.sum(d) - d[i]) / (n - 1) for i in range(n)])
    return float(np.min(loo)), float(np.max(loo))


def decide_three_way(L, U, margin):
    """三档判定（§四，互斥且覆盖全部结果）。区间有限是前提。"""
    if L > -margin and U < margin:
        return "支持"
    if L >= margin or U <= -margin:
        return "不支持"
    return "不可判定"


def summarize_paired(d_values, spec, *, min_n=None, margin=None,
                     purpose="primary"):
    """受试者配对差向量 -> TrialSummary。d_values 为完整受试者的 D_i。

    非有限值不得静默删除：已形成的配对差含非有限值时一律判不可估/不可判定。
    零方差按“全部值精确相等”或 sd==0 判定，且不留数值型区间上下限。
    """
    st = spec["statistics"]
    min_n = int(min_n if min_n is not None else st["min_complete_subjects"])
    margin = float(margin if margin is not None
                   else spec.get("margin_years", 5.0))
    if margin == 5.0 and "trials" in spec:  # 项目专用：按试验读界
        margin = float(spec["trials"].get("ecgdmmld", {}).get(
            "margin_years", 5.0))
    d = np.asarray(list(d_values), dtype=float)
    s = TrialSummary(n=int(len(d)))
    # 已形成的配对差出现非有限值 -> 整试验不可估，不静默删除
    if len(d) > 0 and not np.isfinite(d).all():
        s.fail_reasons.append("nonfinite_difference")
        s.small_sample_report = "存在非有限配对差：不可估"
        s.decision = "不可判定"
        return s
    # 小样本可估性（§3.5 C6）
    if s.n == 0:
        s.small_sample_report = "n=0：只报流程与分母，均值/SD/SE/区间不可估"
        s.decision = "不可判定"
        return s
    if s.n == 1:
        s.mean = float(d[0])
        s.small_sample_report = ("n=1：报告该人差值及均值，SD/SE/区间"
                                 "不可估")
        s.decision = "不可判定"
        return s
    # 精确零方差判定：不留数值型区间上下限
    if _all_equal(d):
        v0 = float(d[0])
        s.mean = v0
        s.sd = 0.0
        s.se = 0.0
        s.ci_low = math.nan
        s.ci_high = math.nan
        s.loo_min = v0
        s.loo_max = v0
        s.fail_reasons.append("zero_variance")
        s.small_sample_report = "方差为零：区间不可估"
        s.decision = "不可判定"
        return s
    mean, sd, se, L, U = _t_interval(d, st["ci_level"])
    s.mean, s.sd, s.se = mean, sd, se
    s.loo_min, s.loo_max = _loo_range(d)
    if sd == 0.0:
        s.ci_low = math.nan
        s.ci_high = math.nan
        s.fail_reasons.append("zero_variance")
        s.small_sample_report = "方差为零：区间不可估"
        s.decision = "不可判定"
        return s
    if not all(map(math.isfinite, (mean, sd, se, L, U))):
        s.ci_low = math.nan
        s.ci_high = math.nan
        s.fail_reasons.append("nonfinite_interval")
        s.decision = "不可判定"
        return s
    s.ci_low, s.ci_high = L, U
    s.estimable = True
    s.adjudicable = s.n >= min_n
    if not s.adjudicable:
        s.small_sample_report = (f"2–17 人（n={s.n}）：报告完整病例统计量，"
                                 "主裁决不可判定")
        s.decision = "不可判定"
        return s
    s.decision = decide_three_way(L, U, margin)
    return s


def summarize_precision(d_values, spec):
    """ECGCIPA ±2 年精度栏（§四 最后一条、§五.6）。

    返回 (halfwidth, halfwidth_le_2yr, estimable)。
    完整配对不足两个、存在非有限值、精确零方差、区间非有限：
    半宽与判定均“不可估”。
    """
    d = np.asarray(list(d_values), dtype=float)
    if len(d) > 0 and not np.isfinite(d).all():
        return math.nan, "不可估", False
    if len(d) < 2 or _all_equal(d):
        return math.nan, "不可估", False
    mean, sd, se, L, U = _t_interval(d, spec["statistics"]["ci_level"])
    if sd == 0.0 or not all(map(math.isfinite, (L, U))):
        return math.nan, "不可估", False
    hw = (U - L) / 2.0
    if not math.isfinite(hw):
        return math.nan, "不可估", False
    threshold = float(spec["precision"]["halfwidth_max_years"])
    return hw, ("是" if hw <= threshold else "否"), True


# ---- QTcF 操作检验（§3.7、§二公式）----

def qtcf(rr_ms, qt_ms):
    """QTcF = QT_ms / (RR_ms/1000)^(1/3)（PREREG2 §二 原文公式）。"""
    return qt_ms / ((rr_ms / 1000.0) ** (1.0 / 3.0))


@dataclass
class QtGateResult:
    status: str = "not_estimable"     # estimated / not_estimable
    n_pairs: int = 0
    mean: float = math.nan
    sd: float = math.nan
    se: float = math.nan
    ci_low: float = math.nan
    ci_high: float = math.nan
    unlocked: bool = False
    reason: str = ""


def qt_gate_evaluate(d_values, spec):
    """QT 闸门判定（§3.7 C4）：

    完整 QT 配对少于 2、存在非有限差值、精确零方差或区间非有限 -> 不可估并暂停
    （且不留数值型区间上下限）；其余情形仅在下限严格大于零时解锁。
    """
    r = QtGateResult()
    d = np.asarray(list(d_values), dtype=float)
    r.n_pairs = int(len(d))
    if len(d) > 0 and not np.isfinite(d).all():
        r.status = "not_estimable"
        r.reason = "nonfinite_difference"
        return r
    min_pairs = int(spec["qt_gate"]["min_pairs"])
    if len(d) < min_pairs:
        r.status = "not_estimable"
        r.reason = f"complete QT pairs {len(d)} < {min_pairs}"
        return r
    if _all_equal(d):
        r.mean = float(d[0])
        r.sd = 0.0
        r.se = 0.0
        r.ci_low = math.nan
        r.ci_high = math.nan
        r.status = "not_estimable"
        r.reason = "zero_variance"
        return r
    mean, sd, se, L, U = _t_interval(d, spec["statistics"]["ci_level"])
    r.mean, r.sd, r.se = mean, sd, se
    if sd == 0.0:
        r.ci_low = math.nan
        r.ci_high = math.nan
        r.status = "not_estimable"
        r.reason = "zero_variance"
        return r
    if not all(map(math.isfinite, (mean, sd, se, L, U))):
        r.ci_low = math.nan
        r.ci_high = math.nan
        r.status = "not_estimable"
        r.reason = "nonfinite_interval"
        return r
    r.ci_low, r.ci_high = L, U
    r.status = "estimated"
    r.unlocked = bool(L > 0)
    if not r.unlocked:
        r.reason = "lower_bound_not_above_zero"
    return r
