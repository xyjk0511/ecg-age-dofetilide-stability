"""报告表：空白模板与结果表写出（§3.5、§3.6、§3.8、§四、§3.7）。

- blank_templates(spec)：方案承诺报告的每一项都有输出位置，数值留空。
- write_results(grant, tables, meta, out_dir, mode)：正式写入入口，
  第一步过闸门（合同一.1）；真实模式核对标记、输出目录干净、
  原子提交完成记录（合同五、六）。

阶段完成记录（qt_gate / age_inference / analyze）也由
write_stage_receipt 写出；完成记录是后续阶段核对上游工件的凭据。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from . import gate as gate_mod
from .gate import GateRejection


# 条目 11：正式表与空白模板共用同一份列定义（列名、列序一致）。
# 各分析阶段在 cli 内按这里的键取列；新增交付表只在此登记一处。
TABLE_COLUMNS = {
    "statistics.csv": [
        "trial", "contrast", "n", "mean_years", "sd_years", "se_years",
        "ci95_low_years", "ci95_high_years", "loo_mean_min_years",
        "loo_mean_max_years", "estimable", "small_sample_report",
        "decision", "halfwidth_years", "halfwidth_le_2yr"],
    "adjudication.csv": [
        "trial", "contrast", "n", "mean_years", "sd_years", "se_years",
        "ci95_low_years", "ci95_high_years", "loo_mean_min_years",
        "loo_mean_max_years", "estimable", "small_sample_report",
        "decision", "halfwidth_years", "halfwidth_le_2yr",
        "sign_positive", "crosses_zero"],
    "individual_differences.csv": [
        "trial", "subject", "D_years", "exceeds_external_reference_7p2"],
    "flow_table.csv": ["trial", "step", "n", "unit", "note"],
    "qc_summary.csv": [
        "trial", "candidate_records", "qc_passed", "qc_failed",
        "qc_failure_rate"],
    "sequence_visit_summary.csv": [
        "trial", "planned_sequence", "visit", "n_randomized",
        "n_included", "n_missing"],
    "morning_window_control.csv": [
        "trial", "contrast", "n", "mean_years", "sd_years", "se_years",
        "ci95_low_years", "ci95_high_years", "note"],
    "qt_gate.csv": [
        "trial", "n_pairs", "mean_ms", "sd_ms", "se_ms",
        "ci95_low_ms", "ci95_high_ms", "status", "unlocked",
        "conclusion"],
    "subject_status.csv": [
        "subject", "complete", "first_fail_reason"],
}


def blank_templates(spec, out_dir) -> Path:
    """写全部空白结果表模板；列定义与正式表共用 TABLE_COLUMNS。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # subject_status_*.csv 按试验命名（合成 analyze 实际输出为
    # subject_status_ecgdmmld.csv / subject_status_ecgcipa.csv）。
    for trial in spec.get("trials", {}):
        pd.DataFrame(columns=TABLE_COLUMNS["subject_status.csv"]).to_csv(
            out / f"subject_status_{trial}.csv", index=False)
    for name, cols in TABLE_COLUMNS.items():
        if name == "subject_status.csv":
            continue
        pd.DataFrame(columns=cols).to_csv(out / name, index=False)
    return out


def render_individual_diff_plot(d_map: dict, trial: str, out_path) -> Path:
    """§3.8 个体层面报告：绘制个体差值 D_i 散点/瀑布分布图（无头 Agg 后端）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    items = sorted(d_map.items(), key=lambda kv: (float(kv[1]), str(kv[0])))
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=120)
    if items:
        labels = [k for k, _ in items]
        vals = [float(v) for _, v in items]
        xs = list(range(len(vals)))
        ax.bar(xs, vals, width=0.65, color="#4C78A8", alpha=0.82, zorder=2)
        ax.scatter(xs, vals, color="#1F3B5C", s=24, zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No complete subjects (n=0)", ha="center",
                va="center", transform=ax.transAxes)
    ax.axhline(0.0, color="#333333", linewidth=1.0)
    ax.axhline(5.0, color="#D62728", linestyle="--", linewidth=0.9,
               label="±5 yr study scale")
    ax.axhline(-5.0, color="#D62728", linestyle="--", linewidth=0.9)
    ax.axhline(7.2, color="#8C564B", linestyle=":", linewidth=0.9,
               label="±7.2 yr external ref (Conners 2025)")
    ax.axhline(-7.2, color="#8C564B", linestyle=":", linewidth=0.9)
    ax.set_title(f"{trial} Individual Paired Differences (D_i, predicted age years)")
    ax.set_ylabel("D_i (predicted age years)")
    ax.set_xlabel("Subject")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(str(p), format="png")
    plt.close(fig)
    return p


def _check_out_dir_clean(out: Path):
    """正式输出目录不得有预先存在的文件（G12，含隐藏文件）。"""
    if out.exists():
        preexisting = [p for p in out.rglob("*") if p.is_file()]
        if preexisting:
            raise GateRejection(
                gate_mod.E_OUTPUT_DIRTY,
                f"formal output dir not empty: {preexisting[:5]}")


def write_results(grant, tables: dict, meta: dict, out_dir, *, mode,
                  plot_callbacks: dict | None = None):
    """正式写入入口（合同一.1 第一步过闸门；合同六.3 原子提交）。

    mode="real"：grant 必须来自 request_grant；meta 不得带合成标记；
    输出目录必须干净；先写暂存目录再原子改名，附 _completion.json。
    plot_callbacks: {filename: callable(path)}，在暂存目录里生成图并一并原子提交。
    mode="synthetic"：只写带 synthetic 标记的结果。
    """
    out = Path(out_dir)
    if mode == "real":
        if grant is None or getattr(grant, "mode", None) != "real":
            raise GateRejection(gate_mod.E_NO_RELEASE,
                                "formal write without a real grant")
        if meta.get("synthetic"):
            raise GateRejection(gate_mod.E_PROVENANCE,
                                "synthetic artifact cannot be formal")
        _check_out_dir_clean(out)
    else:
        meta = dict(meta)
        meta["synthetic"] = True
    tmp = out.parent / (out.name + ".staging")
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    names = []
    for name, df in tables.items():
        df.to_csv(tmp / name, index=False)
        names.append(name)
    for fname, cb in (plot_callbacks or {}).items():
        cb(tmp / fname)
        names.append(fname)
    (tmp / "_meta.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False, default=str),
        encoding="utf-8")
    comp = {"mode": mode, "tables": sorted(names),
            "run_id": meta.get("run_id", getattr(grant, "run_id", "synthetic"))}
    if grant is not None and getattr(grant, "binding", None):
        comp["input_roles"] = sorted(grant.binding.role_to_path)
    (tmp / "_completion.json").write_text(
        json.dumps(comp, indent=1, ensure_ascii=False), encoding="utf-8")
    if out.exists():
        import shutil
        shutil.rmtree(out)
    os.replace(tmp, out)
    return out


def write_stage_receipt(stage_dir, receipt: dict):
    """阶段完成记录（qt_gate/age_inference/analyze）：后续阶段据以核对。"""
    d = Path(stage_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{receipt.get('artifact_type', 'receipt')}.json"
    p.write_text(json.dumps(receipt, indent=1, ensure_ascii=False,
                            default=str), encoding="utf-8")
    return p


def read_stage_receipt(stage_dir, artifact_type):
    """读上游阶段完成记录；缺失返回 None（由调用方按闸门拒绝）。"""
    p = Path(stage_dir) / f"{artifact_type}.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))
