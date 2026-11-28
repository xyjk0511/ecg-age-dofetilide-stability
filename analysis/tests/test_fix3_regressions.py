"""recheck2 的四项回归。放行文件、临床表、波形与模型替身均在测试中生成。"""
import builtins
import io
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from analysis import cli, gate, roster, synth
from analysis.spec import load_spec, trial_spec
from conftest import read_json, rebind_root, write_json
from test_agy2_regressions import _build_two_trial_fixture, _two_trial_base_args
from test_final2_regressions import (
    _build_full_wave_fixture, _make_real_trust, _write_stub_model_files,
)


def test_fix3_foreign_owner_starting_with_letter():
    adeg = synth.cipa_adeg_rows(["201"])
    mapping = {r: f"raw/201/{r}" for r in adeg["EGREFID"] if r}
    mapping["C00001"] = "raw/A299/C00001"
    with pytest.raises(roster.TrialStopError) as stopped:
        roster.build_roster_ecgcipa(adeg, synth.cipa_adsl_rows(["201"]),
                                    trial_spec(load_spec(), "ecgcipa"), mapping)
    assert stopped.value.code == roster.E_ROSTER_CONFLICT


def test_fix3_excluded_dmm_period_with_missing_tpt(tmp_path):
    df = synth.dmmld_clinical_rows(["101"])
    excluded = df.iloc[[0]].assign(TRTA="Moxifloxacin", TPT="", EGREFID="OTHER")
    csv = tmp_path / "clinical.csv"
    pd.concat([df, excluded]).to_csv(csv, index=False)
    spec = trial_spec(load_spec(), "ecgdmmld")
    control = roster.build_roster_ecgdmmld(pd.read_csv(csv), spec)
    assert len(control) == 10
    parsed = roster.read_clinical_csv(None, csv, spec["structural_columns"],
                                      mode="synthetic")
    assert parsed.loc[parsed.EGREFID == "OTHER", "TPT"].iloc[0] is pd.NA
    pd.testing.assert_frame_equal(roster.build_roster_ecgdmmld(parsed, spec),
                                  control)


@pytest.fixture
def approved_run(tmp_path):
    spec = load_spec()
    fx = _build_full_wave_fixture(
        tmp_path, synth.dmmld_clinical_rows(["101", "102", "103"]),
        synth.cipa_adeg_rows(["201"]), synth.cipa_adsl_rows(["201"]))
    weights, source, _, _, model = _write_stub_model_files(tmp_path / "model")
    trust = _make_real_trust(tmp_path / "trust", fx["manifest"], model)
    args = SimpleNamespace(**trust, input_root=fx["input_dir"], spec_override=[],
                           work=tmp_path / "work", with_qt=True, trials="all",
                           wave_dir=fx["wave_dir"], weights_dir=weights,
                           model_source=source)

    def run(stage, trials="all"):
        args.stage, args.trials = stage, trials
        grant = cli._real_grant(args, spec)
        stages = {"roster": cli._do_roster, "qt_gate": cli._do_qt_gate,
                  "age_inference": cli._do_age_inference, "analyze": cli._do_analyze}
        return stages[stage](grant, spec, args, mode="real")

    run("roster")
    run("qt_gate")
    run("age_inference")
    assert len(read_json(args.work / "stages" / "record_values.json")) == 144
    return run, args, trust


def _renew_approval(trust, change_model, model_dir):
    release = read_json(trust["release"])
    pp = release["approved_preprocess"]
    rr = read_json(pp["reproduction_receipt_file"])
    if change_model:
        *_, model = _write_stub_model_files(model_dir, factor_literal="2.0")
        release["approved_model_artifacts"] = rr["model_artifacts"] = model
    else:
        source = Path(pp["preprocess_file"])
        source.write_bytes(source.read_bytes() + b"\n# revision two\n")
        pp["preprocess_sha256"] = rr["preprocess_sha256"] = gate.sha256_file(source)
    write_json(pp["reproduction_receipt_file"], rr)
    pp["reproduction_receipt_sha256"] = gate.sha256_file(pp["reproduction_receipt_file"])
    write_json(trust["release"], release)
    rebind_root(trust)


@pytest.mark.parametrize("field,error", [("preprocess", gate.E_PREPROCESS),
                                          ("model", gate.E_MODEL_HASH)])
def test_fix3_partial_inference_after_reapproval(approved_run, field, error):
    run, args, trust = approved_run
    _renew_approval(trust, field == "model", args.model_source.parent)
    stages = args.work / "stages"
    total = stages / "record_values.json"
    old_total = total.read_bytes()
    with pytest.raises(gate.GateRejection) as stopped:
        run("age_inference", "ecgcipa")
    assert stopped.value.code == error
    assert not total.exists() or total.read_bytes() == old_total
    summary = cli.reporting.read_stage_receipt(stages, "age_inference_receipt")
    assert summary is None or summary["committed"] is False


def test_fix3_analyze_old_matching_receipts_after_reapproval(approved_run):
    run, args, trust = approved_run
    _renew_approval(trust, False, args.model_source.parent)
    with pytest.raises(gate.GateRejection) as stopped:
        run("analyze")
    assert stopped.value.code == gate.E_PREPROCESS
    assert not (args.work / "analyze" / "_completion.json").exists()


@pytest.mark.parametrize("scenario", ["pause", "mode", "run_id", "upstream"])
def test_fix3_old_trial_checked_before_read(tmp_path, monkeypatch, capsys, scenario):
    fx = _build_two_trial_fixture(tmp_path)
    work = tmp_path / "work"
    base = _two_trial_base_args(fx, work)
    assert cli.main(base + ["--stage", "roster"]) == 0
    assert cli.main(base + ["--stage", "qt_gate", "--with-qt"]) == 0
    infer = base + ["--stage", "age_inference", "--wave-dir", str(fx["wave_dir"])]
    assert cli.main(infer + ["--trials", "ecgdmmld"]) == 0
    stages = work / "stages"
    if scenario == "pause":
        synth.dmmld_clinical_rows(["101", "102", "103"], qt_active_extra=0,
                                  jitter=False).to_csv(fx["dmm_csv"], index=False)
        assert cli.main(base + ["--stage", "qt_gate", "--with-qt"]) == 0
        assert read_json(stages / "qt_gate_receipt.json")["conclusion"] == "pause"
    else:
        path = stages / "age_inference_receipt_ecgdmmld.json"
        rec = read_json(path)
        if scenario == "upstream":
            rec["upstream_receipts"]["roster_receipt"] = "00" * 32
        else:
            rec[scenario] = "real" if scenario == "mode" else "previous-run"
        write_json(path, rec)

    blocked = stages / "record_values_ecgdmmld.json"
    def guard(opener):
        def open_checked(file, *args, **kwargs):
            if isinstance(file, (str, Path)) and Path(file) == blocked:
                pytest.fail(f"opened old ECGDMMLD predictions during {scenario}")
            return opener(file, *args, **kwargs)
        return open_checked
    monkeypatch.setattr(builtins, "open", guard(builtins.open))
    monkeypatch.setattr(io, "open", guard(io.open))
    rc = cli.main(infer + ["--trials", "ecgcipa"])
    summary = cli.reporting.read_stage_receipt(stages, "age_inference_receipt")
    if scenario == "pause":
        assert rc == 0
        assert summary["committed"] and not summary["qt_ecgdmmld_unlocked"]
        assert summary["trials_executed"] == ["ecgcipa"]
        values = read_json(stages / "record_values.json")
        assert len(values) == 54 and all(k.startswith("ecgcipa::") for k in values)
    else:
        assert rc == 10 and gate.E_PROVENANCE in capsys.readouterr().err
        assert summary is None or summary["committed"] is False
