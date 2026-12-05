"""Data integrity checks for the completed four-arm crossover report."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "crossover_report", ROOT/"scripts/manifold/report_elr_crossover_final.py"
)
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)
RESULTS = ROOT/"docs/experiments/elr_crossover_final_20261205/results.json"


def test_complete_results_and_shared_prefix_receipt():
    data = REPORT.load_results(RESULTS)
    receipt = json.loads(RESULTS.with_name("verification.json").read_text())
    assert receipt["passed"] and receipt["mode"] == "main"
    assert receipt["source_commit"] == data["source_commit"]
    assert receipt["prefix_pairs"] == [["AA", "AB"], ["BB", "BA"]]
    for arm, run in data["runs"].items():
        checked = receipt["runs"][arm]
        assert run["job"] == checked["job"]
        assert run["trace_checks"] == checked["report"]
        assert run["trace_checks"]["aus_measurements"] == 11445*196
        assert len(run["audit_pairs"]) == 330
        assert all(len(pair["batch_differences"]) == 8 for pair in run["audit_pairs"])
        assert all(pair["restoration_max_error"] <= 1e-6 for pair in run["audit_pairs"])
        assert checked["initial"] == receipt["runs"]["AA"]["initial"]
    for left, right in receipt["prefix_pairs"]:
        assert receipt["runs"][left]["switch"] == receipt["runs"][right]["switch"]
    contrasts = REPORT.contrasts(data)
    assert contrasts["AB-AA"]["final_loss"] == pytest.approx(0.000235)
    assert contrasts["AB-AA"]["late_mean"] == pytest.approx(-0.0000237857142857)
    assert contrasts["BB-BA"]["final_loss"] == pytest.approx(0.001627)


@pytest.mark.parametrize("mutation", ["endpoint", "mean", "prefix", "verification", "health"])
def test_inconsistent_data_is_rejected(tmp_path, mutation):
    data = json.loads(RESULTS.read_text())
    if mutation == "endpoint":
        del data["runs"]["AA"]["validation"]["11445"]
    elif mutation == "mean":
        data["runs"]["BA"]["late_mean"] += 0.01
    elif mutation == "prefix":
        data["runs"]["AB"]["validation"]["5000"] += 0.01
    elif mutation == "verification":
        data["verification_passed"] = False
    else:
        data["runs"]["BB"]["health"]["nan"] = 1
    target = tmp_path/"results.json"
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        REPORT.load_results(target)


def test_complete_training_curve_and_matching_provenance():
    data = REPORT.load_results(RESULTS)
    training = REPORT.load_training(RESULTS.with_name("training.json"), data)
    assert training["final_logged_training_step"] == 11440
    for left, right in (("AA", "AB"), ("BB", "BA")):
        a = [(r["step"], r["loss"]) for r in training["runs"][left]["training"] if r["step"] <= 5000]
        b = [(r["step"], r["loss"]) for r in training["runs"][right]["training"] if r["step"] <= 5000]
        assert a == b
    assert len(training["runs"]["AA"]["training"]) == 1145


@pytest.mark.parametrize("mutation", ["provenance", "job", "missing_point", "nonfinite", "bad_quantiles"])
def test_inconsistent_training_is_rejected(tmp_path, mutation):
    data = REPORT.load_results(RESULTS)
    training = json.loads(RESULTS.with_name("training.json").read_text())
    if mutation == "provenance":
        training["source_commit"] = "different source"
    elif mutation == "job":
        training["runs"]["AA"]["job"] = "1"
    elif mutation == "missing_point":
        training["runs"]["AA"]["training"].pop()
    elif mutation == "nonfinite":
        training["runs"]["AA"]["training"][0]["loss"] = float("nan")
    else:
        training["runs"]["AA"]["geometry"][0]["aus_p10"] = 1.
    target = tmp_path/"training.json"
    target.write_text(json.dumps(training))
    with pytest.raises(ValueError):
        REPORT.load_training(target, data)
