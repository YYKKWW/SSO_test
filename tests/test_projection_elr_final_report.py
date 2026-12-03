"""Checks for the compact completed projection comparison."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "projection_elr_final_report", ROOT/"scripts/manifold/report_projection_elr_final.py"
)
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)
RESULTS = ROOT/"docs/experiments/projection_elr_final_20261203/results.json"


def test_completed_curve_and_independent_receipt():
    data, steps = REPORT.load_results(RESULTS)
    receipt = json.loads(RESULTS.with_name("verification.json").read_text())
    assert data["source_commit"] == receipt["source_commit"]
    assert data["verifier_sha256"] == receipt["verifier_sha256"]
    checked = {r["job"]: r for r in receipt["runs"]}
    for run in data["runs"]:
        assert run["validation"] == checked[run["job"]]["validation"]
        assert run["config_sha256"] == checked[run["job"]]["config_sha256"]
        assert run["heldout_records"] == 315
        assert run["trace_checks"]["aus_measurements"] == 11445*196
    ambient, projected = data["runs"]
    assert len(steps) == 58
    assert data["late_steps"] == list(range(9000, 11401, 200)) + [11445]
    assert sum(projected["validation"][str(s)] < ambient["validation"][str(s)]
               for s in data["late_steps"]) == 0
    assert projected["final_loss"]-ambient["final_loss"] == pytest.approx(0.002666)


@pytest.mark.parametrize("mutation", ["missing_endpoint", "wrong_mean", "no_verification"])
def test_incomplete_or_inconsistent_readout_is_rejected(tmp_path, mutation):
    data = json.loads(RESULTS.read_text())
    if mutation == "missing_endpoint":
        del data["runs"][1]["validation"]["11445"]
    elif mutation == "wrong_mean":
        data["runs"][0]["late_mean"] += 0.01
    else:
        data["manual_verification_passed"] = False
    target = tmp_path/"results.json"
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        REPORT.load_results(target)
