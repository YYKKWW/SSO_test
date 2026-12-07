"""Completed AIR-versus-cosine comparison must retain failed-to-improve outcomes."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location("air_report",ROOT/"scripts/manifold/report_air_elr_final.py")
REPORT=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)
RESULTS=ROOT/"docs/experiments/air_elr_final_20261207/results.json"


def test_completed_pair_and_same_cosine_start():
    air=REPORT.load_air(RESULTS)
    cosine=json.loads((ROOT/"docs/experiments/elr_crossover_final_20261205/results.json").read_text())
    delta=REPORT.comparisons(air,cosine)
    assert delta["AA"]["final_air_minus_cosine"]==pytest.approx(.002662)
    assert delta["BB"]["final_air_minus_cosine"]==pytest.approx(.008541)
    assert delta["AA"]["late_air_worse"]==13
    assert delta["BB"]["late_air_worse"]==14
    assert all(r["initial_numeric_state_matches_cosine"] for r in air["runs"].values())
    assert all(len(r["training"])==1145 for r in air["runs"].values())


@pytest.mark.parametrize("mutation",["endpoint","late_mean","verification","health"])
def test_incomplete_or_inconsistent_readout_is_rejected(tmp_path,mutation):
    data=json.loads(RESULTS.read_text())
    if mutation=="endpoint": del data["runs"]["AA"]["validation"]["11445"]
    elif mutation=="late_mean": data["runs"]["AA"]["late_mean"]+=.01
    elif mutation=="verification": data["verification_passed"]=False
    else: data["runs"]["BB"]["health"]["nan"]=1
    output=tmp_path/"results.json";output.write_text(json.dumps(data))
    with pytest.raises(ValueError):REPORT.load_air(output)
