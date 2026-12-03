"""Guard against mixing pilots, canonical runs or different AUS references."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("projection_four_way", ROOT/"scripts/manifold/plot_projection_four_way.py")
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)
BASE = ROOT/"docs/experiments"
HISTORY = BASE/"frobenius_results_20261119/results.json"
PAIR = BASE/"projection_four_way_20261203/archived_pair.json"


def test_four_complete_historical_curves():
    curves = REPORT.load_curves(HISTORY, PAIR)
    assert len(curves) == 4
    expected = {"4427413": (3.458490, 3.476133285714286),
                "4519941": (3.461758, 3.4792349285714286),
                "4519942": (3.459183, 3.4770127142857143),
                "4427415": (3.462119, 3.4794527142857143)}
    for job, values in curves.items():
        assert len(values) == 58
        assert values[-1] == expected[job][0]
        assert sum(v for s, v in zip(REPORT.STEPS, values) if s in REPORT.LATE)/14 == pytest.approx(expected[job][1])


@pytest.mark.parametrize("bad", ["pilot", "reference", "missing_point"])
def test_invalid_archive_rejected(tmp_path, bad):
    data = json.loads(PAIR.read_text())
    row = next(r for r in data["runs"] if r["job"] == "4519941")
    if bad == "pilot":
        row["full_3b_endpoint_verified"] = False
    elif bad == "reference":
        row["reference_aus_sha256"] = "different reference"
    else:
        del row["validation"]["11445"]
    target = tmp_path/"archive.json"
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        REPORT.load_curves(HISTORY, target)
