import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("lr_analysis", ROOT/"scripts/manifold/analyze_projection_lr.py")
REPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REPORT)
SOURCE = ROOT/"docs/experiments/projection_lr_river_20261204/trace_reduction.json"


def test_alignment_schedule_and_phase_signs():
    _, rows = REPORT.aligned(SOURCE)
    stats = REPORT.statistics(rows)
    assert len(rows) == 58
    assert stats["warmup_validation_points"] == 1
    assert rows[-1]["loss_gap"] == pytest.approx(0.002666)
    assert rows[-1]["nominal_lr"] == pytest.approx(0.001)
    assert stats["correlations"]["all"]["nominal_lr"]["pearson"] == pytest.approx(0.07436307224987815)
    assert stats["correlations"]["400_to_5000"]["nominal_lr"]["pearson"] > 0
    assert stats["correlations"]["late"]["nominal_lr"]["pearson"] < 0


def test_spearman_average_ties():
    assert np.array_equal(REPORT.ranks(np.array([2., 1., 2., 3.])), np.array([1.5, 0., 1.5, 3.]))


@pytest.mark.parametrize("bad", ["next_lr", "missing", "schedule"])
def test_bad_alignment_rejected(tmp_path, bad):
    data = json.loads(SOURCE.read_text())
    for run in data["runs"]:
        if bad == "next_lr":
            run["samples"][0]["nominal_lr"]["median"] += 1e-5
        elif bad == "missing":
            run["samples"].pop()
        else:
            run["warmup_updates"] = 250
    target = tmp_path/"trace.json"
    target.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        REPORT.aligned(target)
