"""Angle semantics and persistent, not peak-based, representative-layer selection."""

import importlib
import json
from pathlib import Path

import numpy as np
import pytest


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/"scripts/manifold"))
    return importlib.import_module("report_module_angles")


def test_angle_definition_and_zero_vector(monkeypatch):
    m = module(monkeypatch)
    cos = np.array([0., .5, -.5, 1., 0.], dtype=np.float32)
    values = m.angles_from_scalars(cos, np.array([1., 1., 1., 1., 0.]))
    np.testing.assert_allclose(values[:4], [0., 30., 30., 90.], atol=2e-5)
    assert np.isnan(values[-1])
    with pytest.raises(ValueError):
        m.angles_from_scalars(np.array([1.1]), np.ones(1))


def test_layer_ranking_not_selected_by_a_single_peak(monkeypatch):
    m = module(monkeypatch)
    angles = np.ones((100, 28, 7, 4), dtype=np.float32)
    angles[:, 7, :, 1] = 4
    angles[:, 7, 5, 1] = 6
    angles[50, 2, 0, 1] = 89
    summary = m.summarize(angles, np.arange(1, 101), 51)
    assert summary["selected_layer_number"] == 8
    assert summary["selected_module"] == "mlp.up"
    assert summary["module_snapshot"][0]["momentum_max_layer_number"] == 3
    assert len(summary["layer_module_summary"]) == 196
    assert len(summary["module_snapshot"]) == 7
    assert summary["layer_ranking"][0]["layer_number"] == 8
    with pytest.raises(ValueError):
        m.summarize(angles, np.arange(1, 101), 3000)


def test_compact_export_preserves_full_statistics(monkeypatch, tmp_path):
    m = module(monkeypatch)
    angles = np.ones((100, 28, 7, 4), dtype=np.float32)
    angles[:, 7, :, 1] = 4
    angles[:, 7, 5, 1] = 6
    source = tmp_path/"source"
    source.mkdir()
    np.savez(source/"angles.npz", angles_deg=angles, steps=np.arange(1, 101))
    (source/"provenance.json").write_text(json.dumps(dict(export_sha256=m.digest(source/"angles.npz"))))
    target = tmp_path/"compact"
    m.compact(source, target, 51)
    summary = json.loads((target/"summary.json").read_text())
    assert summary["selected_layer_number"] == 8
    assert summary["layer_module_summary"] == m.summarize(angles, np.arange(1, 101), 51)["layer_module_summary"]
    with np.load(target/"selected_layer.npz") as data:
        np.testing.assert_array_equal(data["angles_deg"], angles[:, 7:8])
    assert m.digest(target/"selected_layer.npz") == summary["selected_export_sha256"]
