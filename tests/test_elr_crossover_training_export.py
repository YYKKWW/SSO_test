"""Regression checks for the logged train/validation distinction."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("crossover_training_export",
    ROOT/"scripts/manifold/export_elr_crossover_training.py")
EXPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORT)


def log_text():
    lines = [f"iteration {step:8d}/ 11445 | consumed samples: {step*128:12d} | "
             "elapsed time per iteration (ms): 6000.5 | lm loss: 3.450000E+00 |"
             for step in (1, *range(10, 11441, 10))]
    lines += ["validation loss at iteration 11445 on validation set | lm loss value: 3.458612E+00 |"]
    return "\n".join(lines)


def test_training_ends_at_last_log_interval_not_validation_endpoint():
    train, validation = EXPORT.parse_log(log_text())
    assert len(train) == 1145 and train[-1]["step"] == 11440
    assert [r["log_window_updates"] for r in train[:3]] == [1, 9, 10]
    assert validation == {"11445": 3.458612}
    assert train[-1]["loss"] == 3.45


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "bad_batch", "nonfinite"])
def test_bad_logs_are_rejected(mutation):
    text = log_text()
    if mutation == "missing":
        text = text.split("\n", 1)[1]
    elif mutation == "duplicate":
        text += "\n"+text.splitlines()[0]
    elif mutation == "bad_batch":
        text = text.replace("consumed samples:         1280", "consumed samples:         1281")
    else:
        text = text.replace("3.450000E+00", "1E999")
    with pytest.raises(ValueError):
        EXPORT.parse_log(text)
