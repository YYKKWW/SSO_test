"""Summarize the frozen three-arm warm transfer from downloaded evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics


VAL = re.compile(
    r"validation loss at iteration (\d+)(?: on validation set)?"
    r" \| lm loss value: ([0-9.E+\-]+)"
)


def collect(path):
    config = json.loads((path / "launch_config.json").read_text())
    stats = json.loads((path / "snapshots/pilot_statistics.json").read_text())
    audit = json.loads((path / "bf16_step_audit.json").read_text())
    log = (path / "train.log").read_text()
    curve = [{"step": int(s), "loss": float(v)} for s, v in VAL.findall(log)]
    assert [p["step"] for p in curve] == list(range(250, 5501, 250)) + [5723]
    assert all((path / name).exists() for name in ("COMPLETED", "TRAINING_COMPLETED"))
    assert stats["successful_training"] and not config["smoke"]
    counts = stats["counts"]
    assert counts["updates"] == counts["trial_solves"] == 5722 * 252
    assert counts["small_ritz_svd"] == counts["trial_solves"] + 252
    assert stats["actual_elr_matched"] is False
    assert stats["online_full_svd_fallback"] is False
    for counter in ("skipped", "nan"):
        values = [int(x) for x in re.findall(rf"number of {counter} iterations:\s*(\d+)", log)]
        assert values and max(values) == 0
    rows = audit["rows"]
    near = [r for r in rows if r["actual_near"]]
    near_ratios = [r["results"]["actual"]["spectral_elr_over_half_d0"] for r in near]
    per_step = []
    pattern = re.compile(
        r"iteration\s+(\d+)/\s*5723.*?spel-pgd pgd branches: (\d+)/(\d+)"
    )
    for step, numerator, denominator in pattern.findall(log):
        per_step.append(dict(step=int(step), near=int(numerator), components=int(denominator)))
    return {
        "job": path.name,
        "method": stats["method"],
        "final_loss": curve[-1]["loss"],
        "last_four_mean": statistics.mean(p["loss"] for p in curve[-4:]),
        "main_training_validation_seconds": int((path / "training_wall_seconds.txt").read_text()),
        "near_fraction_positive_lr": counts["near"] / counts["updates"],
        "capacity_overflow_fraction_near": counts["direction_cap_overflow"] / counts["near"],
        "sampled_near_counts": per_step,
        "validation_curve": curve,
        "offline_audit": {
            "samples": len(rows), "near_samples": len(near),
            "steps": sorted({r["step"] for r in rows}),
            "max_gap_absolute_error": max(abs(r["cached_gap"] - r["exact_gap"]) for r in rows),
            "max_absolute_returned_radius_error": max(abs(r["results"]["actual"]["radius_relative_error"]) for r in rows),
            "false_near": sum(r["actual_near"] and r["exact_gap"] > 2e-4 for r in rows),
            "missed_near": sum(not r["actual_near"] and r["exact_gap"] <= 2e-4 for r in rows),
            "actual_near_bf16_spectral_elr_over_same_state_half_d0": {
                "min": min(near_ratios), "median": statistics.median(near_ratios),
                "max": max(near_ratios),
            },
            "scope": "32 selected snapshots per arm, not an unbiased trajectory-wide audit; no activation/output ELR",
        },
        "config": config,
        "statistics": stats,
        "log_sha256": hashlib.sha256((path / "train.log").read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [collect(args.results / f"4519937_{i}") for i in range(3)]
    excluded = {"KERNEL_WARM_P2GD_MODE", "KERNEL_SNAPSHOT_DIR"}
    shared = [{k: v for k, v in r["config"].items() if k not in excluded} for r in rows]
    assert shared[0] == shared[1] == shared[2]
    report = {
        "checked_at": "2026-12-03T15:18:22+08:00",
        "scheduler_states": ["COMPLETED 0:0"] * 3,
        "scheduler_elapsed_seconds": [64784, 64625, 64651],
        "rows": rows,
        "warnings": [
            "Only one seed. No online BF16 actual-step matching or output ELR matching.",
            "Small Ritz SVD counts are not full-matrix SVD counts.",
            "Adapter near_repeats and host per-component burst counters disagree; do not use interchangeably or infer a repeated-branch rate from the adapter counter.",
            "Block8 saturation is censored: window_gt8=0 does not certify the absence of larger clusters.",
            "Archived legacy flags do not describe the opt-in adapter; actual return is approximate radial for both branches.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for row in rows:
        print(row["job"], row["method"], row["final_loss"], row["last_four_mean"])


if __name__ == "__main__":
    main()
