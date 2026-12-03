"""Descriptive LR/ELR versus validation-gap analysis; no causal p-values."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    first = np.cumsum(counts)-counts
    return (first+(counts-1)/2)[inverse]


def correlation(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def aligned(source):
    data = json.loads(source.read_text())
    if sorted(r["job"] for r in data["runs"]) != ["4537211", "4537212"]:
        raise ValueError("need the canonical equal-AUS pair, not mixed recipes")
    ambient = next(r for r in data["runs"] if r["job"] == "4537211")
    projected = next(r for r in data["runs"] if r["job"] == "4537212")
    expected = list(range(200, 11401, 200)) + [11445]
    if any([s["step"] for s in r["samples"]] != expected for r in (ambient, projected)):
        raise ValueError("validation steps are missing or misaligned")
    if any((r["warmup_updates"], r["train_updates"], r["peak_lr"], r["min_lr_ratio"])
           != (229, 11445, 0.01, 0.1) for r in (ambient, projected)):
        raise ValueError("unexpected learning-rate schedule")
    rows = []
    for a, p in zip(ambient["samples"], projected["samples"]):
        if a["nominal_lr"] != p["nominal_lr"]:
            raise ValueError("nominal schedules differ")
        row = dict(step=a["step"], nominal_lr=a["nominal_lr"]["median"],
                   median_trial_elr=a["trial_elr"]["median"], median_aus=a["aus"]["median"],
                   ambient_loss=a["validation"], projected_loss=p["validation"],
                   loss_gap=p["validation"]-a["validation"],
                   ambient_momentum_angle_deg=a["momentum_angle_median_deg"])
        if not all(np.isfinite(v) for v in row.values()):
            raise ValueError("nonfinite observation")
        # Optimizer update n uses the LR after n-1 completed scheduler increments.
        t = row["step"]-1
        scheduled = 0.01*t/229 if t <= 229 else 0.001+0.009*(1+np.cos(np.pi*(t-229)/(11445-229)))/2
        if abs(row["nominal_lr"]-scheduled) > 1e-8:
            raise ValueError("logged LR is not aligned to the producing optimizer update")
        rows.append(row)
    return data, rows


def statistics(rows):
    steps = np.array([r["step"] for r in rows])
    gap = np.array([r["loss_gap"] for r in rows])
    windows = {"all": steps > 0, "post_warmup": steps > 229,
               "from_1000": steps >= 1000, "400_to_5000": (steps >= 400)&(steps <= 5000),
               "from_5000": steps >= 5000, "late": steps >= 9000}
    result = {}
    for label, mask in windows.items():
        result[label] = dict(n=int(mask.sum()), **{field: dict(
            pearson=correlation(np.array([r[field] for r in rows])[mask], gap[mask]),
            spearman=correlation(ranks(np.array([r[field] for r in rows])[mask]), ranks(gap[mask])))
            for field in ("nominal_lr", "median_trial_elr", "median_aus")})
    return dict(delta_definition="projected loss minus ambient loss; negative favors preprojection",
                warmup_validation_points=int((steps <= 229).sum()), correlations=result,
                warning="Single autocorrelated training pair; phases/windows are descriptive, not causal tests. No p-values.")


def report(source, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, rows = aligned(source)
    stats = statistics(rows)
    output.mkdir(parents=True, exist_ok=True)
    (output/"analysis.json").write_text(json.dumps(stats, indent=2, allow_nan=False)+"\n")
    with (output/"aligned.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    steps = np.array([r["step"] for r in rows])
    lr = np.array([r["nominal_lr"] for r in rows])
    elr = np.array([r["median_trial_elr"] for r in rows])
    gap = np.array([r["loss_gap"] for r in rows])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7), layout="constrained")
    axes[0].plot(steps, lr, color="#276B9F", label="Logged nominal LR")
    axes[0].plot(steps, elr, color="#C74C68", linestyle="--", label="Median actual trial ELR")
    axes[0].set(xlim=(0, 11600), title="Schedule at validation checkpoints", xlabel="Training step",
                ylabel="Relative step")
    axes[0].legend(frameon=False, fontsize=8)
    keep = steps >= 1000
    axes[1].plot(steps[keep], gap[keep], color="#66517D")
    axes[1].axhline(0, color="#555C60", linewidth=0.8)
    axes[1].axvspan(9000, 11445, color="#EEF0F2", zorder=0)
    axes[1].set(title="Loss gap from step 1000", xlabel="Training step", ylabel="Projected minus ambient")
    scatter = axes[2].scatter(lr[keep], gap[keep], c=steps[keep], cmap="viridis", s=22)
    axes[2].axhline(0, color="#555C60", linewidth=0.8)
    axes[2].set(title="Same trajectory is not an LR sweep", xlabel="Logged nominal LR",
                ylabel="Projected minus ambient")
    fig.colorbar(scatter, ax=axes[2], label="Training step", fraction=0.05)
    for ax in axes:
        ax.grid(axis="y", color="#E0E4E7", linewidth=0.6)
    for extension in ("png", "pdf"):
        fig.savefig(output/f"lr_loss_gap.{extension}", dpi=180)
    plt.close(fig)
    print(json.dumps(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.source, args.output)
