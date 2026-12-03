"""Plot the completed equal-AUS pair from its compact, verified readout."""

import argparse
import csv
import json
import math
from pathlib import Path


def load_results(path):
    data = json.loads(path.read_text())
    if not data["manual_verification_passed"]:
        raise ValueError("independent verification is required")
    ambient, projected = data["runs"]
    if (ambient["arm"], projected["arm"]) != ("ambient", "all"):
        raise ValueError("expected ambient and whole-source projected arms")
    steps = sorted(map(int, ambient["validation"]))
    if steps != sorted(map(int, projected["validation"])) or steps[-1] != 11445:
        raise ValueError("validation endpoints do not match")
    if steps != list(range(200, 11401, 200)) + [11445]:
        raise ValueError("incomplete validation curve")
    for run in (ambient, projected):
        values = list(run["validation"].values())
        if not all(math.isfinite(v) for v in values) or run["nan"] or run["skipped"]:
            raise ValueError("invalid training outcome")
        mean = sum(run["validation"][str(s)] for s in data["late_steps"])/len(data["late_steps"])
        if not math.isclose(mean, run["late_mean"], abs_tol=1e-12):
            raise ValueError("late mean does not agree with the curve")
        if run["final_loss"] != run["validation"]["11445"]:
            raise ValueError("endpoint does not agree with the curve")
    return data, steps


def report(source, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data, steps = load_results(source)
    ambient, projected = data["runs"]
    a = [ambient["validation"][str(s)] for s in steps]
    p = [projected["validation"][str(s)] for s in steps]
    delta = [y-x for x, y in zip(a, p)]
    output.mkdir(parents=True, exist_ok=True)
    with (output/"validation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "ambient_S", "projected_PS", "projected_minus_ambient"])
        writer.writerows(zip(steps, a, p, delta))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6), layout="constrained")
    for ax, lo, title in zip(axes[:2], (1000, 9000), ("Validation from step 1000", "Late validation")):
        ax.plot(steps, a, color="#2679A7", label="Ambient S", linewidth=1.8)
        ax.plot(steps, p, color="#C34D68", label="Projected P(S)", linewidth=1.8)
        ax.set(xlim=(lo, 11550), xlabel="Training step", ylabel="Validation loss", title=title)
        selected = [v for s, x, y in zip(steps, a, p) if s >= lo for v in (x, y)]
        pad = (max(selected)-min(selected))*0.08
        ax.set_ylim(min(selected)-pad, max(selected)+pad)
        ax.grid(axis="y", color="#DADFE2", linewidth=0.6)
        ax.legend(frameon=False, fontsize=9)
    ax = axes[2]
    ax.axhline(0, color="#4F555A", linewidth=0.9)
    ax.axvspan(9000, 11445, color="#EEF0F2", zorder=0)
    ax.plot(steps, delta, color="#615080", linewidth=1.7)
    ax.scatter([11445], [delta[-1]], color="#615080", s=18, zorder=3)
    ax.set(xlim=(1000, 11550), ylim=(-0.011, 0.007), xlabel="Training step",
           ylabel="Projected minus ambient", title="Validation loss difference")
    ax.text(0.04, 0.94, "Above zero: ambient better\nBelow zero: projected better",
            transform=ax.transAxes, va="top", fontsize=9)
    ax.grid(axis="y", color="#DADFE2", linewidth=0.6)
    for extension in ("png", "pdf"):
        fig.savefig(output/f"validation.{extension}", dpi=180)
    plt.close(fig)
    print(json.dumps({"points_per_run": len(steps), "difference": data["difference"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.source, args.output)
