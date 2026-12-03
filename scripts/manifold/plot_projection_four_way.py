"""Plot the four historical full-3B projection recipes, not the canonical pair."""

import argparse
import csv
import json
import math
from pathlib import Path

RECIPES = (
    ("4427413", "MuonH: neither projection", "#276B9F", "-"),
    ("4519941", "MCSD + unit-F: pre only", "#D38C31", "--"),
    ("4519942", "Post-projection only", "#138C87", "-."),
    ("4427415", "MCSD-TP + unit-F: both", "#C74C68", "-"),
)
STEPS = list(range(200, 11401, 200)) + [11445]
LATE = list(range(9000, 11401, 200)) + [11445]


def load_curves(history, archived):
    old = json.loads(history.read_text())["runs"]
    pair = json.loads(archived.read_text())
    if (pair["width"], pair["seed"], pair["full_steps"]) != (256, 1234, 11445):
        raise ValueError("unexpected archived protocol")
    reference = old["4427413"]["aus"]["sha256"]
    rows = {}
    for job in ("4427413", "4427415"):
        row = old[job]
        cfg, training = row["config"], row["config"]["training"]
        if (cfg["model"]["hidden_size"], training["seed"], training["momentum_beta"],
                training["nesterov"], cfg["train_iters"]) != (256, 1234, 0.95, True, 11445):
            raise ValueError("unexpected historical protocol")
        if row["training_health"] != {"skipped": 0, "nan": 0}:
            raise ValueError("unhealthy historical run")
        rows[job] = row["validation"]
    if old["4427415"]["aus"]["reference_sha256"] != reference:
        raise ValueError("historical replay target differs")
    for job in ("4519941", "4519942"):
        matches = [r for r in pair["runs"] if r["job"] == job and not r["gate"]]
        if len(matches) != 1:
            raise ValueError("missing or duplicate archived main run")
        row = matches[0]
        if (not row["full_3b_endpoint_verified"] or row["state"] != "COMPLETED"
                or row["slurm_exit_code"] != "0:0" or row["trace_steps"] != 11445
                or row["reference_aus_sha256"] != reference
                or row["nan_iterations"] or row["skipped_iterations"]):
            raise ValueError("incomplete or mismatched archived main run")
        rows[job] = row["validation"]
    curves = {}
    for job, _, _, _ in RECIPES:
        if sorted(map(int, rows[job])) != STEPS:
            raise ValueError("incomplete validation curve")
        values = [rows[job][str(s)] for s in STEPS]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("nonfinite validation loss")
        curves[job] = values
    return curves


def plot(history, archived, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator

    curves = load_curves(history, archived)
    output.mkdir(parents=True, exist_ok=True)
    with (output/"validation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["step"] + [f"validation_{r[0]}" for r in RECIPES])
        writer.writerows([step] + [curves[r[0]][i] for r in RECIPES] for i, step in enumerate(STEPS))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.titlesize": 11})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.25))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.15, top=0.73, wspace=0.34)
    handles = []
    for job, label, color, style in RECIPES:
        for j, ax in enumerate(axes[:2]):
            line, = ax.plot(STEPS, curves[job], color=color, linestyle=style, linewidth=1.65, label=label)
            if j == 0:
                handles.append(line)
        if job != "4427413":
            delta = [v-ref for v, ref in zip(curves[job], curves["4427413"])]
            axes[2].plot(STEPS, delta, color=color, linestyle=style, linewidth=1.65)
    for ax, title in zip(axes, ("Complete validation curve", "Late-stage detail", "Difference from MuonH")):
        ax.set(xlabel="Training step", title=title)
        ax.grid(axis="y", color="#DFE3E7", linewidth=0.65)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].set(xlim=(0, 11600), ylabel="Validation loss")
    late_values = [v for values in curves.values() for s, v in zip(STEPS, values) if s >= 9000]
    padding = (max(late_values)-min(late_values))*0.08
    axes[1].set(xlim=(9000, 11550), ylim=(min(late_values)-padding, max(late_values)+padding),
                ylabel="Validation loss")
    axes[1].yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axes[2].axhline(0, color="#50575D", linewidth=0.9)
    axes[2].axvspan(9000, 11445, color="#EDF0F2", zorder=0)
    selected_delta = [v-ref for job, values in curves.items() if job != "4427413"
                      for s, v, ref in zip(STEPS, values, curves["4427413"]) if s >= 1000]
    pad = (max(selected_delta)-min(selected_delta))*0.12
    axes[2].set(xlim=(1000, 11550), ylim=(min(selected_delta)-pad, max(selected_delta)+pad),
                ylabel="Validation loss minus MuonH")
    axes[2].text(0.04, 0.96, "Above zero: MuonH better", transform=axes[2].transAxes,
                 va="top", fontsize=9)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.995),
               ncol=2, frameon=False, handlelength=3, columnspacing=3, fontsize=10)
    for extension in ("png", "pdf"):
        fig.savefig(output/f"validation_four_way.{extension}", dpi=200)
    plt.close(fig)
    print(json.dumps({job: {"final": curves[job][-1],
                           "late_mean": sum(v for s, v in zip(STEPS, curves[job]) if s in LATE)/len(LATE)}
                      for job, _, _, _ in RECIPES}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--archived-pair", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.history, args.archived_pair, args.output)
