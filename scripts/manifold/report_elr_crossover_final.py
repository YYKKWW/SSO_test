"""Reproduce the completed common-ELR crossover readout without training."""

import argparse
import csv
import json
import math
from pathlib import Path

ARMS = ("AA", "BB", "BA", "AB")
STEPS = list(range(200, 11401, 200)) + [11445]
LATE = list(range(9000, 11401, 200)) + [11445]
STYLES = {
    "AA": ("A -> A", "#276B9F", "-"),
    "BB": ("B -> B", "#C74C68", "-"),
    "BA": ("B -> A", "#D38C31", "--"),
    "AB": ("A -> B", "#138C87", "-."),
}


def load_results(path):
    data = json.loads(path.read_text())
    if not data["verification_passed"]:
        raise ValueError("completed verification is required")
    if (data["width"], data["seed"], data["updates"], data["switch_after"],
            data["postprojection"], data["aus_control"]) != (256, 1234, 11445, 5000, False, False):
        raise ValueError("unexpected crossover protocol")
    if set(data["runs"]) != set(ARMS) or data["late_steps"] != LATE:
        raise ValueError("incomplete arms or late window")
    for arm in ARMS:
        run = data["runs"][arm]
        if run["state"] != "COMPLETED" or run["exit_code"] != "0:0":
            raise ValueError("unfinished training run")
        if run["health"] != {"nan": 0, "skipped": 0}:
            raise ValueError("unhealthy training run")
        if sorted(map(int, run["validation"])) != STEPS:
            raise ValueError("incomplete validation curve")
        if not all(math.isfinite(v) for v in run["validation"].values()):
            raise ValueError("nonfinite validation loss")
        mean = sum(run["validation"][str(s)] for s in LATE)/len(LATE)
        if not math.isclose(mean, run["late_mean"], rel_tol=0, abs_tol=1e-12):
            raise ValueError("late mean disagrees with validation curve")
        if run["validation"]["11445"] != run["final_loss"]:
            raise ValueError("endpoint disagrees with validation curve")
    for left, right in (("AA", "AB"), ("BB", "BA")):
        if any(data["runs"][left]["validation"][str(s)] !=
               data["runs"][right]["validation"][str(s)] for s in STEPS if s <= 5000):
            raise ValueError("shared-prefix validation differs")
    return data


def contrasts(data):
    pairs = (("AB", "AA"), ("BB", "BA"), ("BA", "AA"), ("BB", "AB"), ("BB", "AA"))
    return {
        f"{left}-{right}": {
            field: data["runs"][left][field]-data["runs"][right][field]
            for field in ("final_loss", "late_mean")
        }
        for left, right in pairs
    }


def load_training(path, data):
    training = json.loads(path.read_text())
    if (not training["verification_passed"] or training["source_commit"] != data["source_commit"]
            or set(training["runs"]) != set(ARMS)):
        raise ValueError("training and validation provenance differs")
    expected = [1, *range(10, 11441, 10)]
    for arm in ARMS:
        row = training["runs"][arm]
        if row["job"] != data["runs"][arm]["job"]:
            raise ValueError("training and validation jobs differ")
        if [r["step"] for r in row["training"]] != expected:
            raise ValueError("incomplete training curve")
        if [r["step"] for r in row["geometry"]] != expected:
            raise ValueError("incomplete geometry curve")
        if not all(math.isfinite(r["loss"]) for r in row["training"]):
            raise ValueError("nonfinite training loss")
        if not all(0 <= r["aus_p10"] <= r["aus_median"] <= r["aus_p90"]
                   and math.isfinite(r["aus_p90"]) and math.isfinite(r["trial_elr"])
                   and r["trial_elr"] >= 0 for r in row["geometry"]):
            raise ValueError("invalid ELR/AUS samples")
    return training


def report_training(path, data, output):
    import matplotlib.pyplot as plt
    import numpy as np

    training = load_training(path, data)
    steps = [r["step"] for r in training["runs"]["AA"]["training"]]
    curves = {a: [r["loss"] for r in training["runs"][a]["training"]] for a in ARMS}
    with (output/"training.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["step", "log_window_updates", *ARMS])
        for i, step in enumerate(steps):
            writer.writerow([step, training["runs"]["AA"]["training"][i]["log_window_updates"],
                             *[curves[a][i] for a in ARMS]])
    with (output/"training_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["arm", "job", "first_update_in_mean", "last_update_in_mean", "mean_training_loss"])
        for arm in ARMS:
            tail = [r for r in training["runs"][arm]["training"] if r["step"] >= 11250]
            writer.writerow([arm, data["runs"][arm]["job"], 11241, 11440,
                             sum(r["loss"] for r in tail)/len(tail)])
    with (output/"elr_aus.csv").open("w", newline="") as stream:
        fields = ("arm", "step", "trial_elr", "aus_median", "aus_p10", "aus_p90")
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for arm in ARMS:
            writer.writerows(dict(arm=arm, **r) for r in training["runs"][arm]["geometry"])
    # Drop the special first-update log; 20 subsequent log windows span 200 updates.
    window = 20
    x = np.asarray(steps[1:])[window-1:]
    smooth = {a: np.convolve(curves[a][1:], np.ones(window)/window, mode="valid") for a in ARMS}
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
    for arm in ARMS:
        label, color, style = STYLES[arm]
        axes[0].plot(x, smooth[arm], color=color, linestyle=style, linewidth=1.7, label=label)
        if arm != "AA":
            axes[1].plot(x, smooth[arm]-smooth["AA"], color=color, linestyle=style, linewidth=1.6)
    axes[0].set(ylabel="Logged training loss", title="Training loss: trailing 200-update mean")
    selected = [v for values in smooth.values() for s, v in zip(x, values) if s >= 1000]
    pad = (max(selected)-min(selected))*.06
    axes[0].set_ylim(min(selected)-pad, max(selected)+pad)
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set(ylabel="Training loss minus A -> A", title="Training loss difference (same smoothing)")
    axes[1].axhline(0, color="#50575D", linewidth=.9)
    selected = [v-ref for arm in ARMS if arm != "AA"
                for s, v, ref in zip(x, smooth[arm], smooth["AA"]) if s >= 1000]
    pad = (max(selected)-min(selected))*.1
    axes[1].set_ylim(min(selected)-pad, max(selected)+pad)
    for ax in axes:
        ax.set(xlim=(1000, 11550), xlabel="Training step")
        ax.axvline(5000, color="#727A82", linestyle=":", linewidth=1)
        ax.grid(axis="y", color="#DFE3E7", linewidth=.65)
    for ext in ("png", "pdf"):
        fig.savefig(output/f"training.{ext}", dpi=190)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), layout="constrained")
    for arm in ARMS:
        label, color, style = STYLES[arm]
        rows = training["runs"][arm]["geometry"]
        sx = [r["step"] for r in rows]
        if arm == "AA":
            axes[0].plot(sx, [r["trial_elr"] for r in rows], color="#343A40", label="Shared trial ELR", linewidth=1.7)
        positive = [r for r in rows if r["trial_elr"] > 0]
        axes[1].plot([r["step"] for r in positive],
                     [r["aus_median"]/r["trial_elr"] for r in positive],
                     label=label, color=color, linestyle=style, linewidth=1.5)
    axes[0].set(title="Recorded common cosine ELR", ylabel="Trial ELR")
    axes[0].legend(frameon=False)
    axes[1].set(title="Returned FP32-master displacement", ylabel="Median matrix AUS / trial ELR")
    axes[1].axhline(1, color="#727A82", linestyle=":", linewidth=1)
    axes[1].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.set(xlim=(0, 11550), xlabel="Training step")
        ax.axvline(5000, color="#727A82", linestyle=":", linewidth=1)
        ax.grid(axis="y", color="#DFE3E7", linewidth=.65)
    for ext in ("png", "pdf"):
        fig.savefig(output/f"elr_aus.{ext}", dpi=190)
    plt.close(fig)


def report(source, output, training=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    data = load_results(source)
    curves = {arm: [data["runs"][arm]["validation"][str(s)] for s in STEPS] for arm in ARMS}
    output.mkdir(parents=True, exist_ok=True)
    with (output/"validation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["step"] + list(ARMS))
        writer.writerows([s] + [curves[a][i] for a in ARMS] for i, s in enumerate(STEPS))
    differences = contrasts(data)
    (output/"contrasts.json").write_text(json.dumps(differences, indent=2) + "\n")
    audit_fields = ("arm", "step", "elr_multiplier", "nominal_elr", "loss_b_minus_a",
                    "paired_batch_sd", "b_batch_wins", "median_bf16_chord_a",
                    "median_bf16_chord_b", "restoration_max_error")
    with (output/"joint_audit.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=audit_fields, lineterminator="\n")
        writer.writeheader()
        for arm in ARMS:
            for pair in data["runs"][arm]["audit_pairs"]:
                if pair["scope"] == "joint":
                    writer.writerow({"arm": arm, **{k: pair[k] for k in audit_fields if k != "arm"}})
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.titlesize": 11})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.16, top=0.75, wspace=0.34)
    handles = []
    for arm in ARMS:
        label, color, style = STYLES[arm]
        for index, ax in enumerate(axes[:2]):
            line, = ax.plot(STEPS, curves[arm], label=label, color=color,
                            linestyle=style, linewidth=1.7)
            if index == 0:
                handles.append(line)
        if arm != "AA":
            delta = [v-ref for v, ref in zip(curves[arm], curves["AA"])]
            axes[2].plot(STEPS, delta, color=color, linestyle=style, linewidth=1.7)
    for ax, title in zip(axes, ("Full validation", "Late-stage validation", "Difference from A -> A")):
        ax.set(xlabel="Training step", title=title)
        ax.grid(axis="y", color="#DFE3E7", linewidth=0.65)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].set(xlim=(0, 11600), ylabel="Validation loss")
    late_values = [v for values in curves.values() for s, v in zip(STEPS, values) if s >= 9000]
    padding = (max(late_values)-min(late_values))*0.08
    axes[1].set(xlim=(9000, 11550), ylim=(min(late_values)-padding, max(late_values)+padding),
                ylabel="Validation loss")
    axes[2].axhline(0, color="#50575D", linewidth=0.9)
    delta_values = [v-ref for a in ARMS if a != "AA" for s, v, ref in
                    zip(STEPS, curves[a], curves["AA"]) if s >= 1000]
    padding = (max(delta_values)-min(delta_values))*0.1
    axes[2].set(xlim=(1000, 11550), ylim=(min(delta_values)-padding, max(delta_values)+padding),
                ylabel="Loss minus A -> A")
    for ax in (axes[0], axes[2]):
        ax.axvline(5000, color="#727A82", linestyle=":", linewidth=1)
    axes[2].text(0.04, 0.96, "Above zero: A -> A better", transform=axes[2].transAxes,
                 va="top", fontsize=9)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.99),
               ncol=4, frameon=False, handlelength=3, columnspacing=2)
    fig.text(0.52, 0.865, "A: ambient S   |   B: projected P(S)   |   switch after step 5000",
             ha="center", fontsize=10)
    for extension in ("png", "pdf"):
        fig.savefig(output/f"validation.{extension}", dpi=190)
    plt.close(fig)
    # A separate late panel stays legible in short reports and slides.
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    for arm in ARMS:
        label, color, style = STYLES[arm]
        ax.plot(STEPS, curves[arm], label=label, color=color, linestyle=style, linewidth=1.8)
    ax.set(xlim=(9000, 11550), ylim=(min(late_values)-.004, max(late_values)+.004),
           xlabel="Training step", ylabel="Validation loss", title="Late validation after the step-5000 switch")
    ax.legend(frameon=False, ncol=2, fontsize=9)
    ax.grid(axis="y", color="#DFE3E7", linewidth=.65)
    for extension in ("png", "pdf"):
        fig.savefig(output/f"validation_late.{extension}", dpi=190)
    plt.close(fig)
    with (output/"summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["arm", "job", "final_validation", "late_mean", "elapsed", "final_minus_AA"])
        for arm in ARMS:
            row = data["runs"][arm]
            writer.writerow([arm, row["job"], row["final_loss"], row["late_mean"], row["elapsed"],
                             row["final_loss"]-data["runs"]["AA"]["final_loss"]])
    if training is not None:
        report_training(training, data, output)
    print(json.dumps(differences, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--training", type=Path)
    args = parser.parse_args()
    report(args.source, args.output, args.training)
