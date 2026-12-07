"""Compare the completed AIR pair with the frozen same-seed cosine controls."""

import argparse
import csv
import json
import math
from pathlib import Path

STEPS = [*range(200, 11401, 200), 11445]
LATE = [*range(9000, 11401, 200), 11445]


def load_air(path):
    data = json.loads(path.read_text())
    if (not data["verification_passed"] or not data["verification"]["passed"]
            or data["late_steps"] != LATE or set(data["runs"]) != {"AA", "BB"}
            or (data["width"], data["seed"], data["updates"], data["postprojection"], data["aus_control"])
               != (256, 1234, 11445, False, False)):
        raise ValueError("incomplete or mismatched AIR comparison")
    for arm, row in data["runs"].items():
        if (row["state"] != "COMPLETED" or row["exit_code"] != "0:0"
                or any(row["health"].values()) or not row["initial_numeric_state_matches_cosine"]
                or row["trace_checks"]["schedule_steps_verified"] != 11445
                or row["trace_checks"] != data["verification"]["runs"][arm]["report"]):
            raise ValueError("unverified or unhealthy AIR run")
        if sorted(map(int, row["validation"])) != STEPS or not all(map(math.isfinite, row["validation"].values())):
            raise ValueError("incomplete validation curve")
        if (row["validation"]["11445"] != row["final_loss"]
                or not math.isclose(sum(row["validation"][str(s)] for s in LATE)/len(LATE), row["late_mean"], abs_tol=1e-12)):
            raise ValueError("inconsistent final or late validation loss")
    return data


def comparisons(air, cosine):
    result = {}
    for arm in ("AA", "BB"):
        a, c = air["runs"][arm], cosine["runs"][arm]
        result[arm] = dict(final_air_minus_cosine=a["final_loss"]-c["final_loss"],
            late_air_minus_cosine=a["late_mean"]-c["late_mean"],
            late_air_worse=sum(a["validation"][str(s)] > c["validation"][str(s)] for s in LATE))
    result["final_projected_minus_ambient"] = dict(
        cosine=cosine["runs"]["BB"]["final_loss"]-cosine["runs"]["AA"]["final_loss"],
        air=air["runs"]["BB"]["final_loss"]-air["runs"]["AA"]["final_loss"])
    return result


def report(air_path, cosine_path, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from report_elr_crossover_final import load_results

    air, cosine = load_air(air_path), load_results(cosine_path)
    output.mkdir(parents=True, exist_ok=True)
    delta = comparisons(air, cosine)
    (output/"comparison.json").write_text(json.dumps(delta, indent=2)+"\n")
    with (output/"summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["input", "schedule", "job", "peak_matrix_elr", "final_validation", "late_validation_mean", "elapsed"])
        for arm in ("AA", "BB"):
            for label, source in (("cosine", cosine), ("AIR", air)):
                row = source["runs"][arm]
                writer.writerow([arm, label, row["job"], .01 if label == "cosine" else row["schedule"]["peak"],
                                 row["final_loss"], row["late_mean"], row["elapsed"]])
    curves = {(a, s): [source["runs"][a]["validation"][str(k)] for k in STEPS]
              for a in ("AA", "BB") for s, source in (("cosine", cosine), ("AIR", air))}
    with (output/"validation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        keys = list(curves)
        writer.writerow(["step"]+[f"{a}_{s}" for a,s in keys])
        writer.writerows([k]+[curves[key][i] for key in keys] for i,k in enumerate(STEPS))
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.titlesize":11,
                         "axes.spines.top":False, "axes.spines.right":False, "pdf.fonttype":42})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    fig.subplots_adjust(left=.055, right=.985, bottom=.16, top=.76, wspace=.34)
    handles=[]
    for arm, color in (("AA", "#276B9F"), ("BB", "#C74C68")):
        for schedule, style in (("cosine", "-"), ("AIR", "--")):
            for i, ax in enumerate(axes[:2]):
                line,=ax.plot(STEPS, curves[arm,schedule], color=color, linestyle=style,
                              linewidth=1.7, label=f"{'A' if arm=='AA' else 'B'} {schedule}")
                if i==0: handles.append(line)
        axes[2].plot(STEPS, [a-c for a,c in zip(curves[arm,"AIR"], curves[arm,"cosine"])],
                     color=color, linewidth=1.7, label="Ambient A" if arm=="AA" else "Projected B")
    for ax, title in zip(axes, ("Validation from step 1000", "Late validation", "AIR minus cosine")):
        ax.set(title=title, xlabel="Training step")
        ax.grid(axis="y", color="#DFE3E7", linewidth=.65)
    for ax, lo in zip(axes[:2], (1000,9000)):
        values=[v for curve in curves.values() for k,v in zip(STEPS,curve) if k>=lo]
        pad=(max(values)-min(values))*.08
        ax.set(xlim=(lo,11550), ylim=(min(values)-pad,max(values)+pad), ylabel="Validation loss")
    axes[2].axhline(0,color="#50575D",linewidth=.9)
    selected=[a-c for arm in ("AA","BB") for k,a,c in
              zip(STEPS,curves[arm,"AIR"],curves[arm,"cosine"]) if k>=1000]
    pad=(max(selected)-min(selected))*.1
    axes[2].set(xlim=(1000,11550),ylim=(min(selected)-pad,max(selected)+pad), ylabel="Validation loss difference")
    axes[2].legend(frameon=False,fontsize=9)
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.52,.99),ncol=4,frameon=False)
    fig.text(.52,.865,"A: ambient S  |  B: projected P(S)  |  matched cumulative matrix ELR",ha="center")
    for ext in ("png","pdf"):
        fig.savefig(output/f"air_vs_cosine.{ext}",dpi=190)
    plt.close(fig)
    print(json.dumps(delta,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("air",type=Path)
    parser.add_argument("cosine",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    report(args.air,args.cosine,args.output)
