"""Export verified scalar angles, then report modules and a prespecified layer ranking."""

import argparse
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np

MODULES = ("attention.q", "attention.k", "attention.v", "attention.o", "mlp.gate", "mlp.up", "mlp.down")
SHORT = ("Q", "K", "V", "O", "MLP gate", "MLP up", "MLP down")
VECTORS = ("gradient", "momentum", "nesterov_source", "polar")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def angles_from_scalars(cosines, norms):
    if cosines.shape != norms.shape or not np.isfinite(cosines).all() or not np.isfinite(norms).all():
        raise ValueError("invalid vector scalar arrays")
    if (np.abs(cosines) > 1+2e-5).any() or (norms < 0).any():
        raise ValueError("invalid signed cosine or vector norm")
    result = np.degrees(np.arcsin(np.clip(np.abs(cosines.astype(np.float64)), 0, 1)))
    result[norms == 0] = np.nan
    return result.astype(np.float32)


def export(directory, output):
    """Completed native MuonH only. No training state or source file is modified."""
    cfg = json.loads((directory/"resolved_config.json").read_text())
    completion = json.loads((directory/"completion.json").read_text())
    progress = json.loads((directory/"elr_trace_progress.json").read_text())
    meta = json.loads((directory/"elr_vectors.json").read_text())
    layout = json.loads((directory/"aus_trace.json").read_text())
    band = cfg["frobenius_band"]
    if (completion["exit_code"] or completion["training_exit_code"] or cfg["train_iters"] != 11445
            or cfg["exit_interval"] or cfg["method"] != "manifold_muonh" or cfg["geometry"] != "frobenius"
            or band["lower"] != 1 or band["upper"] != 1 or not progress["completed"]
            or progress["steps_written"] != 11445 or meta["steps"] != 11445
            or meta["weight_storage"] != "FP32 master" or not meta["observation_only"]):
        raise ValueError("need a complete, successful native MuonH sphere observer")
    if (digest(directory/"elr_vectors.npy") != meta["sha256"]
            or digest(directory/"aus_trace.json") != meta["layout_sha256"]):
        raise ValueError("source scalar trace/layout checksum mismatch")
    source = np.load(directory/"elr_vectors.npy", mmap_mode="r", allow_pickle=False)
    if source.shape != (11445, 196, len(meta["fields"])) or source.dtype != np.float32:
        raise ValueError("unexpected scalar trace shape/dtype")
    cos_cols = [meta["fields"].index(v+"_radial_cosine") for v in VECTORS]
    norm_cols = [meta["fields"].index(v+"_norm") for v in VECTORS]
    values = angles_from_scalars(source[:, :, cos_cols], source[:, :, norm_cols])
    packed = np.full((11445, 28, len(MODULES), len(VECTORS)), np.nan, dtype=np.float32)
    names, seen = [], set()
    for col, row in enumerate(layout["matrices"]):
        match = re.search(r"(?:^|\.)layers\.(\d+)\.", row["parameter"])
        if not match or row["label"] not in MODULES:
            raise ValueError("unknown logical matrix")
        layer, module = int(match[1]), MODULES.index(row["label"])
        if not 0 <= layer < 28 or (layer, module) in seen:
            raise ValueError("duplicate/out-of-range layer or module")
        seen.add((layer, module))
        packed[:, layer, module] = values[:, col]
        names.append(dict(layer_index=layer, layer_number=layer+1, module=row["label"], parameter=row["parameter"]))
    if len(seen) != 196:
        raise ValueError("missing logical matrices")
    output.mkdir(parents=True, exist_ok=True)
    target = output/"angles.npz"
    if target.exists() or (output/"provenance.json").exists():
        raise FileExistsError("refusing to overwrite an existing angle export")
    np.savez_compressed(target, angles_deg=packed, steps=np.arange(1, 11446, dtype=np.int32))
    job = int((directory/"job_id.txt").read_text().strip().split(";")[0])
    info = dict(job=job, steps=11445, width=cfg["model"]["hidden_size"], seed=cfg["training"]["seed"],
        vectors=list(VECTORS), modules=list(MODULES), shape=list(packed.shape), matrix_layout=names,
        source_commit=cfg["source_commit"], config_sha256=digest(directory/"resolved_config.json"),
        source_array_sha256=meta["sha256"], source_layout_sha256=meta["layout_sha256"],
        export_sha256=digest(target), zero_norm_observations=int(np.isnan(packed).sum()),
        angle_definition="asin(abs(<W,Z>)/(||W||F*||Z||F)); current FP32 master; zero-vector angle undefined",
        precision="arcsin evaluated in float64 from logged FP32 cosines, stored in float32", completed=True)
    json_file(output/"provenance.json", info)
    print(json.dumps({k: v for k, v in info.items() if k != "matrix_layout"}, indent=2))


def summarize(angles, steps, reference_step):
    if angles.ndim != 4 or angles.shape[1:] != (28, 7, 4) or angles.shape[0] != len(steps):
        raise ValueError("expected time x 28 layers x 7 modules x 4 vectors")
    if not np.array_equal(steps, np.arange(1, len(steps)+1)) or reference_step not in steps:
        raise ValueError("non-contiguous updates or absent reference step")
    means = np.nanmean(angles.astype(np.float64), axis=0)
    layer_scores = np.nanmean(means[:, :, 1], axis=1)
    chosen = int(np.nanargmax(layer_scores))
    module = int(np.nanargmax(means[chosen, :, 1]))
    snapshot = angles[reference_step-1]
    modules = []
    for j, name in enumerate(MODULES):
        row = dict(module=name, short_name=SHORT[j])
        row.update({v+"_median_deg": float(np.nanmedian(snapshot[:, j, k])) for k, v in enumerate(VECTORS)})
        largest = int(np.nanargmax(snapshot[:, j, 1]))
        row.update(momentum_max_deg=float(snapshot[largest, j, 1]), momentum_max_layer_number=largest+1,
                   momentum_full_mean_deg=float(np.nanmean(means[:, j, 1])),
                   polar_full_mean_deg=float(np.nanmean(means[:, j, 3])))
        modules.append(row)
    layers = []
    for i in range(28):
        for j, name in enumerate(MODULES):
            row = dict(layer_index=i, layer_number=i+1, module=name)
            for k, v in enumerate(VECTORS):
                series = angles[:, i, j, k]
                peak = int(np.nanargmax(series))
                row.update({v+"_full_mean_deg": float(means[i, j, k]), v+"_max_deg": float(series[peak]),
                            v+"_max_step": int(steps[peak])})
            layers.append(row)
    return dict(reference_step=reference_step, full_steps=int(steps[-1]), module_snapshot=modules,
        layer_module_summary=layers, layer_ranking=[dict(layer_number=int(i)+1, mean_M_deg=float(layer_scores[i]))
            for i in np.argsort(-layer_scores)],
        selected_layer_number=chosen+1, selected_module=MODULES[module],
        selection_rule="largest full-run mean M angle across seven modules; then largest full-run module mean within that layer",
        selected_layer_mean_M_deg=float(layer_scores[chosen]),
        selected_module_mean_M_deg=float(means[chosen, module, 1]),
        global_snapshot_median_deg={v: float(np.nanmedian(snapshot[:, :, k])) for k, v in enumerate(VECTORS)},
        scope="One native MuonH seed; descriptive layer selection, not statistical significance")


def csv_file(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compact(exported, output, reference_step):
    """Compute full-table statistics at the source; transfer only the selected layer."""
    info = json.loads((exported/"provenance.json").read_text())
    if digest(exported/"angles.npz") != info["export_sha256"]:
        raise ValueError("export checksum mismatch")
    with np.load(exported/"angles.npz", allow_pickle=False) as data:
        angles, steps = data["angles_deg"], data["steps"]
    summary = summarize(angles, steps, reference_step)
    summary["provenance"] = info
    layer = summary["selected_layer_number"]-1
    output.mkdir(parents=True, exist_ok=True)
    target = output/"selected_layer.npz"
    if target.exists():
        raise FileExistsError(target)
    np.savez_compressed(target, angles_deg=angles[:, layer:layer+1], steps=steps)
    summary["selected_export_sha256"] = digest(target)
    json_file(output/"summary.json", summary)
    print(json.dumps(dict(selected_layer=layer+1, bytes=target.stat().st_size)))


def figures(angles, steps, summary, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    layer = summary["selected_layer_number"]-1
    module = MODULES.index(summary["selected_module"])
    curves = angles[:, layer] if angles.shape[1] == 28 else angles[:, 0]
    indices = np.arange(len(steps))
    colors = ("#2878B5", "#DF821D", "#269B8D", "#CB4255", "#7761A6", "#829B30", "#58636E")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), sharey=True, layout="constrained")
    for j, label in enumerate(SHORT):
        axes[0].plot(steps[indices], curves[indices, j, 1], color=colors[j], lw=1.5, label=label)
    axes[0].set_title(f"(a) Layer {layer+1}: EMA momentum by module", loc="left", pad=10)
    labels = (r"Gradient $G_t$", r"EMA $M_t$", r"Nesterov $S_t$", r"$H_t=\mathrm{msign}(S_t)$")
    for k, (name, color) in enumerate(zip(labels, ("#236ca0", "#7751a5", "#147e74", "#b15d1f"), strict=True)):
        axes[1].plot(steps[indices], curves[indices, module, k], color=color, lw=1.6, label=name)
    axes[1].set_title(f"(b) Layer {layer+1}, {SHORT[module]}: vectors", loc="left", pad=10)
    for ax in axes:
        ax.axvline(summary["reference_step"], lw=.8, ls="--", color="#a5abb2", zorder=0)
        ax.set(xlabel="Training iteration", ylabel="Angle to current tangent plane (degrees)", xlim=(0, 11445))
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value/1000:g}k" if value else "0"))
        ax.grid(axis="y", color="#e1e5e9", lw=.7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper right", frameon=False, fontsize=9, ncol=2 if ax is axes[0] else 1)
    for ext in ("png", "pdf"):
        fig.savefig(output/f"representative_layer_angles.{ext}", dpi=190)
    plt.close(fig)

    mean = np.empty((28, 7))
    for row in summary["layer_module_summary"]:
        mean[row["layer_index"], MODULES.index(row["module"])] = row["momentum_full_mean_deg"]
    fig, ax = plt.subplots(figsize=(8.1, 9), layout="constrained")
    im = ax.imshow(mean, aspect="auto", cmap="YlGnBu", vmin=0)
    ax.set_xticks(range(7), SHORT, rotation=25, ha="right")
    ax.set_yticks(range(28), range(1, 29))
    ax.set_ylabel("Transformer layer (1-based)")
    ax.set_title("Full-run mean EMA angle by layer and module", loc="left", pad=12)
    for i in range(28):
        for j in range(7):
            ax.text(j, i, f"{mean[i,j]:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if mean[i,j] > .62*mean.max() else "#24333c")
    ax.add_patch(Rectangle((-.5, layer-.5), 7, 1, fill=False, lw=1.8, edgecolor="#cf3d4f"))
    fig.colorbar(im, ax=ax, label="Mean angle (degrees)", shrink=.8)
    for ext in ("png", "pdf"):
        fig.savefig(output/f"layer_module_mean_M_heatmap.{ext}", dpi=180)
    plt.close(fig)


def report(exported, output, reference_step):
    if (exported/"selected_layer.npz").exists():
        summary = json.loads((exported/"summary.json").read_text())
        if (digest(exported/"selected_layer.npz") != summary["selected_export_sha256"]
                or summary["reference_step"] != reference_step):
            raise ValueError("compact export checksum/reference mismatch")
        with np.load(exported/"selected_layer.npz", allow_pickle=False) as data:
            angles, steps = data["angles_deg"], data["steps"]
        if angles.shape != (summary["full_steps"], 1, 7, 4) or not np.array_equal(steps, np.arange(1,len(steps)+1)):
            raise ValueError("invalid selected-layer export")
    else:
        info = json.loads((exported/"provenance.json").read_text())
        if digest(exported/"angles.npz") != info["export_sha256"]:
            raise ValueError("export checksum mismatch")
        with np.load(exported/"angles.npz", allow_pickle=False) as data:
            angles, steps = data["angles_deg"], data["steps"]
        summary = summarize(angles, steps, reference_step)
        summary["provenance"] = info
    output.mkdir(parents=True, exist_ok=True)
    json_file(output/"summary.json", summary)
    csv_file(output/"module_snapshot.csv", summary["module_snapshot"])
    csv_file(output/"layer_module_summary.csv", summary["layer_module_summary"])
    layer = summary["selected_layer_number"]-1
    curves = angles[:, layer] if angles.shape[1] == 28 else angles[:, 0]
    with gzip.open(output/"selected_layer_curves.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("step", "layer_number", "module", *[v+"_angle_deg" for v in VECTORS]))
        for t, step in enumerate(steps):
            for j, module in enumerate(MODULES):
                writer.writerow((int(step), layer+1, module, *[float(x) for x in curves[t, j]]))
    figures(angles, steps, summary, output)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("layer_module_summary", "provenance")}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    e = sub.add_parser("export")
    e.add_argument("directory", type=Path)
    e.add_argument("output", type=Path)
    c = sub.add_parser("compact")
    c.add_argument("exported", type=Path)
    c.add_argument("output", type=Path)
    c.add_argument("--reference-step", type=int, default=3000)
    r = sub.add_parser("report")
    r.add_argument("exported", type=Path)
    r.add_argument("output", type=Path)
    r.add_argument("--reference-step", type=int, default=3000)
    args = p.parse_args()
    if args.mode == "export":
        export(args.directory, args.output)
    elif args.mode == "compact":
        compact(args.exported, args.output, args.reference_step)
    else:
        report(args.exported, args.output, args.reference_step)


if __name__ == "__main__":
    main()
