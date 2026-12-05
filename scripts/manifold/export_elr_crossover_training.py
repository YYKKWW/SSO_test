"""Export logged training loss and sampled ELR/AUS from verified H20 runs."""

import argparse
import datetime
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

TRAIN = re.compile(r"iteration\s+(\d+)\s*/\s*(\d+).*?consumed samples:\s*(\d+)"
                   r".*?elapsed time per iteration \(ms\):\s*([\d.]+).*?\| lm loss:\s*([\d.Ee+-]+)")
VAL = re.compile(r"validation loss at iteration\s+(\d+)(?: on validation set)?"
                 r"\s*\| lm loss value:\s*([\d.Ee+-]+)")
ARMS = ("AA", "BB", "BA", "AB")


def parse_log(text):
    train = []
    for step, horizon, samples, milliseconds, loss in TRAIN.findall(text):
        if int(horizon) != 11445 or int(samples) != int(step)*128:
            raise ValueError("training log has a different horizon or global batch")
        train.append(dict(step=int(step), loss=float(loss), seconds=float(milliseconds)/1000))
    if [r["step"] for r in train] != [1, *range(10, 11441, 10)]:
        raise ValueError("incomplete or duplicate training log")
    previous = 0
    for row in train:
        row["log_window_updates"] = row["step"]-previous
        previous = row["step"]
    validation = {step: float(loss) for step, loss in VAL.findall(text)}
    if len(VAL.findall(text)) != len(validation):
        raise ValueError("duplicate validation records")
    if not all(math.isfinite(r["loss"]) for r in train) or not all(map(math.isfinite, validation.values())):
        raise ValueError("nonfinite loss")
    return train, validation


def export(project, readout, output):
    if output.exists():
        raise ValueError("refusing to overwrite an existing training export")
    checked = json.loads(readout.read_text())
    receipt = json.loads((project/"results/manifold/elr_crossover_main_verification.json").read_text())
    register = json.loads((project/"results/manifold/elr_crossover_20261204_register.json").read_text())
    if (not checked["verification_passed"] or not receipt["passed"]
            or receipt["source_commit"] != checked["source_commit"]):
        raise ValueError("completed crossover verification is required")
    paths = {r["arm"]: r for r in register["runs"] if not r["gate"]}
    rows = {}
    for arm in ARMS:
        row, reference = paths[arm], checked["runs"][arm]
        if row["job"] != reference["job"]:
            raise ValueError("job identity differs")
        directory = Path(row["directory"])
        config = directory/"resolved_config.json"
        if hashlib.sha256(config.read_bytes()).hexdigest() != reference["config_sha256"]:
            raise ValueError("configuration changed")
        matches = list((project/"logs").glob(f"*_{row['job']}.out"))
        if len(matches) != 1:
            raise ValueError("expected one primary training log")
        raw = matches[0].read_bytes()
        train, validation = parse_log(raw.decode())
        if validation != reference["validation"]:
            raise ValueError("raw validation disagrees with the final readout")
        meta = json.loads((directory/"elr_vectors.json").read_text())
        trace = np.load(directory/"elr_vectors.npy", mmap_mode="r", allow_pickle=False)
        if trace.shape != (11445, 196, len(meta["fields"])):
            raise ValueError("unexpected every-matrix trace")
        columns = {field: meta["fields"].index(field) for field in ("nominal_lr", "aus")}
        geometry = []
        for point in train:
            frame = trace[point["step"]-1]
            rates = frame[:, columns["nominal_lr"]]
            if not np.all(rates == rates[0]):
                raise ValueError("matrix ELR is not shared")
            aus = frame[:, columns["aus"]].astype(float)
            geometry.append(dict(step=point["step"], trial_elr=float(rates[0]),
                                 aus_median=float(np.median(aus)), aus_p10=float(np.quantile(aus, .1)),
                                 aus_p90=float(np.quantile(aus, .9))))
        rows[arm] = dict(job=row["job"], log_sha256=hashlib.sha256(raw).hexdigest(),
                         vector_sha256=meta["sha256"], training=train, geometry=geometry)
    for left, right in (("AA", "AB"), ("BB", "BA")):
        a = [(r["step"], r["loss"]) for r in rows[left]["training"] if r["step"] <= 5000]
        b = [(r["step"], r["loss"]) for r in rows[right]["training"] if r["step"] <= 5000]
        if a != b:
            raise ValueError("shared-prefix training loss differs")
    payload = dict(observed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
                   source_commit=checked["source_commit"], verification_passed=True,
                   log_interval=10, final_logged_training_step=11440, final_validation_step=11445,
                   aus_definition="Frobenius chord between unit-normalized FP32 master weights; not radians or BF16 model displacement",
                   note="Training loss is Megatron's logged interval average: first update, then updates 2..10, then 10-update windows. It is not validation loss. Geometry is sampled at the last update of each log interval.",
                   runs=rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")
    print(json.dumps(dict(output=str(output), arms=list(rows), points_per_arm=len(rows["AA"]["training"]))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--readout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.project, args.readout, args.output)
