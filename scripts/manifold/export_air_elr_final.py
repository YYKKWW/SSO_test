"""Read completed AIR jobs and their final verification; never submit jobs."""

import argparse
import datetime
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

from export_elr_crossover_training import parse_log

LATE = [*range(9000, 11401, 200), 11445]


def export(project, output):
    if output.exists():
        raise ValueError("final AIR readout already exists; inspect before overwriting")
    register = json.loads((project/"results/manifold/elr_air_20261205_seed1234_matched_sum_register.json").read_text())
    receipt_path = project/"results/manifold/elr_air_20261205_seed1234_matched_sum_main_verification.json"
    receipt = json.loads(receipt_path.read_text())
    if not receipt["passed"] or receipt["mode"] != "main" or set(receipt["runs"]) != {"AA", "BB"}:
        raise ValueError("both full AIR runs must pass final verification")
    rows = [r for r in register["runs"] if not r["gate"]]
    accounting = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j",
        ",".join(r["job"] for r in rows), "--format=JobID,State,ExitCode,Elapsed,Start,End"], text=True)
    states = {}
    for line in accounting.splitlines():
        fields = line.strip().split("|")
        if fields[0] in {r["job"] for r in rows}:
            states[fields[0]] = dict(zip(("job", "state", "exit_code", "elapsed", "start", "end"), fields))
    origin = json.loads((project/"runtime_origin.json").read_text())
    base = Path(origin["source_project"])
    base_receipt = json.loads((base/"results/manifold/elr_crossover_main_verification.json").read_text())
    reference = base_receipt["runs"]["AA"]["initial"]
    runs = {}
    for row in rows:
        arm, job, directory = row["arm"], row["job"], Path(row["directory"])
        if states[job]["state"] != "COMPLETED" or states[job]["exit_code"] != "0:0":
            raise ValueError("AIR job is not completed")
        raw = (directory/"resolved_config.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["config_sha256"]:
            raise ValueError("resolved AIR config changed")
        cfg = json.loads(raw)
        done = json.loads((directory/"completion.json").read_text())
        if done["exit_code"] or done["training_exit_code"]:
            raise ValueError("training completion receipt failed")
        logs = list((project/"logs").glob(f"*_{job}.out"))
        if len(logs) != 1:
            raise ValueError("missing or ambiguous training log")
        log = logs[0].read_bytes()
        train, validation = parse_log(log.decode())
        if sorted(map(int, validation)) != [*range(200, 11401, 200), 11445]:
            raise ValueError("incomplete AIR validation curve")
        health = {key: max(map(int, re.findall("number of "+key+r" iterations:\s*(\d+)", log.decode())))
                  for key in ("nan", "skipped")}
        if any(health.values()):
            raise ValueError("unhealthy AIR training")
        checked = receipt["runs"][arm]
        if checked["initial"] != reference or checked["job"] != job:
            raise ValueError("AIR initial state differs from cosine")
        report = checked["report"]
        if (report["steps"] != 11445 or report["schedule_steps_verified"] != 11445
                or report["matrix_schedule"] != "air" or report["audit_records"] != 660):
            raise ValueError("AIR full schedule or audit is incomplete")
        spec = cfg["matrix_schedule"]
        if not math.isclose(spec["executed_sum"], spec["reference_sum"], rel_tol=0, abs_tol=1e-10):
            raise ValueError("AIR and cosine cumulative schedules differ")
        tail = [r["loss"] for r in train if r["step"] >= 11250]
        runs[arm] = dict(**states[job], config_sha256=row["config_sha256"], log_sha256=hashlib.sha256(log).hexdigest(),
                         initial_numeric_state_matches_cosine=True, health=health, validation=validation,
                         training=train, final_loss=validation["11445"],
                         late_mean=sum(validation[str(s)] for s in LATE)/len(LATE),
                         train_tail_mean=sum(tail)/len(tail), trace_checks=report, schedule=spec)
    payload = dict(observed_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
                   source_commit=receipt["source_commit"], origin=origin, verification_passed=True,
                   verification_receipt_sha256=hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
                   verification=receipt, width=256, seed=1234, beta=.95, nesterov=True,
                   updates=11445, tokens_per_run=3000238080, late_steps=LATE,
                   auxiliary_schedule="unchanged cosine", postprojection=False, aus_control=False, runs=runs)
    output.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")
    print(json.dumps({a: {k:r[k] for k in ("job", "final_loss", "late_mean", "train_tail_mean", "elapsed")}
                      for a,r in runs.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.project, args.output)
