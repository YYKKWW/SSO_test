"""Evaluate the exact ambient polar against the projected linear oracle from paired spectra."""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def observations(root, arm):
    if root.is_file():
        with gzip.open(root, "rt") as f:
            return [r for r in map(json.loads, f) if r["trajectory"] == arm[0].upper()]
    path, = root.glob("elrx_"+arm+"_500_*/polar_pairs.jsonl")
    with path.open() as f:
        return list(map(json.loads, f))


def score(row):
    a,b = [row["pair"][k] for k in "AB"]
    s,t = np.asarray(a["sigma"]),np.asarray(b["sigma"])
    c = np.asarray(a["c"])
    if a["rank64"] != len(s) or b["rank64"] != len(t):
        raise ValueError("this diagnostic assumes full rank")
    normal = s@c
    # <T, polar(S)> = ||S||_* - <Q,S><Q,polar(S)>.
    gap = 1-(s.sum()-normal*c.sum())/t.sum()
    if gap < -1e-8 or not np.isclose(t@t, s@s-normal**2,rtol=3e-6,atol=0):
        raise ValueError("inconsistent pair")
    # At equal angle the first-order gain is divided by the tangential length.
    na = np.sqrt(len(s)-c.sum()**2)
    nb = np.sqrt(len(t)-np.sum(b["c"])**2)
    if min(na,nb) < 1e-10:
        raise ValueError("undefined tangent ray")
    return max(0.,float(gap)),float(row["tangent_cos"]),float((1-gap)*nb/na)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--export",type=Path,help="Write only the paired scalar spectra, no weights")
    args = parser.parse_args()
    groups = defaultdict(list)
    archive = []
    for arm in ("aa","bb"):
        for row in observations(args.root,arm):
            groups[arm,row["step"]].append(score(row))
            if args.export:
                archive.append(dict(trajectory=arm[0].upper(),step=row["step"],layer=row["layer"],
                    label=row["label"],tangent_cos=row["tangent_cos"],weight_sigma=row["spectra"]["W"],
                    pair={r:{k:row["pair"][r][k] for k in ("sigma","c","rank64")} for r in "AB"}))
    if args.export:
        with gzip.open(args.export,"xt") as f:
            for row in archive:
                print(json.dumps(row,allow_nan=False),file=f)
    result = []
    for (arm,step),values in sorted(groups.items()):
        gap,cos,ratio = np.array(values).T
        result.append(dict(trajectory=arm[0].upper(),step=step,n=len(gap),
            raw_exact_gap_median=float(np.median(gap)),raw_exact_gap_p90=float(np.percentile(gap,90)),
            within_budget={str(tol):int((gap<=tol).sum()) for tol in (.001,.01,.05)},
            exact_equal_angle_A_over_B=float(np.median(ratio)),A_higher=int((ratio>1).sum()),
            bf16_tangent_cos_median=float(np.median(cos))))
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
