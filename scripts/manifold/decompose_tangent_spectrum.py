"""Separate spectrum, normal capture and coherent alignment in exact polar angles."""
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]/"docs/experiments/projection_review_20261211"


def factors(pair):
    s,c = (np.asarray(pair[k],dtype=float) for k in ("sigma","c"))
    r = len(s)
    if pair["rank64"] != r:
        raise ValueError("restrict to nonzero singular modes before evaluating")
    u = s/np.linalg.norm(s)
    flat = np.ones(r)/np.sqrt(r)
    a = u@flat
    h = flat-a*u
    spread = np.linalg.norm(h)
    normal = c@u
    cp = c-normal*u
    capture = np.linalg.norm(cp)
    alignment = (cp@h)/(capture*spread) if capture*spread else 0.
    radial = c@flat
    if not np.isclose(radial,a*normal+spread*capture*alignment,rtol=0,atol=1e-12):
        raise ValueError("radial factorization failed")
    tail = slice(r//2,None)
    return dict(rank=r,k99=int(np.searchsorted(np.cumsum(u**2),.99)+1),
                nuclear_rank_fraction=a*a,spread=spread,capture=capture,
                alignment=abs(alignment),signed_alignment=alignment,input_normal=normal,
                inherited=a*normal,reshaped=spread*capture*alignment,
                radial=radial,angle=np.degrees(np.arcsin(min(1.,abs(radial)))),
                diagonal_energy=c@c,restricted_min_eigenvalue=1-c@c,
                coherence=abs(c.sum())/max(abs(c).sum(),1e-100),
                weak_energy=u[tail]@u[tail],weak_radial=c[tail]@flat[tail],
                weak_capture=c[tail]@c[tail],same_sign_fraction=np.mean(c*radial>0))


def main():
    rows = []
    with gzip.open(ROOT/"spectra.jsonl.gz","rt") as f:
        for row in map(json.loads,f):
            w = np.array(row["weight_sigma"])
            w /= np.linalg.norm(w)
            for rule in "AB":
                rows.append(dict(path=row["trajectory"],rule=rule,step=row["step"],layer=row["layer"]+1,
                                 weight_stable=1/w[0]**2,weight_k99=int(np.searchsorted((w*w).cumsum(),.99)+1),
                                 weight_bound=w.sum()/np.sqrt(len(w)),
                                 label=row["label"],**factors(row["pair"][rule])))
    with (ROOT/"tangent_factors.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.right":False,"axes.spines.top":False})
    fig,axes = plt.subplots(2,2,figsize=(10,6.3))
    fig.subplots_adjust(top=.78,bottom=.16,left=.086,right=.98,wspace=.21,hspace=.46)
    fig.text(.086,.934,"Why the projected polar tilts early",fontsize=18,weight="bold")
    fig.text(.086,.887,"GQA, width 256, seed 1234. Both directions evaluated at the same MCSD states.",
             color="#415268")
    steps = sorted({r["step"] for r in rows})
    for ax,(key,title) in zip(axes.flat,[
        ("spread","1. Spectral spread"),("capture","2. Normal captured across modes"),
        ("alignment","3. Alignment with spectral reweighting"),("angle","Exact polar angle to tangent plane (degrees)")]):
        for rule,color,label in [("A","#21669b","Raw input S"),("B","#bf4a26","Projected input P(S)")]:
            samples = [[r[key] for r in rows if r["path"]=="B" and r["rule"]==rule and r["step"]==step]
                       for step in steps]
            if any(len(v)!=21 for v in samples):
                raise ValueError("incomplete paired sample")
            lo,mid,hi = np.percentile(samples,[25,50,75],axis=1)
            ax.fill_between(steps,lo,hi,color=color,alpha=.11,lw=0)
            ax.plot(steps,mid,"o-",color=color,ms=3,lw=2,label=label)
        ax.set_title(title,loc="left",fontsize=11,weight="bold")
        ax.set_xticks([1,115,200,300,400,500])
        ax.set_xlim(-5,505)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y",color="#d9e0e6",lw=.6)
        ax.set_axisbelow(True)
        ax.spines["left"].set_color("#95a1ad")
        ax.spines["bottom"].set_color("#95a1ad")
    for ax in axes[1]:
        ax.set_xlabel("Training step")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.074,.882),
               ncol=2,frameon=False)
    fig.text(.086,.034,"Median and interquartile range over 21 matrices. The three factors multiply per projected matrix, not across medians.",
             fontsize=9,color="#415268")
    for ext in ("png","pdf"):
        fig.savefig(ROOT/("tangent_factors."+ext),dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(12,4.1))
    fig.subplots_adjust(top=.73,bottom=.24,left=.065,right=.98,wspace=.24)
    fig.text(.065,.914,"Early projection changes which singular modes carry the sphere normal",fontsize=16,weight="bold")
    fig.text(.065,.842,"Same MCSD states, GQA, seed 1234. Medians over 21 matrices; bands show the middle 50%.",
             color="#415268")
    series = [
        ("99% energy rank", [("B","weight_k99","Weight W","#167668"),("B","k99","Projected input","#bf4a26")]),
        ("Normal energy in mode span (%)",[("A","diagonal_energy","Raw input","#21669b"),("B","diagonal_energy","Projected input","#bf4a26")]),
        ("Polar angle to tangent plane (deg)",[("A","angle","Raw input","#21669b"),("B","angle","Projected input","#bf4a26")])]
    for ax,(title,lines) in zip(axes,series):
        for rule,key,label,color in lines:
            vals = [[r[key]*(100 if key=="diagonal_energy" else 1) for r in rows
                     if r["path"]=="B" and r["rule"]==rule and r["step"]==step] for step in steps]
            lo,mid,hi = np.percentile(vals,[25,50,75],axis=1)
            ax.fill_between(steps,lo,hi,color=color,alpha=.11,lw=0)
            ax.plot(steps,mid,"o-",color=color,ms=3,lw=2,label=label)
        ax.set_title(title,loc="left",fontsize=11,weight="bold")
        ax.set_xticks([1,115,200,300,400,500])
        ax.set_xlim(-5,505)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y",color="#d9e0e6",lw=.6)
        ax.set_axisbelow(True)
        ax.set_xlabel("Training step")
        ax.legend(frameon=False,fontsize=8,loc="upper right" if ax!=axes[0] else "center right")
    fig.text(.065,.035,"The mode span is generated by paired rank-one matrices, not by all left or right singular vectors separately. Angles use exact polar factors.",fontsize=9,color="#415268")
    for ext in ("png","pdf"):
        fig.savefig(ROOT/("normal_capture."+ext),dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
