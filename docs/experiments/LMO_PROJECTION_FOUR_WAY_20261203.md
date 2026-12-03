# LMO Projection Four Way Comparison

**Checked December 3, 2026, UTC+8.** The historical four recipes have all
completed full 3B. Keep them separate from the latest canonical two-arm
experiment: the mathematical protocol is matched, but finite-precision
momentum, tangent-projection and return arithmetic were not identical
across all historical implementations.

## What The Four Switch Settings Mean

Let H(Z)=msign(Z), U(Z)=Z/norm_F(Z), and P be the Frobenius tangent
projector at W. Directions below omit the descent sign. All four methods
still return the trial weight to the fixed sphere. **Postprojection here
means projecting the LMO output before the trial, not the final sphere
return**, which is present in every row.

| Pre LMO projection | Post LMO projection | Unit direction | Recipe |
|---|---|---|---|
| No | No | U(H(S)) | Native MuonH |
| Yes | No | U(H(P(S))) | MCSD + unit-F |
| No | Yes | U(P(H(S))) | Post-only |
| Yes | Yes | U(P(H(P(S)))) | MCSD-TP + unit-F |

The common momentum convention is M=beta*M_old+(1-beta)*G, followed by
S=beta*M+(1-beta)*G. Stored M remains ambient: projecting S does not
transport or overwrite M. This is Muon-style Nesterov, not point
extrapolation or simply replacing G by the current Riemannian gradient.

## Historical Full 3B Results

Width 256, 28 layers, seed 1234, beta=0.95 Nesterov, Frobenius
R=sqrt(D_out), nominal peak LR 0.010, 229 warmup updates and the original
11,445-update cosine horizon. Same model/data/order and auxiliary AdamW;
hidden-matrix weight decay is zero. Each arm uses the same per-matrix
FP32 returned-AUS targets from MuonH 4427413; no row adaptation is used.
The three variants replay the reference, whereas native MuonH produces it.

| Pre | Post | Job | Final val loss | Late mean | Final minus neither |
|---|---|---:|---:|---:|---:|
| No | No | 4427413 | **3.458490** | **3.476133** | 0 |
| Yes | No | 4519941 | 3.461758 | 3.479235 | +0.003268 |
| No | Yes | 4519942 | 3.459183 | 3.477013 | +0.000693 |
| Yes | Yes | 4427415 | 3.462119 | 3.479453 | +0.003629 |

The late mean uses **9000:200:11400 plus 11445**, fourteen correlated
evaluations in one seed. These are fixed-recipe comparisons, not each
method's best learning rate or a seed-level significance test.

![Historical four-way validation comparison](projection_four_way_20261203/validation_four_way.png)

[Vector figure](projection_four_way_20261203/validation_four_way.pdf) |
[All 58 validation points per recipe](projection_four_way_20261203/validation.csv).
Left: the complete logged curve from step 200. Middle: updates 9000--11445.
Right: loss minus native MuonH from step 1000; positive favors MuonH and
the shaded region marks the prespecified late window. Lines connect raw
evaluations without smoothing or seed-error bands. These are the four
historical matched-AUS recipes above, not the latest canonical pair or
the separate no-AUS-control experiments.

| Descriptive contrast | Final difference | Late mean difference |
|---|---:|---:|
| Add preprojection, postprojection off | +0.003268 | +0.003102 |
| Add preprojection, postprojection on | +0.002936 | +0.002440 |
| Add postprojection, preprojection off | +0.000693 | +0.000879 |
| Add postprojection, preprojection on | +0.000361 | +0.000218 |

Positive means the added projection recipe has higher loss. None of these
four historical contrasts establishes a full-budget performance gain from
adding projection. Small postprojection differences are especially unsafe
to attribute to geometry because the historical arithmetic was not a
single canonical four-switch implementation.

Jobs 4519941 and 4519942 completed with Slurm exit 0:0, zero NaNs/skips,
full 11,445-step AUS traces and verified endpoints. Elapsed times are
18:50:40 and 18:35:24. Maximum absolute replay errors are 6.101e-8 and
6.150e-8. The source/config/reference checks and completed trace hashes
passed the read-only collector on December 3. Sources:

- [Completed pre-only and post-only receipts and curves](projection_four_way_20261203/archived_pair.json).
- [Native MuonH and historical both-projections curves/configurations](frobenius_results_20261119/results.json).
- [Original four-way protocol and startup snapshot](MCSD_SPHERE_STATUS_20261127.md).

## Latest Canonical Pair

The new implementation shares ambient EMA lerp arithmetic, uses the current
FP32 normal denominator norm_F(W)^2 rather than nominal R^2, and gives both
arms identical unit normalization and AUS-to-trial/return arithmetic. Only
the LMO input switch differs. Postprojection is **on in both arms**.

| Pre | Post | Job | Final val loss | Late mean |
|---|---|---:|---:|---:|
| No | Yes | 4537211 | **3.458309** | **3.475778** |
| Yes | Yes | 4537212 | 3.460975 | 3.478572 |

Preprojection increases final loss by **0.002666** and late mean by
**0.002794** in this better-controlled pair. The early benefit reverses;
all fourteen late evaluations favor ambient input. These numbers replace
neither historical row: they are a separately versioned experiment.
See [final curves, checks and held-out audits](ELR_PROJECTION_FINAL_20261203.md).

In exact arithmetic on the Frobenius sphere, for a fixed state and polar
output, postprojection and a general-ray radial return reach the same local
point when actual AUS is matched. The latest same-state check agrees within
1.88e-7 relative point error. Thus historical postprojection loss differences
cannot by themselves demonstrate an intrinsic advantage or disadvantage of
the tangent direction: numerical differences may accumulate along training.

## Conclusion

Current evidence favors ambient input for full-budget validation in these
tested recipes. Preprojection has a verified radial-perturbation robustness
property, but neither this property nor a more tangent source guarantees a
lower LLM loss after the practical polar kernel and normalization.

A strictly canonical **four-arm training ablation is not yet complete**:
the two no-postprojection arms have not been run with the latest common
arithmetic. This report organizes completed evidence; it does not silently
fill those cells with historical runs or submit new training tasks.

Rebuild the figure with:

```bash
python scripts/manifold/plot_projection_four_way.py \
  --history docs/experiments/frobenius_results_20261119/results.json \
  --archived-pair docs/experiments/projection_four_way_20261203/archived_pair.json \
  --output docs/experiments/projection_four_way_20261203
```
