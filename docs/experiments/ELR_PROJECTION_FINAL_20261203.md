# Completed ELR Projection Comparison

**Verified December 3, 2026, UTC+8.** Both full 3B runs completed normally.
Projecting the Nesterov source before the LMO improves early validation but
loses at the endpoint and throughout the prespecified late window. This
experiment supports radial-perturbation robustness, not a full-budget LLM
performance advantage from preprojection.

[Results and paired diagnostics](projection_elr_final_20261203/results.json) |
[Independent verification](projection_elr_final_20261203/verification.json) |
[Frozen protocol](PROJECTION_ELR_3B_20261202.md) |
[Overview](FROBENIUS_3B_6B_SUMMARY.md)

## Full Budget Results

Both arms use width 256, 28 layers, seed 1234, beta=0.95 Muon-style
Nesterov and 11,445 updates / 3,000,238,080 tokens from initialization.
Data order, auxiliary AdamW, BF16 polar kernel, ambient EMA arithmetic,
post-LMO tangent projection, unit-F and radial return are shared. Each
logical matrix follows the same native-MuonH actual AUS target at every
update. The nominal peak LR is 0.010; the replay coefficient is solved
from the target AUS rather than kept equal to the nominal LR.

| LMO input | Job | Final validation | Late mean | H20 elapsed |
|---|---:|---:|---:|---|
| Ambient S | 4537211 | **3.458309** | **3.475778** | 18:52:14 |
| Projected P(S) | 4537212 | 3.460975 | 3.478572 | 18:46:04 |

Projected minus ambient is **+0.002666** at the endpoint and **+0.002794**
in the late mean. Projected input loses all **14/14** late evaluations
(9000:200:11400 plus 11445). These are correlated evaluations in one seed,
not 14 independent replications.

![Equal AUS validation comparison](projection_elr_final_20261203/validation.png)

[Vector figure](projection_elr_final_20261203/validation.pdf) |
[All 58 evaluations per arm](projection_elr_final_20261203/validation.csv)

| Step | Ambient S | Projected P(S) | Projected minus ambient |
|---:|---:|---:|---:|
| 3000 | 3.785081 | 3.777446 | -0.007635 |
| 6000 | 3.629261 | 3.627215 | -0.002046 |
| 9000 | 3.507158 | 3.509181 | +0.002023 |
| 11400 | 3.454493 | 3.457869 | +0.003376 |
| 11445 | 3.458309 | 3.460975 | +0.002666 |

This is a **canonical matched-AUS mechanism pair**, not untouched MuonH
versus MCSD-TP. Native MuonH's separate completed observer ends at 3.458490;
the canonical ambient control is close at 3.458309. Under Nesterov, the
projected input is P(S), not simply the current Riemannian gradient P(G).

## Geometry And Loss Are Different Outcomes

**Preprojection strongly suppresses artificial radial sensitivity.** With
the fixed +/-0.1*norm(S)*UNIT_F(W) injection, median tangent-unit-direction
change is 0.3588 / 0.3018 without preprojection on the two trajectories,
versus zero at the median with preprojection. The projected-input relative
change is about 4.44e-8. BF16 polar arithmetic still leaves projected
direction-change P90 of 0.0083 / 0.0085 and maximum about 0.0261, so this
is not exact numerical invariance or proof that real radial momentum hurts.

**Postprojection calibrates ELR to AUS.** For the same state and polar
output, general-ray radial return and tangent-ray return at exactly matched
local AUS follow the same tangent ray. Maximum observed relative returned
point difference is 1.88e-7. In this Frobenius-sphere setting, postprojection
does not independently improve the direction once actual AUS is strictly
matched. This equivalence does not extend automatically to other manifolds.

**Late directions become similar.** At step 11400 the median cosine of
ambient-input versus projected-input unit tangent directions is 0.99961
on the ambient trajectory and 0.99927 on the projected trajectory. Earlier
trajectory differences can persist even when the current directions nearly
agree; this does not establish the cause of the final loss gap.

## Held Out Direction Audit

At each state, change one of 21 blocks at a time, using the same FP32 master
AUS and eight fixed held-out microbatches per candidate. Differences below
zero favor the first named rule; wins require a difference below -1e-6.

| Trajectory | Step | P(S) minus ambient, mean | P(S) wins / 21 | M-only minus ambient, mean |
|---|---:|---:|---:|---:|
| Ambient | 1400 | -1.853e-5 | 10 | +8.093e-6 |
| Ambient | 3000 | -2.286e-6 | 13 | -1.154e-5 |
| Ambient | 6000 | +6.584e-5 | 6 | +3.751e-5 |
| Ambient | 9000 | +2.498e-5 | 10 | +9.744e-6 |
| Ambient | 11400 | -2.515e-5 | 13 | -3.909e-5 |
| Projected | 1400 | +1.514e-5 | 10 | +2.356e-5 |
| Projected | 3000 | +1.619e-5 | 9 | -2.292e-5 |
| Projected | 6000 | -5.766e-6 | 12 | -1.214e-5 |
| Projected | 9000 | -3.290e-5 | 11 | +1.026e-5 |
| Projected | 11400 | -5.349e-5 | 13 | -1.006e-4 |

Neither full-source nor M-only projection wins consistently across both
trajectories and stages. At step 11400, M-only has lower mean candidate
loss than both other rules on both trajectories, but there is **no complete
3B M-only training arm**. Its input would be beta*P(M)+(1-beta)*G; this
does not transport or overwrite the stored ambient EMA buffer.

FP32 master AUS is tightly matched, but quantizing candidate weights to
BF16 changes their actual chords. At step 11400, paired relative chord
differences have medians about 0.20% / 0.22%, with a largest value of
1.73% across the audits. Tiny held-out loss differences must retain this
qualification. Blocks, stages and fixed microbatches are not independent
seed-level evidence; local loss wins do not override the full training loss.

## Verification

Both GPU jobs exited **COMPLETED, 0:0** with zero NaNs and zero skipped
updates. For each run the external verifier checked all 196 logical matrices,
2,243,220 AUS values, 4,486,440 before/after norms and 35,891,520 vector
scalars. Maximum AUS target error is **9.203e-8**, norm-continuity error
is zero, and all five held-out stages are complete: 315 candidate records
per trajectory, each with eight microbatches. Same-state and radial-injection
records number 1260 and 840 per trajectory.

CPU verification job 4537236 failed before analysis because its environment
could not locate git. The unchanged independent verifier was rerun in the
login environment and **passed on all four gate/main artifacts at 15:19:50
UTC+8 on December 3**. This was an analysis-environment error, not a training
failure. Frozen runtime source is
`765097610c6ba7ee8c71253433e5e837a83f160f`, a server snapshot rather than an
asserted public GitHub commit. The compact readout and verification receipt
retain source/config hashes; full scalar arrays remain on H20.

## Next Decision

Keep ambient input as the current equal-AUS performance reference. Do not
expand width, token budget or projection schedules to explain away this
negative full-budget result. If continuing the geometry mechanism study,
freeze one M-only-input pilot against ambient input before training it;
advance only a reproducible effect to a matched full 3B pair. A second seed
of the present pair is needed before generalizing its observed ordering.
Early-only projection is a post-hoc hypothesis, not a validated next recipe.

The separate current-norm annulus result remains small: final 3.458393
versus native MuonH 3.458490. Its nine-point late window differs from this
study's 14-point window and must not be compared directly. See the
[completed annulus report](BAND_CURRENTNORM_RESULTS_20261202.md).

No new GPU tasks were submitted for this readout; the account queue was
empty when checked on December 3. Rebuild the figure locally with:

```bash
python scripts/manifold/report_projection_elr_final.py \
  docs/experiments/projection_elr_final_20261203/results.json \
  docs/experiments/projection_elr_final_20261203
```
