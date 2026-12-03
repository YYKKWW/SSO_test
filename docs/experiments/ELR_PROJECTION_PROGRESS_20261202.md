# ELR Projection Interim Results

**Archived intermediate snapshot.** Both main runs have now completed;
see the [December 3 final results](ELR_PROJECTION_FINAL_20261203.md).
The progress and pending-state statements below refer only to December 2.

**Checked December 2, 2026, 15:01 UTC+8.** The canonical 3B pair has not
finished. Preprojection helps the intermediate validation curve but the
lead reverses after step 7400. Geometry and robustness benefits are
measurable; a full-budget validation benefit is not established.

[Frozen protocol](PROJECTION_ELR_3B_20261202.md) |
[Experiment overview](FROBENIUS_3B_6B_SUMMARY.md)

## Execution

| Run | Job | Last logged step | State |
|---|---:|---:|---|
| Native MuonH angle observer | 4536391 | 11440 / 11445 | Running |
| Annulus B with current-norm scaling | 4536392 | 11350 / 11445 | Running |
| Canonical ambient-input control | 4537211 | 8850 / 11445 | Running |
| Canonical projected-input arm | 4537212 | 8900 / 11445 | Running |

Collected logs report zero NaN/skipped updates. The two canonical arms
match the same per-matrix AUS trace with maximum absolute error
**9.203e-8** through their published 8800-step prefixes. Each has 945
same-state records, 630 normal-injection records and 189 held-out candidate
records, covering the first three of five held-out audit steps. Endpoints
and the prespecified late mean are not available yet; the late window
starts at step 9000. CPU verification job 4537236 remains dependency-pending.

## Training Curve

Both arms use width 256, seed 1234, beta=0.95 Nesterov, the original full
3B schedule, common unit-F/postprojection/return arithmetic and identical
actual AUS targets. The input to the practical polar kernel is S or P(S).
The ambient-input control is not an untouched native MuonH recipe.

| Matched step | Ambient S | Projected P(S) | Projected minus ambient |
|---:|---:|---:|---:|
| 3000 | 3.785081 | 3.777446 | -0.007635 |
| 6000 | 3.629261 | 3.627215 | -0.002046 |
| 8000 | 3.550300 | 3.551057 | +0.000757 |
| 8800 | 3.512641 | 3.514133 | +0.001492 |

All seven logged evaluations from 7600 through 8800 favor ambient input.
These checkpoints are correlated observations in one seed, not independent
replications. The main training curves should finish before selecting a
new phase-dependent projection rule.

## Momentum and Post Polar Geometry

On the native MuonH trajectory, the table gives median acute angles to
the current sphere tangent plane, in degrees. H is the polar output.

| Step | G | M | S | H | Median AUS / trial ELR |
|---:|---:|---:|---:|---:|---:|
| 1400 | 0.153 | 7.456 | 5.491 | 7.315 | 0.990594 |
| 6000 | 0.150 | 4.112 | 3.122 | 4.208 | 0.996907 |
| 11000 | 0.069 | 0.750 | 0.636 | 1.000 | 0.999829 |

The current gradient is nearly tangent; historical momentum and the polar
output have larger normal components, especially early. Nevertheless the
median angular-step discrepancy is roughly 1% early and below 0.02% late:
these measurements do not show that ELR is generally invalid for MuonH.

In the canonical pair, postprojection makes the descent tangent to FP32
precision. AUS / trial ELR is 0.999965 at step 1400 and 0.999998 at step
8800 in both arms; its small residual is consistent with finite-step radial
return rather than a radial component of the direction.

For the same state, polar output and matched AUS, explicit postprojection
versus a general-ray radial return differs by at most **1.88e-7** relative
to the current weight norm. This supports the proposed Frobenius-sphere
equivalence check. Postprojection controls ELR-to-AUS calibration; it is not
an independent new tangent direction at strictly matched AUS.

## Radial Perturbation Robustness

Inject +/-0.1*norm(S)*UNIT_F(W) at the same state, without changing training.
The statistic is the Frobenius difference between unit tangent directions.

| Trajectory | Ambient direction change, median | Projected direction change, median | Projected change, P90 |
|---|---:|---:|---:|
| Ambient-input | 0.394450 | 0 | 0.008240 |
| Projected-input | 0.338398 | 0 | 0.008464 |

The projected input itself changes by only about 4.44e-8 at the median.
The practical BF16 polar map still has a nonzero upper tail: projected
direction change reaches about 0.0262. Preprojection strongly suppresses
sensitivity to artificial radial information, but this is not exact
numerical invariance or evidence that real normal momentum always hurts.

## Actual Held Out Loss

For each state, perturb one of 21 blocks at a time and average eight fixed
microbatch losses per candidate. Negative projected-minus-ambient favors
projecting the complete S. The win count requires a difference below -1e-6.

| Training trajectory | Step | Mean paired loss difference | Projected wins / 21 blocks |
|---|---:|---:|---:|
| Ambient-input | 1400 | -1.853e-5 | 10 |
| Ambient-input | 3000 | -2.286e-6 | 13 |
| Ambient-input | 6000 | +6.584e-5 | 6 |
| Projected-input | 1400 | +1.514e-5 | 10 |
| Projected-input | 3000 | +1.619e-5 | 9 |
| Projected-input | 6000 | -5.766e-6 | 12 |

There is no stable advantage across both trajectories and these three
states. Training-gradient linear predictions and held-out comparisons also
disagree; neither should substitute for full training. Matrices/layers and
fixed microbatches are not independent seeds. The forward-model BF16 chords
are not exactly matched: maximum paired relative difference reaches 0.45%,
despite tightly matched FP32 master AUS. Small loss differences must retain
this numerical qualification.

Only projecting M, rather than the whole Nesterov source S, has slightly
lower mean candidate loss at steps 3000 and 6000 on both trajectories.
The differences are about 6e-6 to 4e-5 and are mixed across blocks. This
remains a counterfactual candidate, not a third complete 3B training run
or an established better recipe.

## Separate Annulus Observation

At matched step 11200, B-current-norm has validation 3.450593 versus native
MuonH 3.450372 (+0.000221). Its earlier lead has nearly disappeared. This
arm changes the feasible norm region and boundary rule, so it cannot
identify the isolated pre-LMO projection effect. No final endpoint was
available at this snapshot.

## Decision

Finish the current full 3B pair and remaining 9000/11400 audits. The strongest
current claims concern radial-perturbation robustness and predictable
angular step control, not validation superiority. If the late reversal
persists, prioritize a prespecified M-only-input or early-on/late-off
projection contrast over another width, LR or longer-token grid. Freeze
the next rule before evaluating an independent seed; do not treat this
intermediate readout as a successful full-budget result.
