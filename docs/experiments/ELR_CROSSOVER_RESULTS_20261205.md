# Common-ELR Crossover: Completed Results

**Verified December 5, 2026, UTC+8.** All four full 3B runs completed normally.
Switching from projected to ambient LMO input improves on continuous
projection, but does not catch the continuous ambient control. The reverse
switch nearly matches that control. This motivates a second seed, not a
claim that either hybrid outperforms MuonH.

[Frozen protocol](ELR_CROSSOVER_3B_20261204.md) |
[Results and paired audits](elr_crossover_final_20261205/results.json) |
[Verification receipt](elr_crossover_final_20261205/verification.json) |
[Overview](FROBENIUS_3B_6B_SUMMARY.md)

## Four Matched Trajectories

**A:** ambient Nesterov source S, unified MuonH-style input.
**B:** tangent-projected source P_W(S), MCSD + unit-F.
Both omit post-LMO tangent projection and use the same practical polar
kernel, unit-F normalization and radial return. AUS is observed, not
controlled. A is not a bitwise replication of untouched native MuonH.

Fixed: width 256, 28 layers, seed 1234, beta=0.95 Muon-style Nesterov,
R=sqrt(D_out), matrix peak ELR=0.010, 229-step warmup and the unchanged
11,445-update cosine horizon. Each run processes 3,000,238,080 tokens from
initialization; data order and auxiliary AdamW are shared. Only the LMO
input rule switches, after update 5000; no momentum reset or LR restart.

| Arm | Before / after step 5000 | Job | Train mean* | Final val. loss | Late val. mean | H20 elapsed |
|---|---|---:|---:|---:|---:|---|
| AA | Ambient / ambient | 4545791 | **3.431872** | **3.458612** | 3.476125 | 18:50:09 |
| BB | Projected / projected | 4545792 | 3.434159 | 3.461124 | 3.478272 | 18:59:58 |
| BA | Projected / ambient | 4545793 | 3.432474 | 3.459497 | 3.476863 | 18:57:15 |
| AB | Ambient / projected | 4545794 | 3.432123 | 3.458847 | **3.476101** | 18:48:51 |

*Training mean covers updates 11241--11440 (20 logged interval averages).
Training is logged through 11440, not 11445; no final training point was
fabricated. This is a different metric/window from validation.

Late mean uses 9000:200:11400 plus 11445 (14 correlated evaluations).
AB's late-mean advantage over AA is only **0.000024** and its endpoint
is worse by **0.000235**. Treat this as a near-tie, not a performance win.

![Common-ELR crossover validation](elr_crossover_final_20261205/validation.png)

[Vector figure](elr_crossover_final_20261205/validation.pdf) |
[Standalone late panel](elr_crossover_final_20261205/validation_late.pdf) |
[All 58 evaluations per arm](elr_crossover_final_20261205/validation.csv) |
[Summary table CSV](elr_crossover_final_20261205/summary.csv) |
[Exact paired contrasts](elr_crossover_final_20261205/contrasts.json)

## Training And Actual Update Size

![Training loss and difference](elr_crossover_final_20261205/training.png)

The display uses a **trailing 200-update mean** without future data. The
source export retains all **1,145** logged losses per arm: update 1,
updates 2--10, then 10-update intervals. Raw interval losses are in
[training CSV](elr_crossover_final_20261205/training.csv) and the
[export with source-log hashes](elr_crossover_final_20261205/training.json).
[Training summary](elr_crossover_final_20261205/training_summary.csv) and
[vector training figure](elr_crossover_final_20261205/training.pdf) are separate
from the unsmoothed validation curves.

The final 200-update training means have the same ordering as final
validation: AA, AB, BA, BB. The reversal is therefore also visible in
training, not only the selected validation endpoint. This remains one seed
and is not independent statistical replication.

<details>
<summary>Recorded ELR and actual AUS diagnostic</summary>

![Recorded ELR and actual AUS](elr_crossover_final_20261205/elr_aus.png)

All four runs share the recorded trial ELR. Actual returned AUS is not
controlled: here it is the **unit-normalized FP32-master chord**, not an
angle in radians or a BF16 model displacement. The per-matrix median AUS/ELR
changes with the input rule and approaches one late. At update 11440 it is
approximately 0.99984 (AA), 0.99999 (BB), 0.99983 (BA), and 0.99999 (AB).
This does not establish that earlier actual-step differences are irrelevant.

[ELR/AUS CSV](elr_crossover_final_20261205/elr_aus.csv) |
[Vector figure](elr_crossover_final_20261205/elr_aus.pdf).
Geometry is sampled at each logged interval's last update, not averaged
over the training-loss window. Every-matrix source arrays remain on H20.

</details>

## What The Switches Show

| Contrast | Final difference | Late-mean difference | Reading |
|---|---:|---:|---|
| AB - AA | +0.000235 | -0.000024 | Adding late projection after an ambient prefix is nearly neutral |
| BB - BA | +0.001627 | +0.001409 | Removing late projection after a projected prefix helps |
| BA - AA | +0.000885 | +0.000738 | Switching to ambient input does not erase the prefix effect |
| BB - AB | +0.002277 | +0.002171 | Ambient prefix is better under the same projected suffix |
| BB - AA | +0.002512 | +0.002147 | Continuous projection loses at full budget |

Projection still helps early: at step 5000, B's validation is **3.671416**
versus A's **3.677806**, a difference of **-0.006390**. Nevertheless, the
ambient prefix produces the better endpoint under either suffix. Early
validation alone therefore does not identify the better final training state.

The suffix effect depends on the prefix: the endpoint difference-in-differences
is **0.001392**. This is descriptive evidence of a history-by-rule interaction,
not a statistical significance test. Training state includes weights,
momentum and auxiliary optimizer history. It does not isolate a better
weight-space valley, and the sphere tangent is not the river tangent.

## Same-State Step-Size Audit

At each sampled W/G/M, evaluate both directions at 0.5, 1 and 2 times the
current ELR. The following joint candidate differences are **B minus A**
on eight shared held-out microbatches; negative favors preprojection.

| Trajectory | Step | 0.5x ELR | 1x ELR | 2x ELR |
|---|---:|---:|---:|---:|
| AA | 5000 | +0.000118 | +0.000249 | +0.001103 |
| BB | 5000 | +0.000043 | +0.000308 | +0.000382 |
| AA | 9000 | -0.000298 | -0.000221 | -0.000187 |
| BB | 9000 | +0.000276 | +0.000024 | +0.000030 |
| BA | 9000 | -0.000151 | +0.000052 | +0.000118 |
| AB | 9000 | -0.000182 | +0.000078 | -0.000197 |
| AA | 11400 | +0.000509 | -0.000254 | +0.000188 |
| BB | 11400 | -0.000182 | +0.000396 | +0.000121 |
| BA | 11400 | +0.000396 | +0.000373 | +0.000032 |
| AB | 11400 | -0.000037 | -0.000089 | +0.000261 |

There is **no universal monotone small-step penalty for preprojection** in
these sampled states. At step 9000 on AA, all three scales favor B; near
11400 the signs depend on state and scale. Many differences are comparable
to microbatch variation. These local outcomes do not overturn full-budget
validation or prove that current LR explains the late reversal.

The audit records effective BF16 chords: equal trial ELR does not force
equal returned AUS or quantized displacement. Shared pre-switch states
(AA/AB and BB/BA) are duplicates by design, not independent observations.
Single-block tests cover 21 blocks across layers 0/14/27. Complete paired
microbatch differences and restoration errors are retained in the results
JSON; [joint audit CSV](elr_crossover_final_20261205/joint_audit.csv) is the
compact lookup. Fixed microbatches, blocks and stages are not independent seeds.

## Verification And Reproduction

All four jobs and CPU verifier **4545795** completed with exit **0:0**.
Each arm has zero NaNs/skips, all 11,445 updates, 196 logical matrices,
2,243,220 AUS values, 4,486,440 before/after norms and 660 held-out candidate
records with eight microbatch losses each. Maximum absolute trial-ELR/LR
error is **9.3133e-9**; norm-continuity error is zero.

Initial model, optimizer, gradients and RNG fingerprints agree across all
four arms. Complete step-5000 fingerprints and scalar prefixes agree within
AA/AB and BB/BA. Thus these are matched-prefix interventions, not four
unrelated historical runs. The final periodic training log at 11440 is not
an incomplete run: the final validation and completed update count are 11445.

Frozen H20 source is `6caac3d8ab5af088b73e0d1a91f576e01f12d153`;
this identifies a runtime snapshot, not an asserted public GitHub commit.
These common-ELR/no-postprojection runs are separate from the earlier
[equal-AUS/postprojection pair](ELR_PROJECTION_FINAL_20261203.md).

```bash
python scripts/manifold/report_elr_crossover_final.py \
  docs/experiments/elr_crossover_final_20261205/results.json \
  docs/experiments/elr_crossover_final_20261205 \
  --training docs/experiments/elr_crossover_final_20261205/training.json
```

## Next Test: A Frozen Second Seed

**Subsequent user-requested follow-up:** an
[AIR schedule comparison](AIR_ELR_PLAN_20261205.md) is now running as
AA **4556117** and BB **4556118**, after both CUDA gates and CPU verification passed.
Keep that schedule intervention separate from the second-seed replication
below; no second-seed runs have been submitted.

**Recommended, not submitted:** repeat AA/BB/BA/AB at **seed 2026**, keeping
all other settings, the step-5000 switch and full 3B budget unchanged.
Within that seed, share initialization, data order and held-out batches
and repeat the same prefix checks. Compare paired effects within each seed;
do not compare a new hybrid against seed-1234 controls.

Prioritize AB-AA and BB-BA for the suffix effect, and BA-AA and BB-AB for
the prefix effect. Keep both the endpoint and the fixed late window; do
not select a new switch or LR from this readout. Four single-H20 runs cost
about 19 hours each at the observed rate. Actual parallelism must follow
the user's resource cap and current availability.

If budget is limited, AA/BB/AB retain the central reverse-switch question,
but all four are preferable for testing the observed asymmetry. A second
seed tests replication; two seeds do not by themselves establish generality.
Only after replication should we separate weight history from momentum
history or expand to a different architecture.
