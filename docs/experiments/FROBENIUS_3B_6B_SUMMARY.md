# Frobenius Sphere Experiments

**December 11 update:** [Paired 3B results and report](projection_review_20261211/README.md) · [Early tangent-space spectra](projection_review_20261211/SPECTRAL_GEOMETRY.md) · [Next experiments and job IDs](projection_review_20261211/METHOD.md).
Both seeds and the GQA half-projection pair finished. The older submission notes below are historical.

**Seed-2026 replication submitted December 8:**
[Reviewed protocol and jobs](SEED2026_PROJECTION_REPLICATION_20261208.md).
Two sequential one-H20 pairs: MLA **4573700/4573701**, then GQA
**4573789/4573790**. Full 3B, cosine peak 0.010 and beta=0.95 Nesterov
remain fixed; only the paired LMO-input rule differs. True matched-AUS
same-state diagnostics are inert and separate from common-ELR training.
Both MLA H20 gates passed; GQA is dependency-queued. No new outcome is claimed.

**Completed December 8:** AIR alpha=K/2 endpoints are **3.459688/3.465014**,
late means **3.483630/3.487624**; both remain worse than cosine. Dense MLA
cosine endpoints are **3.466278/3.479561**, late means
**3.485244/3.497677**. Both pairs completed all 11,445 updates, with final
verification passed. Projected input loses all 14 late evaluations in both.
The smaller AIR peak improves the endpoint but does not consistently improve
the late window. The newer replication link above distinguishes geometry
diagnostics from a performance claim; dated startup snapshots below are historical.

**AIR shape follow-up running December 7, 20:04 UTC+8:**
[alpha/K=1/2 matched 3B pair](AIR_HALF_3B_20261207.md), jobs
**4566495 / 4566496**, both at update 90 after the two single-H20 gates and
paired CPU verification passed. No NaNs/skips; initial model, buffers,
optimizer, gradients and RNG match the previous AIR exactly.
Only alpha and its calibrated peak change: 0.0132048439, same cumulative
ELR 62.8325, terminal 0.001 and 229-step warmup. Width 256, seed 1234,
beta=0.95 Nesterov and all original GQA settings are preserved.
No new full-budget outcome is available; the MLA pair is unchanged.

**Dense MLA full 3B pair, December 7, 19:20 UTC+8:**
[Protocol and verified startup](MLA_3B_PROTOCOL_20261207.md).
Ambient A **4566405** and projected B **4566406** have reached update 70;
both H20 gates and paired CPU checks passed. Each uses one H20, cosine
peak 0.010, seed 1234 and beta=0.95 Nesterov. The measured dense MLA model
has 75,027,712 parameters and 280 logical matrices. Every-step G/M/S/polar
and AUS diagnostics are enabled. No completed MLA loss is available yet.

**Completed AIR comparison, December 7:**
[Full 3B results](AIR_ELR_RESULTS_20261207.md). AIR A/B finish at
**3.461274 / 3.469665**, versus cosine **3.458612 / 3.461124**.
Both late means are also worse; final trace verification passed.
The default alpha=K/8 configuration is not a gain here. Shape tuning is
proposed at that readout; the subsequently authorized K/2 pair is recorded
above. The separate MLA comparison retains cosine.

**Archived AIR startup, December 5, 20:50 UTC+8:**
[Matched-cumulative AIR study](AIR_ELR_PLAN_20261205.md): MuonH-style AA
**4556117** and MCSD + unit-F BB **4556118** have AIR traces verified through
update 300 after both
CUDA gates and CPU initial-state verification passed. Two H20s total;
width 256, 3B, seed 1234, beta=0.95 Nesterov. Matrix peak ELR is 0.0186469074,
terminal 0.001, cumulative amount matched to cosine. Auxiliary AdamW stays
unchanged. Full initial numerical states match cosine exactly. No new
full-budget validation endpoint is claimed.

**Completed December 5:** [Common-ELR crossover results](ELR_CROSSOVER_RESULTS_20261205.md).
All four full 3B runs and final prefix/trace verification passed. Final loss:
AA **3.458612**, BB **3.461124**, BA **3.459497**, AB **3.458847**.
A uses ambient LMO input; B preprojects S; both omit postprojection and
observe AUS without control. Switching B to A helps versus continuous B
but does not catch AA. Switching A to B nearly matches AA (late difference
-0.000024), suggesting a history-by-rule interaction, not an established
hybrid advantage. A frozen seed-2026 replication is recommended, **not submitted**.
The [launch protocol](ELR_CROSSOVER_3B_20261204.md) and December 4 startup
receipt remain archived separately; cleanup recovered 14.014 GiB.
The completed report now includes all logged training losses, trailing
training-mean curves, raw validation/late detail, and actual ELR/AUS
diagnostics, with CSV and vector exports. These completed cosine results
are kept separate from the later AIR comparison above.

**Step-size analysis, December 4:**
[Measured LR/ELR and river-valley test plan](PROJECTION_LR_RIVER_VALLEY_20261204.md).
From step 5000, LR and projected-minus-ambient loss have descriptive Pearson
r=-0.980, consistent with projection becoming less favorable as steps shrink.
All-point Pearson is +0.074 and phase behavior differs; this is not a causal
LR test. That earlier analysis did not submit jobs; the subsequently
authorized crossover batch is recorded above. Dense MLA has since been
submitted as the full 3B pair above; Gated DeltaNet remains a proposal.

**Completed four-way inventory, December 3:**
[LMO pre/post projection comparison](LMO_PROJECTION_FOUR_WAY_20261203.md)
now includes verified final results for pre-only 4519941 (3.461758) and
post-only 4519942 (3.459183), alongside native MuonH (3.458490) and the
historical both-projections replay (3.462119). The latest canonical
two-arm pair is reported separately; historical arithmetic differences
prevent labeling the combined inventory a strict canonical 2x2 ablation.

**Final projection update, December 3, 2026:**
[Completed equal-AUS 3B pair](ELR_PROJECTION_FINAL_20261203.md): ambient
LMO input finishes at **3.458309**, projected P(S) at **3.460975**.
Projected input's early lead reverses; its late mean is worse by 0.002794
and all 14 late evaluations favor ambient input. Complete scalar traces
and all five held-out stages pass external verification. Geometry and
radial robustness are measurable, but full-budget performance superiority
is not supported. Both main jobs are completed; the account queue is empty
at this check. Older running-state paragraphs below are dated snapshots.

**Completed annulus update, December 2, 15:47 UTC+8:**
[Current-norm B](BAND_CURRENTNORM_RESULTS_20261202.md) finishes full 3B at
3.458393 vs matched MuonH 3.458490. Its late mean is lower by 0.000331,
with 8/9 lower late evaluations. This improves on fixed-R B, but the gain
is small, single-seed and still behind the historical NorMuon reference.

**Completed module/layer diagnostic:** [MuonH angles through all 11,445 updates](MUONH_MODULE_ANGLES_20261202.md)
provides G/M/S/polar tables, all 196 matrix summaries, and layer-23 curves
selected by full-run mean momentum angle. This completed diagnostic is
separate from the dated training-progress snapshot below.

**Archived progress: December 2, 2026, 15:01 UTC+8**

[ELR projection interim readout](ELR_PROJECTION_PROGRESS_20261202.md): the
two canonical 3B arms have reached about 8900 / 11445. Projected input's
early lead reverses by step 7600; at common step 8800 it trails by 0.001492.
Numerical postprojection equivalence and radial robustness are supported,
but paired eight-batch held-out outcomes are mixed. All four current jobs
remain running; full-budget and remaining late-audit conclusions are pending.

**Earlier checked submission: December 2, 2026, 00:37 UTC+8**

[Full 3B projection ELR mechanism pair](PROJECTION_ELR_3B_20261202.md):
**4537211** (ambient LMO input) and **4537212** (projected input) are running
after both real CUDA gates passed; each reached step 100 without NaN/skips.
They share momentum arithmetic,
postprojection, unit-F, actual AUS targets and a common return. Every-step
raw M/polar measurements and same-state eight-batch held-out audits are
recorded on both trajectories. No final outcome is available yet.

**Previous checked submission: December 1, 2026, 20:36 UTC+8**

[Current-norm step and momentum tangency test](BAND_CURRENTNORM_ELR_20261201.md):
B-current-norm **4536392** and native MuonH **4536391** are running after two
passed CUDA/Megatron gates. Both reached step 200 with zero NaN/skips and
finite every-step, every-matrix traces. Raw ambient M is recorded before any
source/cone projection, alongside G/S, polar/update angles, norms and AUS.
This checks the proposed step scaling and ELR interpretation; it is not yet
a new performance result. The experiment uses two H20s total.

**Earlier results and queue snapshot: November 27, 2026, 12:16 UTC+8**

[Current MCSD tests](MCSD_SPHERE_STATUS_20261127.md): the two missing fixed-sphere
3B arms are running: **4519941** (MCSD + unit-F, actual-ray AUS replay) and
**4519942** (post-only, original tangent replay). Both H20 integration gates
passed. Main logs reach step 10; there is **no new validation endpoint yet**.
Each run uses one H20. The norm-band exploration is paused, and other-project
ELR results are not mixed into this comparison.

[Last completed annulus control: full 3B B AUS replay](FROBENIUS_BAND_AUS_RESULTS_20261126.md).
Job 4504355 finishes at **3.458382**, versus MuonH **3.458490**. Its
predeclared late mean is **3.464850**, versus MuonH **3.464835**: a near-match,
not an established advantage. All **2,243,220** matrix updates pass AUS
verification. NorMuon-Sphere remains lower at **3.455796**. These endpoints
are historical results, not new outcomes from the two running MCSD tests.

[Earlier: completed full 3B norm-band A/B](FROBENIUS_BAND_RESULTS_20261125.md).
A reaches **3.460861**, B **3.459655**: both trail MuonH **3.458490**
and NorMuon-Sphere **3.455796** at the endpoint and in the fixed late window.
The pilot advantage reverses near 2.6B tokens. The completed AUS control
above largely removes B's late deficit, supporting angular step size as an
important part of the comparison. It does not isolate the pre-LMO geometry.

The [November 19 momentum x projection and held-out readout](FROBENIUS_RESULTS_20261119.md)
remains the main mechanism evidence. At full 3B, the earlier MCSD-TP + unit-F
AUS replay ends at 3.462119, behind MuonH's 3.458490. Both width-384 normalized MCSD recipes
also finish behind MuonH. These endpoints are not replaced by short pilots.

MCSD and MCSD-TP are evaluated against MuonH and NorMuon-Sphere using
Megatron Dense LMs. The completed matched 3B comparison favors
**NorMuon-Sphere**. True point extrapolation now runs on H20, but its
pilots and completed 3000-step continuations have **not beaten Muon-style Nesterov**
at their respective endpoints.

[3B comparison](#latest) | [Momentum and LR](#comparisons) |
[6B results](#six-b) | [Point pilot](#point-pilot) |
[Next tests](#next) | [Full history](FROBENIUS_3B_6B_HISTORY.md) |
[Related papers](FROBENIUS_RELATED_WORK.md)

| Evidence | Coverage | Interpretation |
|---|---|---|
| Historical 3B coverage through November 14 | 77 runs recorded across the earlier ledger and dated readouts | Historical count; newer AUS/width endpoints are listed separately below |
| Completed 6B | 4 runs, two methods and two seeds | Earlier frozen configurations, not the new Nesterov setting |
| Completed point pilots | 8 earlier configurations + 2 fixed-gamma pilots | Separate from full-budget results |
| November 2 point/LR batch | All 8 completed | [Complete LR readout](FROBENIUS_RESULTS_20261105.md), [3000-step point results](FROBENIUS_RESULTS_20261104.md#point-extrapolation-at-step-3000) |
| November 4 normalization/seed batch | All 4 completed | [Matched endpoints and second-seed baselines](FROBENIUS_H20_READOUT_20261112.md#full-3b-results) |
| November 10 fixed-point/unit-F batch | 2 pilots and 5 full 3B runs completed | [LR grid and fixed-point endpoint](FROBENIUS_ELR_AUS_20261113.md#completed-3b-results) |
| ELR/AUS and width-384 study | All six full 3B arms complete | [Endpoints and full curves](FROBENIUS_RESULTS_20261119.md#4-full-3b-endpoints-remain-the-main-performance-test) |
| Momentum x projection | All four matched 3,000-step arms available | [Factorial comparison](FROBENIUS_RESULTS_20261119.md#1-completed-momentum-x-projection-comparison) |
| Late held-out audit | 252 candidate records across three states | [Paired losses and caveats](FROBENIUS_RESULTS_20261119.md#3-completed-same-state-held-out-audit) |
| Norm-band pilot | Four completed 3,000-step runs; 28,224 sampled matrix records | [Validation, norm saturation, AUS and measured msign angles](FROBENIUS_BAND_RESULTS_20261122.md) |
| Full 3B norm-band A/B | Both complete; full every-matrix norm/AUS traces | [Pilot gains reverse; neither beats MuonH/NorMuon at full budget](FROBENIUS_BAND_RESULTS_20261125.md) |
| B with MuonH AUS targets | Complete full 3B; 58 validation points | [Late loss nearly matches MuonH; all trace checks pass](FROBENIUS_BAND_AUS_RESULTS_20261126.md) |
| Fixed-sphere MCSD and post-only AUS pair | Both full 3B jobs completed; final 3.461758 / 3.459183 | [Verified four-way inventory and arithmetic qualifications](LMO_PROJECTION_FOUR_WAY_20261203.md) |

This is a dated evidence summary, not a live dashboard. All losses are
validation cross-entropy; lower is better. No historical results were removed:
[historical LR tables and ledger](FROBENIUS_3B_6B_HISTORY.md#ledger),
[all-project inventory](ALL_EXPERIMENTS.md).

<a id="latest"></a>

## Matched 3B Comparison

**Fixed:** width 256, 3B tokens, Frobenius radius `R=sqrt(D_out)`, peak
LR=0.010, beta=0.95 Nesterov, seed=1234. Same model, data and auxiliary AdamW.
Nesterov here combines gradients; it does not extrapolate the model point.

| Method | Final val. loss | Difference from NorMuon | H20 wall time |
|---|---:|---:|---|
| **NorMuon-Sphere** | **3.455796** | 0 | 18:31:38 |
| MuonH | 3.458490 | +0.002694 | 18:28:51 |
| MCSD-TP | 3.461153 | +0.005357 | 18:33:09 |
| MCSD | 3.461687 | +0.005891 | 18:28:58 |

![Matched 3B validation curves](frobenius_3b_6b/nesterov095_matched_20261029.png)

[Vector figure](frobenius_3b_6b/nesterov095_matched_20261029.svg) |
[Curves, configurations and jobs](frobenius_3b_6b/latest_batch_20261029.json)

This is a single-seed, fixed-LR comparison, not a statistically established
method ranking or a comparison of globally optimal configurations.

### New Matched LR Grid

Same width, budget, beta=0.95 Nesterov and seed. Only complete endpoint
losses enter this table; running cells are not filled with intermediate losses.

| Method | LR=0.010 | LR=0.012 | LR=0.015 |
|---|---:|---:|---:|
| MCSD | **3.461687** | 3.463020 | 3.474075 |
| MuonH | **3.458490** | 3.458744 | 3.466872 |
| NorMuon-Sphere | **3.455796** | 3.458990 | 3.465047 |

All six new cells completed. Increasing LR has not improved any method. MCSD LR=0.015 is
0.012388 worse than its LR=0.010 reference. MuonH's 0.012 difference is
only 0.000254 and requires multiple seeds before attributing a reliable effect.

![Matched LR validation curves](frobenius_results_20261105/lr_grid_validation.png)

[All job states, times, train curves and caveats](FROBENIUS_RESULTS_20261105.md).

### New Normalization Ablation

MCSD-unitF finishes at **3.460665**, compared with standard MCSD's 3.461687
under the same LR=0.010, beta=0.95 Nesterov and seed=1234. The difference is
-0.001022; MuonH and NorMuon-Sphere still have lower final losses.

MCSD-NorUnit finishes at **3.460299** at LR=0.010, improving on unit-F alone
by 0.000366 in seed 1234. At LR=0.008 both runs are worse at the final
endpoint than their LR=0.010 counterparts, despite lower loss earlier.
The figure below is the November 5 intermediate snapshot.

![Normalization ablation and same-step differences](frobenius_results_20261105/normalization_validation.png)

[Final results and aligned LR comparisons](FROBENIUS_H20_READOUT_20261112.md).

<a id="comparisons"></a>

## Momentum and Learning Rate

At beta=0.95, LR=0.010 and seed=1234, enabling Muon-style Nesterov helps
**all four methods**, not just MCSD.

| Method | EMA | Nesterov | Change |
|---|---:|---:|---:|
| MCSD | 3.467720 | 3.461687 | -0.006033 |
| MCSD-TP | 3.467858 | 3.461153 | -0.006705 |
| MuonH | 3.464988 | 3.458490 | -0.006498 |
| NorMuon-Sphere | 3.463500 | 3.455796 | -0.007704 |

The MCSD/MCSD-TP improvement repeats at seed 2026 (3.464190 / 3.463603).
The matched seed-2026 baselines completed: MuonH **3.463144** (4390470)
and NorMuon-Sphere **3.462039** (4390471). Both still lead plain MCSD and
MCSD-TP in that seed.

**LR=0.015 and 0.020 were tested.** Those results use earlier momentum
settings and remain in the [full LR grids](FROBENIUS_3B_6B_HISTORY.md#comparisons).
They cannot substitute for the requested beta=0.95 Nesterov grid.
The six-run LR=0.012/0.015 grid was submitted on November 2 as
[4375562--4375567](FROBENIUS_POINT_LR_BATCH_20261102.md).
The [MCSD-NorUnit plan](FROBENIUS_NESTEROV_NORUNIT_20261029.md#november-4-submission)
was submitted on November 4 with a matched unit-F-only control.

<a id="six-b"></a>

## Completed 6B Comparison

Earlier frozen configurations, trained from initialization on the new 6B
index. Learning rate and momentum differ between methods.

| Method / configuration | Seed 1234 | Seed 2026 | Two-seed mean |
|---|---:|---:|---:|
| MCSD / LR=0.010 / 0.95 EMA | 3.431077 | 3.428305 | 3.429691 |
| NorMuon-Sphere / LR=0.015 / 0.9 Nesterov | **3.426804** | **3.414900** | **3.420852** |

The mean difference is +0.008839 for MCSD. More tokens did not reverse this
earlier comparison. The new 0.95 Nesterov configuration and point variants
have no completed 6B results.

<details>
<summary>6B validation curves and exact run records</summary>

![Seed-1234 6B validation curves](frobenius_3b_6b/validation_loss_6b.png)

[CSV measurements](frobenius_3b_6b/validation_6b.csv) |
[All four jobs, times and qualifications](FROBENIUS_3B_6B_HISTORY.md#six-b)

</details>

<a id="point-pilot"></a>

## New Point-Extrapolation Pilot

The model holds live extrapolated Y and one accepted-point X buffer.
Gradient evaluation is at Y; no gradient EMA is used. The following runs
reached step 3000 (786M tokens) with the unchanged 3B cosine horizon.

| Selected configuration | Val. loss at 3000 |
|---|---:|
| **Nesterov beta=0.95, LR=0.010** | **3.778030** |
| Point cap=0.90, LR=0.005 | 3.857235 |
| Point cap=0.90, LR=0.0025 | 3.814502 |
| Point cap=0.95, LR=0.0025 | 3.811040 |
| Point cap=0.95, LR=0.00125 | **3.788594** |
| Fixed point gamma=0.95, LR=0.00125 | 3.789622 |
| Fixed point gamma=0.95, LR=0.0025 | 3.812622 |

The best tested point configuration now trails Nesterov by **0.010564**.
Its gap shrank from 0.066324 at step 1000 but did not improve between steps
2800 and 3000. This is not a crossover or an established acceleration result.
**These losses cannot be compared directly with the final 3B/6B tables.**
Neither fixed-gamma pilot improved on its matched capped-FISTA variant.
The full 3B fixed-gamma test (`4424382`) finished at **3.511619** in
18:35:26. It did not close the gap to MCSD's Nesterov endpoint (3.461687)
under the tested recipes, which use different peak LRs.

![Point-pilot validation and difference from Nesterov](frobenius_point_lr_20261104/point_validation_3000.png)

[Original six pilots, algorithm and resume checks](MCSD_POINT_PILOT_20261031.md) |
[Latest curves and machine-readable data](frobenius_point_lr_20261104/results.json)

<a id="next"></a>

## Next Tests

| Priority | Test | Status / decision |
|---|---|---|
| Completed | Full LR=0.012/0.015 grid and MCSD-unitF | Seven new 3B endpoints; [results](FROBENIUS_RESULTS_20261105.md) |
| Completed | MCSD-NorUnit, LR=0.010, seed=1234 | 4390469; final validation loss 3.460299 |
| Mechanism | Sample accepted/live angular displacement and compare X/Y on identical diagnostic batches | Proposed; no extra production evaluations enabled |
| Completed: fairness | Baseline second seed at the matched LR=0.010 setting | 4390470 / 4390471 |
| Completed | Normalized variants at LR=0.012 | 4419139: 3.463637; 4419140: 3.463414 |
| Completed | Full 3B fixed-point extrapolation | 4424382: 3.511619 |
| Completed | Normalized winner replication, seed 2026 | 4428698: final 3.464919, vs. 3.464190 for plain MCSD |
| Completed | MuonH reference, MCSD-TP control, MCSD-TP AUS replay | 3.458490 / 3.461894 / 3.462119 |
| Completed | Width-384, matched 3B projection comparison | MuonH 3.292725; MCSD-unitF 3.296856; MCSD-TP-unitF 3.297710 |
| Completed | No-momentum G vs. P_W G through 3,000 | 4459729 / 4459730; no consistent six-point projection gain |
| Completed | Late same-state held-out audit | 4464032; mixed paired effects, no stable matrix-group winner |
| Completed | Frobenius norm-band pilot | 4479797--4479800; best early endpoint 3.773680; [not full 3B](FROBENIUS_BAND_RESULTS_20261122.md) |
| Completed | Full-budget narrow cone / wider ambient band | 4487882: 3.459655; 4487881: 3.460861; neither beats MuonH |
| Completed mechanism test | B with matrix-wise MuonH AUS targets | 4504355; final 3.458382, late mean 3.464850; no stable late win vs. MuonH |
| Completed | MCSD + unit-F with general-ray AUS matching, full 3B | 4519941; final 3.461758; late mean 3.479235 |
| Completed | Nesterov no-pre-projection arm through full 3B, same post-projection/AUS | 4519942; final 3.459183; late mean 3.477013 |
| Completed mechanism diagnostic | Same-state radial-gradient contamination, matched sphere/AUS | [Canonical pair](ELR_PROJECTION_FINAL_20261203.md): robust to radial injection, but no full-budget preprojection win |
| Replication | Broader held-out samples, then a seed-specific matched-AUS pair if warranted | Endpoint-and-late-mean promotion condition not met; defer width/6B and band grids |

The completed eight-job batch used two serial single-GPU lanes. Six full 3B runs were
explicitly requested, not automatically promoted point pilots. The separate
November 4 follow-up adds four 3B jobs on two serial lanes. The November 12
[H20 readout](FROBENIUS_H20_READOUT_20261112.md) preserves the earlier
snapshot; the [November 19 readout](FROBENIUS_RESULTS_20261119.md) covers the
completed projection studies, and the [November 22 readout](FROBENIUS_BAND_RESULTS_20261122.md)
adds the norm-band pilot. The [November 25 readout](FROBENIUS_BAND_RESULTS_20261125.md)
supersedes that pilot's provisional performance interpretation with full 3B endpoints.
The [November 26 AUS control](FROBENIUS_BAND_AUS_RESULTS_20261126.md) adds the
completed matched-angular-step comparison and its revised next-test priorities.
The [November 27 status](MCSD_SPHERE_STATUS_20261127.md) records the return to
fixed-sphere MCSD and the two newly started full-budget contrasts.
[Submission details](FROBENIUS_POINT_LR_BATCH_20261102.md).

**Current research priority:** distinguish direction quality from actual
angular step size and stochastic-gradient effects. Relevant evidence and
limits are summarized in the [recent-paper reading list](FROBENIUS_RELATED_WORK.md).
The experiments do not yet establish universal superiority or a scaling law.

<a id="ledger"></a>

## Reproduction and Records

| Need | Resource |
|---|---|
| Full historical tables, including LR=0.015/0.020 | [Preserved 3B/6B report](FROBENIUS_3B_6B_HISTORY.md) |
| Every older protocol, cancellation and small test | [Project inventory](ALL_EXPERIMENTS.md) |
| Algorithm pseudocode and actual code paths | [Implementation guide](OPTIMIZER_PSEUDOCODE_GUIDE.md) |
| Redraw point-pilot figures on CPU | [Command and released JSON](MCSD_POINT_PILOT_20261031.md#reproduce-the-figures) |
| Environment, launch and resume | [Experiment 3 guide](mcsd_three_geometries/README.md) |
| Current scientific context | [Recent papers and proposed diagnostics](FROBENIUS_RELATED_WORK.md) |

**Protocol:** 28 layers, width 256, FFN 768, 4 query heads / 2 KV groups,
73,418,496 parameters; sequence length 2048, global batch 128, micro-batch 4,
one H20 per run. BF16 model, FP32 master weights; hidden-matrix weight decay
zero, auxiliary AdamW LR=0.001. Shape-based radii use r=1.

3B means 11445 steps; 6B means 22889. Both use 2% warmup and cosine decay to
10% of peak. Validation uses 40 batches every 200 steps and at the scheduled
endpoint. Its iterator advances, so align iteration and seed. Different
budget horizons have different LR schedules. Older width-384
initialization-energy-matched radii belong to a separate protocol.
