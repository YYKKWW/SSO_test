# Small-Step Warm MCSD-TP/P2GD: 3B Transfer

## Final Results Checked December 3

All three jobs **4519937_0--2 completed**, exit 0:0, on November 28--29.
They reached 5723 iterations with no logged skipped or NaN iterations.
**The small-step cluster policy does not retain the short-path advantage.**
Ambient wins this three-arm comparison; the reused half-D0 control remains
better than all three. This is one seed, not an independent-seed conclusion.

| New near policy | Final validation | Last-four mean | Near calls | Train + validation time |
|---|---:|---:|---:|---:|
| Cluster top<=6 | 3.451283 | 3.468467 | 33.658% | 17:57:11 |
| Top-1 | 3.440217 | 3.457953 | 26.853% | 17:54:31 |
| **Ambient** | **3.430187** | **3.448983** | 16.545% | 17:55:29 |

Last-four means use steps 5000, 5250, 5500, and 5723. Near rates divide by
1,441,944 positive-LR matrix-component updates, not by training iterations.
Scheduler times, including smoke and audits, are 17:59:44 / 17:57:05 / 17:57:31.
The inherited `pgd` log label means a near-region branch here, **not** a
full-SVD projected-gradient update.

### The Ranking Changes Late in Training

| Step | Cluster | Top-1 | Ambient | Cluster minus ambient |
|---|---:|---:|---:|---:|
| 500 | 4.185973 | 4.200569 | 4.175046 | +0.010927 |
| 2500 | 3.742394 | 3.759151 | 3.767081 | -0.024687 |
| 3000 | 3.675267 | 3.678977 | 3.695625 | -0.020358 |
| 4000 | 3.554884 | 3.547394 | 3.555329 | -0.000445 |
| 4250 | 3.535028 | 3.531085 | 3.532117 | +0.002911 |
| 5000 | 3.473984 | 3.464848 | 3.458530 | +0.015454 |
| 5723 | 3.451283 | 3.440217 | 3.430187 | +0.021096 |

Cluster is below ambient at every sampled validation from 1250 through 4000,
then above it at every evaluation from 4250 onward. Its final deficit is
0.021096 versus ambient and 0.011066 versus top-1. The last-four means agree
with the endpoint ranking, so the reversal is not confined to one evaluation.

Against reused references below, new ambient is 0.000542 worse than current
warm MCSD-TP and 0.006330 worse than half-D0. It is below historical
MuonSphere/SSO, but those are contextual baselines, not fresh source-matched
arms. The new cluster is worse than both historical baselines.

### What the Diagnostics Establish

- **Cost:** main training times are within 160 seconds of each other.
  Original-matrix SVD is absent from the online adapter; each positive-LR
  component update uses one block8/K10 solve and an 8x8 Ritz SVD. Compared
  with the reused warm MCSD-TP control, cluster costs only 16 extra seconds.
- **Branch occupancy:** at logged step 5720, cluster/top-1/ambient use the
  near branch for 215/252, 191/252, and 130/252 components (85.3%, 75.8%,
  and 51.6%). The policy therefore no longer behaves like a rare correction.
  This is a potential mechanism to test, not proof that more near calls
  caused the poorer validation loss.
- **Capacity:** cluster exceeds the top-6 cap 2,578 times, 0.531% of its near
  calls; 1,240 windows saturate block8. The size of a saturated cluster is
  unknown. A zero `window_gt8` counter does not certify complete coverage.
- **Precision:** the full 32-snapshot audit per arm, including startup,
  has maximum current-gap error 2.931e-3 and maximum returned radius errors
  1.505e-4 / 1.505e-4 / 8.145e-4. There are no observed false/missed near
  decisions in these selected samples. This is not trajectory-wide accuracy
  certification; quoting only the separate eight-snapshot audit understates
  the observed numerical errors.
- **Actual BF16 movement:** among 16/14/13 selected near snapshots, the median
  spectral movement relative to same-state half-D0 is 0.711/0.719/0.719.
  Ranges are 0.471--1.315, 0.507--0.816, and 0.476--0.832. Fixed raw ratio
  0.075 does not match the returned BF16 step, and no output ELR was measured.
- **Counter limitation:** adapter `near_repeats` differs from the host's
  component-state burst statistics. Do not interchange their denominators
  or report the adapter ratio as a verified consecutive-component rate.

### Decision

Do not promote this fixed-ratio cluster configuration or launch another
long-run gap grid. The cheap backend is operational, but this setting does
not establish a practical P2GD-type advantage. The earlier exact,
BF16-matched short paths remain positive evidence for a different protocol;
the present result neither reproduces nor isolates their geometry effect.

Next, use the saved late matrix snapshots for paired **complete-return**
audits: hold the state and momentum fixed, compare uncapped exact geometry
with top6/warm geometry, and match returned BF16 spectral movement against
ambient, top-1, and half-D0. Record correction rank, radial movement and
directional work. Matrix snapshots alone cannot measure actual LLM loss.
For that, reuse the existing step768 full-state checkpoint for a bounded
paired replay, or separately arrange a late full-state capture; the new
3B runs did not save full-model checkpoints. Only a repeatable advantage
over shrinkage and simple directions justifies another independent trajectory.

No jobs were submitted or cancelled on December 3. The account queue was
empty at 15:18 UTC+08; home storage had approximately 11 GB available.

[Machine-readable final report](../results/warm_p2gd_smallstep_3b_20261126/final_summary_20261203.json) |
[Logs, configurations and offline audits](../results/warm_p2gd_smallstep_3b_20261126/final_evidence_20261203.tar.gz) |
[Report generator](../../scripts/report_warm_p2gd_transfer.py)

To reproduce the report, extract the evidence archive and run:

```bash
python -B scripts/report_warm_p2gd_transfer.py /path/to/extracted/results /tmp/final_summary.json
```

## Question

Does the cluster-direction benefit seen in the
[BF16-matched short paths](p2gd_replication_recovery_20261125.md) survive a
cheap, fixed-step, full-budget implementation?

**Persistent warm block8/K10 is already tested**, including completed 3B
MCSD-TP and ambient-radial runs. The new part is the **small-step numerical
cluster direction, top<=6**, compared with top-1 and ambient at the same raw
momentum coefficient. This is not another claim that the spectral backend is
new, and not a rerun of the old `c8` cluster experiment.

**Historical launch, November 27 at 12:11 UTC+08:** submitted as **4519937_0--2** after
network recovery. Cluster and top-1 passed CUDA tests and separate four-step
smokes; their fresh main-training processes started. Ambient is queued behind
the two-concurrent-job cap.
The independent ELR jobs were not changed.

**Historical progress at14:07 UTC+08:** cluster/top1 reached600/5723; validation at500
is4.185973/4.200569. Ambient is still queued. No full-budget result yet.
[Weekly analysis](weekly_summary_20261121_20261127.md).

[November 27 analysis](results_update_20261127.md) |
[Submission receipt](../results/warm_p2gd_smallstep_3b_20261126/submission.json)

## Three New Arms

All use the same safe MCSD-TP direction `D0`. In the near region, first form

```text
Z = -0.075 * ||D0||_F * M / ||M||_F       # zero if M or D0 is zero
```

| Arm | Near direction | Return |
|---|---|---|
| Cluster, top<=6 | Numerical-cluster cone-type repair of Z | Approximate radial |
| Top-1 | Z - <u1 v1^T, Z> u1 v1^T | Same |
| Ambient | Z, without top correction | Same |

For the cluster arm, let `A=sym(U^T Z V)=Q diag(a) Q^T`, with ascending
eigenvalues. Clamp them to nonpositive values and set the largest to zero,
forming `B`. The direction is `Z + U(B-A)V^T`. Do **not** renormalize after
repair. This is exact cone projection only for a complete true top eigenspace;
a thresholded/truncated numerical cluster is an engineering approximation.

Every positive-LR component update performs one warm block8/K10 Ritz solve
on its trial. Both branches return `R*Y/sigma1_hat(Y)` and cache the scaled
Ritz values for the next point. Only the 8x8 Ritz matrix is SVD-factorized.
Bootstrap uses the same approximate solver. There is no full-matrix SVD,
norm-SVD, online accuracy gate, or per-step BF16 coefficient search.

### Why 0.075?

Use the **first 32 updates (769--800)** of the completed diagnostic panel,
not its final validation ranking, to estimate a plausible transfer scale.
That panel starts with `Z=-0.5*||D0||_F*M/||M||_F` and then multiplies the
trial coefficient by `alpha_ratio`. Hence its effective raw ratio is
`0.5*alpha_ratio`, not `alpha_ratio` alone.

| Prefix | Near calls | Mean effective ratio | Median |
|---|---:|---:|---:|
| Cluster | 461 | 0.075295 | 0.073341 |
| Top-1 | 238 | 0.070274 | 0.064163 |

Freeze **0.075 for all three new arms**. This is a hypothesis based on a
late-stage seed1234 prefix; the 3B experiment starts fresh with seed2345.
It is neither an optimal coefficient nor a guarantee of equal actual steps.
The existing old ambient `rho=0.5` and `c8` runs use different step rules.

**Returned BF16 spectral/output ELR is not matched online.** Sparse offline
checks report BF16 spectral movement relative to same-state half-D0, sphere
error, true versus estimated gap and capacity. No activation samples are
collected, so this audit does not measure output ELR. A gain in this panel
would support practical viability, not isolate a fully step-matched effect.

## Frozen Protocol

| Setting | Value |
|---|---|
| Width / layers / head dimension | 256 / 28 / 128 |
| Training budget | 5723 updates, 3,000,500,224 processed tokens |
| Data | Existing indexed 3B training source; no new download or repeated 1B source |
| Seed | 2345 |
| Sequence / global batch / microbatch | 4096 / 128 / 4 |
| Peak / minimum LR | 0.015 / 0.0015 |
| Schedule | 250 warmup updates, cosine over 5723 updates |
| Validation | 20 batches every 250 updates and at the end |
| Momentum | Reference Nesterov, 0.9 |
| Main weights / geometry | FP32 master; FP32 QR and Ritz; BF16 model/NS8 |
| Near gap and cluster window | 2e-4, from the returned approximate cache |
| Basis / iterations / direction cap | 8 / 10 / 6 |
| Matrix weight decay | Zero; auxiliary optimizer unchanged |
| Resources | One H20 per arm, at most two concurrent new jobs |
| Checkpoints | Disabled; small bounded matrix snapshots only |

Top>6 and saturated block8 windows are counted, not certified as complete.
The same eight-vector cache is propagated throughout training; offline
audits never replace it with exact vectors. New runs share data, seed and
configuration but diverge after their first different update.

## Reused Completed References

No duplicate jobs are submitted for these results. Lower validation loss is
better. All are width256, seed2345, 3B; old MuonSphere/SSO are contextual
references, not fresh source-matched arms.

| Reference | Final loss | Train + validation time | Job |
|---|---:|---:|---|
| Current warm MCSD-TP | 3.429645 | 17:56:55 | 4453017_0 |
| Current near-only half-D0 | **3.423857** | 17:57:09 | 4453017_1 |
| Current ambient-radial, rho=0.5 | 3.432013 | 17:54:03 | 4442918_2 |
| Historical cluster K10/c8, top<=4 | 3.432620 | 17:41:00 | See results ledger |
| Historical MuonSphere | 3.436023 | 16:35:03 | 4346705_0 |
| Historical SSO | 3.435041 | 18:28:11 | 4346705_1 |

The new project is based on the verified source-only snapshot of
`warm-radial-controls-3b-20261117`, manifest SHA256
`ec80d212d45bf1c7dfcad269e38a515c533874c8eb712fc0e57dd03a363cd186`.
All shared recorded training fields are checked against completed control
4453017_0 before submission. Source changes are opt-in and frozen separately.

## Checks and Decision

- Local: 40 regression tests passed (17 warm-backend/transfer and 23 direct
  return/control tests); offline BF16 audit
  smoke passed. Tests reject original-matrix SVD or any `svdvals` online,
  verify cache reuse, zero inputs, top-cap overflow and paired launch fields.
- H20: CUDA tests and an independent four-step smoke must pass before each
  fresh 3B run starts. Smoke is not part of the reported training trajectory.
- Report final loss, last-four evaluation mean, wall time, near occupancy,
  repetition and capacity; disclose approximate-radius/gap/BF16-step audits.
- Promote the cluster only if it improves over **both** new top-1 and ambient
  arms, remains competitive with completed half-D0, and retains useful speed.
  A numerical-cluster radial result is not standard P2GD convergence evidence.
- Do not expand width, gap grid or token budget before these results.

## Code

- [Direction and cached update](../../scripts/warm_p2gd_transfer.py)
- [Launch configuration](../../scripts/run_kernel_lmo_pilot.py)
- [Process-local optimizer adapter](../../scripts/pretrain_kernel_lmo_pilot.py)
- [Offline BF16 step audit](../../scripts/audit_warm_p2gd_transfer.py)
- [Regression tests](../../scripts/test_warm_p2gd_transfer.py)
- [Safe source preparation](../../scripts/prepare_warm_p2gd_transfer.py)
- [Three-arm Slurm array](../../slurm/warm_p2gd_transfer_3b_20261126.sbatch)

```bash
python -B -m unittest discover -s scripts -p 'test_warm*.py' -v
```

The H20 script reuses the existing SSO environment. Expected train/validation
time is roughly 18--20 hours per arm from the completed warm controls, not a
measured runtime for this new direction. With two concurrent slots, three
arms need roughly two waves plus scheduler delay.

The first archive was rejected before preparation because macOS added
AppleDouble metadata files. Repacking with `COPYFILE_DISABLE=1` and
`--no-xattrs --no-mac-metadata` fixed packaging without changing algorithm
source. Frozen manifest SHA256:
`7f724f06ece727e871fad3c47c4ebb8ee51b9b9d073ccb760a99588cdc419614`.

Preparation/submission command (already executed; the preparer
is idempotent after a successful submission; never bypass an existing intent
record after an ambiguous `sbatch` response):

```bash
module purge
module load python/3.12.1 cuda/12.4
source "$HOME/envs/sso_h20/bin/activate"
python -B "$HOME/prepare_warm_p2gd_transfer.py" \
  --base "$HOME/projects/warm-radial-controls-3b-20261117" \
  --target "$HOME/projects/warm-p2gd-smallstep-3b-20261126" \
  --overlay "$HOME/warm_p2gd_transfer_20261126.tar.gz" --submit
```
