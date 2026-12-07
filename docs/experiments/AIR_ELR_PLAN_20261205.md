# AIR ELR Follow-Up

**Completed and verified December 7:** both full 3B jobs and final CPU
verification passed. AIR final losses are 3.461274 (A) and 3.469665 (B),
worse than their cosine controls. See the
[complete results and tuning decision](AIR_ELR_RESULTS_20261207.md).
The launch and early-progress snapshots below are preserved as dated history.

**Checked December 5, 2026, 20:50 UTC+8.** Both full 3B AIR jobs are running
on SPG-7-2 after their CUDA gates and CPU verification passed. Each reached
at least 300 updates with the executed AIR schedule verified. No full-budget AIR endpoint is available;
the completed cosine crossover results remain unchanged.

[Checked submission and verification receipt](air_elr_20261205/status.json) |
[Completed cosine curves and tables](ELR_CROSSOVER_RESULTS_20261205.md)

| Method | Full 3B job | State at this check | CUDA gate |
|---|---:|---|---:|
| MuonH-style ambient input (AA) | **4556117** | Running, AIR verified through 300 | 4556114, passed |
| MCSD + unit-F projected input (BB) | **4556118** | Running, AIR verified through 300 | 4556115, passed |

Concurrency is capped at **two single-H20 jobs**. At submission, SPG-7-2 had
eight free GPUs; six are left unrequested by this batch. Expected duration
is about **19--22 hours after main startup**, based on the completed cosine
runs, not a measured AIR completion time. Checkpoints are disabled; logs,
configs and every-matrix scalar diagnostics are retained.

## Schedule And Calibration

Yu et al. define AIR by affine-normalizing a shifted inverse-square-root
profile to prescribed endpoints, with alpha=K/8 by default. Their principal
comparison matches the discrete cumulative LR, terminal LR and warmup
duration, rather than fixing equal peaks. See
[Section 3.3, Section 4.1 and Appendix B.8](https://arxiv.org/pdf/2610.40362).
The inverse-square-root optimum is derived under an alignment model;
AIR is a finite-horizon construction, not a universal optimum for our Dense LM.

```text
q(k) = (1 + k/alpha)^(-1/2)
f(k) = (q(k) - q(K)) / (1 - q(K))
eta_AIR(k) = terminal + (peak - terminal) * f(k)
```

Our existing update is `trial = W + eta*norm_F(W)*D`, with `norm_F(D)=1`.
Therefore eta already equals the norm-relative trial step. Apply AIR directly
to eta; do not divide by R a second time. Returned AUS remains observed,
not controlled. Equality of trial ELR does not imply equality of actual AUS.

For our exact executed indices (positions 0..11444), including warmup:

| Schedule | Peak matrix ELR | Configured terminal | Cumulative matrix ELR |
|---|---:|---:|---:|
| Existing cosine | 0.0100000000 | 0.001 | 62.832500 |
| AIR, matched cumulative amount | **0.0186469074** | 0.001 | **62.832500** |
| AIR, same peak only | 0.0100000000 | 0.001 | 37.596500 |

Same-peak AIR uses only **59.84%** of the cosine cumulative amount. This is
a legitimate practical recipe test, but not a schedule-shape-only control.
The matched peak is calibrated, not claimed to be our empirically optimal LR.

The existing Megatron convention uses the schedule at the number of already
completed updates. Update 1 uses position 0; update 230 reaches the peak at
position 229. With T=11445, warmup=229, K=11216 and alpha=1402, the configured
terminal is at position T, just beyond the last executed update. The last
executed matched-AIR value is 0.00100034966, versus cosine 0.00100000018.
Both the full executed sum and this indexing are preserved explicitly.

## Submitted Matched Pair

Use width=256, 3B, seed=1234 and beta=0.95 Nesterov. Compare continuous
ambient input A against continuous projected input B under the **same AIR**
schedule, retaining the common practical polar kernel, unit-F, radial
return, no postprojection and matrix decay zero. Keep auxiliary AdamW on
its original cosine schedule to isolate the constrained matrix schedule.

| Arm | LMO input | Matrix schedule | Primary comparison |
|---|---|---|---|
| AIR AA | S throughout | Matched-cumulative AIR | Existing cosine AA, final 3.458612 |
| AIR BB | P_W(S) throughout | Matched-cumulative AIR | Existing cosine BB, final 3.461124 |

This two-run experiment changes the schedule without changing seed or adding
a switch. It also tests whether the projected-minus-ambient gap changes
under AIR. Adding a second seed at the same time would confound this
initial schedule comparison; replicate the selected frozen protocol later.

Keep final validation and the existing 14-point late window as primary
outcomes. Record every-matrix norms, actual AUS and the **executed AIR ELR**;
the outer cosine carrier or auxiliary LR is not the matrix LR in this variant.
Check every matrix/update against the resolved AIR schedule, so a silent
cosine fallback cannot be mistaken for a successful AIR experiment.

## Validation And Provenance

Both real eight-update CUDA gates passed, including every-matrix AIR trace
checks and 264 eight-microbatch held-out candidate records per gate.
Maximum absolute trial-ELR/LR discrepancy was **4.453e-9**. CPU verifier
**4556116** then passed initial model/optimizer/gradient/RNG identity checks
and automatically released both main jobs. The short CUDA gates occur
during warmup; they are not evidence of full-horizon or peak-LR stability.
The separate CPU numerical preflight covers 60 updates, including AIR decay.
Local related tests passed **35/35** before submission.

The live check was extended through **300 flushed updates** for every
matrix, including post-warmup decay. At update 300 the recorded matrix ELR
is **0.0180098508**, matching AIR, not the outer cosine carrier. Initial
model, buffers, full optimizer, gradients and RNG fingerprints in both
main runs also match the completed cosine AA control exactly. This verifies
a common numerical starting state, not only equal configuration fields.

All shared main-run model, data, momentum, auxiliary-training and radius
settings match the completed cosine AA control. **2,197 original Megatron
source files** were checked unchanged. Runtime source is frozen at
`a756148cc021e34409e798fbef23e4ca488c1f38`, an H20 snapshot, not an asserted
public GitHub commit. Its origin records the prior verified runtime
`6caac3d8ab5af088b73e0d1a91f576e01f12d153`. The old Git ancestry was incomplete,
so the independent runtime was created from its current source tree;
the failed clone was retained and the original experiment was not modified.

Final CPU verifier **4556119** is queued after both main jobs. It will
check the full AIR sequence in addition to the complete scalar traces.
Available storage was **22.92 GiB** at the earlier 20:19 accounting check. No dataset,
tokenizer or earlier result was deleted for this batch.

Only this AA/BB pair was submitted. Same-peak AIR, AIR crossover arms and
seed-2026 replication remain unsubmitted follow-ups.

[Completed cosine crossover](ELR_CROSSOVER_RESULTS_20261205.md) |
[Main overview](FROBENIUS_3B_6B_SUMMARY.md)
