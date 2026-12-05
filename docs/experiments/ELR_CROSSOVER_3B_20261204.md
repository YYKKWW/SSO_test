# Common ELR Crossover Experiment

**Completed; verified December 5, 2026, UTC+8.** All four main runs and the
final CPU verifier passed, including exact step-5000 shared-prefix checks.
[Final curves, switch effects and second-seed recommendation](ELR_CROSSOVER_RESULTS_20261205.md)
are now available. This page preserves the launch protocol and dated receipts.

Four full 3B trajectories test whether
the late reversal comes from the current LMO input or from earlier training
history. Same-state input-by-ELR probes add independent local step-size
variation. No MLA/Gated-DeltaNet, extra LR grid or longer-token jobs are
included. Results from the earlier equal-AUS pair are not reused as controls.

[Motivation and measured correlation](PROJECTION_LR_RIVER_VALLEY_20261204.md) |
[Archived December 4 startup receipts](elr_crossover_20261204/status.json) |
[Overview](FROBENIUS_3B_6B_SUMMARY.md)

## Four Full Budget Arms

A is the common-kernel MuonH-style input S. B is MCSD + unit-F input P_W(S).
**Both omit post-LMO tangent projection.** The stored EMA remains ambient;
the projected quantity is the complete Nesterov mixture S, not only M.

| Arm | Updates 1--5000 | Updates 5001--11445 | Full 3B job |
|---|---|---|---:|
| AA | A | A | 4545791 |
| BB | B | B | 4545792 |
| BA | B | A | 4545793 |
| AB | A | B | 4545794 |

```text
M = lerp(M, G, 1-beta)
S = lerp(G, M, beta)
rule = prefix if update <= 5000 else suffix
Q = S if rule == A else S - W*inner(W,S)/inner(W,W)
H = practical_polar(Q)
D = -UNIT_F(H)                         # no post-LMO projection
Y = W + eta_t*norm_F(W)*D
W_next = R*UNIT_F(Y)
```

Trial ELR equals eta_t for a nonzero direction up to arithmetic error.
AUS is recorded, **never replayed, inverted or fed back**. The same
current-norm return arithmetic applies in every arm; A is a unified
MuonH-style implementation, not a claim of bitwise untouched native MuonH.

Common protocol: width 256, 28 layers, FFN 768, 4 query heads / 2 KV groups,
sequence 2048, global batch 128, microbatch 4, seed 1234. Fixed Frobenius
radius R=sqrt(D_out), beta=0.95 Nesterov, BF16 model and FP32 master/state,
existing practical polar kernel, global clipping at 1 and no matrix decay.
Auxiliary AdamW uses its unchanged 0.001 peak schedule. Matrix ELR peaks at
0.010 with 229 warmup updates and the original 11,445-step cosine horizon,
ending at 0.001. Every arm starts from initialization and processes
3,000,238,080 tokens from the same frozen 3B source/order. Four 3B arms are
not one 12B-token training trajectory.

## Prefix Identity Without Checkpoint Recovery

Each trajectory runs continuously: no optimizer replacement, momentum
reset, new warmup, LR restart or checkpoint load at the switch. AA/AB
recompute the same A prefix, and BB/BA recompute the same B prefix.
This costs four full-run equivalents rather than the earlier proposed
3.13-equivalent checkpoint-fork strategy, but avoids a new recovery path
and large model checkpoint payloads. It is an explicit budget tradeoff,
not a claim that old step-5000 checkpoints existed.

At initialization and immediately after update 5000, hash the model,
buffers, full optimizer state including FP32 masters and auxiliary states,
gradients, CPU/CUDA/tensor-parallel/Python/NumPy RNGs and training counters.
The CPU verifier requires matching initial state across all arms and exact
matching prefix fingerprints and scalar traces within AA/AB and BB/BA.
Fingerprint timing is inside the optimizer hook, before the outer training
loop increments its consumed-sample counter; that field is labeled as such.

## Local Direction By Step Size Audit

Before updates **3000, 5000, 7000, 9000 and 11400**, inspect both A/B
directions at the same W/G/M using **0.5, 1 and 2 times the current ELR**.
This never chooses a training step or changes the LR schedule.

- Joint candidates modify all 196 hidden logical matrices together.
- Single-block candidates inspect Q/K/V/O and MLP gate/up/down in layers
  0, 14 and 27: 21 logical blocks per state.
- Each of 22 scopes has 2 input rules x 3 ELRs: 132 candidate records per
  state, 660 records per full trajectory, each averaging 8 fixed held-out
  microbatch losses. Diagnostic sequences come from the existing 6B append,
  outside the 3B training source, and are shared across all arms.
- Record candidate-minus-baseline losses, effective BF16 chords, actual
  FP32 trial ELRs and training-gradient linear changes. Restore model rows,
  training flags and RNG; repeated/restored baseline tolerance is 1e-6.

The held-out data SHA256 is
`f65464eb0a27088de9585564efb6f4eda7c3e307bf0dc15f397ecf4929663620`.
Local single-block/microbatch observations are not independent seeds or a
replacement for full-budget validation. BF16 chord/noise effects must be
retained when interpreting small candidate loss differences.

Every optimizer update also records norms and actual AUS for all 196
matrices, plus raw G/M/S, LMO input, polar and descent radial cosines/norms,
nominal LR and trial ELR. No matrix SVD, online selection or row adaptation
is added to training.

## Prespecified Interpretation

Primary outcomes are final validation and the mean over
9000:200:11400 plus 11445. These fourteen evaluations are correlated.

| Comparison | What it tests |
|---|---|
| AA versus AB; BA versus BB | Suffix/input effect within each common prefix |
| AA versus BA; AB versus BB | Prefix/full-training-state effect under a common suffix |
| BA versus both continuous controls | Whether the proposed hybrid helps at this switch point |
| Same-state A/B at three ELRs | Local direction-by-step interaction without different trajectories |

If a prefix advantage persists, it concerns weights **and momentum/auxiliary
history**, not solely a better loss basin. A common cooldown or symmetric
momentum-state diagnostic is a later follow-up, not part of this batch.
The sphere tangent is not the river tangent. Neither current loss ordering
nor these interventions alone proves the river-valley assumptions.

## Gates And Resource Limits

Four real 8-update Megatron/CUDA gates use a switch after update 4, audits
before updates 2 and 6, and the unchanged full 3B LR horizon. Gate jobs are
4545786/4545787/4545788/4545789. At most two run concurrently. CPU job
4545790 checks complete traces, all observations and shared-prefix identity;
all four long jobs depend on its success. Final CPU job 4545795 repeats
the checks after training. Dependency failure cancels the long tasks.

Main concurrency is capped at **four single-H20 jobs**, leaving four of
the eight GPUs free on the idle node at submission. No exclusive node or
additional GPU observer is requested. Reference full runs took about
19 hours; budget approximately 19--22 hours after actual startup, including
the additional observational forwards. This is an estimate, not a completed
optimizer timing result. Each main job has a 32-hour limit.

Local related tests: **42 passed**. H20's unchanged environment has no
pytest, so a framework-free numerical preflight was used there; all four
policies passed with maximum relative-step error below 1.4e-8. Real CUDA
gates are still required and their state is recorded separately from tests.

**Completed real gates:** all four reached update 8 with Slurm exit 0:0.
Each has 264 paired candidate records with eight microbatch losses per
record. CPU verifier 4545790 completed in 19 seconds and passed full
initial-state, shared-prefix fingerprint and scalar-trace identity checks.
Maximum absolute trial-ELR/LR discrepancy in the CUDA gates is 6.534e-9.
The analogous update-5000 identity check subsequently passed for both
main-run prefix pairs in final CPU verification job 4545795.

The first attempt's gates 4545763/4545764 failed before any optimizer
update because layout checking ran before Megatron registered logical
matrices. Dependents were cancelled. The recovery moves checking to the
first optimizer update and adds a regression test; it does not change
numerical rules. Original source/logs/registers are preserved. Recovery
runtime snapshot is `6caac3d8ab5af088b73e0d1a91f576e01f12d153`, an H20
snapshot rather than an asserted public GitHub commit.

## Storage Cleanup

Removed only 15 completed October point-extrapolation pilot checkpoint
directories, totaling **14.014 GiB** of recovery payloads. The account had
no active jobs at deletion. Logs, configs, completion/resume-test receipts,
results and **all 1B/3B/6B datasets and tokenizer files** were retained.
Disk free space increased from about **11 GB to 25 GB** after NFS refreshed.
The full deletion manifest is retained in the account readouts directory.
New runs write scalar traces and diagnostic JSONL, but no model checkpoints.
After staging both attempts and preallocating the four active traces,
available storage is **23.45 GiB** at the recorded check.
