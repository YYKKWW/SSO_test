# Projection ELR Full 3B Mechanism Test

**Completed:** both full 3B arms and all five audit stages are now available.
See the [December 3 final readout](ELR_PROJECTION_FINAL_20261203.md);
startup and pending states below are preserved as dated protocol history.

Two single-H20 runs test whether projecting the momentum mixture before
the LMO improves the tangent direction after actual angular step size is
controlled. Both process 3,000,238,080 tokens from initialization. The
six-step gates check integration; they do not replace the full 3B runs.

| Arm | LMO input | After LMO | Full 3B job | CUDA gate |
|---|---|---|---:|---:|
| Ambient-input control | S | Tangent projection, unit-F | 4537211 | 4537209 |
| Projected-input MCSD-TP diagnostic | P(S) | Tangent projection, unit-F | 4537212 | 4537210 |

Both main jobs depend on both gates passing. This is a canonical matched-AUS
mechanism comparison, **not an untouched MuonH versus MCSD-TP benchmark**.
The native MuonH reference is completed job 4427413. Existing jobs 4536391
and 4536392 continue separately and are not changed by this submission.

**Checked December 2, 00:37 UTC+8:** both gates completed with exit 0:0
(2:15 and 2:16), and both full 3B jobs reached step 100 with zero NaN/skips.
Maximum AUS replay error remains `9.203e-8`. These are integration and startup
outcomes, not final validation results. [Dated status](projection_elr_20261202/status.json).

The existing native-MuonH recorder at step 2500 has median tangent-plane
angles 0.379 degrees for G, 7.021 for M, 5.229 for S and 7.238 for the polar
output. Median actual AUS / trial ELR is 0.990863. This motivates separating
momentum and post-polar effects; the angle or roughly 1% step discrepancy
alone does not establish a loss improvement from either projection.

## Shared Update

```text
M = lerp(M, G, 1-beta)                   # same ambient EMA in both arms
S = lerp(G, M, beta)                     # same Muon-style Nesterov
Q = S or P_W(S)                         # the only training-arm toggle
H = practical_msign(Q)                  # existing BF16 polar kernel
D = -UNIT_F(P_W(H))
a = reference_AUS[step, logical_matrix]
sin_theta = a*sqrt(1-a*a/4)
cos_theta = 1-a*a/2
Y = W + norm_F(W)*(sin_theta/cos_theta)*D
W_next = R*UNIT_F(Y)                     # identical return arithmetic
```

P_W uses the actual current FP32 normal, including its rounded norm. This
avoids confusing a nominal radius residual with a projection effect. M is
stored in the ambient space; projection changes the LMO input, not the EMA
buffer. Under Nesterov, P(S) is not simply the current Riemannian gradient.

Width 256, 28 layers, FFN 768, four query heads and two KV groups, sequence
2048, global batch 128, microbatch four, seed 1234; beta=0.95 Nesterov.
The original 11,445-update cosine horizon, 229 warmup updates, nominal peak
matrix LR 0.010, auxiliary AdamW schedule, shape radii and practical polar
kernel are unchanged. The constrained coefficient is solved from the common
AUS trace; nominal LR does not claim to equal the replay coefficient.
Hidden-matrix weight decay is zero. No SVD or extra training backward is added.

## Every Step Measurements

For all 196 logical matrices, record FP32 before/after norms, returned AUS,
trial ELR, nominal LR, and signed radial cosines/norms of G, raw updated M,
S, Q, H and D. The angle of a nonzero Z to the current sphere tangent is
asin(abs(inner(W,Z))/(norm(W)*norm(Z))). Zero-vector angles are undefined.

Files are `elr_vectors.npy`, `matrix_norms.npy`, `aus.npy` and their metadata,
plus sparse `momentum_angle_probe.jsonl`. Progress files publish a flushed
prefix every 100 updates; unwritten preallocated rows are not observations.
Two full runs need about 0.32 GiB for the main scalar arrays. No checkpoints
are written, and at most two additional H20 GPUs are requested.

## Same State Diagnostics

At 20 prespecified steps spanning warmup through 11,445, inspect Q/K/V/O
and MLP gate/up/down in layers 0, 14 and 27. Compare three counterfactuals:

| Rule | Input |
|---|---|
| Ambient | beta*M + (1-beta)*G |
| Project only M | beta*P(M) + (1-beta)*G |
| Project the whole source | P(beta*M + (1-beta)*G) |

`projection_same_state.jsonl` records tangent-direction agreement, current
gradient alignment, the unnormalized projected-source linear objective,
nominal-LR AUS with/without postprojection, the finite-step AUS prediction
error, and the difference of equal-AUS returns with/without postprojection.
`projection_normal_injection.jsonl` adds +/-0.1*norm(S)*UNIT_F(W) to S and
measures input and tangent-direction sensitivity. These candidates never
become training steps and never overwrite the stored M or gradient.

For one common state and polar output, radial return with or without explicit
postprojection follows the same tangent ray. Matching a valid local AUS
therefore yields the same point in exact arithmetic. The main role tested
for postprojection is ELR-to-AUS calibration, not an independent new direction
at exactly matched AUS. This statement is specific to the Frobenius sphere
and radial return, not general Stiefel or spectral constraints.

## Actual Held Out Loss

Before updates 1400, 3000, 6000, 9000 and 11400 on **both** trajectories,
evaluate the three candidate input rules above on 21 blocks, one block at
a time, at identical reference AUS. Each candidate has eight fixed held-out
microbatch losses. The 16 diagnostic sequences span appended positions of
the existing 6B payload, outside the 3B training source; they are not a
representative validation benchmark or independent seeds. Their SHA256 is
`f65464eb0a27088de9585564efb6f4eda7c3e307bf0dc15f397ecf4929663620`.

The observer restores model rows in a finally block, preserves CPU/CUDA RNG
and training flags, and checks repeat/restored forwards at 1e-6. It records
the actual BF16 forward-weight chord separately from the matched FP32 master
chord. Both trajectories receive the same audit steps and data. These
observations go to `heldout_direction_audit.jsonl`; they do not select an
online update, restart or learning rate.

## Decisions and Integrity

Primary outcomes are final validation and the prespecified 14-point late
mean over 9000:200:11400 plus 11445. Direction/held-out diagnostics are paired
within one state; matrix quantiles and checkpoints are not independent seed
replications. No claim of performance superiority follows from a smaller
momentum angle, a better linear objective or one favorable microbatch.

Local related tests: **307 passed**. Real CUDA/Megatron gates additionally
check layout identity, all returned-AUS targets, raw-M recording, sparse
diagnostics, eight-batch candidate restoration and unchanged LR horizon.
Runtime is isolated in `SSO_test-projection-elr-3b-20261201`; source version
7650976 is a server snapshot, not asserted to be a public GitHub commit.

The independent CPU verifier also passed on both gate artifacts: maximum
master-AUS error `9.203e-8`, zero norm-continuity error, 63 held-out candidates
per gate and eight microbatches per candidate. [Verification receipt](projection_elr_20261202/gates.json).
CPU job **4537236** runs the same artifact checks after both full 3B jobs
succeed, with no GPU allocation. It operates outside the frozen trainer,
so completion checks do not depend on the trainer's early-exit behavior.

The first gates 4537192/4537193 failed before the first optimizer update
because logical-matrix names had not been registered. Dependent full jobs
4537194/4537195 were automatically cancelled without training. Their
receipts are preserved; corrected attempt 2 is listed above. Only statuses
and completed validation receipts establish execution success.
