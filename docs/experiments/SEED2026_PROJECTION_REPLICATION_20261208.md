# Projection Replication: GQA and Dense MLA, Seed 2026

**December 11:** All four runs finished. See the [paired results](projection_review_20261211/README.md). Earlier status notes are historical.

**Checked December 8, 2026, 22:04 UTC+8:** both MLA full runs reached
update 30/11,445 without NaNs/skips after their H20 gates and paired CPU
verification passed. Both GQA full runs are submitted and dependency-queued.
No seed-2026 performance outcome is available yet.

## Design Review

The paired second-seed design is appropriate for checking whether the
observed preprojection effect repeats. It does not establish a universal
advantage of either optimizer, a scaling law, or causality from tangent
angles alone. Compare the projection effect **within each architecture
and seed**. Architecture and parameter count are not matched across GQA
and MLA. Two seeds support replication, not a reliable significance claim.

The completed seed-1234 results motivate this test:

| Architecture / schedule | Ambient S | Projected P_W(S) | Projected minus ambient |
|---|---:|---:|---:|
| GQA / cosine | 3.458612 | 3.461124 | +0.002512 |
| GQA / AIR alpha=K/8 | 3.461274 | 3.469665 | +0.008391 |
| GQA / AIR alpha=K/2 | 3.459688 | 3.465014 | +0.005326 |
| Dense MLA / cosine | 3.466278 | 3.479561 | +0.013283 |

Both latest pairs completed all 11,445 updates and final verification.
The alpha=K/2 AIR late means are 3.483630 / 3.487624; MLA late means are
3.485244 / 3.497677. Projected input loses all 14 late evaluations in both
pairs. AIR K/2 improves its endpoints over K/8, but the ambient late mean
is worse, so expanding the AIR grid is not the immediate priority.

## Four Full Runs

Every run starts from initialization: width 256, 28 layers, 3B tokens
(3,000,238,080 processed), seed **2026**, beta=0.95 Muon-style Nesterov,
cosine matrix peak 0.010, terminal 0.001 and 229 warmup updates.

| Architecture | Ambient S | Projected P_W(S) | Execution |
|---|---:|---:|---|
| Dense MLA | 4573700 | 4573701 | Running, both at least update 30 |
| GQA | 4573789 | 4573790 | Starts after both MLA main jobs terminate |

Training remains common-ELR: common practical polar kernel, unit-F,
fixed Frobenius radius sqrt(D_out), radial return, no post-LMO tangent
projection and **no training AUS control**. Auxiliary AdamW, tokenization,
data paths, evaluation and all model settings match the corresponding
seed-1234 controls. Checkpoints remain disabled. A is a unified MuonH-style
control, not an untouched native-MuonH implementation; this is not an
MCSD-TP comparison.

The account had four unallocated H20s at the resource check. The submitted
experiment uses **at most two concurrently**, leaving two unrequested.
The second architecture is an independent experiment and may proceed even
if the first wave terminates unsuccessfully. Each full run is expected to
take about 19--22 hours after startup; two sequential waves take about
38--44 hours plus queue time. These are estimates, not completion promises.

## Corrected Same-State Diagnostics

The previous same-state audit matched nominal ELR only and assumed seven
matrices per layer. This replication adds explicit GQA **7** / MLA **10**
matrix labels, with head-interleaved MLA K/V storage preserved.

Before updates **3000, 9000 and 11400**, freeze the same W, current gradient
G and stored EMA M, form the same prospective Nesterov source S, and compare:

```text
D_A = -unit_F(polar(S))
D_B = -unit_F(polar(P_W(S)))

Common-ELR diagnostic:
    trial = W + eta * norm_F(W) * D
    candidate = R * unit_F(trial)

Matched-AUS diagnostic:
    target = chord(unit_F(candidate_A), unit_F(W))
    keep candidate_A unchanged
    solve the non-tangent B ray for exactly the same master-weight chord
    use the same radial return
```

The non-tangent ray solver is reused from the existing general-ray replay;
the tangent-only tan(theta) shortcut would be incorrect here. Maximum
allowed absolute FP32-master chord mismatch is **2e-6**; an infeasible ray
is not silently labeled matched. The A target is fixed by the current
state and original ELR, not selected using held-out loss. This is a local
direction comparison at that step size, not a per-method best-LR test.

Evaluate both directions on the same eight fixed diagnostic microbatches
reused from the seed-1234 experiment. Cover the joint update over all matrices,
and individual matrices in layers **0, 14 and 27**. Only multiplier 1 is
used: the two step modes already answer the new matching question, without
repeating the old 0.5/1/2 nominal-ELR grid.

Record target and actual FP32 master chords, the effective BF16 model
chords, trial ELRs, current-gradient linear change, candidate losses and
restoration errors. **BF16 displacement is recorded, not claimed equal.**
Diagnostic batches are not a representative benchmark or independent seeds.
This is a diagnostic local update, not a step that the optimizer may accept.

## Inertness and Gates

- Before and after every audit, hash model weights, buffers, full chained
  optimizer state, gradients and CPU/CUDA/tracker/NumPy/Python RNG states.
- Restore all temporary parameters, train/eval flags and RNG state. Abort
  on a changed training-state fingerprint or failed baseline restoration.
- Eight-update real H20 gates exercise both diagnostic modes at updates
  2 and 6 before releasing the corresponding full runs.
- MLA gates: **4573697 / 4573698**; paired gate verifier: **4573699**;
  final verifier: **4573702**.
- Both MLA H20 gates passed: 248 candidates per gate, maximum absolute
  matched-master-AUS error 3.773e-9 and two unchanged complete training-state
  fingerprints per gate. This verifies implementation, not performance.
- GQA gates: **4573786 / 4573787**, each depends on
  `afterany:4573700:4573701`; paired gate verifier **4573788** and full
  runs **4573789 / 4573790** follow successful GQA gates. Final verifier:
  **4573791**. GQA gates are submitted, not yet passed.
- Expected full diagnostic records per run: **264 GQA / 372 MLA**, each
  with eight microbatch losses. Every-matrix G/M/S/polar angles, norms and
  actual AUS remain recorded over all 11,445 training updates.

Primary outcomes are final validation and the original fixed 14-point
late mean (9000:200:11400 plus 11445). Report within-seed paired effects
and their consistency across seeds; do not treat validation times or
matrix samples as independent repetitions. No per-layer policy, schedule
or optimizer branch is selected using these probes.

## Source Checks

Local related tests: **278 passed**. Deployment compared all eight old/new
gate and main configurations across both architectures: shared training
settings are identical except for the intentional seed change; diagnostic
metadata changes are separate. The production update, direction, projection
and radial-return ASTs are unchanged; 3,065 other tracked Megatron files
are byte-identical to the verified MLA runtime.

Frozen H20 runtime: `SSO_test-projection-replication-20261208`, commit
`56a3ae560b4c794e131561f6fb4874c391d11a78`. This is a retained H20 snapshot,
not an asserted public GitHub commit. Runtime changes are limited to the
crossover audit/validation, observation entry point, submission options
and tests. This document is not a standalone public training-code release.

[MLA job register](projection_replication_20261208/projection_replication_20261208_mla_seed2026_matched_aus_register.json) |
[GQA job register](projection_replication_20261208/projection_replication_20261208_gqa_seed2026_matched_aus_register.json) |
[Shared protocol checks](projection_replication_20261208/replication_protocol_check_20261208.json) |
[Passed MLA paired gate verification](projection_replication_20261208/projection_replication_20261208_mla_seed2026_matched_aus_gates_verification.json)
