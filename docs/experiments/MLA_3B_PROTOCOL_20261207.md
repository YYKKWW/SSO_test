# Dense MLA: Full 3B Projection Comparison

**Completed December 8:** both full runs and final verifier 4566407 passed.
Ambient/projected final validation is **3.466278 / 3.479561**, with fixed
late means **3.485244 / 3.497677**. The second-seed replication is now
[submitted with corrected matched-AUS diagnostics](SEED2026_PROJECTION_REPLICATION_20261208.md).
The startup snapshot below is archived history, not current queue status.

**Checked December 7, 2026, 19:20 UTC+8.** Both full runs reached update
70/11,445 without NaNs or skipped updates, after passing eight-update H20
gates and the paired CPU verifier. This is a running experiment, not a
completed performance result. Two H20s total, one per run.

## Question and Arms

Does the previously observed preprojection effect also occur in a small
dense model with multi-head latent attention (MLA), rather than only the
existing GQA model? The architecture uses Megatron's existing
`MLASelfAttention`, inspired by [DeepSeek's MLA](https://arxiv.org/abs/2412.19437).
It has no MoE and is not a full DeepSeek reproduction.

| Arm | LMO input | Full 3B job | Status at check |
|---|---|---:|---|
| A: MuonH-style | Ambient Nesterov source S | **4566405** | Running; update 70 |
| B: MCSD + unit-F | Tangent projection P_W(S) | **4566406** | Running; update 70 |

Both arms use the same polar kernel, unit-F normalization and radial
return. Neither applies post-LMO tangent projection or controls actual
AUS. A is a common-implementation MuonH-style control, not an untouched
native MuonH replication. The continuous AA/BB labels in the launcher do
not mean these runs switch methods.

## Fixed Protocol

| Setting | Value |
|---|---|
| Trainable parameters, measured in both runs | **75,027,712** |
| Layers / hidden width / FFN width | 28 / 256 / 768 |
| Attention heads | 4 |
| Query / KV latent ranks | 128 / 128 |
| QK non-positional / positional head dimensions | 64 / 32 |
| Value head dimension | 64 |
| Q/K latent normalization | RMSNorm enabled |
| RoPE base | 1,000,000 |
| Sequence / global batch / microbatch | 2048 / 128 / 4 |
| Processed tokens / updates | 3,000,238,080 / 11,445 |
| Seed / momentum | 1234 / beta=0.95, Muon-style Nesterov |
| Hidden matrix schedule | Cosine peak 0.010, terminal 0.001; 229 warmup updates |
| Auxiliary AdamW schedule | Unchanged cosine, peak 0.001 |
| Frobenius radius | R = sqrt(D_out), fixed r=1 for each logical matrix |
| Hidden matrix weight decay | 0 |
| Model weights / optimizer master | BF16 / FP32 |
| Checkpoints | Disabled; logs and scalar diagnostics retained |

AIR is deliberately excluded: its tested configuration did not improve
the GQA results. This experiment changes the architecture, not the schedule
at the same time. MLA absolute loss should not be compared with GQA as if
architecture and parameter count were matched.

## Recorded Diagnostics

Ten logical matrices per layer give **280 matrices**: Q-down, Q-up,
KV-down, positional K, K-up, V-up, O, and MLP gate/up/down. KV-up K/V rows
are head-interleaved; the implementation partitions those actual storage
rows rather than treating the weight as two contiguous halves.

Every update records norms and signed radial cosines for G, updated EMA M,
Nesterov source S, the selected LMO input, polar output and final descent
direction, plus nominal LR, trial ELR, actual AUS and returned displacement.
The angle to the tangent plane is asin(abs(radial cosine)); zero vectors
are excluded. AUS here is the FP32-master unit-normalized chord, not an
angle in radians or the actual BF16 forward-weight displacement.

This pair has no sparse held-out candidate-update audit. Evaluate final
validation loss and the prespecified late mean at
9000:200:11400 plus 11445. Compare module-wise angles and AUS trajectories
with GQA, but do not infer universal architectural behavior from one seed.

## Verification and Provenance

- H20 gates **4566402 / 4566403** completed eight updates normally.
- Paired CPU verifier **4566404** passed: initial model, buffers, optimizer,
  gradients and RNG match across A/B; 280 logical matrices are covered.
- Each gate validated 2,240 AUS samples and 35,840 vector/scalar values.
  Maximum trial-ELR/LR discrepancy was below 4.1e-9.
- Final CPU verifier **4566407** waits for both full runs; it has not passed
  yet and no final MLA outcome is available.
- Local mapping, launcher and existing optimizer/schedule tests: **81 passed**.
- Frozen H20 source snapshot:
  `d95e2b136afd9b88982e35b0813e4e9d2681248f`.
  This identifies the retained H20 runtime, not an asserted public GitHub commit.
- Runtime directory: `SSO_test-mla-3b-20261207-v4`.
  The new layout and adapter are in `scripts/manifold/mla_layout.py`;
  model registration is in `scripts/manifold/pretrain_elr_crossover.py`.
  These runtime code paths are not yet a standalone public MLA release.

The local-attention adapter only accepts MLA's extra dimension arguments
and checks compatibility; its attention forward remains Megatron's native
implementation. Early setup attempts failed before any optimizer updates
and their dependent long runs were canceled. They are not performance
experiments and are not the active jobs above.

## Decision After Completion

1. Confirm full trace coverage and final verification before comparing losses.
2. Compare B minus A at the endpoint and fixed late window; report both even
   if the sign changes during training.
3. Compare G/M/S/polar tangent angles by MLA module, not only global medians.
4. Replicate a stable effect with another seed before expanding the grid or
   adding Gated DeltaNet. No DeltaNet job is submitted in this batch.

[Completed AIR results and limited tuning proposal](AIR_ELR_RESULTS_20261207.md)
