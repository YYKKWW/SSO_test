# Projection Step Size And River Valley Hypotheses

**Checked December 4, 2026, UTC+8.** The corrected hypothesis is that
pre-LMO projection becomes less favorable as the step size becomes smaller.
The second half of the completed equal-AUS run is consistent with that
association, but does not identify a causal step-size effect. Training
age, momentum, data exposure and accumulated trajectory differences change
at the same time. No new GPU training was submitted for this analysis.

**Subsequent authorized test:** the [common-ELR crossover batch](ELR_CROSSOVER_3B_20261204.md)
is now running after passed CUDA/prefix gates. It uses independent continuous
prefix recomputation and no checkpoints, rather than the checkpoint-fork
strategy proposed below. This analysis remains a dated hypothesis record.

## Measured Step Sizes And Validation Gaps

Use only the latest canonical pair: ambient S, job 4537211, versus P(S),
job 4537212. Both share postprojection, unit-F, radial return, ambient EMA,
beta=0.95 Nesterov and per-matrix actual AUS targets. These are not untouched
MuonH versus MCSD. Define delta = validation_projected - validation_ambient;
negative favors preprojection.

The scalar trace hashes were checked before reducing the observations.
Each validation checkpoint n is aligned to the actual producing optimizer
update, trace row n-1. That update uses the scheduler state after n-1 prior
increments. Reported ELR is the median over 196 logical FP32 master matrices;
the full trace quantiles and both trajectories are retained in the JSON.

| Step | Logged nominal LR | Actual median trial ELR | Validation delta |
|---:|---:|---:|---:|
| 200 | 0.0086900 | 0.0086477 | +0.036435 |
| 400 | 0.0099949 | 0.0099026 | +0.072551 |
| 3000 | 0.0087121 | 0.0086387 | -0.007635 |
| 5000 | 0.0065466 | 0.0065148 | -0.004299 |
| 7400 | 0.0035934 | 0.0035875 | -0.000305 |
| 7600 | 0.0033682 | 0.0033638 | +0.000247 |
| 9000 | 0.0020155 | 0.0020144 | +0.002023 |
| 11445 | 0.0010000 | 0.0009998 | +0.002666 |

| Descriptive window | Evaluations | Pearson nominal LR vs delta | Spearman |
|---|---:|---:|---:|
| All observations | 58 | +0.074 | -0.483 |
| After warmup | 57 | +0.027 | -0.534 |
| From step 1000 | 54 | -0.816 | -0.804 |
| Steps 400--5000 | 24 | +0.438 | +0.593 |
| From step 5000 | 34 | -0.980 | -0.966 |
| Prespecified late window, 9000--11445 | 14 | -0.803 | -0.670 |

Using actual median ELR instead of nominal LR gives -0.980 from step 5000,
and +0.074 over all observations. Thus the association is not an artifact
of treating the nominal replay schedule as the actual coefficient.
There is no single global linear relationship: large startup gaps dominate
the all-point Pearson statistic, and the earlier window has a different
sign. Windows are descriptive, not independent tests; no p-values or
seed-level significance claims are made. The 229-update warmup has only
**one validation checkpoint**, at step 200, so it cannot support a warmup
correlation claim. After warmup, LR is monotone with time: a regression
controlling for step cannot manufacture independent LR variation.

![Measured schedule and loss-gap association](projection_lr_river_20261204/lr_loss_gap.png)

The schedule panel samples validation steps, not every warmup update.
The gap and scatter panels start at step 1000 to reveal smaller differences;
the two larger early gaps are retained in the table, CSV and all-point
statistics. Colors identify time, making its confounding role explicit.
[PDF](projection_lr_river_20261204/lr_loss_gap.pdf) |
[Aligned CSV](projection_lr_river_20261204/aligned.csv) |
[Statistics](projection_lr_river_20261204/analysis.json) |
[Hash-pinned trace reduction](projection_lr_river_20261204/trace_reduction.json).

## What The River Valley Explanation Does And Does Not Say

The river-valley view separates progress along a slowly changing, low-curvature
direction from loss caused by oscillations across sharper directions. A
trajectory with higher current loss can therefore reveal better progress
after a common cooldown. This is a useful hypothesis for the observed
reversal, not evidence that MuonH already reached a better basin.
[Wen et al., ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/6a1fe80a9e2dcda0b3e5fd0fd87eb097-Abstract-Conference.html).

The sphere tangent plane is orthogonal to the current W. A river tangent
is defined by the local loss geometry, for example a low-curvature Hessian
direction under the paper's assumptions. They are not the same subspace.
Neither a large angle between M and the sphere tangent nor a smaller
projected-source angle establishes progress along the river. The theory
does not directly prove the behavior of the present polar-LMO/Nesterov
optimizer. A recent [momentum follow-up](https://arxiv.org/abs/2609.30957)
also studies this landscape, including acceleration through admissible
larger steps; its assumptions do not establish our optimizer ordering.

## Priority One A Two By Two Crossover At Step 5000

Interpret the proposed switch as **5000**, not 500, in both places. Freeze
one switch point before running the test. For the proposed no-AUS-control
study, use the same original cosine ELR schedule in all arms; record AUS
without replay or feedback.

- A: ambient LMO input, MuonH-style no-pre/no-post update.
- B: projected LMO input, MCSD + unit-F, with postprojection also off.
- Both: same EMA lerp arithmetic, practical polar, normalization and return;
  Y=W-eta_t*norm_F(W)*UNIT_F(D), followed by R*UNIT_F(Y).
- Same width 256, seed 1234, beta=0.95 Nesterov, original data order,
  auxiliary AdamW, fixed R and 11,445-update horizon. Strict ELR is eta_t
  for nonzero directions up to arithmetic error. These are unified recipe
  implementations, not an assertion of bitwise untouched native MuonH.

| Prefix through update 5000 | Suffix from update 5001 | Role |
|---|---|---|
| A | A | Continuous ambient-input control |
| B | B | Continuous projected-input control |
| B | A | Proposed MCSD-to-MuonH-style switch |
| A | B | Essential reverse switch |

Within each prefix, fork the **same full checkpoint** into both suffixes.
Carry FP32 weights, BF16 model copy, ambient M, auxiliary optimizer state,
scheduler counters, data position and RNG. Do not reset momentum, repeat
warmup or restart the cosine horizon. Only toggle preprojection. Test
resume equivalence before using a checkpoint for the causal comparison.
If instead following the latest postprojected pair, keep postprojection
on in every arm and label A an ambient-input control, not native MuonH.
Do not change both the LMO input and the postprojection switch at once.

| Observed pattern after sufficient suffix training | Supported interpretation |
|---|---|
| A suffix beats B suffix within both prefixes | Current late input/update rule matters |
| A prefix beats B prefix under each common suffix | Earlier full training state retains an advantage |
| B-to-A beats both continuous controls | The proposed hybrid is useful in this seed |
| Rankings depend on the prefix and suffix jointly | State-by-update interaction, not one universal LR rule |

Retained-prefix advantage concerns weights **and momentum/auxiliary history**;
it does not isolate a better weight-space valley. A symmetric momentum-reset
or standardized-state audit can be added later, not silently inserted into
the primary test. Old runs saved no checkpoints, so their step-5000 states
cannot be resumed directly. Two replayed prefixes are needed. Reusing the
two prefixes costs 35,780 total updates for four endpoints, about 3.13
full-run equivalents rather than four independent full runs.

## Priority Two Separate The LR Effect From Trajectory History

At common saved states near updates 3000, 5000 and 9000, compare the two
LMO inputs at identical W/G/M and trial ELR multipliers 0.5, 1 and 2.
Keep postprojection and the return fixed. Use fixed held-out batches and
paired candidate forwards, first jointly across hidden matrices and then
by module if an effect is visible. Compare candidate-minus-unperturbed
loss, not absolute losses from two different training trajectories.

This is a local direction-by-step interaction test, not a full-training
ranking. Log effective BF16 chords, repeated/restored forward error and
the unperturbed loss; tiny differences near the quantization/noise floor
are not evidence. Only then consider short paired continuation branches
at altered matrix ELRs, keeping the auxiliary schedule unchanged.

A separate common 500--1000-update cooldown from both prefix states, using
one fixed suffix optimizer and identical small-ELR schedule/data, is a
practical river-valley probe. If higher-loss prefixes consistently emerge
better after cooldown, that supports hidden progress in the **full training
state**, not a proof that the loss possesses the paper's assumed geometry.
Do not start with another large width/LR/WSD grid.

## Cross Architecture Generality

Start with small **dense** architecture variants at about 50--100M total
parameters. A 3B budget then spans roughly 30--60 tokens per parameter;
report both total and non-embedding counts. Match tokenizer, sequence,
data, precision, clipping and beta. Compare methods within an architecture;
do not rank architectures from differently tuned absolute losses.

| Architecture | What to observe separately | Purpose |
|---|---|---|
| Existing Qwen3-like GQA control | Q/K/V/O and MLP gate/up/down | Reproduce the known pattern |
| Dense MLA variant | Q down/up, KV down, K/V up, positional-key path, O and MLP | Test low-rank latent attention without MoE routing |
| Dense Gated DeltaNet or a fixed hybrid pattern | Q/K/V, output/gating projections, decay/write gates and MLP | Test recurrent memory and multiplicative gating |

MLA uses compressed latent representations rather than the existing fused
GQA layout. A dense MLA experiment is an architectural ablation, not a
reproduction of the full DeepSeek-V3 MoE system.
[DeepSeek-V3 report](https://arxiv.org/abs/2412.19437).
Gated DeltaNet contains convolution/SiLU/L2-normalized query/key paths and
separate gates. The intervening nonlinearities mean L2 normalization alone
does not guarantee invariance to scaling an entire parameter matrix.
[Gated Delta Networks](https://arxiv.org/html/2412.06464v3#S3.SS4).

Record raw data gradient G, raw updated ambient M, Nesterov S and polar H
**before any corresponding projection**, with signed radial cosine and
acute tangent-plane angle. Include per-module median and P10/P90, row/column
shapes, current norms, nominal LR, actual ELR and AUS. A 1500--3000-update
observer pilot tests early patterns only; full-budget decline needs a later
3B observer and another seed. Also run a small unconstrained AdamW or Muon
observer with data gradients measured before decay to distinguish architecture
behavior from trajectories induced by the sphere constraint. Small radial
rescaling probes should test scale sensitivity directly, not infer exact
invariance solely from a small gradient angle.

Local Megatron contains `multi_latent_attention.py` and `ssm/gated_delta_net.py`,
but the project's optimizer layout only recognizes GQA QKV/O and MLP
matrices. MLA projections and GDN fused input blocks need explicit logical
registrations and coverage/shape/resume tests; otherwise some matrices
could silently remain on auxiliary AdamW. GDN also requires a compatible
flash-linear-attention kernel. These architectures are **not yet validated
end to end by this project**. Keep convolution, norm and special gate
parameters on a shared, explicitly documented auxiliary policy initially.

## Reproduce This Analysis

```bash
python scripts/manifold/analyze_projection_lr.py \
  docs/experiments/projection_lr_river_20261204/trace_reduction.json \
  docs/experiments/projection_lr_river_20261204
```

This analysis reads completed scalar traces and does not alter any training
source, scheduler or running job. Five focused analysis tests pass.
