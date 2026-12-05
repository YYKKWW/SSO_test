# AIR ELR Follow-Up

**Prepared locally, not submitted to H20.** No AIR validation loss is
available. The completed cosine crossover results remain unchanged.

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

## Recommended First Pair

Use width=256, 3B, seed=1234 and beta=0.95 Nesterov. Compare continuous
ambient input A against continuous projected input B under the **same AIR**
schedule, retaining the common practical polar kernel, unit-F, radial
return, no postprojection and matrix decay zero. Keep auxiliary AdamW on
its original cosine schedule to isolate the constrained matrix schedule.

| Arm | LMO input | Matrix schedule | Primary comparison |
|---|---|---|---|
| AIR AA | S throughout | Matched-cumulative AIR | Existing cosine AA, final 3.458612 |
| AIR BB | P_W(S) throughout | Matched-cumulative AIR | Existing cosine BB, final 3.461124 |

This two-run proposal changes the schedule without changing seed or adding
a switch. It also tests whether the projected-minus-ambient gap changes
under AIR. Adding a second seed at the same time would confound this
initial schedule comparison; replicate the selected frozen protocol later.

Keep final validation and the existing 14-point late window as primary
outcomes. Record every-matrix norms, actual AUS and the **executed AIR ELR**;
the outer cosine carrier or auxiliary LR is not the matrix LR in this variant.
Check every matrix/update against the resolved AIR schedule, so a silent
cosine fallback cannot be mistaken for a successful AIR experiment.

The local implementation also supports same-peak calibration and the full
four-arm AIR crossover. The choice of the initial H20 batch remains pending
user confirmation; no AIR jobs or second-seed jobs were launched in this readout.

[Completed cosine crossover](ELR_CROSSOVER_RESULTS_20261205.md) |
[Main overview](FROBENIUS_3B_6B_SUMMARY.md)
