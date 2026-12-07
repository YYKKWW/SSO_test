# AIR Versus Cosine: Completed 3B Results

**Verified December 7, 2026, UTC+8.** Both AIR runs completed normally on
December 6; the full-schedule CPU verifier passed. AIR's default shape did
not improve this Dense LM experiment. This is one matched configuration
and one seed, not evidence that AIR cannot work after tuning.

[Full curves and verification receipt](air_elr_final_20261207/results.json) |
[Summary CSV](air_elr_final_20261207/summary.csv) |
[Original launch protocol](AIR_ELR_PLAN_20261205.md)

## Matched Results

Width 256, 28 layers, 3B tokens, seed 1234 and beta=0.95 Nesterov. A uses
ambient S; B uses P_W(S). Both use the common polar kernel, unit-F, radial
return, no postprojection and no actual-AUS control. Auxiliary AdamW stays
on its original cosine schedule. AIR's matrix peak is 0.0186469074 versus
cosine 0.010; both have configured terminal 0.001 and executed cumulative
matrix ELR 62.8325, including the 229-update warmup.

| Input | Schedule | Job | Final validation | Late mean | H20 elapsed |
|---|---|---:|---:|---:|---|
| Ambient A | Cosine | 4545791 | **3.458612** | **3.476125** | 18:50:09 |
| Ambient A | AIR | 4556117 | 3.461274 | 3.480477 | 18:50:21 |
| Projected B | Cosine | 4545792 | **3.461124** | **3.478272** | 18:59:58 |
| Projected B | AIR | 4556118 | 3.469665 | 3.488075 | 18:57:32 |

The late mean uses the same 14 evaluations, 9000:200:11400 plus 11445.
AIR minus cosine is **+0.002662 / +0.008541** at the endpoint and
**+0.004352 / +0.009804** in the late mean for A/B. AIR loses 13/14 and
14/14 late evaluations respectively; these are correlated, not independent seeds.

![AIR versus cosine validation](air_elr_final_20261207/air_vs_cosine.png)

[Vector figure](air_elr_final_20261207/air_vs_cosine.pdf) |
[Validation CSV](air_elr_final_20261207/validation.csv) |
[Exact differences](air_elr_final_20261207/comparison.json)

## Interpretation

AIR improves intermediate validation, then loses the lead. The last
evaluation where AIR is no worse than cosine is step 9000 for A and 8200
for B; all following sampled evaluations favor cosine. Early loss therefore
does not predict the full-budget ranking in this schedule test either.

The projected-minus-ambient final gap grows from **0.002512** under cosine
to **0.008391** under AIR. Thus changing this schedule does not remove the
observed disadvantage of preprojection. It does not identify whether the
cause is peak scale, early state, late noise, or their interaction.

Training supports the same ordering. The final 200 logged training updates
(11241--11440) average 3.435438 / 3.443523 for AIR A/B, versus
3.431872 / 3.434159 for cosine. Complete raw training windows are retained
in the AIR results JSON; final validation remains the primary outcome.

## Is Tuning Worthwhile?

**Follow-up running December 7:** the user-authorized alpha=K/2 pair is
running as **4566495 / 4566496**, after passed matched H20 gates. Shared
settings remain unchanged; no new endpoint is available.
[Frozen configuration and job record](AIR_HALF_3B_20261207.md).
The candidate statuses below describe the earlier readout before this submission.

Yes, but use a small **shape** study rather than declaring 0.018647 optimal.
For this exact horizon, changing alpha while preserving cumulative ELR,
terminal 0.001 and warmup gives the following calibrated peaks:

| alpha / K | Calibrated peak | Status |
|---:|---:|---|
| 1/8 | 0.0186469074 | Completed; worse than cosine |
| 1/4 | 0.0153844268 | Candidate; not submitted |
| **1/2** | **0.0132048439** | Suggested next shape; not submitted |
| 1 | 0.0118191271 | Optional later candidate; not submitted |

Prioritize one matched A/B pair at alpha=K/2 if returning to AIR. Do not
change alpha, terminal, seed and architecture simultaneously. Same-peak
AIR at 0.010 is a different practical-recipe test: its cumulative amount
is only 59.84% of the current cosine, so it cannot isolate shape alone.
No new AIR jobs were submitted during the original readout. The subsequently
authorized alpha=K/2 follow-up is recorded above; the separate MLA comparison
keeps cosine fixed.

## Verification

Jobs 4556117/4556118 completed with exit 0:0, zero NaNs/skips, all 11,445
updates and 3,000,238,080 processed tokens each. CPU job **4556119** passed
the full AIR sequence, 196 matrices, 2,243,220 AUS samples and 660 held-out
candidate records per arm. Initial model/buffer/optimizer/gradient/RNG
fingerprints agree with the cosine control. The last periodic training log
is 11440; final validation at 11445 exists and is used above.

Runtime snapshot is `a756148cc021e34409e798fbef23e4ca488c1f38`, an H20
snapshot rather than an asserted public GitHub commit. Neither finished
runtime was modified while collecting this readout.

```bash
python scripts/manifold/report_air_elr_final.py \
  docs/experiments/air_elr_final_20261207/results.json \
  docs/experiments/elr_crossover_final_20261205/results.json \
  docs/experiments/air_elr_final_20261207
```
