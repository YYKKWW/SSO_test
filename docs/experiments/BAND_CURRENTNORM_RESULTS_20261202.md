# Completed Current Norm Annulus Test

**Verified December 2, 2026, 15:47 UTC+8.** Both matched width-256, seed-1234
runs completed all 11,445 updates / 3,000,238,080 tokens, with Slurm exit
0:0, successful training receipts, zero NaNs and zero skipped updates.

Current-norm B improves over the old fixed-R B. It finishes slightly below
MuonH and has a lower prespecified late mean, but the endpoint difference
is only 0.000097 in one seed. This is a small paired gain, not an established
general performance advantage of the annulus.

[Results JSON](band_currentnorm_final_20261202/results.json) |
[Frozen protocol](BAND_CURRENTNORM_ELR_20261201.md) |
[Overview](FROBENIUS_3B_6B_SUMMARY.md)

## Matched Results

The newly completed pair shares width 256, beta=0.95 Nesterov, nominal
peak LR 0.010, seed 1234, the original 3B data/order and auxiliary AdamW
schedule. Hidden-matrix decay is zero. B keeps fixed bounds [0.9R,1.1R]
and the old active-cone rule; only its trial budget changes from eta*R to
eta*norm_F(W). It does not use exact AUS replay or add an SVD.

| Recipe | Job | Final validation | Late mean | H20 elapsed |
|---|---:|---:|---:|---|
| Current-norm B | 4536392 | 3.458393 | **3.464505** | 18:55:00 |
| Native MuonH observer | 4536391 | 3.458490 | 3.464835 | 18:44:14 |
| Historical B, fixed-R budget | 4487882 | 3.459655 | 3.465577 | 18:40:47 |
| Historical B, exact MuonH AUS replay | 4504355 | **3.458382** | 3.464850 | 18:56:55 |

The late window was fixed before outcomes: 10,000:200:11,400 plus 11,445
(nine evaluations). Current-norm B minus this run's MuonH:

- Final loss: **-0.000097**.
- Late mean: **-0.000331**; B is lower at **8 of 9** evaluations.
- Late RMS difference: **0.000485**; largest absolute difference: 0.001021.
- Compared with historical fixed-R B, endpoint improves by **0.001262**
  and late mean by **0.001072**.

Historical controls are completed same-protocol references, not newly
randomized replicas. The native observer reproduces all 58 printed
validation values of original MuonH 4427413 exactly. Late evaluations are
correlated and are not nine independent seeds. The completed historical
NorMuon-Sphere reference remains lower: final 3.455796, late mean 3.461993.

## What Changed Numerically

For nonzero unit-F descent V, the new trial is

```text
Y = W + eta*norm_F(W)*V
W_next = original return to fixed [0.9R,1.1R]
```

The relative trial step is therefore eta. With the old fixed-R budget,
growth of norm(W) toward 1.1R reduces that relative budget toward eta/1.1.
The new formula removes this norm-induced attenuation; it does not make
the entire trajectory or angular step exactly equal to MuonH's.

At the final update, B's median trial ELR / nominal LR is **1.000000** and
median actual AUS / nominal LR is **0.9999995** (MuonH: 0.9998285). The
largest absolute `|trial ELR - nominal LR|` over all nonzero directions in
the full run is **8.382e-9**. These measurements support step calibration,
not by themselves a benefit from changing the feasible geometry.

Final norm/R ranges from **1.059999 to 1.100000**, with median **1.100000**.
**163/196 matrices (83.2%)** are within 2e-6 of the upper bound. The annulus
is therefore not broadly occupied at the endpoint: most blocks sit on its
upper boundary. This does not isolate a benefit of norm freedom versus
step scaling, altered directions or the larger effective radius.

## Integrity and Timing

Each run verifies 2,243,220 returned AUS values, 4,486,440 norm measurements
and 35,891,520 ELR/vector scalars. Completed metadata, layout and array hashes,
finite values and bounds pass checks; maximum between-update norm
discontinuity is zero. Full scalar traces remain on H20; only the compact
final readout is published. Runtime snapshot:
`831e64b903f7ff56b1518320f3e478d21c4d1597` (server snapshot, not asserted to
be a public GitHub commit).

B takes 10:46 longer than the newly observed MuonH, about 0.96% in total
shared-node wall time. This is not an isolated optimizer microbenchmark;
it includes startup, evaluation and observation overhead.

## Decision

Keep current-norm scaling as the better tested annulus recipe. A single
prespecified second-seed replication is a reasonable next check if pursuing
this branch; do not launch another interval/LR grid on the basis of a
0.000097 endpoint difference. The outcome still does not beat the historical
NorMuon-Sphere reference and is not evidence of a theorem-certified MCSD
advantage. The separate same-sphere pre-LMO projection tests remain the
primary direction study.
