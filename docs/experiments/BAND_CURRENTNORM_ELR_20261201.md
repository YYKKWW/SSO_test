# Current Norm Band Update and Momentum Tangency Test

**Completed:** see the [December 2 final readout](BAND_CURRENTNORM_RESULTS_20261202.md).
The startup snapshot below is preserved separately from the final results.

Submitted December 1, 2026. Two matched width-256, seed-1234 runs use the
existing 3B data and original 11,445-update schedule. Each uses one H20;
the batch never requests more than two GPUs. No checkpoints are saved.

| Arm | Six-update gate | Full 3B job | Trial scale |
|---|---:|---:|---|
| Native MuonH observation control | 4536389 | 4536391 | eta times fixed R; native arithmetic unchanged |
| B with current-norm step | 4536390 | 4536392 | eta times current norm(W) |

**Verified December 1, 20:36 UTC+8:** both six-update CUDA/Megatron gates
completed with exit `0:0`, and both full jobs are running. Each main run has
reached step 200 with zero skipped/NaN iterations; all six vectors' scalar
traces are finite through the published 200-step prefix. These are startup
checks, not full-budget performance results.
[Actual registration](band_currentnorm_20261201/register.json) |
[Checked status and gate receipts](band_currentnorm_20261201/status.json).

Each gate validated 196 logical matrices, 2,352 norm measurements, 1,176
actual AUS measurements and 18,816 ELR/vector scalars. Norm continuity error
was zero; the current-norm gate's largest trial-ELR/LR error was `5.05e-9`.
The two main jobs began only after **both** gates passed.

## Controlled Change

B keeps its original [0.9R,1.1R] closed annulus and active-cone source/ray
corrections. Only the absolute trial budget changes:

```text
M = beta*M_old + (1-beta)*G           # ambient EMA, no projection yet
S = beta*M + (1-beta)*G              # Muon-style Nesterov input
Q = original active-cone correction of S
H = practical_msign(Q)
V = original corrected descent, normalized in Frobenius norm
Y = W + eta*norm_F(W)*V              # new; formerly eta*R*V
W_next = original projection of Y to the fixed [0.9R,1.1R] annulus
```

R remains fixed. Neither bound follows the current norm. The scalar norm is
computed from each logical matrix's **pre-update FP32 master weights**, not
the entire fused QKV parameter. There is no exact AUS replay, extra SVD,
extra gradient evaluation, PGD branch or new persistent full-matrix state.

For a nonzero unit-F descent, the relative trial length becomes eta:
`||Y-W||_F/||W||_F = eta`. Returned AUS also depends on the direction's
radial component, so this is not identical to exact AUS matching.

Native MuonH uses the existing [R,R] control path and ordinary update order.
The observer performs no source/update modification. A new full reference is
needed because older complete references did not record the full M/polar
angle trajectory. Its validation prefix should be checked against historical
MuonH 4427413; original B 4487882 and exact-AUS B 4504355 are additional
historical controls, not new jobs in this batch.

## What Is Recorded

Every update and all 196 logical matrices record the signed radial cosine
and Frobenius norm of **G, M, S, Q, msign(Q), and the final unit descent V**.
M is captured **after the ambient EMA update but before any source/cone
projection and before changing W**. A dedicated boundary test ensures the
logger does not substitute the already-corrected Q for raw M.

For each nonzero vector Z, the acute angle to the plane is

```text
c_Z = inner_product(W,Z) / (norm_F(W)*norm_F(Z))
angle_degrees = asin(clip(abs(c_Z),0,1))*180/pi
```

Zero-vector angles are undefined; the norm is recorded as zero so analysis
can exclude them. Zero cosine alone must not label a zero vector as tangent.
Signed cosines preserve the distinction between inward and outward radial
motion. All 19 scalar channels, including norms, are FP32; angles can be
converted in FP64 during analysis without new optimization computations.

**Plane interpretation:** for MuonH this is the sphere's tangent space. For
B it is the iso-norm plane orthogonal to the current W; inside the annulus
it is not the feasible tangent space, which is the full ambient space.

| File | Contents |
|---|---|
| `aus.npy`, `aus_trace.json` | Every returned normalized FP32 chord and matrix layout |
| `matrix_norms.npy`, `matrix_norms.json` | Every norm before update and after return |
| `elr_vectors.npy`, `elr_vectors.json` | Six vectors' signed cosines/norms; trial ELR, AUS, nominal LR, relative returned displacement |
| `elr_trace_progress.json` | Last flushed scalar prefix, published every 100 steps and at completion |
| `momentum_angle_probe.jsonl` | Existing sparse raw G/M/S diagnostic for cross-checking |
| `band_diagnostics.jsonl` | Existing sparse angles, ELR and boundary diagnostics |

The recorder batches a single device-to-host scalar transfer per update.
The two full runs' arrays occupy about **0.32 GiB combined**, excluding small
JSON/log files. Preallocated unwritten tails are not observations: use the
minimum of published norm/ELR flush counters, or completed metadata.

## How to Test the ELR Interpretation

1. Plot M's acute angle versus step for both arms, with matrix median and
   P10--P90, then split Q/K, V/O and MLP. These bands describe matrix
   heterogeneity, not seed uncertainty. Also inspect signed cosine and norm.
2. Plot S, polar and final-descent angles. A nearly tangent M need not stay
   tangent after the nonlinear polar map; the actual update uses S and V,
   not raw M alone.
3. Compare measured trial ELR with eta, and returned AUS with both the
   tangential approximation and finite-step angular prediction. For
   q=W/||W||, unit descent V, c=<q,V>, and a=trial ELR:

```text
theta_exact = atan2(a*sqrt(max(0,1-c*c)), 1+a*c)
AUS_exact  = 2*sin(theta_exact/2)
AUS_small  = a*sqrt(max(0,1-c*c))
```

Positive radial annulus projection preserves this angle for a nonzero trial.
Thus deviations from AUS approximately equal to ELR can be attributed more
precisely to radial orientation or finite-step/numerical effects. Near-zero
steps use absolute errors, not unstable ratios.

These measurements test tangency and the angular-step approximation. They
do **not** prove loss-level scale invariance `L(cW)=L(W)`, optimizer
stationarity or all assumptions of an ELR theory. See
[Hyperball section 4.2](https://arxiv.org/html/2606.16899v2#S4.SS2).

## Locked Settings and Integrity

28 layers, width 256, FFN 768, 4 query heads / 2 KV groups, sequence 2048;
global batch 128, microbatch 4, seed 1234, beta=0.95 Nesterov. Nominal peak
matrix LR=0.010, 229 warmup updates and cosine decay to 10%; auxiliary
AdamW peak LR=0.001. Matrix decay is zero. BF16 model, FP32 master/state,
and the effective ten-step practical polar kernel are unchanged.

Shared model/data/numerics and protected source hashes were checked against
the complete MuonH reference before submission. Runtime snapshot:
`831e64b903f7ff56b1518320f3e478d21c4d1597` in isolated H20 tree
`SSO_test-band-currentnorm-20261201`; this is not asserted to be a public
GitHub commit. Old runtimes and experiments remain unchanged.

The local related suite passed **209 tests**, including unchanged native
control arithmetic, bitwise-inert logging, raw preprojection M, fixed bounds,
current-norm ELR, zero-vector handling, per-logical-block scaling and the
unchanged main LR horizon in the six-step gates. The full comparison uses
the endpoint and the existing nine-point late window 10,000:200:11,400 plus
11,445, not a selected checkpoint.
