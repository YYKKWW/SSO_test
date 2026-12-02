# MuonH Momentum Angles by Module and Layer

Completed native MuonH observer **4536391**, width 256, seed 1234, full 3B
and 11,445 updates. This readout covers all 28 layers and seven logical
matrix types: 2,243,220 matrix updates, with G, raw ambient EMA M, Nesterov
input S and the practical BF16 polar output H recorded before changing W.
Measurements use the current FP32 master weights, not rounded BF16 forward
weights. Source/layout checksums and the successful completion receipt are
checked before exporting. No training jobs or GPU allocation are added.

[Full tables and provenance](muonh_module_angles_20261202/summary.json) |
[Module table CSV](muonh_module_angles_20261202/module_snapshot.csv) |
[All 196 layer-module summaries](muonh_module_angles_20261202/layer_module_summary.csv)

## Module Comparison at Step 3000

The first four numerical columns are medians across the 28 layers at the
same step, in degrees. The last column reports the largest M angle across
layers at that step. Layer numbers are **one-based** throughout this readout.
These descriptive differences are not statistical significance estimates.

| Logical matrix | G | M | S | H = msign(S) | Largest M and layer |
|---|---:|---:|---:|---:|---|
| Q | 0.00051 | 5.501 | 4.354 | 4.690 | 5.903, layer 22 |
| K | 0.00062 | 6.356 | 4.922 | 5.705 | 6.823, layer 24 |
| V | 0.252 | 6.415 | 3.480 | 8.125 | 9.978, layer 23 |
| O | 0.387 | 6.161 | 4.589 | 6.661 | 10.223, layer 17 |
| MLP gate | 0.367 | 7.360 | 6.168 | 7.320 | 7.862, layer 24 |
| MLP up | 0.241 | 7.038 | 5.632 | 7.381 | 7.985, layer 24 |
| MLP down | 0.222 | 7.813 | 6.167 | 7.122 | 8.339, layer 24 |

Q/K current gradients are especially close to tangent, yet their historical
EMA is not. MLP down has the largest cross-layer median M angle at this
step. V/O show larger individual-layer M deviations; V also has the largest
cross-layer median polar angle. Input and output normal components should
therefore be measured separately, not inferred from the current gradient.

## A Persistently Prominent Layer

Select a layer using the **full-run mean M angle, averaged equally over its
seven logical matrices**. No single-step maximum, validation loss or curve
shape is used for selection. The top layers are:

| Layer | Full-run, cross-module mean M angle |
|---:|---:|
| 23 | 4.891 degrees |
| 26 | 4.798 degrees |
| 25 | 4.780 degrees |
| 27 | 4.744 degrees |
| 19 | 4.682 degrees |

The corresponding mean for layer 1 is 2.934 degrees. Large deviations are
more common among the middle/later layers in this run, but they are not
monotonic in depth. Layer 23 is selected by the stated rule. Within it,
V has the largest full-run mean M angle, **6.054 degrees**.
Its full-run M maximum is **13.502 degrees at step 1486**; its polar-output
maximum is **14.753 degrees at step 1206**. These maxima occur at different
updates and are not the layer-selection criterion.

![Full trajectory of the selected layer](muonh_module_angles_20261202/representative_layer_angles.png)

Left: M angles for all seven logical matrices in layer 23. Right: G, M, S
and H for its V matrix. Both panels use the same degree scale; the dashed
line marks step 3000. Curves, ranking and tables use every recorded update,
without smoothing. These are single-matrix trajectories, not uncertainty bands.

[Vector PDF](muonh_module_angles_20261202/representative_layer_angles.pdf) |
[Full selected-layer curves CSV](muonh_module_angles_20261202/selected_layer_curves.csv.gz)

The [compact NPZ](muonh_module_angles_20261202/selected_layer.npz) and summary
are sufficient to regenerate both figures without downloading the full archive.

![All layers and modules](muonh_module_angles_20261202/layer_module_mean_M_heatmap.png)

The heatmap shows full-run mean M angles, with the selected layer outlined.
It makes the whole layer/module distribution visible alongside the selected
curve. [Heatmap PDF](muonh_module_angles_20261202/layer_module_mean_M_heatmap.pdf).

## Interpretation and Reproduction

Angles are acute angles to the current tangent plane:
`asin(abs(<W,Z>)/(norm_F(W)*norm_F(Z)))`. Zero means tangent, not aligned with
W. Signed inward/outward information is not shown by this acute angle.
The complete export contains no zero-norm observations; a zero vector would
otherwise have an undefined angle rather than being classified as tangent.

This establishes measurable module/layer heterogeneity in normal momentum
and polar outputs. It does not prove that removing those components improves
validation loss or that every block's loss is exactly scale invariant. For
the controlled training and held-out evidence, see the
[ELR projection readout](ELR_PROJECTION_PROGRESS_20261202.md).

The report script depends only on NumPy and Matplotlib (rendered with
Matplotlib 3.11.1); export needs only NumPy. Export the original completed
observer, compute the compact summary, then redraw locally:

```bash
python scripts/manifold/report_module_angles.py export RUN_DIRECTORY EXPORTED_ANGLES
python scripts/manifold/report_module_angles.py compact EXPORTED_ANGLES COMPACT_EXPORT --reference-step 3000
python scripts/manifold/report_module_angles.py report COMPACT_EXPORT OUTPUT --reference-step 3000
```

Or redraw directly from the checked-in compact scalar data:

```bash
python scripts/manifold/report_module_angles.py report \
  docs/experiments/muonh_module_angles_20261202 /tmp/muonh-angles --reference-step 3000
```

The full NPZ remains outside Git. Published summary/provenance, CSV data and
figures identify its checksum. The compact export retains the complete
selected-layer curves and full-table statistics, avoiding a full-array download.
Three focused tests check acute-angle semantics, zero-vector handling,
selection by persistent mean rather than a peak and compact-export equivalence.
