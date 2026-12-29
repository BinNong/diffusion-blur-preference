# Response to review6 — completed experimental revision

**Status:** all three new measurement sets, their offline judges, the repeated-split analyses,
and the figures are complete. The direct-PSF result is negative and is reported as such. A local
current-version reproduction candidate and its integrity checks are supplied; a public
current-version GitHub Release and immutable Zenodo DOI remain unfinished and are not claimed.

We thank the reviewer for identifying that the previous manuscript showed an experimental plan
where quantitative evidence was required. We have not added another research direction. We have
completed the proposed measurements, preserved unsuccessful outcomes, corrected one post-
measurement judge implementation with a regression audit, and updated the abstract, main results,
Supplement, and conclusion from the saved outputs.

## 1. Real-image curves, transfer, and the exact estimand

The completed experiment contains 6600 finite rows on all 100 official BSDS test images and 6600
finite rows on 100 class-balanced CIFAR-10 test images. Eleven shapes have six operators each.
The primary split was frozen before measurement with `default_rng(20261224)`, independently for
each dataset.

For shape `s` and operator `i`:

- the exponent is estimated from seven reference curves on the 50 fitting images;
- the scalar anchor is the arithmetic mean over those 50 fitting images, not one selected image;
- the prediction target is the arithmetic mean over the other 50 test images, not an individual
  image's density contrast;
- the test images do not influence exponent estimation or calibration;
- the exact rFFT `u0 = 0.4` anchor is excluded, leaving four scored operators on each of 11 shapes.

For source-to-target transfer, only the exponent comes from the source fitting half. The target
contributes its own protocol-allowed fitting-image anchor, but its exponent is not re-estimated.
This is one-anchor cross-dataset exponent transfer, not zero-calibration transport and not two
independent within-dataset fits relabelled as transfer.

The completed relative RMSE values are percentages; brackets are 2000-replicate test-image
bootstrap 95% intervals with the exponent and fitting anchor fixed.

| Exponent source (50 fit) | Test-mean target (other 50) | rFFT | Full grid |
|---|---|---:|---:|
| BSDS | BSDS | 1.968 [1.797, 3.178] | 2.040 [1.862, 3.241] |
| CIFAR-10 | CIFAR-10 | 4.085 [3.302, 4.855] | 4.121 [3.343, 4.887] |
| CIFAR-10 | BSDS | 2.594 [2.367, 3.630] | 2.674 [2.448, 3.697] |
| BSDS | CIFAR-10 | 4.004 [3.237, 4.775] | 4.029 [3.258, 4.802] |

Every arm has 44 scored points and no nonpositive-mean bootstrap exclusion. Primary rFFT per-shape
errors range from 0.689% to 2.807% on BSDS and from 3.410% to 4.705% on CIFAR-10. The main paper
now includes measured/predicted curves for two frozen R4 shapes per dataset, while its error table
and the Supplement include all 11 shapes.

The main paper also reports every CIFAR-10 class and all three BSDS input-spectrum strata.
Primary class errors range from 1.370% (three airplane test images) to 6.494% (four frog test
images). BSDS low/medium/high spectral-stratum errors are 2.602%/1.891%/3.747%, with 15/17/18
test images. These small groups are descriptive, not a class ranking or semantic BSDS labels.

### Repeated stratified splits

Following the reviewer's sampling comment, we completed five additional CIFAR-10 splits with
exactly five fitting and five test images per class and five input-spectrum-stratified BSDS splits.
Seeds 20261225–20261229 are fixed in `repro/analyze_review6_splits.py`. Every split refits its
exponent and anchors without new density measurements.

- CIFAR-10 pooled rFFT errors span 1.362–2.687%.
- BSDS pooled rFFT errors span 1.624–3.024%.
- The original primary CIFAR-10 result, 4.085%, is above the additional-split range and remains
  the primary result; we did not replace it with a more favourable partition.
- Small subgroup results are less stable. Automobile and horse reach 11.401% and 13.433% across
  additional five-test-image class means; the low-spectrum BSDS stratum reaches 8.147%.

The Supplement reports every split, every per-shape primary result, and every subgroup range.
These are split-sensitivity checks on the same selected 100 images per dataset, not new independent
samples or Monte-Carlo confidence intervals over all images.

## 2. Direct spatial PSFs: full results and a negative conclusion

All 5760 direct-PSF measurements are complete. The Supplement defines every PSF on its `63 x 63`
grid, including normalisation, angles, anisotropy, motion quadrature, defocus subpixel integration,
circular boundary conditions, actual attained scales, and both spectral coordinates. Filtering
retains the complex FFT response and wraparound. All 48 kernels pass the independent CPU audit;
the maximum spatial-versus-FFT circular-convolution discrepancy is `6.88e-15`. The largest
attained-coordinate deviation is `0.01918` for discretised defocus.

Applying the original seven-reference exponent gives the following completed rFFT errors. The
brackets are 120-image bootstrap 95% intervals. Category-CV instead refits on all other categories
in the 23-shape collection.

| Shape | Frozen-exponent relative RMSE (%) | Category-CV relative RMSE (%) |
|---|---:|---:|
| R5MO | 75.059 [69.782, 81.009] | 43.129 |
| R5MA | 76.178 [70.435, 82.744] | 44.045 |
| R5GA | 82.111 [75.478, 90.020] | 43.815 |
| R5DO | 120.183 [110.505, 131.839] | 68.059 |
| R5DE | 86.484 [79.723, 94.002] | 48.845 |
| R5ML | 97.052 [91.404, 103.932] | 57.995 |
| R5MD | 71.379 [66.551, 77.168] | 38.039 |
| R5AO | 79.622 [73.525, 86.482] | 43.036 |

The pooled frozen-exponent error is **86.004%** over 30 rFFT points and **86.137%** over the
identical full-grid points. The 23-shape category-CV pooled error is **31.130%** over 90 rFFT
points and **30.989%** with the full-grid coordinate. All 12 category fits converge and every
corrected shape prediction is finite. The eight direct PSFs still have category-CV errors of
38.039–68.059%, compared with 13.270–18.699% for the original 15 shapes.

Thus we do **not** claim that the empirical exponent generalises to arbitrary nonnegative spatial
kernels. The revised conclusion is deliberately narrower: one-anchor arithmetic-mean curve
transport works for the tested real images and zero-phase spectral constructions, while the
completed direct-PSF experiment identifies a substantial failure of that transport. The main
paper displays all eight measured/predicted PSF curves and their kernel insets.

### The 23-shape and 14-shape collections are different

- The **14-shape descriptor analysis** uses eight raw physical references (including ideal
  low-pass), W1/W4/B1/M2, and dense W8/TK50. W2 is only a construction control.
- The **23-shape category-CV** uses seven smooth references, four validation shapes, four frozen
  R4 shapes, and eight direct PSFs. It excludes ideal low-pass as the declared hard-cut boundary
  and dense W8/TK50/W2 because of their estimator roles.

The Supplement lists all 23 shapes, their 12 categories, every fold's fitted exponent, and every
held-out error. This broader post-hoc stress analysis is not a newly independent model-selection
experiment or a random sample of all blur kernels.

### Disclosed post-measurement judge correction

The first completed judge exposed two implementation issues for non-exact rFFT anchors. An
interpolated log full-grid coordinate had not been exponentiated, causing non-finite R5DO/R5DE
full-grid predictions; additionally, the two bracketing measurements used for anchor interpolation
remained in the scored rows.

The corrected judge exponentiates that coordinate and excludes all calibration-source rows. Six
shapes have an exact measured anchor and four scored points. R5DO/R5DE have a scalar log-log
interpolated anchor using two bracketing means, both excluded, leaving three scored points. We
do not describe these as exact measured-anchor cases or score interpolation sources as predictions.

The initial rFFT pooled value of 81.441% over 34 rows becomes **86.004% over 30 correctly scored
rows**. The initial full-grid value covered only 24 rows because two shapes were non-finite and is
not retained as a complete comparison. The correction does not improve or rescue PSF accuracy.
Raw measurements and all exact-anchor predictions are unchanged, and the real-image analysis is
byte-identical. `results/review5_anchor_fix_audit.json`, the preserved pre-correction output, and
the preserved original judge source provide machine-checked before/after evidence.

## 3. Why rFFT remains the primary coordinate

The rFFT convention and evaluation protocol were frozen before the full-grid sensitivity analysis.
It is not retained because it happens to give lower error in a post-hoc comparison. The full-grid
coordinate has the correct conjugate multiplicity, but that does not make the empirical one-power
model mathematically superior or guarantee better prediction. We therefore refit and report both
coordinates on identical operators without reselecting favourable rows. Neither discrete average
is claimed to be resolution invariant.

## 4. Current-version reproducibility

We agree that a manifest referring to future work is not a public immutable archive. The previous
public v1.0.1/Zenodo record remains a review-2 archive and is not misrepresented as this revision.

The local current-version candidate is built with:

```bash
python3 repro/build_review5_manifest.py --archive
```

`results/review5_repro_manifest.json` records the current sources, raw measurements, input and
operator hashes, exact splits, PSF configurations, environment, model revisions, and complete
commands. `results/review5_archive_validation.json` records strict JSON parsing, per-file SHA-256,
and ZIP CRC validation. The package includes the new real-image and direct-PSF raw outputs,
repeated splits, figure data, corrected and pre-correction judges, and the anchor-fix audit.
Model weights and credentials are excluded. FFHQ and AFHQ inputs have explicit pinned rebuild
commands rather than unaccompanied redistribution or an undocumented missing temporary pool.

These checks establish a verified **local** candidate, not independent reproduction by a second
author. **A public current-version Release and immutable Zenodo DOI are still required and have
not been performed.** We do not mark that publication requirement as resolved.

## 5. Abstract, conclusion, and final reporting

The abstract and conclusion now report the actual BSDS/CIFAR-10 errors, cross-dataset exponent
transfer, and direct-PSF failure. Cross-dataset held-out validation is no longer described as
wholly future work. The remaining claims are correspondingly narrower: the primary CIFAR-10 split
is sensitive to partitioning, subgroup means can be unstable, target calibration is still needed,
and direct physical PSFs do not follow the zero-phase exponent with useful accuracy.

The main manuscript now contains the real-image result table and curves, all primary class and
spectral-stratum errors, the eight-PSF error table and curves, the category-CV result, and the
negative conclusion. The Supplement contains complete per-shape, per-split, per-subgroup, and
per-category outputs plus the correction audit. All numbers are taken from the saved JSON judges,
not inferred from the experiment plan.
