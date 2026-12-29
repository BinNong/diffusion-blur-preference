# Response to review5 — completed experimental revision

**Status:** the requested real-image and physical-operator measurements and judges are complete.
Their positive and negative outcomes are now reported in the manuscript. The later review-6
response gives the complete tables and repeated-split analysis. A verified local reproduction
candidate is supplied; a public current-version Release and immutable Zenodo DOI remain separate,
unfinished publication steps.

We thank the reviewer for distinguishing density-sign evidence from quantitative curve prediction.
We completed the new experiments rather than relying on their protocol descriptions. We also
 narrowed the interpretation of the blind-deconvolution experiments and retained all relevant
negative results.

## Major Comment 1: quantitative curves on real natural images

The frozen protocol measured all 100 official BSDS test images and 100 class-balanced CIFAR-10
test images. Seven smooth references and four R4 constructions each have six operators, giving
6600 complete rows per dataset. The primary `default_rng(20261224)` split assigns 50 images to
fitting and 50 to testing before measurement.

The exponent and scalar anchors use only fitting-image arithmetic means. The target is the other
50 images' arithmetic mean, not one image. Cross-dataset transfer moves only the exponent; the
target still supplies its own fitting-image anchor. This is not zero-calibration transport.

The completed pooled relative RMSE values are:

- BSDS within-dataset: **1.968%** (test-image bootstrap 95% interval 1.797–3.178%);
- CIFAR-10 within-dataset: **4.085%** (3.302–4.855%);
- CIFAR-10 exponent to BSDS: **2.594%** (2.367–3.630%);
- BSDS exponent to CIFAR-10: **4.004%** (3.237–4.775%).

Full-grid errors for the same four arms are 2.040%, 4.121%, 2.674%, and 4.029%, respectively.
Each arm has 44 scored points over all 11 shapes. No nonpositive-mean bootstrap replicate is
excluded. Main-text figures now show measured and predicted curves, and the Supplement gives
all per-shape values.

Five additional class-stratified CIFAR-10 splits give 1.362–2.687%; five input-spectrum-
stratified BSDS splits give 1.624–3.024%. The primary CIFAR-10 value lies above that additional
range and remains primary. Small subgroup means can vary more widely. These are split-sensitivity
checks on the same selected images, not independent population samples. All CIFAR-10 classes,
BSDS spectral strata, and repeated splits are reported in the paper and Supplement.

## Major Comment 2: the final test is not a universal error rate

The 1.786% result remains scoped to the four specified frozen R4 constructions under one-point
calibration. The completed direct spatial-PSF experiment now provides a strong counterexample to
broader transport. It measures eight nonnegative PSFs, six scale-tuned operators per shape, and
5760 rows on the same 120 generated images.

The original seven-reference exponent gives **86.004% pooled rFFT relative RMSE**, with per-shape
errors of **71.379–120.183%**. Full-grid pooling gives **86.137%** on the same 30 points. The
23-shape leave-one-category-out analysis gives **31.130%** rFFT error over 90 points and **30.989%**
with the full grid; direct-PSF fold errors remain 38.039–68.059%. All category fits converge and
all corrected predictions are finite.

We therefore do not claim a universal physical-kernel law. The main paper includes every direct-
PSF error and measured/predicted curve. The Supplement defines all eight `63 x 63` kernels,
normalisation, phase-preserving circular convolution, directions, anisotropy, motion quadrature,
and actual attained coordinates. Its separate 23-shape membership table explains the distinction
from the 14-shape descriptor analysis.

A disclosed post-measurement judge audit corrected full-grid interpolation exponentiation and
removed interpolation-source rows from scoring. R5DO/R5DE use a scalar log-log interpolated anchor
from two bracketing means, both excluded, leaving three scored points; exact-anchor shapes have
four. Raw measurements and exact-anchor predictions are unchanged, while the real-image analysis
is byte-identical. The corrected PSF error is larger, not smaller, than the initial rFFT value.
`results/review5_anchor_fix_audit.json` preserves the complete before/after evidence.

## Major Comment 3: rFFT versus full-grid spectral coordinate

The completed paired analysis is in `results/review5_coordinate_analysis.json`. It uses identical
stored Lambda values and operators. The original exact-anchor results are unchanged by the later
non-exact-anchor judge correction.

- Dense rFFT parameters: `(-0.757860, -7.502125, 3.566189)`, log RMSE `0.018694`;
- Dense full-grid parameters: `(-0.748833, -7.454337, 3.537786)`, log RMSE `0.018899`;
- Seven-reference parameters: `(-0.637923, -5.510164, 2.772489)` versus
  `(-0.622736, -5.437075, 2.727486)`;
- Validation relative RMSE: 1.466% versus 1.538%;
- R4 final-test relative RMSE: 1.786% versus 1.940%.

The rFFT convention was frozen before this comparison and is retained for continuity, not selected
post hoc for accuracy. Full-grid conjugate weighting does not by itself establish a superior
empirical model. Neither coordinate is claimed to be resolution invariant.

## Major Comment 4: blind-deconvolution interpretation

Section VII remains titled **“Numerical observations on a blind-deconvolution surrogate.”** PnP
denoiser substitution is not treated as minimising the declared objective. Direct optimisation is
incomplete and unconstrained; zero-blur grid selections are not physically validated kernel
estimates or evidence of a general posterior operator bias.

The manuscript retains the unconstrained image range, incomplete convergence, selected-point
L-BFGS comparison, and absence of restoration-quality benchmarks. No new algorithm or certified
MAP solution is claimed.

## Major Comment 5: current-version reproducibility

The previous public v1.0.1 and Zenodo archive correspond to review 2 and are not represented as
this revision. The current local candidate is built using:

```bash
python3 repro/build_review5_manifest.py --archive
```

The manifest covers current sources, raw results, input/operator hashes, data splits, PSF
configurations, model revisions, environment, and exact commands. The validation sidecar records
strict JSON, per-file SHA-256, and ZIP CRC checks. It includes the new raw outputs, repeated
splits, figure data, and pre-/post-correction audit evidence. Model weights and credentials are
excluded; missing generated pools have explicit pinned rebuild commands.

These are verified local integrity checks, not independent reproduction by another author or a
public immutable release. **A current-version GitHub Release and Zenodo DOI remain required and
have not been performed.**

## Major Comment 6: descriptor definitions and multiplicity

All nine permutation tests were reproduced with 10000 permutations and the original seed. Holm
correction covers the complete nine-test family. Adjusted p-values are 0.0009 for transition
width, 0.0016 for width/dynamic range, 0.0016 for passband, 0.2220 for radial centroid, 0.2599
for anisotropy, and 0.0120 for stopband. Transition centre is not significant after correction
(raw 0.0339, Holm 0.1695).

The Supplement defines every descriptor and distinguishes exploratory associations from causal
mechanisms. It also lists the exact 14-shape descriptor collection separately from the 23-shape
category-CV collection.

## Minor comments

The formal Nguyen et al. reference is *SIAM Journal on Imaging Sciences* 19(4), 2670–2700 (2026),
DOI `10.1137/26M1856330`. The main text gives the complete relative-RMSE formula, protocol roles,
calibration estimand, and limitations. The abstract and conclusion now contain the actual
real-image results and direct-PSF failure rather than describing those experiments as future work.
