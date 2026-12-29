# Response to review4

We thank the reviewer for identifying the remaining issues of experimental independence,
mathematical scope, and reproducibility. We have retained the scientific-discovery scope rather
than adding an unvalidated restoration algorithm. All newly described measurements and frozen
judges are complete; the remaining publication step is an immutable public archive.

## Major Comment 1: independence of held-out shapes

We agree that W1/W4/B1/M2 served both to compare candidate forms and to report prediction error.
They are now called **validation shapes** throughout. Table V reports validation error, not an
independent final-test error.

Before any new final-test measurement, we froze the one-power model, direct integrated estimator,
seven smooth physical training references, calibration at u0 = 0.4, fit domain [0.13, 0.86], and
error metrics. We then defined four previously unmeasured test constructions: cosine-power (R4C),
exponential-rational (R4E), Gompertz (R4G), and compact smoothstep (R4S). Each contributes one
measured arithmetic-mean calibration value; all other in-domain points are predicted. The frozen
protocol is in `repro/sweep_law_test.py` and the independent offline judge is
`repro/analyze_review4_final.py`. Per-shape errors and image-bootstrap intervals are reported,
not only pooled RMSE. This is one-point calibrated prediction, never zero-shot prediction.

**Completed result:** all 24 operators and the frozen judge are complete. R4C/R4E/R4G/R4S have
relative RMSE 1.559%, 2.107%, 1.773%, and 1.656%; pooled MAE is 87.22 nats, RMSE 150.94 nats,
and relative RMSE 1.786%. Whole-image bootstrap 95% intervals for the four relative RMSE values
are [1.213,2.409]%, [0.931,3.548]%, [1.418,2.669]%, and [1.302,2.464]%. Raw values and intervals
are in `results/review4_final_analysis.json`.

## Major Comment 2: single-image contrast versus population-mean curve

The fitted object is the arithmetic image mean, not a separate law for every image. Equation (2)
now defines Lambda-bar = N^(-1) sum_i Lambda_i and writes both b(u) and the integrated approximation
in terms of Lambda-bar. Equation (10), the Abstract, fitting objective, figures, and Conclusion use
the same distinction. The primary conditions are stated explicitly: EDM/FFHQ-64, generated 64x64
images, t = 0.002, positive mean curves, and 0.13 <= u <= 0.86. We do not claim that each image
has the same exponent or even the same sign at every operator.

## Major Comment 3: complete operator definition

We added the implemented complex response explicitly:

  h_hat_beta(f) = sqrt(g2(f; beta)),

so the phase is identically zero rather than inherited from a physical kernel. The rFFT half-grid
is completed by Hermitian symmetry, giving a real spatial operator. DC is one, 0 <= g2 <= 1 for
beta in [0,1], and FFT multiplication implements circular convolution with wraparound. The inverse
FFT generally has negative sidelobes and full-grid support. We therefore call these **spectral
attenuation operators**, not nonnegative finite-support physical blur kernels. A supplementary
figure displays the exact centred spatial operators and an audit records negative-mass fractions
and mass outside the displayed crop.

## Major Comment 4: cross-model scaling

The earlier NCSN++ experiment established density-sign robustness only. The text now says so
explicitly and does not use it as evidence for scaling-parameter transport.

We additionally froze a full NCSN++ scaling experiment at sigma = 0.01 and 0.20: seven physical
training shapes, four validation shapes, four final-test shapes, six operators per shape, and the
same 100 real training-distribution FFHQ-256 images. The one-power form and train/validation/test
split are fixed before measurement. Parameters are refitted separately at each noise level; the
judge reports exponent monotonicity, parameter drift, and per-shape validation/final errors.

**Completed result:** all 18000 rows are complete and pass the frozen judge. At sigma = 0.01 and
0.20, respectively, the fitted (b_inf, A, q) values are (-0.71768, -6.12964, 3.05333) and
(-0.70982, -6.06792, 3.02574); training log RMSE is 0.00760/0.00765 and b(u) is nonincreasing on
both tested grids. Final-test pooled relative RMSE is 1.180%/1.174%, with per-shape errors from
0.346% to 1.845%. The sigma = 0.20-minus-0.01 parameter change is (0.00786, 0.06171, -0.02759).
These images remain training-distribution inputs, not a held-out dataset or controlled-resolution
comparison.

## Major Comment 5: distinct uncertainty sources

Image bootstrap, trace variability, and solver variability remain separate. The full-curve solver
audit is explicitly limited to four images and is not a joint population interval. Sign robustness
is not equated with parameter certainty.

We froze an additional four-probe BSDS experiment on eight images sampled without replacement
(seed 20261124), covering all eight low-noise kernels and four high-noise kernels. Its judge reports
per-image/operator sign flips and repeat SDs. The final-shape judge also includes 2000 whole-image
bootstraps of prediction error; these intervals describe image sampling only, not shape-population
or solver uncertainty.

**Completed result:** all 384 rows and the frozen judge are complete. All 256 low-noise repeats
are positive (median/max repeat SD 149.1/415.4 nats); 122/128 high-noise repeats are positive
(median/max SD 32.43/66.39 nats). Two of 96 cells change sign, both on image 28 at high noise:
Gaussian1 has mean/SD 30.04/24.49 nats and Defocus1 has 15.62/24.94 nats. This confirms that
sign robustness is setting-dependent and does not imply parameter precision.

## Major Comment 6: blind-deconvolution scope

We follow route A. The title now ends with “an Exploratory Analysis of Blind Image Deconvolution.”
Section VII is an exploratory counterexample study, not an algorithmic contribution. We retain the
negative result that all 16 direct-optimisation profiles select the no-blur boundary; consequently,
the kernel-bias variance is zero and a Lambda/kernel-bias correlation is unidentified. No recovery
quality, universal kernel direction, or global MAP claim is made.

## Major Comment 7: matching code archive

The review-4 protocol, raw JSON outputs, offline judges, figure scripts, model revisions, hashes,
and exact commands are collected in `results/review4_repro_manifest.json` (25 files with SHA-256
and byte counts). The model weights
remain external; their official sources, revisions, and SHA-256 values are recorded. Pre-frozen
experiments and post-hoc analyses are labelled separately. The old v1.0.1/Zenodo archive is not
represented as containing this version. A new immutable release remains a publication step and is
not falsely marked complete in this working response.

## Minor comments

- The Abstract removes the 900/900 count and distinguishes validation from final testing.
- Equation (2) uses Lambda-bar and states the positive-mean domain and experimental conditions.
- Equation (6) now defines the exact zero-phase circular operator.
- Tables V–VI use validation terminology and explain that the same four shapes selected the model.
- Table VII includes two-sided permutation p values from 10000 label permutations. All nine tested
  descriptors remain in the saved analysis; p values are unadjusted and exploratory.
- Equation (12) gives the third-order Lagrange remainder and smoothness condition.
- Figure 1 removes the obsolete 388-nat pilot line and uses the combined 120-image source files.
- Figure 3 uses larger fonts and Lambda-bar notation.
- The Conclusion retains conditional curve transfer rather than a universal spectral law.

## Verification record

All frozen raw outputs and offline judges are complete. The seven new/updated result JSON files
and the manifest pass strict JSON parsing; all 25 manifest SHA-256 values and byte counts match.
The final main paper is 11 pages and the supplement is 8 pages. Both compile without overfull
boxes, undefined references, or LaTeX errors, and all 19 pages were rendered and inspected. The
only remaining publication step is a new immutable public release; it is not described as complete.
