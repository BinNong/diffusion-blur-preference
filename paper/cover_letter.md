# Cover letter — IEEE Transactions on Image Processing

**Manuscript type:** Regular Paper  
**Title:** Quantifying Blur Preference in Diffusion Priors: Spectral Characterization and an Exploratory Analysis of Blind Image Deconvolution  
**Authors:** Bin Nong (Tianfu College of Southwestern University of Finance and Economics; corresponding author, nongbin@tfswufe.edu.cn), Jing Xu (许静; Tianfu College of Southwestern University of Finance and Economics; xujing@tfswufe.edu.cn)

---

Dear Editors,

We submit this manuscript as a Regular Paper to *IEEE Transactions on Image Processing*.
The work is a quantitative study of a learned image prior, not a claim of a new restoration
network. It asks how diffusion-marginal density changes when the same image is blurred, how
that change can be predicted on unseen spectral profiles, and what can—and cannot—be inferred
for blind deconvolution.

## Scientific contribution

Prior work has established blurry high-density regions and MAP pathologies. In particular,
Nguyen, Pauwels and Weiss analyse blur preference and MAP failure, Karczewski et al. study
high-density sampling, and Perrone and Favaro analyse classical-prior blur preference. Our
contribution is deliberately narrower: a paired measurement in nats, a common spectral
coordinate, and a predictive analysis of that coordinate.

For EDM/FFHQ-64 evaluated on all 100 official BSDS test images, all 800 low-noise image–kernel
pairs have positive preference. The image-level count is 100/100, with exact 95%
Clopper–Pearson interval [0.9638, 1]. The main generated-image pools are explicitly identified
as model samples, not real FFHQ or AFHQv2 splits. A separate native continuous-VE NCSN++
experiment evaluates 100 real FFHQ-256 images across three kernels and three noise levels;
all 900 measurements are positive. These are training-distribution inputs, not a claimed
held-out FFHQ split.

For smooth positive curves, we investigate

> Λ̄ ≈ 𝓜(shape) · u^(b∞) · exp((A/q)u^q),

where Λ̄ is the arithmetic mean over the same 120 generated images, not a per-image universal law.

We estimate the spectral response by a direct joint fit to the integrated curve, rather than by
polynomial differentiation. At t = 0.002, the direct log-residual estimator gives
(b∞, A, q) = (−0.757860, −7.502125, 3.566188). These values are not presented as universal
constants: direct-nats fitting, alternative derivatives, and fitting-window changes all remain
visible. A 2000-replicate image bootstrap supplies the full parameter covariance and a joint
normal-approximation ellipsoid, rather than marginal intervals alone.

Most importantly, the validation predicts curves on shapes omitted from fitting. The shared
exponent is learned from seven smooth physical references. Each of four validation shape
classes supplies only one calibration value at u = 0.4; its four other measured points are
then predicted. Across these 16 predictions, MAE is 59.46 nats, RMSE is 127.78 nats, and
pooled relative RMSE is 1.466%. A second power reduces the training error but gives 1.457%
validation relative RMSE, no material predictive gain. Because these shapes select the model,
they are not described as an independent final test. Four newly frozen test constructions give
per-shape relative RMSE values of 1.559%, 2.107%, 1.773%, and 1.656%, with pooled relative RMSE
1.786%. The independent NCSN++ scaling experiment completes 18000 rows and gives final-test
pooled relative RMSE 1.180%/1.174% at sigma = 0.01/0.20. We claim one-point calibrated curve
transport within the tested conditions, not a unique functional form or zero-measurement prediction.

The shape-factor analysis evaluates transition position and width, anisotropy, spectral zeros,
and passband support on 14 distinct shapes. Transition width and passband fraction have the
strongest associations, whereas radial-position and anisotropy descriptors do not yield a
unified predictor. Sign-changing high-pass/band-pass examples are excluded from logarithmic
shape-factor fitting rather than clipped. An exact score-path identity and comparisons with
isotropic, stationary-spectral, and directional-quadratic references explain why retained
power is informative but cannot be sufficient in general.

## Blind-deconvolution scope

The application analysis is explicitly exploratory. We distinguish the smoothed-prior MAP
surrogate from the exact clean-image posterior and give the complete PnP update in the
Supplementary Material. A denoiser is not generally the proximal map of the corresponding
potential, so PnP-grid minima are not certified profile-MAP solutions.

The Gaussian PnP experiment over-blurs in 79/80 high-noise configurations, but multi-kernel
and real-BSDS pilots frequently under-blur. The extended direct study completes 1008 three-start
Adam runs on four generated and four real images; all 16 profiles select the no-blur boundary.
This zero bias variance makes a clean-preference/kernel-bias correlation unidentified. Matched
L-BFGS/ODE checks at 48 points obtain lower objectives than Adam in 42 cases, without supplying
a global certificate. A pre-fixed spectral correction does not consistently improve kernel error.
Accordingly, the manuscript does not claim a universal causal direction, an improved restoration
algorithm, PSNR/SSIM gains, or a completed comparison with LADiBI and other recovery baselines.

## Organisation and reproducibility

The main text is organised around measurement, empirical blur preference, direct spectral
estimation and prediction, theoretical interpretation, and exploratory implications. A unified
protocol table and an innovation-boundary table replace repeated literature and experiment
descriptions. Detailed estimator sensitivity, numerical audits, optimisation traces, and the
corrected-kernel audit are retained in a separate supplement.

The current public release is
https://github.com/BinNong/diffusion-blur-preference/releases/tag/v2.0.0. Its reproduction
package includes the experiment scripts, manuscript and supplement, raw results, saved probes,
figure sources, exact image splits, PSF configurations, environment versions, and complete
commands. An 878-file manifest records file hashes and input provenance. The package includes the
18,960 real-image/direct-PSF measurements, repeated split analyses, the 2000-replicate
full-pipeline sensitivity analysis, and correction audits. Model weights and credentials are
excluded; pinned reconstruction commands are supplied for external inputs.

The earlier v1.0.1 release and https://doi.org/10.5281/zenodo.24279314 cover review 2 only and
are retained for provenance; they are not presented as the archive of the present experiments.

Held-out cross-domain validation, same-family controlled-resolution comparison, local/global
optimality certificates, and restoration-quality benchmarks remain open. We retain these
limitations rather than convert bounded numerical experiments into general claims.

## Confirmations

- The manuscript is original and has not been published or submitted elsewhere.
- All authors have approved the manuscript and agree with its submission.
- Pre-registration records and post-hoc analyses are distinguished in the source; their
  self-reported dates are not independent timestamp certificates.

We would be glad to address any questions.

Sincerely,  
Bin Nong  
Tianfu College of Southwestern University of Finance and Economics  
Mianyang, China  
nongbin@tfswufe.edu.cn
