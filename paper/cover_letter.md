# Cover letter — IEEE Transactions on Image Processing

**Manuscript type:** Regular Paper  
**Title:** Quantifying Blur Preference in Diffusion Image Priors: Spectral Prediction and Failure Boundaries  
**Authors:** Bin Nong (corresponding author; nongbin@tfswufe.edu.cn) and Jing Xu (许静; xujing@tfswufe.edu.cn)  
**Affiliation for both authors:** Tianfu College of Southwestern University of Finance and Economics, Mianyang, China

Dear Editors,

We submit this manuscript as a Regular Paper to *IEEE Transactions on Image Processing*.
It presents a quantitative study of diffusion image priors rather than a new restoration
network. We measure how the diffusion-marginal density of the same image changes under blur,
predict this change for unseen spectral profiles, and identify conditions under which the
prediction fails.

## Contribution and significance

Blurry high-density regions and maximum-a-posteriori pathologies have been established in prior
work. Our contribution is a paired measurement in nats on a common spectral coordinate, a
direct integrated-curve estimator, and a protocol that separates reference fitting, one-point
calibration, model-selection validation, and frozen final testing. This turns a qualitative
observation into falsifiable curve predictions rather than another demonstration of the sign
of blur preference.

All 800 low-noise image–kernel pairs measured on the 100 official BSDS test images have positive
preference. For smooth positive arithmetic-mean curves, one-calibration prediction gives pooled
relative root-mean-square errors of 1.466% on four validation classes and 1.786% on four
separately frozen final-test shapes. Complete experiments on 100 BSDS and 100 class-balanced
CIFAR-10 images use disjoint sets of 50 fitting and 50 test images. Held-out mean errors are
1.968% and 4.085%; target-anchored cross-dataset exponent transfer gives 2.594% and 4.004%.
An independent NCSN++/FFHQ-256 study supports sign and curve-prediction robustness within its
training-distribution protocol.

The applicability boundary is a central result. Eight direct nonnegative spatial point-spread
functions produce 86.004% pooled real-FFT error under the tested 63×63-kernel, 64×64-image
circular-convolution conditions. We therefore claim conditional transport within the measured
smooth zero-phase families, not a universal physical-blur law. Transition width and passband
support are informative but incomplete shape descriptors, and score-path analysis explains why
retained power alone cannot determine density preference.

## Scope and supplementary material

Blind deconvolution is used only to examine implications for an explicitly declared
smoothed-prior objective. The experiments do not establish a global optimum, posterior operator
bias, improved restoration quality, or superiority to traditional and learned recovery methods.
Detailed estimator sensitivity, joint covariance, trace and solver audits, per-shape and
alternative-split results, exact point-spread functions, optimisation settings, and correction
records are supplied in the separate five-page supplement.

## Reproducibility

The current source, manuscript, raw measurements, and reproduction archive are publicly
available at
https://github.com/BinNong/diffusion-blur-preference/releases/tag/v2.0.1. Project versions are
collected under https://doi.org/10.5281/zenodo.24279313. The archive includes 18,960 new
real-image/direct-PSF measurements, exact splits, 2000 full-pipeline bootstrap replicates,
figure sources, input and operator hashes, model revisions, and reconstruction commands.

Thank you for considering this manuscript.

Sincerely,  
Bin Nong  
Tianfu College of Southwestern University of Finance and Economics  
Mianyang, China  
nongbin@tfswufe.edu.cn

---

## Items to complete in Author Portal, not assertions in this draft letter

- Confirm the author list, order, contributions, originality, and submission with both authors.
- Register and link valid ORCID records for Bin Nong and Jing Xu.
- Select the most appropriate current TIP EDICS categories in Author Portal.
- Disclose every posted preprint with its URL, or explicitly declare that none has been posted.
- Confirm any previous rejection/resubmission history and applicable publication charges.
