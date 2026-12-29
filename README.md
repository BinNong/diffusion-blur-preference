# Diffusion Blur Preference

Reproduction materials for **Quantifying Blur Preference in Diffusion Image Priors: Spectral Prediction and Failure Boundaries**, by Bin Nong and Jing Xu.

## Version status

The current **v2.0.1** release contains the **11-page main paper**, **five-page supplement**, and complete reproduction package:

- [GitHub Release v2.0.1](https://github.com/BinNong/diffusion-blur-preference/releases/tag/v2.0.1)
- [All-versions DOI: 10.5281/zenodo.24279313](https://doi.org/10.5281/zenodo.24279313)

The earlier immutable v2.0.0 archive contains the previous 16-page manuscript and is retained for provenance. The manifest field `release_status` identifies the current version explicitly.

## Contents

- `repro/`: measurement, optimisation, analysis, plotting, validation, and archive-building scripts.
- `results/`: raw results, saved probes and operators, exact image splits, figure data, and integrity records.
- `paper/`: current manuscript, supplement, compiled PDFs, figures, cover letter, and review records.
- `code/`: upstream source code with its original licenses retained in the respective directories.
- `data/`: selected input tensors recorded by the input manifest.
- `tools/`: environment and asset setup scripts.

Start with `results/review5_repro_manifest.json` for exact command groups, input provenance, and per-file SHA-256 values. `results/review5_archive_validation.json` records strict JSON, archive CRC, and archive hash checks.

The experimental record includes:

- 6,600 BSDS and 6,600 CIFAR-10 real-image scaling measurements;
- 5,760 direct spatial-PSF measurements;
- repeated real-image split analyses;
- a 2,000-replicate full-pipeline image bootstrap;
- real-FFT/full-grid comparisons, correction audits, and source/figure data.

## Reproduction

The tested Linux/CUDA environment is recorded in `results/review5_environment.txt`. Run GPU workflows serially. The manifest separates data preparation, primary GPU workflows, offline analysis, and document rebuilding.

After preparing the pinned inputs, rebuild and verify the candidate archive with:

```bash
python3 repro/build_review5_manifest.py --archive
```

Representative CPU analysis and document commands in the tested environment are:

```bash
./venv2/bin/python repro/analyze_review5_real.py
./venv2/bin/python repro/analyze_review5_physical.py
./venv2/bin/python repro/analyze_review6_splits.py
CUDA_VISIBLE_DEVICES='' ./venv2/bin/python repro/analyze_review7_full_bootstrap.py
cd paper && tectonic -X compile --keep-logs main.tex
cd paper && tectonic -X compile --keep-logs supplement.tex
cd paper && tectonic -X compile --keep-logs cover_letter.tex
```

The archive builder verifies completed raw experiments, frozen protocol hashes, selected input tensors, required analyses, and the review-2 baseline before producing the ZIP. Local integrity checks do not replace independent reproduction or execution of GPU workflows.

## Data and checkpoints

Model weights and credentials are excluded. Official checkpoint URLs, revisions, and hashes are recorded in `results/review2_edm_checkpoint_sha256.txt`, `results/external_assets.json`, and `results/score_sde_ffhq_asset.json`. The generated EDM pools can be rebuilt with `repro/make_pool.py`.

Real-image provenance is recorded in `results/bsds300_real_manifest.json`, `results/cifar100_test_manifest.json`, and `results/ffhq256_real_manifest.json`. FFHQ and AFHQ inputs have explicit pinned reconstruction commands; images without the required attribution metadata are not redistributed.

## Scientific scope

The evidence is empirical and limited to the stated checkpoints, image pools, noise levels, operators, and numerical protocols. Positive prediction results concern conditional spectral-curve transport after calibration. The direct spatial-PSF experiment is a negative result under the documented 63×63-kernel, 64×64-image circular-convolution protocol, not evidence about every optical PSF or boundary convention. Blind deconvolution is exploratory; no universal physical-kernel law, posterior operator-bias theorem, global optimum, or improved restoration algorithm is claimed.

## Licensing

Third-party projects retain their original license files under `code/`. No new top-level license has been selected for the combined repository; contact the authors before reusing original materials outside the terms of the upstream projects.
