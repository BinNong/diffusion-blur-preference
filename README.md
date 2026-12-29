# Diffusion Blur Preference

Reproduction materials for **Quantifying Blur Preference in Diffusion Priors: Spectral Characterization and an Exploratory Analysis of Blind Image Deconvolution**, by Bin Nong and Jing Xu.

## Current release

**[v2.0.0 — current manuscript and complete reproduction package](https://github.com/BinNong/diffusion-blur-preference/releases/tag/v2.0.0)**

The release includes the current paper, supplement, analysis source, raw measurements, figure sources, exact image splits, PSF configurations, environment records, and reproduction commands. The versioned reproduction ZIP is attached to the release. Earlier v1.0.x releases cover review 2 only and are retained for provenance.

## Contents

- `repro/`: measurement, optimisation, analysis, plotting, validation, and archive-building scripts.
- `results/`: raw JSON results, saved probes and operators, split definitions, figure data, and integrity records.
- `paper/`: manuscript and supplement sources, compiled PDFs, figures, cover letter, and review responses.
- `code/`: upstream EDM, blind-deblurring, FFHQ, improved-diffusion, and guided-diffusion source code. Upstream licenses are retained in their respective directories.
- `data/`: selected input tensors recorded by the input manifest.
- `tools/`: environment and asset setup scripts.

Start with `results/review5_repro_manifest.json`. It contains **878 file records**, exact command groups, input provenance, and per-file SHA-256 values. `results/review5_archive_validation.json` records strict JSON, archive CRC, and archive hash checks.

The current additions include:

- 6,600 BSDS and 6,600 CIFAR-10 real-image scaling measurements;
- 5,760 direct spatial-PSF measurements;
- repeated real-image split analyses;
- a 2,000-replicate full-pipeline image bootstrap;
- rFFT/full-grid comparisons, correction audits, and source/figure data.

## Reproduction

The tested Linux/CUDA environment is recorded in `results/review5_environment.txt`. Run GPU workflows serially. The manifest separates data preparation, primary GPU workflows, offline analysis, and figure/paper rebuilding.

To rebuild and verify the current archive after preparing the pinned inputs:

```bash
python3 repro/build_review5_manifest.py --archive
```

Representative CPU analysis commands in the tested environment are:

```bash
./venv2/bin/python repro/analyze_review5_real.py
./venv2/bin/python repro/analyze_review5_physical.py
./venv2/bin/python repro/analyze_review6_splits.py
CUDA_VISIBLE_DEVICES='' ./venv2/bin/python repro/analyze_review7_full_bootstrap.py
python3 repro/build_review5_manifest.py --archive
cd paper && tectonic -X compile --keep-logs main.tex
cd paper && tectonic -X compile --keep-logs supplement.tex
```

The archive builder verifies all completed raw experiments, frozen protocol hashes, selected input tensors, required analyses, and the review-2 baseline before producing the ZIP. Local integrity checks do not replace independent reproduction or execution of the GPU workflows.

## Data and checkpoints

Model weights and credentials are excluded. Official checkpoint URLs, revisions, and hashes are recorded in `results/review2_edm_checkpoint_sha256.txt`, `results/external_assets.json`, and `results/score_sde_ffhq_asset.json`. The generated EDM pools can be rebuilt with `repro/make_pool.py`.

Real-image provenance is recorded in `results/bsds300_real_manifest.json`, `results/cifar100_test_manifest.json`, and `results/ffhq256_real_manifest.json`. FFHQ and AFHQ inputs have explicit pinned reconstruction commands; images without the required attribution metadata are not redistributed.

## Scientific scope

The evidence is empirical and limited to the stated checkpoints, image pools, noise levels, operators, and numerical protocols. Positive prediction results concern conditional spectral-curve transport after calibration. The direct spatial-PSF experiment is a negative result under the documented 63×63-support, 64×64-image circular-convolution protocol, not evidence about every optical PSF or boundary convention. No universal physical-kernel law, globally optimal blind deconvolution, or improved restoration algorithm is claimed.

## Licensing

Third-party projects retain their original license files under `code/`. No new top-level license has been selected for the combined repository; contact the authors before reusing original materials outside the terms of the upstream projects.
