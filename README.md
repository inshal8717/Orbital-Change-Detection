# Self-Supervised Satellite Change Detection

[![CI](https://github.com/inshal8717/Orbital-Change-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/inshal8717/Orbital-Change-Detection/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Status: research](https://img.shields.io/badge/status-research-orange)

A research project that detects change between two satellite images using a neural network pretrained without change labels.

## Overview

**What it is.** A PyTorch pipeline for label-free change detection on Sentinel-2 imagery. A small CNN is pretrained on
unlabelled images, then used to compare the features of two images of the same place.

**What it does.**

- **Input:** two co-registered Sentinel-2 images (bands B02, B03, B04, B08; 10 m) taken at different dates.
- **Output:** a per-pixel change score map and a binary change mask. It shows where something changed, not what.
- **Scope:** tested on urban change only (buildings, roads, construction).

**Status.** This is a research baseline, not a product. On real data it does not beat a plain colour difference
(pooled test F1 0.185 against 0.270). See [Results](#results).

## Install

Requires Python 3.10 or newer. A CPU is sufficient.

```bash
git clone https://github.com/inshal8717/Orbital-Change-Detection.git
cd Orbital-Change-Detection
pip install -e ".[geo,test,lint,dashboard]"
```

| Extra | Purpose |
| --- | --- |
| `geo` | GeoTIFF read and write (rasterio) |
| `fetch` | Sentinel-2 download (rasterio, pystac-client, planetary-computer) |
| `dashboard` | Interactive dashboard (streamlit, plotly) |
| `figures` | Result figures (matplotlib) |
| `test`, `lint` | pytest, ruff, mypy |

## Usage

Everything runs through one command line: `python -m sat_change <command>`. Run `python -m sat_change` to list the
commands and `python -m sat_change <command> --help` for options.

**Check the install** (synthetic data, about 1 minute):

```bash
python -m sat_change demo --synthetic
```

**Detect change in your own pair.** This needs a trained checkpoint; create one with `python -m sat_change demo` or
`experiment-train`. Checkpoints are written to `outputs/` and are not stored in the repository.

```bash
python -m sat_change predict \
  --before before.tif --after after.tif \
  --checkpoint outputs/demo/best.pt \
  --output outputs/change.tif
```

This writes the score map, a binary mask (`change_mask.tif`) and a JSON summary. Use `--threshold` to override the
default Otsu threshold. The two images must already be co-registered.

**Dashboard.** `python -m sat_change dashboard` opens a local Streamlit app for uploading a pair, viewing the change map
and, if a mask is supplied, computing IoU, F1, precision, recall and AUROC.

Input formats and Sentinel-2 download: [`docs/research/DATA_AND_FETCHING.md`](docs/research/DATA_AND_FETCHING.md).

## Method

1. **Pretrain without labels.** The CNN matches two augmented views of the same patch (SimCLR-style contrastive loss).
   v2 adds a label-free loss that matches the same patch at two dates.
2. **Compare.** Both dates pass through the same network; the cosine distance between features is the change score.
3. **Threshold.** A threshold fitted on validation scenes turns the score into a mask.

Details and design trade-offs: [`docs/research/METHOD.md`](docs/research/METHOD.md).

## Results

### Real data (OSCD)

24 Sentinel-2 pairs with urban change masks ([OSCD](docs/research/DATA_SOURCES.md)), split by scene into 9 train, 5
validation and 10 test. Thresholds are fitted on validation scenes. Three seeds per network. Metrics count all test
pixels together, the measure fixed before testing.

<!-- v2:test_combined file=v2_results_final.json base=v2_results.json -->
| Method | AUROC | PR-AUC | F1 | IoU | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 network, as originally built | 0.628 ± 0.005 | 0.075 ± 0.002 | 0.127 ± 0.003 | 0.068 ± 0.002 | 0.079 ± 0.003 | 0.330 ± 0.062 |
| Improved network (after the loop) | 0.785 ± 0.007 | 0.111 ± 0.004 | 0.185 ± 0.004 | 0.102 ± 0.002 | 0.125 ± 0.004 | 0.355 ± 0.002 |
| Improved scoring, untrained network | 0.694 ± 0.003 | 0.085 ± 0.003 | 0.155 ± 0.004 | 0.084 ± 0.002 | 0.092 ± 0.003 | 0.503 ± 0.021 |
| Colour difference, shared stretch | 0.738 | 0.214 | 0.270 | 0.156 | 0.261 | 0.278 |
| Colour difference, raw values | 0.760 | 0.291 | 0.330 | 0.197 | 0.442 | 0.263 |
<!-- /v2 -->

- The v1 network does not work on real data; pretraining did not beat random weights.
- The improved network is a clear step up from v1, but it does not beat the colour difference overall.
- Averaged per scene it does (F1 0.273 against 0.241). On three farmland scenes it marks seasonal crop change as
  change, and those false marks decide the pooled score.
- Validation did not show this, because all five validation scenes are cities.

Per-scene tables, failure examples and causes: [`V2_RESULTS.md`](docs/research/V2_RESULTS.md). All experiments, kept
and discarded: [`V2_EXPERIMENTS.md`](docs/research/V2_EXPERIMENTS.md).

### Synthetic data (pipeline check only)

Every method scores near perfectly on these simple scenes, so they verify the pipeline but say nothing about
real-world accuracy. Pretraining used scenes 0–7; scoring used scenes 8–11.

<!-- v2:synthetic file=synthetic_results.json -->
| Method | AUROC | F1 | IoU | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trained network (shared stretch, current) | 0.999 | 0.739 | 0.588 | 0.588 | 1.000 |
| Same trained network, old per-photo stretch | 0.491 | 0.181 | 0.101 | 0.103 | 0.798 |
| Same network, untrained (random weights) | 0.998 | 0.875 | 0.780 | 0.825 | 0.944 |
| Colour difference, shared stretch | 1.000 | 0.999 | 0.999 | 0.999 | 1.000 |
| Colour difference, per-photo stretch | 0.740 | 0.240 | 0.138 | 0.144 | 0.757 |
| Colour difference, raw values | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
<!-- /v2 -->

AUROC measures how well a method ranks changed pixels above unchanged ones (0.5 is chance, 1.0 is perfect). The first
two rows use the same weights; a shared brightness stretch for both dates raised AUROC from 0.491 to 0.999
([details](docs/research/METHOD.md)). Pretraining is not shown to help here: untrained weights score as well.

### Case studies

Three UAE sites with documented change (Expo 2020, Al Dhafra solar plant, Mohammed bin Rashid Al Maktoum Solar Park)
were run on real Sentinel-2 pairs. They have no ground truth and are not scored. See
[`CASE_STUDIES.md`](docs/research/CASE_STUDIES.md).

![Al Dhafra Solar PV: before, after, network marks, colour-difference marks](docs/img/v2/case_final_aldhafra_solar.jpg)

*Al Dhafra Solar PV, January 2020 and January 2024. Orange: improved network. Cyan: colour difference. Contains
modified Copernicus Sentinel data.*

### Reproducing the results

```bash
pip install -e ".[geo,fetch,test,figures]"
python -m sat_change fetch-oscd                       # OSCD, about 513 MB
for seed in 42 43 44; do
  python -m sat_change experiment-train --config configs/baseline.json --seed $seed
  python -m sat_change experiment-train --config configs/pair_dense_t01.json --seed $seed
done                                                  # about 70 minutes on 2 CPU cores
python -m sat_change experiment-eval --config configs/pair_dense_t01.json --seeds 42 43 44
python -m sat_change tables --check                   # tables match the result files
```

`experiment-eval` opens test scenes only with `--split test` and records every test pass in
`docs/data/v2_test_ledger.json`. Synthetic results: `python -m sat_change reproduce`, then `python -m sat_change tables`.

## Limitations

- Does not beat a colour difference on real data; farmland seasonal change is read as change.
- Small evaluation: 10 test and 5 validation scenes, all labelled for urban change only.
- Binary mask only; the type of change is not identified.
- Inputs must be co-registered at pixel level; misalignment causes false positives.
- Thresholds were fitted on Level-1C imagery (OSCD) but applied to Level-2A imagery in the case studies.
- `best.pt` is the checkpoint with the lowest training loss, not chosen on held-out data.
- Pretraining uses every image under the data root unless the data is split as the benchmark commands do.

Planned work: [`FUTURE_WORK.md`](docs/research/FUTURE_WORK.md).

## Project structure

```text
src/sat_change/    package and command line
configs/           one JSON file per experiment configuration
tests/             unit, end-to-end and dashboard tests
docs/research/     method, results, experiment log, data notes
docs/data/         result files the README tables are generated from
docs/img/          figures
```

## Development

```bash
ruff check .
mypy
python -m pytest -q --cov=sat_change
```

CI runs these on Python 3.10 and 3.12. Contributions are welcome: run the checks above, regenerate tables with
`python -m sat_change tables` after changing a result file, and do not commit raw imagery, checkpoints or files over 5 MB.

## References

- Daudt, R.C., Le Saux, B., Boulch, A. and Gousseau, Y. (2018). Urban Change Detection for Multispectral Earth
  Observation Using Convolutional Neural Networks. IGARSS, pp. 2115–2118.
- Chen, T., Kornblith, S., Norouzi, M. and Hinton, G. (2020). A Simple Framework for Contrastive Learning of Visual
  Representations. ICML.
- Contains modified Copernicus Sentinel data. Dataset licences: [`DATA_SOURCES.md`](docs/research/DATA_SOURCES.md).

## License

Code: [MIT](LICENSE). Figures in `docs/img/v2/` showing OSCD label masks are CC BY-NC-SA 4.0
(see [`DATA_SOURCES.md`](docs/research/DATA_SOURCES.md)).
