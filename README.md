# Self-Supervised Satellite Change Detection

[![CI](https://github.com/inshal8717/self-supervised-satellite-change-detection-train/actions/workflows/ci.yml/badge.svg)](https://github.com/inshal8717/self-supervised-satellite-change-detection-train/actions/workflows/ci.yml)

A research pipeline for comparing two co-registered Sentinel-2 images of the same area at different dates. It learns image features without change labels, then produces a dense change-score map and binary mask. It indicates **where** a change may have occurred, not **what** changed.

**Project page:** https://inshal8717.github.io/self-supervised-satellite-change-detection-train/

> **Research status:** v2 was evaluated on real OSCD imagery. The improved model is better than v1, but it does not beat a simple colour-difference baseline overall (test F1 0.185 vs. 0.330 for raw colour difference). It also mistakes seasonal farmland changes for change of interest. Treat this as an experimental baseline, not an operational monitoring product.

## At a glance

- **Input:** two co-registered Sentinel-2 images with bands B02, B03, B04 and B08 at 10 m.
- **Output:** per-pixel change scores, a binary change mask, and a JSON summary.
- **Method:** SimCLR-style self-supervised pretraining, a label-free temporal consistency loss in v2, dense feature comparison and thresholding.
- **Runtime:** Python 3.10+; CPU is supported.
- **Data:** synthetic examples for smoke tests; OSCD for the real-data benchmark; optional Sentinel-2 imagery from Microsoft Planetary Computer.

## Quick start

Install the project and run the synthetic smoke test:

```bash
pip install -e ".[geo,test,lint,dashboard]"
python scripts/demo.py --synthetic
```

To build the synthetic results and project page:

```bash
python scripts/reproduce_results.py
python scripts/build_site.py
```

To run inference on your own pair, first train or obtain a checkpoint (checkpoints are not committed):

```bash
python -m sat_change.predict \
  --before before.tif --after after.tif \
  --checkpoint outputs/demo/best.pt \
  --output outputs/change.tif
```

The command writes a score GeoTIFF, a binary mask named `change_mask.tif`, and a JSON summary. Use `--threshold` to supply a fixed threshold instead of Otsu.

For an interactive local interface:

```bash
streamlit run app.py
```

The dashboard accepts before/after `.npy` or GeoTIFF images, an optional mask, and a checkpoint from `outputs/`. It displays the inputs, score map, mask, threshold and changed fraction. With a ground-truth mask, it also reports IoU, F1, precision, recall and AUROC. GeoTIFFs with CRS metadata can be displayed geographically and downloaded. The dashboard is local; it is not hosted.

## How it works

1. **Self-supervised pretraining:** a small CNN learns from two augmented views of the same image patch using a SimCLR-style contrastive loss. No change labels are used.
2. **v2 temporal loss:** an additional label-free loss compares the same location across two dates, encouraging features to ignore some irrelevant temporal differences.
3. **Dense comparison:** both dates pass through the same encoder. Cosine distances between feature maps at three scales are resized to the input resolution and averaged.
4. **Mask generation:** a threshold converts scores into a binary mask. Otsu is available for label-free inference; the OSCD benchmark uses a threshold fitted on validation scenes.

The encoder is fully convolutional, with a stem and three stride-2 stages of widths `32 → 64 → 128 → 256`. Inference uses overlapping tiles to limit memory per forward pass, although both input scenes are loaded in full.

## Data and input requirements

Images may be `.npy`, `.tif` or `.tiff`, stored as `C × H × W`. Sentinel-2 L2A surface reflectance bands B02, B03, B04 and B08 at 10 m are expected; reflectance may be in `0..1` or Sentinel integer scale `0..10000`.

Images with the same scene key and different dates form a pair. The scene key is the filename with its trailing date removed; the earliest and latest acquisitions are used as before/after. Files in a `masks/` directory are ground-truth masks, not imagery.

Example:

```text
data/real/
  vegas/
    images/
      vegas_2023-03-31.tif
      vegas_2023-09-07.tif
    masks/
      vegas.tif  # optional evaluation mask
```

**Images must already be co-registered at pixel level.** Misalignment can create false change scores.

## Fetch real Sentinel-2 imagery

The fetch script downloads Sentinel-2 L2A surface reflectance from Microsoft Planetary Computer without an account or API key, then co-registers both dates to a common 10 m UTM grid.

```bash
pip install -e ".[fetch]"
python scripts/fetch_sentinel2.py \
  --center=-115.2,36.1 \
  --size 6 \
  --before 2023-01-01/2023-03-31 \
  --after 2023-08-01/2023-10-31 \
  --scene vegas \
  --output data/real \
  --cloud-max 25 \
  --limit 3
```

Options: `--center` is `lon,lat`; `--size` is the AOI side length in km; `--before` and `--after` are ISO date windows; `--scene` sets the filename key; `--cloud-max` filters candidate scenes by scene-level cloud cover; and `--limit` controls how many acquisitions are median-composited per window. The script excludes cloud, shadow and nodata pixels using the Sentinel scene classification mask. Add `--mask path/to/change_mask.tif` to provide an optional ground-truth mask.

Without a mask, score maps can be inspected, but F1, IoU and AUROC cannot be calculated.

Fetching notes:
- Sentinel-2 processing baseline 04.00 (January 2022) introduced a 1000-value offset for some data. The script removes it so dates share a scale.
- Scene classification can incorrectly mask bright sand, roofs and solar mirrors. If this affects a scene, try `--no-scl`; inspect the result because cloud and shadow filtering will then be less strict.
- For Google Earth Engine, use `COPERNICUS/S2_SR_HARMONIZED`, create one composite per date window, mask clouds, and export both dates to the same grid.

## Results

### Real data: OSCD v2

The real benchmark uses 24 OSCD Sentinel-2 scene pairs with change masks, split by scene into 9 training, 5 validation and 10 test scenes. Thresholds are fitted on validation scenes; the test set is evaluated once per configuration. Network results are averaged over three seeds. Pooled test metrics count all test pixels together, as specified before testing.

| Method | AUROC | PR-AUC | F1 | IoU | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 network | 0.628 ± 0.005 | 0.075 ± 0.002 | 0.127 ± 0.003 | 0.068 ± 0.002 | 0.079 ± 0.003 | 0.330 ± 0.062 |
| Improved v2 network | 0.785 ± 0.007 | 0.111 ± 0.004 | 0.185 ± 0.004 | 0.102 ± 0.002 | 0.125 ± 0.004 | 0.355 ± 0.002 |
| Improved scoring, untrained network | 0.694 ± 0.003 | 0.085 ± 0.003 | 0.155 ± 0.004 | 0.084 ± 0.002 | 0.092 ± 0.003 | 0.503 ± 0.021 |
| Colour difference, shared stretch | 0.738 | 0.214 | 0.270 | 0.156 | 0.261 | 0.278 |
| Colour difference, raw values | 0.760 | 0.291 | 0.330 | 0.197 | 0.442 | 0.263 |

**Interpretation:** v2 improves substantially over v1 and has higher AUROC than the colour-difference baselines, but its final pooled mask F1 is lower. It has higher mean per-scene F1 than the raw baseline (0.273 vs. 0.241) and wins on 5–6 of 10 test scenes, but seasonal crop changes in three farmland scenes drive the pooled result down. All five validation scenes were urban, so validation did not reveal this failure.

The v2 improvement came from dropping the coarsest feature scale, adding the label-free temporal pair loss, and lowering contrastive temperature. The model still responds to seasonal, lighting and crop differences that are not the target of OSCD's urban-change labels.

### Synthetic data (pipeline check only)

Synthetic scenes have simple, distinct changed regions and mild noise. They are useful for checking that the pipeline runs, not for estimating real-world accuracy.

| Method | AUROC | F1 | IoU | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trained network, shared stretch | 0.999 | 0.739 | 0.588 | 0.588 | 1.000 |
| Trained network, old per-photo stretch | 0.491 | 0.181 | 0.101 | 0.103 | 0.798 |
| Same network, random weights | 0.998 | 0.875 | 0.780 | 0.825 | 0.944 |
| Colour difference, shared stretch | 1.000 | 0.999 | 0.999 | 0.999 | 1.000 |
| Colour difference, raw values | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

A key fix was to normalize both dates with one shared brightness stretch. Per-photo stretching shifted the two images independently and caused widespread false change; shared stretching improved the same trained network's AUROC from 0.491 to 0.999 without retraining. The synthetic results also show that pretraining has not been demonstrated to help: random weights score very highly, and colour difference is stronger.

Metric note: AUROC measures ranking of changed pixels above unchanged pixels; F1 and IoU measure the resulting binary mask. Since changed pixels are rare, PR-AUC and precision-recall are important alongside AUROC.

## UAE case studies

The project includes visual case studies for Expo 2020, Al Dhafra Solar PV and Mohammed bin Rashid Al Maktoum Solar Park. They have no ground-truth masks and are **not scored**.

![Al Dhafra Solar PV: before, after, network marks and colour-difference marks](docs/img/v2/case_final_aldhafra_solar.jpg)

*Al Dhafra Solar PV, Abu Dhabi, January 2020 and January 2024. Orange marks the improved network; cyan marks colour difference. Contains modified Copernicus Sentinel data.*

Both methods identify the solar plant and Expo site, but both miss much of the low-contrast mirror field at the solar park. Sources and discussion are in [Case studies](docs/CASE_STUDIES.md); the before/after slider is on the [project page](https://inshal8717.github.io/self-supervised-satellite-change-detection-train/).

## Reproduce the v2 benchmark

```bash
pip install -e ".[geo,fetch,test,figures]"
python scripts/fetch_benchmark.py                 # OSCD, about 513 MB
bash scripts/run_queue_v2.sh baseline:42 baseline:43 baseline:44 \
  pair_dense_t01:42 pair_dense_t01:43 pair_dense_t01:44 # about 70 min on 2 CPU cores
python scripts/evaluate_v2.py --config configs/v2/pair_dense_t01.json --seeds 42 43 44
python scripts/render_v2_tables.py --check
```

The evaluation command defaults to validation; use `--split test` only to run the test split. Test passes are recorded in `docs/data/v2_test_ledger.json`. To fetch and render the UAE examples, run `python scripts/run_case_studies.py --fetch`.

Detailed per-scene results, experiment history and the improvement plan:
- [v2 results](docs/V2_RESULTS.md)
- [v2 experiment log](docs/V2_EXPERIMENTS.md)
- [v2 improvement summary](docs/V2_IMPROVEMENT_SUMMARY.md)
- [v2 plan](docs/V2_PLAN.md)
- [model improvement loop](docs/V2_MODEL_IMPROVEMENT.md)
- [data sources](docs/DATA_SOURCES.md)

## Limitations and next steps

- The real benchmark is small: 9 training, 5 validation and 10 test scenes, with urban-change labels only.
- The improved model does not beat raw colour difference overall and mistakes seasonal farmland changes for relevant change.
- Synthetic scenes are easy; their near-perfect scores do not predict real performance.
- OSCD thresholds were fitted on Level-1C imagery, while the fetch script downloads Level-2A. UAE case studies cross this gap and have no ground truth.
- The model outputs a change mask, not a change category or calibrated probability.
- `best.pt` is selected by lowest training loss, not held-out detection performance.
- Training reads all images under its data root. Pretraining can include later evaluation scenes unless the data are split carefully; the benchmark and reproduction scripts handle their own scene splits.
- The benchmark split is by scene, not patch, to reduce spatial leakage. Otsu on each scene's own scores is label-free but is not the same as a validation-fitted deployment threshold.

Priority improvements:
1. Add more unlabelled image pairs across regions and seasons, including farmland; add a farmland scene to validation.
2. Build a larger, more varied validation and test set, and reserve a fresh test set for future changes.
3. Compare against NDVI/NDBI/NDWI differences and a small supervised U-Net trained on the same labelled scenes.
4. Test seasonal, haze and misregistration augmentations, a learned feature-difference head, and a wider encoder.
5. Make the dashboard's before/after overlay easier to inspect.

The idea that large-scale unlabelled pretraining or target-region adaptation could outperform supervised learning with few labels remains a hypothesis. It needs a direct supervised comparison and a benchmark with broader change types.

## Development

```bash
pip install -e ".[geo,test,lint,dashboard]"
ruff check .
python -m pytest -q
```

CI runs lint and tests on Python 3.10 and 3.12. The test suite contains 73 tests, including a CPU end-to-end smoke test, project-page build checks, result-table consistency checks and split-leakage checks.

## Project structure

```text
src/sat_change/   library: data, I/O, model, training, inference, metrics and v2 benchmark utilities
scripts/          synthetic data, demos, Sentinel-2 fetch, benchmark, experiments and site generation
configs/v2/       experiment configurations
app.py            local Streamlit dashboard
docs/             project page, results, experiment log, case studies and data files
tests/            unit and end-to-end tests
```

## License

See [LICENSE](LICENSE).
