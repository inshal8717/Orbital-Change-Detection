# Self-Supervised Satellite Change Detection

[![CI](https://github.com/inshal8717/Orbital-Change-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/inshal8717/Orbital-Change-Detection/actions/workflows/ci.yml)

A research pipeline for comparing two co-registered Sentinel-2 images of the same area at different dates. It learns image features without change labels, then produces a dense change-score map and binary mask. It indicates **where** a change may have occurred, not **what** changed.

**Project page (pictures, results, glossary):** https://inshal8717.github.io/Orbital-Change-Detection/

> **Research status:** v2 was evaluated on real OSCD imagery. The improved model is better than v1, but it does not beat a simple colour-difference baseline overall (test F1 0.185 vs. 0.330 for raw colour difference). It also mistakes seasonal farmland changes for change of interest. Treat this as an experimental baseline, not an operational monitoring product.

## At a glance

**Task.** Input: two co-registered Sentinel-2 images (bands B02, B03, B04, B08, 10 m) of one place at two dates.
Output: a per-pixel change score map and a binary change mask. It says *where* something changed, not *what*.

**How it works.**

1. **Pretrain without labels.** A small CNN learns features from single satellite images by matching two augmented
   views of the same patch (SimCLR-style contrastive loss). v2 adds a second, also label-free loss that matches the
   same patch at two dates, so the network learns to ignore differences that do not matter.
2. **Compare.** Both dates go through the same network. The cosine distance between their features is the change score.
3. **Decide.** A threshold fitted on validation scenes turns the score into a mask.

**How to run it** (Python 3.10+, CPU is enough):

| Goal | Command | Time |
| --- | --- | --- |
| Check the install on synthetic data | `pip install -e ".[geo,test,lint,dashboard]"` then `python scripts/demo.py --synthetic` | ~1 min |
| Your own before/after pair | `python -m sat_change.predict --before b.tif --after a.tif --checkpoint outputs/demo/best.pt --output out.tif` | seconds |
| Reproduce the real-data results | see "Reproduce the real-data results" below | ~70 min |
| Interactive dashboard | `streamlit run app.py` | - |

A checkpoint is needed for your own pair. Train one with `scripts/demo.py` or `scripts/train_v2.py`; checkpoints are not
stored in the repository. Details are under "Quick start" and "Real satellite data".

**Result in one line:** on real data the improved network beats the old one but not a plain colour difference
(pooled test F1 0.185 against 0.270). Use it as a research baseline, not a product.

## What it looks like (synthetic example)

One held-out **synthetic** scene. Orange means "changed". The first two are the question, the third is the answer key,
and the rest are attempts at the answer.

| Before | After | What really changed | Trained network | Same network, old scaling | Colour difference, raw |
| :---: | :---: | :---: | :---: | :---: | :---: |
| <img src="docs/img/example_before.png" width="120"> | <img src="docs/img/example_after.png" width="120"> | <img src="docs/img/example_truth.png" width="120"> | <img src="docs/img/example_model.png" width="120"> | <img src="docs/img/example_model_old.png" width="120"> | <img src="docs/img/example_raw.png" width="120"> |

With the old scaling, the network marks most of the scene as changed. With the fix it finds the patch, though it still
marks some extra pixels.

## Results on held-out synthetic scenes (pipeline check only, not real-world)

The network was pretrained on scenes 0–7 and scored on scenes 8–11, which it never saw. Every method uses the same
scenes and the same per-scene Otsu cut-off. Reproduce with `python scripts/reproduce_results.py`.

| Method | AUROC | F1 | IoU | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trained network (shared stretch, current) | 0.999 | 0.739 | 0.588 | 0.588 | 1.000 |
| Same trained network, old per-photo stretch | 0.491 | 0.181 | 0.101 | 0.103 | 0.798 |
| Same network, untrained (random weights) | 0.998 | 0.875 | 0.780 | 0.825 | 0.944 |
| Colour difference, shared stretch | 1.000 | 0.999 | 0.999 | 0.999 | 1.000 |
| Colour difference, per-photo stretch | 0.740 | 0.240 | 0.138 | 0.144 | 0.757 |
| Colour difference, raw values | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

How to read it: AUROC is a score from 0 to 1 for how well a method ranks truly changed pixels above unchanged ones.
0.5 is the same as guessing and 1.0 is perfect. F1 and IoU score the final changed/unchanged map the same way. The
project page has a glossary.

**What was wrong, and the fix.** The code used to stretch each photo's brightness using that photo's own percentiles
(`normalize_reflectance`). A large change in one photo shifts its stretch, so the whole scene looked different from the
other photo. Both dates now share one stretch (`normalize_pair`, used by `score_pair`). The same trained weights went
from AUROC 0.491 to 0.999 with no retraining, which is the first two rows. `stretch="per_photo"` keeps the old
behaviour so that comparison stays reproducible.

**What the table does not show.** Three things limit the conclusions:

1. **Pretraining is not shown to help.** The same network with random, untrained weights scores AUROC 0.998, and a
   better F1 (0.875) than the trained one (0.739).
2. **The network does not beat a plain colour difference.** Subtracting the photos, with no network, scores 1.000 on
   AUROC and F1 0.999.
3. **The automatic cut-off over-marks changed pixels for the network.** It ranks pixels almost perfectly (AUROC 0.999)
   but Otsu thresholding picks a cut-off that gives precision 0.588, so the final map is worse than the ranking.

The scenes are synthetic, with flat, distinct changed patches and mild noise, so every method here finds them easily.
These numbers check that the pipeline runs and show how the methods compare. They do not predict real-world accuracy.

## Results on real data (v2): OSCD, real Sentinel-2 imagery

The synthetic scenes above are too easy to separate the methods, so v2 tests on real imagery: the
[OSCD benchmark](docs/DATA_SOURCES.md), split by scene into 9 train, 5 validation and 10 test scenes. Thresholds are
fitted on the validation scenes and the test scenes are scored once per configuration. Three seeds per network.

F1 and the other map metrics below count all test pixels together. This was the measure fixed before testing.

<!-- v2:test_combined file=v2_results_final.json base=v2_results.json -->
| Method | AUROC | PR-AUC | F1 | IoU | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 network, as originally built | 0.628 ± 0.005 | 0.075 ± 0.002 | 0.127 ± 0.003 | 0.068 ± 0.002 | 0.079 ± 0.003 | 0.330 ± 0.062 |
| Improved network (after the loop) | 0.785 ± 0.007 | 0.111 ± 0.004 | 0.185 ± 0.004 | 0.102 ± 0.002 | 0.125 ± 0.004 | 0.355 ± 0.002 |
| Improved scoring, untrained network | 0.694 ± 0.003 | 0.085 ± 0.003 | 0.155 ± 0.004 | 0.084 ± 0.002 | 0.092 ± 0.003 | 0.503 ± 0.021 |
| Colour difference, shared stretch | 0.738 | 0.214 | 0.270 | 0.156 | 0.261 | 0.278 |
| Colour difference, raw values | 0.760 | 0.291 | 0.330 | 0.197 | 0.442 | 0.263 |
<!-- /v2 -->

What this shows:

1. **The v1 network does not work on real data.** It is far below a colour difference, and pretraining did not beat
   random weights.
2. **The improved network is a clear step up from v1,** from three changes found on validation scenes: drop the
   coarsest feature scale, add a loss that compares the same patch at two dates (no labels), and lower the contrastive
   temperature.
3. **It still does not beat the colour difference overall.** Averaged per scene it does (F1 0.273 against 0.241), and
   it wins on 5 or 6 of 10 scenes. But on three scenes with farmland it marks seasonal crop change as change, and those
   false marks decide the pooled score.
4. **Validation did not warn about this.** On the five validation scenes, all of them cities, the improved network
   was ahead (0.292 against 0.224).

Details, per-scene tables and failure examples: [`docs/V2_RESULTS.md`](docs/V2_RESULTS.md). Every experiment, kept
or discarded: [`docs/V2_EXPERIMENTS.md`](docs/V2_EXPERIMENTS.md). Summary of the improvement loop:
[`docs/V2_IMPROVEMENT_SUMMARY.md`](docs/V2_IMPROVEMENT_SUMMARY.md).

### Why the trained model underperforms the simple baselines

These are the causes the experiments support, plus one that is a hypothesis.

1. **The training signal is not about change.** Contrastive pretraining teaches the network to recognise that two
   augmented views of one image match. Nothing in that task says which differences count as change, so the features
   also react to season, lighting and crop cycles. The pair loss helped because it uses the same place at two dates.
2. **Only nine training scenes.** The network is trained on very little real imagery, and v1 pretraining did not beat
   random weights on real data (table above).
3. **Seasonal change in farmland is read as change.** On three of ten test scenes this decides the pooled score. A
   colour difference also reacts to crops, but it is less affected here.
4. **Validation could not show it.** All five validation scenes are cities, so tuning never saw the failure.
5. **Hypothesis, untested:** the 8 px filter and the raw-values difference score 0.275 and 0.331, so the baselines
   may be strong partly because OSCD labels large, bright urban changes that a colour difference captures well.

The remedies not yet tried (farmland in validation, supervised comparison, more training scenes) are listed in
[`docs/V2_EXPERIMENTS.md`](docs/V2_EXPERIMENTS.md).

### Case studies in the UAE

Three places with a large, documented change, fetched as real Sentinel-2 pairs: the Expo 2020 site, the Al Dhafra
solar plant and the Mohammed bin Rashid Al Maktoum Solar Park. There is no answer key for these, so they are shown
and discussed, not scored.

![Al Dhafra Solar PV: before, after, network marks, colour-difference marks](docs/img/v2/case_final_aldhafra_solar.jpg)

*Al Dhafra Solar PV, Abu Dhabi, January 2020 and January 2024. Orange: marked by the improved network. Cyan: marked
by the colour difference. Contains modified Copernicus Sentinel data.*

Both methods find the solar plant and the Expo site. Both miss most of the new mirror field at the solar park, where
the change is low in contrast. Write-up with sources: [`docs/CASE_STUDIES.md`](docs/CASE_STUDIES.md). A before/after
slider is on the project page (`docs/case-studies.html`).

### Reproduce the real-data results

```bash
pip install -e ".[geo,fetch,test,figures]"
python scripts/fetch_benchmark.py                                           # OSCD, about 513 MB
bash scripts/run_queue_v2.sh baseline:42 baseline:43 baseline:44 \
    pair_dense_t01:42 pair_dense_t01:43 pair_dense_t01:44                   # about 70 minutes on 2 CPU cores
python scripts/evaluate_v2.py --config configs/v2/pair_dense_t01.json --seeds 42 43 44        # validation scenes only
python scripts/run_case_studies.py --fetch                                  # UAE sites
python scripts/render_v2_tables.py --check                                  # tables match the result files
```

`evaluate_v2.py` never opens a test file unless `--split test` is given, and it records every test pass in
`docs/data/v2_test_ledger.json`.

## Architecture

```mermaid
flowchart LR
    A[Sentinel-2 images<br/>B02 B03 B04 B08] --> B[Per-band robust normalisation]
    B --> C[Random patch + two augmented views]
    C --> E[Shared CNN encoder]
    E --> H[NT-Xent contrastive loss]
    H --> E

    B --> I[Before / after scenes]
    I --> J[Same encoder, dense features at 3 scales]
    J --> K[Cosine distance, upsampled and averaged]
    K --> L[Otsu threshold]
    L --> M[Change mask and score map]
```

The encoder is fully convolutional: a stem and three stride-2 stages with widths `32 → 64 → 128 → 256`. Feature
distances from all three stages are resized to the input size and averaged.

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

- **Fix the farmland failure.** Pretrain on more unlabelled pairs that include fields in different seasons, and
  add a farmland scene to validation. That needs a fresh test set, because the current one has now been looked at.
- **Harder synthetic test.** Add seasonal lighting shifts, clouds, small misregistration and sensor noise. On the
  current synthetic scenes a colour difference scores perfectly.
- **More baselines and a bigger evaluation.** Add NDVI/NDBI/NDWI differences and a small supervised U-Net trained on
  the same scenes, and build a larger, more varied validation and test set.
- **The untested experiments** listed at the end of [`docs/V2_EXPERIMENTS.md`](docs/V2_EXPERIMENTS.md).
- **Demo.** `app.py` exists. A before/after slider with the marks on top, as on the case-study page, would make it
  easier to show.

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

## Tests and lint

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
