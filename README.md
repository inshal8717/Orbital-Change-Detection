# Self-Supervised Satellite Change Detection

[![CI](https://github.com/inshal8717/Orbital-Change-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/inshal8717/Orbital-Change-Detection/actions/workflows/ci.yml)

**In plain words:** give it two satellite photos of the same place, taken months apart, and it marks the pixels that
changed. Most systems like this need people to hand-label thousands of "this changed" examples. This one first
learns what satellite images look like from **unlabelled** photos, then compares what its neural network "sees" in
the two photos. It has only been tested on urban change (new buildings, roads, construction); other kinds of change
such as deforestation or flooding have not been tested.

> **Status: a research project.** Tested on real data in v2 (OSCD, 24 Sentinel-2 scene pairs with change masks).
> The original network loses clearly to a plain colour difference there. An improved version, trained on
> before/after pairs without labels, is better than the colour difference on most city scenes but fails on
> farmland, and **does not beat it overall** on the measure fixed in advance (test F1 0.185 against 0.270). On
> synthetic scenes every method is near perfect, so those numbers only check that the pipeline runs and say nothing
> about real-world accuracy. Every results section below is labelled **synthetic** or **real data**. Earlier figures
> in this repository (AUROC 0.98) were measured on the training scenes and are withdrawn.

> **v3 (supervised, not label-free):** a frozen SSL4EO-S12 encoder with a small trained change head reaches a pooled
> F1 of about 0.53 on the 10 OSCD test scenes against 0.33 for the best plain colour difference, and wins every test
> scene. It uses labels and 13 bands, so it answers a different question from the self-supervised work above. See
> [the results](docs/research/FOUNDATION_RESULTS.md) for what this does and does not show.

## What the project does and how to run it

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
| Check the install on synthetic data | `pip install -e ".[geo,test,lint,dashboard]"` then `python -m sat_change demo --synthetic` | ~1 min |
| Your own before/after pair | `python -m sat_change predict --before b.tif --after a.tif --checkpoint outputs/demo/best.pt --output out.tif` | seconds |
| Reproduce the real-data results | see "Reproduce the real-data results" below | ~70 min |
| Interactive dashboard | `python -m sat_change dashboard` | - |

A checkpoint is needed for your own pair. Train one with `python -m sat_change demo` or `python -m sat_change experiment-train`.
Checkpoints are written to `outputs/` and are not stored in the repository. Details are under "Quick start" and "Real satellite data".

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
scenes and the same per-scene Otsu cut-off. Reproduce with `python -m sat_change reproduce`.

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

How to read it: AUROC is a score from 0 to 1 for how well a method ranks truly changed pixels above unchanged ones.
0.5 is the same as guessing and 1.0 is perfect. F1 and IoU score the final changed/unchanged map the same way. The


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
[OSCD benchmark](docs/research/DATA_SOURCES.md), split by scene into 9 train, 5 validation and 10 test scenes. Thresholds are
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

Details, per-scene tables and failure examples: [`docs/research/V2_RESULTS.md`](docs/research/V2_RESULTS.md). Every experiment, kept
or discarded: [`docs/research/V2_EXPERIMENTS.md`](docs/research/V2_EXPERIMENTS.md). Summary of the improvement loop:
[`docs/research/V2_IMPROVEMENT_SUMMARY.md`](docs/research/V2_IMPROVEMENT_SUMMARY.md).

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
[`docs/research/V2_EXPERIMENTS.md`](docs/research/V2_EXPERIMENTS.md).

### Case studies in the UAE

Three places with a large, documented change, fetched as real Sentinel-2 pairs: the Expo 2020 site, the Al Dhafra
solar plant and the Mohammed bin Rashid Al Maktoum Solar Park. There is no answer key for these, so they are shown
and discussed, not scored.

![Al Dhafra Solar PV: before, after, network marks, colour-difference marks](docs/img/v2/case_final_aldhafra_solar.jpg)

*Al Dhafra Solar PV, Abu Dhabi, January 2020 and January 2024. Orange: marked by the improved network. Cyan: marked
by the colour difference. Contains modified Copernicus Sentinel data.*

Both methods find the solar plant and the Expo site. Both miss most of the new mirror field at the solar park, where
the change is low in contrast. Write-up with sources: [`docs/research/CASE_STUDIES.md`](docs/research/CASE_STUDIES.md). A before/after
slider is not published (see the case-study write-up).

### Reproduce the real-data results

```bash
pip install -e ".[geo,fetch,test,figures]"
python -m sat_change fetch-oscd                                           # OSCD, about 513 MB
for seed in 42 43 44; do python -m sat_change experiment-train --config configs/baseline.json --seed $seed; done
for seed in 42 43 44; do python -m sat_change experiment-train --config configs/pair_dense_t01.json --seed $seed; done
# about 70 minutes on 2 CPU cores
python -m sat_change experiment-eval --config configs/pair_dense_t01.json --seeds 42 43 44        # validation scenes only
python -m sat_change case-studies --fetch                                  # UAE sites
python -m sat_change tables --check                                  # tables match the result files
```

`experiment-eval` never opens a test file unless `--split test` is given, and it records every test pass in
`docs/data/v2_test_ledger.json`.

## Frozen pretrained encoder with a supervised head (v3)

The v2 results above show the self-supervised network losing to a plain colour difference. v3 asks a different
question: does a **supervised** model built on a public pretrained encoder beat the best simple baseline? The encoder is
the SSL4EO-S12 ResNet-50 (13 Sentinel-2 bands, CC-BY-4.0 weights), kept frozen. A small head (about 0.4 million
parameters) is trained on the OSCD masks of the 14 development scenes. Every method is cut with one threshold rule fitted
on development scenes only, the 10 test scenes were scored once, and the success rule was fixed beforehand.

<!-- v2:foundation_table file=foundation_results.json split=test -->
| Method | Pooled F1 | Mean scene F1 | AUROC | PR-AUC | Oracle F1 (upper bound) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Colour difference, raw values (the bar) | 0.329 | 0.219 | 0.760 | 0.291 | 0.332 |
| Colour difference, shared stretch | 0.261 | 0.219 | 0.738 | 0.214 | 0.271 |
| Frozen SSL4EO-S12 encoder + head | 0.528 ± 0.015 | 0.412 ± 0.012 | 0.890 ± 0.009 | 0.552 ± 0.008 | 0.552 ± 0.003 |
| Same architecture, random encoder weights | 0.390 ± 0.006 | 0.328 ± 0.006 | 0.865 ± 0.006 | 0.410 ± 0.017 | 0.442 ± 0.005 |
<!-- /v2 -->

The pretrained head's interval against the raw colour difference stays above zero for all three seeds. The gain over a
random-weight encoder is clear on the development scenes but not provable on the test scenes. Details, caveats and the
development results are in [docs/research/FOUNDATION_RESULTS.md](docs/research/FOUNDATION_RESULTS.md); the plan is in
[docs/research/FOUNDATION_PLAN.md](docs/research/FOUNDATION_PLAN.md).

```bash
python -m sat_change fetch-oscd --supervised                       # 13 bands + development-scene masks (about 2 GB)
python -m sat_change fit-head --config configs/head_ssl4eo.json --variant pretrained    # about 50 minutes on 2 CPU cores
python -m sat_change fit-head --config configs/head_ssl4eo.json --variant random        # the ablation
python -m sat_change eval-head --config configs/head_ssl4eo.json --split dev            # development scores, no test scene
python -m sat_change eval-head --config configs/head_ssl4eo.json --split test           # the single test pass
python -m sat_change export-head --config configs/head_ssl4eo.json                      # package one head for release
```

`notebooks/kaggle_fit_head.ipynb` runs the same commands on a GPU notebook. Future work: Prithvi-EO-2.0 as a second
encoder, fine-tuning the encoder, and other labelled Sentinel-2 change datasets if a clearly licensed one appears.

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

Requires Python 3.10 or newer. CPU is enough.

```bash
pip install -e ".[geo,test,lint,dashboard]"

# Smoke test: 2 epochs on 8 synthetic scenes, about a minute on CPU
python -m sat_change demo --synthetic

# Held-out synthetic experiment (a few minutes on CPU); writes docs/data/synthetic_results.json
python -m sat_change reproduce
python -m sat_change tables       # regenerates the README table from that file

# Interactive dashboard at http://localhost:8501
python -m sat_change dashboard
```

Running `python -m sat_change demo` on its own (without `--synthetic`) uses `data/real` when it holds image pairs and masks, and
generates synthetic data otherwise.

### Run change detection on your own pair

```bash
python -m sat_change predict \
  --before before.tif --after after.tif \
  --checkpoint outputs/demo/best.pt \
  --output outputs/change.tif
```

This writes the score map, a binary mask (`change_mask.tif`), and a JSON summary. Use `--threshold` to set a fixed
threshold instead of Otsu.

## Data layout

Imagery is `C × H × W`, as `.npy` or `.tif`/`.tiff`. Images with the same scene key and different dates form a pair.
The scene key is the filename with its trailing date removed. Within a scene, the earliest and latest acquisitions form
the before/after pair. Anything inside a `masks/` folder is ground truth and is never used as imagery.

```text
data/real/
  vegas/
    images/vegas_2023-03-31.tif
    images/vegas_2023-09-07.tif
    masks/vegas.tif        # optional, for evaluation
```

Sentinel-2 L2A bands `B02, B03, B04, B08` at 10 m are the expected inputs. Reflectance can be `0..1` or Sentinel's
integer scale (`0..10000`).

## Real satellite data

`python -m sat_change fetch-sentinel2` downloads Sentinel-2 L2A surface reflectance from Microsoft Planetary Computer. It needs
no account or API key, and it co-registers both dates onto one 10 m UTM grid. Install the extras first with
`pip install -e ".[fetch]"`.

```bash
python -m sat_change fetch-sentinel2 \
  --center=-115.2,36.1 \
  --size 6 \
  --before 2023-01-01/2023-03-31 \
  --after 2023-08-01/2023-10-31 \
  --scene vegas \
  --output data/real \
  --cloud-max 25 \
  --limit 3 \
  --mask path/to/change_mask.tif
```

| Option | Meaning |
| --- | --- |
| `--center` | AOI centre as `lon,lat`. Use the `=` form for negative longitudes. |
| `--size` | AOI side length in km. |
| `--before`, `--after` | Acquisition windows as ISO date ranges. |
| `--scene` | Scene key used in all output filenames. |
| `--cloud-max` | Maximum scene-level cloud cover for candidate acquisitions. |
| `--limit` | Acquisitions to median-composite per window. Clouds, shadows and nodata are excluded (SCL mask). |
| `--mask` | Optional ground-truth change mask (GeoTIFF), written for evaluation. |

Without a mask you can still inspect the score maps, but IoU, F1 and AUROC are not computed.

Two things to know when fetching, both found on the UAE case studies:

- **Pairs that straddle January 2022.** Sentinel-2 images processed with baseline 04.00 or later store every value
  1000 higher. The script removes that offset, so both dates share one scale. Before this fix such a pair looked
  changed everywhere.
- **Bright ground and the cloud mask.** `--limit` composites exclude pixels that Sentinel-2's scene classification
  calls cloud or shadow. Over pale sand, bright roofs and mirror fields it is often wrong (31% of one Dubai image was
  discarded). Pass `--no-scl` for such scenes and rely on `--cloud-max` and the median instead.

To export the same inputs from Google Earth Engine instead, filter `COPERNICUS/S2_SR_HARMONIZED` by area, date and
cloud cover, mask clouds, make one composite per window, reproject both to the same grid, and name the files with the
scene key and window date.

## Methodology

Two augmented views of the same patch are positives. All other samples in the batch are negatives. Pretraining never
sees before/after pairs, so it learns from single images. Augmentations are flips, rotations, mild gain and bias
jitter, noise and blur, which keep spatial structure. At inference, the two dates are scaled with one shared stretch,
their features are compared with cosine distance at three scales. The scales are upsampled and averaged, and Otsu thresholding gives a
label-free mask.

**Evaluation caveats:** the held-out split is by scene, not by patch, which avoids spatial leakage. Each scene's
threshold is chosen by Otsu on that scene's own scores, so no label is used. Thresholds fitted on a separate validation
region would be more honest for deployment. Report precision-recall curves as well as F1, because changed pixels are
rare.

## Engineering trade-offs

- **Small CNN instead of a large pretrained backbone:** it trains on a CPU and keeps dense feature stages. A larger
  model might transfer better, at the cost of compute and pretrained-weight assumptions.
- **Self-supervised instead of supervised:** no annotation is needed. The price is a threshold-sensitive anomaly score,
  not a calibrated class probability.
- **Tiled inference with overlap:** the network runs tile by tile, which bounds memory per forward pass. Both input
  scenes are still loaded in full, and overlap adds runtime.
- **Shared stretch at inference, per-image stretch in training:** pretraining sees single photos, so each is
  stretched on its own. Scoring a pair uses one stretch for both dates, which is what fixed the original failure. The
  mismatch between the two did not hurt on the synthetic scenes, but training on shared-stretch pairs is untested.
- **AdamW with cosine decay:** a stable default for contrastive training. It is not tuned for any particular biome.

## v2: what was done, and what is next

The work order was [`docs/research/V2_PLAN.md`](docs/research/V2_PLAN.md), followed by the improvement loop in
[`docs/research/V2_MODEL_IMPROVEMENT.md`](docs/research/V2_MODEL_IMPROVEMENT.md).

Done:

- **Real-data test** on OSCD with a validation-fitted threshold and a ledger of test passes.
- **Local case studies** on three UAE sites, with sources for each change.
- **Better decision threshold.** A threshold fitted on validation scenes replaces per-scene Otsu for the benchmark.
- **Six improvement experiments,** each with its hypothesis written down before the run.
- **Two fixes to the Sentinel-2 fetch script** (see "Real satellite data").

Not done yet:

- **Fix the farmland failure.** Pretrain on more unlabelled pairs that include fields in different seasons, and
  add a farmland scene to validation. That needs a fresh test set, because the current one has now been looked at.
- **Harder synthetic test.** Add seasonal lighting shifts, clouds, small misregistration and sensor noise. On the
  current synthetic scenes a colour difference scores perfectly.
- **More baselines and a bigger evaluation.** Add NDVI/NDBI/NDWI differences and a small supervised U-Net trained on
  the same scenes, and build a larger, more varied validation and test set.
- **The untested experiments** listed at the end of [`docs/research/V2_EXPERIMENTS.md`](docs/research/V2_EXPERIMENTS.md).
- **Demo.** The dashboard exists. A before/after slider with the marks on top, as on the case-study page, would make it
  easier to show.

## Where this approach could beat labelled imagery

None of this has been shown yet. The supervised comparison has not been run, and today the label-free network loses to
a colour difference. These are the conditions under which the label-free approach has a real chance, each with a test
that would confirm or reject it.

1. **Scale of unlabelled data.** Change labels are scarce (OSCD has 24 pairs), but unlabelled Sentinel-2 is not. Pretraining
   on thousands of pairs across climates and seasons is where a supervised model on 9 scenes cannot follow.
   *Test:* plot score against number of pretraining pairs, against a U-Net trained on the same 9 labelled scenes.
2. **Few labels, or none, in the target region.** A supervised model trained on cities can fail on a desert or
   farmland site with no labels. A label-free model can be pretrained on the target region itself.
   *Test:* train on OSCD cities, evaluate on the UAE sites with labels drawn by hand, against pretraining on UAE imagery.
3. **Learning what not to call change.** The pair loss already helps. Pretraining with matched pairs across seasons,
   haze and small misregistration could teach the network to ignore crops and lighting, the exact failure seen here.
   *Test:* add farmland to validation, then check whether the three failing scenes recover.
4. **Fine-tuning on a few labels.** Pretrained features plus a small head on 5 to 10 labelled scenes often beat training from
   scratch on the same labels. *Test:* the same labelled scenes, pretrained versus random initialisation.
5. **Label noise and annotator bias.** OSCD marks urban change only, so a supervised model learns that definition. A label-free
   score ranks all change and could be thresholded for other uses. *Test:* this needs a benchmark with other change types.

Until the supervised baseline exists, "better than labelled imagery" stays a hypothesis.

## Limitations

This is a research baseline, not an operational product.

- On real data (OSCD test scenes) the improved network does not beat a plain colour difference overall, and the
  original network is far below it. See "Results on real data (v2)".
- It marks seasonal change in farmland as change. On three of ten test scenes it ranks pixels worse than guessing.
- The real-data evaluation is small: ten test scenes and five validation scenes, all labelled for urban change only.
- On synthetic scenes every method is near perfect, so those results say nothing about real accuracy.
- The validation-fitted thresholds come from Level-1C imagery (OSCD). `fetch_sentinel2.py` downloads Level-2A. The
  UAE case studies apply the thresholds across that gap and are not scored.
- The model outputs a binary change mask. It does not identify the type of change.
- Inputs must already be co-registered at pixel level. Misalignment produces false positives.
- `sat_change.training.pretrain` does not read manifests or splits. The benchmark split is enforced by the folder layout that
  `python -m sat_change fetch-oscd` writes; the synthetic held-out split is set up by `python -m sat_change reproduce`.
- `best.pt` is the checkpoint with the lowest training loss. It is not chosen on held-out data.
- Pretraining uses every image under the data root, including scenes you later evaluate on, unless you split them
  as the benchmark and reproduction commands do.

## Tests and lint

```bash
pip install -e ".[geo,test,lint,dashboard]"
ruff check .
mypy
python -m pytest -q --cov=sat_change
```

CI runs lint, type check and tests (with a coverage floor) on every push and pull request, on Python 3.10 and 3.12 (`.github/workflows/ci.yml`). The suite has 83
tests, including an end-to-end run on tiny synthetic data that finishes in a few seconds on a CPU, checks that
the generated tables match the committed results, and checks that every v2 result table
matches its result file and that no scene sits in two splits.

## Dashboard

`python -m sat_change dashboard` lets you choose a method: a trained checkpoint from `outputs/` (a self-supervised encoder or a v3
head, which needs 13-band input), or a plain colour difference that needs no model. Upload a before/after pair (`.npy` or GeoTIFF),
and optionally upload a mask. It shows the inputs, the dense change heatmap, the binary mask, the threshold and the
changed fraction. With a mask, it also shows IoU, F1, precision, recall and AUROC. GeoTIFF inputs with CRS metadata
get a map of changed pixels and GeoTIFF downloads. The dashboard runs locally only, and is not hosted.

## Project layout

```text
src/sat_change/
  data/          loading, splitting and writing imagery and masks
    io, scenes (benchmark splits), pairs (training pairs), oscd, sentinel2, synthetic
  models/        networks and scorers; no training code
    encoder, checkpoint (load a checkpoint), inference (tiled scoring), baselines (colour differences)
  training/      fits weights
    pretrain (self-supervised), experiment (one config, one seed)
  evaluation/    metrics, thresholds, comparisons, reports
    metrics, protocol, postprocess, experiment, single, tables, figures, summary
  __main__.py    the single command line: python -m sat_change <command>
  dashboard.py   Streamlit page (thin layer over detect.py)
  detect.py      checkpoint + two images -> score, mask, metrics (used by the dashboard and tests)
  predict.py, demo.py, reproduce.py, case_studies.py, example_images.py, paths.py
configs/         one JSON file per experiment configuration
tests/           unit tests, the synthetic end-to-end test, the dashboard test and a layout test
docs/            README images (img/), result data the tables are generated from (data/),
                 and the experiment log, plan and case-study write-up (research/)
data/            local inputs (not tracked): benchmark, real, synthetic, reproduce
outputs/         local checkpoints and run logs (not tracked)
```

Imports run one way: `data` imports nothing from the other subpackages, `models` may import `data`, `training` and
`evaluation` may import `models` and `data`, and `training` and `evaluation` never import each other. A test enforces it.

Logic lives in `src/` so it can be imported and tested. Each command's options are shown by
`python -m sat_change <command> --help`.

## License

See `LICENSE`.
