# Satellite Change Detection with a Frozen Foundation Encoder

[![CI](https://github.com/inshal8717/Orbital-Change-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/inshal8717/Orbital-Change-Detection/actions/workflows/ci.yml)

This project focuses on detecting changes in urban areas using satellite imagery captured at different points in time. By comparing two Sentinel-2 satellite images of the same location, taken several months apart, the model identifies areas where changes have occurred, such as new buildings, roads, and construction. It uses a pre-trained neural network developed using a large collection of unlabelled Sentinel-2 satellite images (SSL4EO-S12). Rather than training the entire network from scratch, the project keeps the pre-trained model unchanged and trains only a small additional component, known as the change detection head, using labelled examples of urban changes. The current scope is limited to urban change detection, with other types of changes, such as deforestation and flooding, left for future investigation.

> **Status: a research project, tested on real data.** On the OSCD benchmark (24 Sentinel-2 scene pairs with change
> masks) the model reaches a pooled F1 of about **0.53** on the 10 test scenes, against **0.33** for the best plain
> colour difference. It beats the colour difference on every test scene, for all three training seeds. It is a
> **supervised** model that reads 13 bands, so it answers a different question from the earlier label-free version,
> which lost to the colour difference (see "Earlier versions"). It has not been tried on any other dataset. Every
> number below is on real data unless it is labelled synthetic.

## Why this approach (the short version)

**Why the project changed.** The first two versions trained a small network from scratch on unlabelled satellite
images, with no change labels at all. On real data that network lost to a plain colour difference: pooled test F1 0.185
against 0.330 (the first version scored 0.127). Six improvement experiments helped, but the cause was not something
tuning could fix. The network had little to learn from (9 training scenes plus the unlabelled imagery on hand), and its
training task, matching two views of one image, never told it which differences count as change. It also read seasonal
change in farmland as change. Details are under "Earlier versions".

**Why this approach.** Each part answers one of those problems:

1. **A public encoder instead of our own pretraining.** SSL4EO-S12 was trained by its authors on a very large
   collection of unlabelled Sentinel-2 images, far more than this project could collect or train on without a large GPU.
   Reusing it gives us that scale for free.
2. **A small supervised head instead of a label-free score.** Labels are the missing signal. They tell the model what
   counts as change, and with them the model learns to ignore things like seasons and lighting.
3. **A frozen encoder instead of fine-tuning.** Only 398,529 parameters are trained, against 23.5 million in the encoder.
   That overfits less on 14 labelled scenes, trains on a CPU in about 50 minutes, and keeps the experiment simple enough
   to check.
4. **One fair test.** Every method uses one threshold rule, the settings and the success rule were fixed before the 10
   test scenes were scored, and the test pass ran once.

**What was given up.** It is no longer label-free, and it needs all 13 Sentinel-2 bands. The result answers a different
question from the earlier work: does a supervised model on a pretrained encoder beat the best simple baseline? It does
(0.53 against 0.33). It does not show that self-supervised pretraining beats a pixel difference, and with random encoder
weights the same head already scores 0.39, so part of the gain comes from the head and the labels rather than from
pretraining.

**Not chosen, for now.** Pretraining a larger network ourselves on more unlabelled imagery would still lack a change
signal and needs cloud GPUs. Fine-tuning the encoder needs more labelled scenes than OSCD offers. A newer geospatial
model such as Prithvi-EO-2.0 is future work.

## What the project does and how to run it

**Task.** Input: two co-registered Sentinel-2 images (all 13 bands, B1 to B12) of one place at two dates. Output: a
per-pixel change probability map and a binary change mask. It says *where* something changed, not *what*.

**How it works.**

1. **Encode.** Both dates go through the same frozen SSL4EO-S12 ResNet-50. It turns each image into feature maps at
   five scales, from fine detail to a coarse overview. Nothing in the encoder is trained here.
2. **Compare.** The head takes the absolute difference of the before and after features at each scale. Where the
   features differ, something may have changed.
3. **Decide.** A small decoder merges the five scales from coarse to fine into one change probability per pixel. A
   threshold, fitted on the development scenes only, turns the probability into a mask.

**How to run it** (Python 3.10+, CPU is enough for everything below):

| Goal | Command | Time |
| --- | --- | --- |
| Check the install on synthetic data | `pip install -e ".[geo,test,lint,dashboard]"` then `python -m sat_change demo --synthetic` | ~1 min |
| Try the model on a before/after pair | `python -m sat_change dashboard`, pick a head checkpoint, upload two 13-band images | seconds |
| Reproduce the real-data results | see "Reproduce the real-data results" below | ~50 min per variant |
| Interactive dashboard | `python -m sat_change dashboard` | - |
| HTTP API for scripts or a frontend | `pip install -e ".[geo,api]"`, then `SAT_CHECKPOINT=outputs/release/head_ssl4eo_seed44.pt SAT_API_KEYS=<your key> python -m uvicorn --factory sat_change.api:create_app --port 8000` | seconds to start |
| API in Docker | `docker build -f Dockerfile.api -t sat-change-api .`, then the run line in the Dockerfile's header | minutes to build |

A trained head checkpoint is needed for your own pair. Train one with `fit-head`, or download the released head file
(a small `.pt`, about 1.6 MB, attached to a GitHub Release, never stored in git) and place it under `outputs/` (for the API, the path goes in `SAT_CHECKPOINT`). Details of the API, its keys and limits are under "API" below. The
encoder weights are downloaded on first use and checked against a pinned SHA-256. Checkpoints are not stored in the
repository.

**Result in one line:** a frozen pretrained encoder with a small supervised head scores pooled F1 0.53 on 10 real test
scenes, a gain of about 0.2 over the best colour difference. Use it as a research baseline, not a product.

## Results on real data: OSCD, real Sentinel-2 imagery

The [OSCD benchmark](docs/research/DATA_SOURCES.md) has 24 scenes. 14 are development scenes (used for training the head,
choosing the threshold and cross-validation) and 10 are the official test scenes. The 10 test scenes were scored once,
with settings fixed beforehand, and the pass is recorded in `docs/data/v2_test_ledger.json`. Every method is cut with the
same threshold rule: the threshold that maximises pooled F1 on the development scenes, applied unchanged to the test
scenes, with no post-processing. Learned rows show the mean and standard deviation over three seeds (42, 43, 44).

<!-- v2:foundation_table file=foundation_results.json split=test -->
| Method | Pooled F1 | Mean scene F1 | AUROC | PR-AUC | Oracle F1 (upper bound) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Colour difference, raw values (the bar) | 0.329 | 0.219 | 0.760 | 0.291 | 0.332 |
| Colour difference, shared stretch | 0.261 | 0.219 | 0.738 | 0.214 | 0.271 |
| Frozen SSL4EO-S12 encoder + head | 0.528 ± 0.015 | 0.412 ± 0.012 | 0.890 ± 0.009 | 0.552 ± 0.008 | 0.552 ± 0.003 |
| Same architecture, random encoder weights | 0.390 ± 0.006 | 0.328 ± 0.006 | 0.865 ± 0.006 | 0.410 ± 0.017 | 0.442 ± 0.005 |
<!-- /v2 -->

How to read it: pooled F1 counts all test pixels together and was the measure fixed before testing. AUROC and PR-AUC
score how well a method ranks truly changed pixels above unchanged ones, with no threshold. "Oracle F1" is the best F1
any single threshold could reach on those scenes. It uses the labels, so it is an upper bound, not a result. The
"bar" is the raw colour difference on four bands, the strongest simple baseline from the earlier version.

<!-- v2:foundation_compare file=foundation_results.json split=test -->
| Comparison | Pooled F1 difference [95% interval] | Verdict |
| --- | ---: | ---: |
| head_pretrained vs diff_raw | seed42: +0.215 [+0.137, +0.370]<br>seed43: +0.179 [+0.096, +0.346]<br>seed44: +0.204 [+0.122, +0.375] | better |
| head_pretrained vs diff_shared | seed42: +0.283 [+0.190, +0.376]<br>seed43: +0.246 [+0.152, +0.350]<br>seed44: +0.272 [+0.174, +0.380] | better |
| head_random vs diff_raw | seed42: +0.060 [-0.040, +0.164]<br>seed43: +0.053 [-0.062, +0.203]<br>seed44: +0.069 [-0.093, +0.233] | inconclusive |
| head_pretrained vs head_random | seed42: +0.155 [+0.036, +0.251]<br>seed43: +0.125 [-0.011, +0.232]<br>seed44: +0.135 [-0.039, +0.281] | inconclusive |
<!-- /v2 -->

The success rule was written down before the test pass: the model beats the bar only if the scene-resampled 95%
interval of its pooled-F1 difference stays above zero for every seed. It does (first row).

What this shows:

1. **The pretrained head beats the best colour difference.** Pooled F1 is about 0.53 against 0.33, the interval is above
   zero for all three seeds, and the head wins all 10 test scenes in every seed. The gap is large, which is the kind a
   10-scene test can resolve.
2. **The baseline did not move.** Recomputed under the new threshold rule the raw colour difference scores 0.329. The
   earlier version reported 0.330 under its own rule.
3. **The threshold is not what limits it.** The head's fixed-threshold F1 (0.53) is close to its oracle F1 (0.55), so
   the threshold fitted on development scenes transfers to the test scenes.
4. **Pretraining helps on the development scenes, but this test cannot prove it.** With random encoder weights the same
   head already reaches 0.39 on test, and its interval against the bar straddles zero. On the 14 development scenes
   the pretrained head beats the random one for all three seeds (+0.126, +0.170, +0.135, all intervals above zero),
   but on the test scenes the interval excludes zero for seed 42 only. Do not read the test result as proof that
   pretraining causes the gain.

Per-scene F1 on the test scenes, averaged over the three seeds (the head wins all ten):

| Scene | Colour difference (raw) | Frozen encoder + head |
| --- | ---: | ---: |
| lasvegas | 0.62 | 0.70 |
| montpellier | 0.47 | 0.59 |
| chongqing | 0.08 | 0.55 |
| milano | 0.18 | 0.49 |
| brasilia | 0.18 | 0.48 |
| rio | 0.24 | 0.49 |
| dubai | 0.29 | 0.37 |
| norcia | 0.06 | 0.20 |
| saclay_w | 0.03 | 0.18 |
| valencia | 0.03 | 0.08 |

The development results (14 scenes, 7-fold cross-validation, scored with the same rule) and full caveats are in
[`docs/research/FOUNDATION_RESULTS.md`](docs/research/FOUNDATION_RESULTS.md). The working plan, decisions and
risks are in [`docs/research/FOUNDATION_PLAN.md`](docs/research/FOUNDATION_PLAN.md).

### What this does not show

These limit what you should conclude. Read them before quoting the 0.53.

1. **It is not an unsupervised result.** The head is trained with labels and reads 13 bands. The bar uses four bands
   and labels only for its threshold. The experiment asks whether a supervised model on a pretrained encoder beats the
   best simple baseline. It does not show that self-supervised pretraining beats a pixel difference.
2. **Ten test scenes, one dataset.** OSCD covers urban change only. Nothing here says how the model behaves in another
   region, with another sensor or for another kind of change. A ten-scene test resolves large gaps and not small ones.
3. **Some scenes stay poor.** `valencia`, `saclay_w` and `norcia` score F1 below 0.2. The head still beat the colour
   difference there, but a pooled score hides how weak those scenes remain.
4. **Not compared with published methods.** The comparison is against this project's own baselines under one
   protocol. No published OSCD model was rerun here, and published numbers use other protocols.
5. **Code identity.** The test pass ran on an uncommitted working tree on top of commit `16fbdf6`, so the commit
   recorded in the results and the ledger carries a `+uncommitted` marker. The configuration file's SHA-256 is recorded
   in the results and checked before any test pass.
6. **No tuning on the test scenes.** The configuration was fixed before the first out-of-fold run and never changed. The
   development numbers are cross-validated but were seen during the work, so treat them as development-grade.

### Reproduce the real-data results

```bash
pip install -e ".[geo,fetch,test,figures]"
python -m sat_change fetch-oscd --supervised                      # 13 bands + development-scene masks, about 2 GB
python -m sat_change fit-head --config configs/head_ssl4eo.json --variant pretrained   # ~50 min on 2 CPU cores
python -m sat_change fit-head --config configs/head_ssl4eo.json --variant random       # the random-weight ablation
python -m sat_change eval-head --config configs/head_ssl4eo.json --split dev           # development scores, no test scene
python -m sat_change eval-head --config configs/head_ssl4eo.json --split test          # the single test pass
python -m sat_change tables --check                               # tables match the result files
python -m sat_change export-head --config configs/head_ssl4eo.json                     # package one head for release
```

`eval-head --split test` refuses to run if the configuration changed since the development run, and records every test
pass in `docs/data/v2_test_ledger.json`. A second pass needs a written reason. `notebooks/kaggle_fit_head.ipynb` runs the
same commands on a GPU notebook; it has not been run.

## Architecture

```mermaid
flowchart LR
    A[Before image<br/>13 Sentinel-2 bands] --> E1[Frozen SSL4EO-S12<br/>ResNet-50]
    B[After image<br/>13 Sentinel-2 bands] --> E2[Same frozen encoder]
    E1 --> F[Features at 5 scales<br/>strides 2 4 8 16 32]
    E2 --> F
    F --> D[Absolute difference<br/>per scale]
    D --> H[Change head<br/>1x1 reduce, coarse-to-fine merge]
    H --> P[Change probability per pixel]
    P --> T[Threshold fitted on<br/>development scenes]
    T --> M[Change mask and score map]
```

- **Encoder (frozen, 23.5 million parameters).** SSL4EO-S12 ResNet-50, trained by the dataset's authors with MoCo
  self-supervision on unlabelled Sentinel-2 images (13 bands). Weights are CC-BY-4.0, loaded with `weights_only=True`
  and a pinned SHA-256. Input is the raw digital numbers divided by 10 000, with no mean or standard deviation.
- **Head (trained, 398,529 parameters).** A 1×1 convolution with batch norm reduces each scale's feature difference
  (64, 256, 512, 1024 and 2048 channels) to one width. The scales are merged from coarse to fine by upsampling, adding
  and refining, and one convolution gives a logit per pixel.
- **Training.** The encoder features are computed once per scene and cached. The head trains on random aligned
  128 px crops with a weighted cross-entropy plus Dice loss (positive weight 10), 800 steps, batch 8, AdamW with
  weight decay 1e-4 and learning rate 1e-3. There is no image-space augmentation.
- **Ablation.** The same architecture with random encoder weights, to see how much the pretraining adds.

## Quick start

Requires Python 3.10 or newer. CPU is enough.

```bash
pip install -e ".[geo,test,lint,dashboard]"

# Smoke test on synthetic data, about a minute on CPU (checks that the code runs, not accuracy)
python -m sat_change demo --synthetic

# Interactive dashboard at http://localhost:8501
python -m sat_change dashboard
```

### Run change detection on your own pair

The dashboard is the way to run the head on your own images. Put a head checkpoint under `outputs/`, start the
dashboard, choose "Trained checkpoint" and upload the before and after files. The two images must be registered at pixel
level and carry all 13 bands in this order:

`B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B10, B11, B12`

as `.npy` or GeoTIFF, with Sentinel-2 L1C digital numbers (the scale OSCD uses and the encoder was trained on). The
dashboard shows the change probability map, the mask and the threshold. If you also upload a mask it reports IoU, F1,
precision, recall and AUROC. Without a checkpoint you can still choose "Colour difference (no model)".

The same code is available from Python through `sat_change.detect.run_detection` and
`sat_change.models.checkpoint.load_detector`. The older `predict` command only works with a v2 self-supervised
checkpoint, not a head.

## Data layout

OSCD is downloaded by `python -m sat_change fetch-oscd --supervised`, which writes the benchmark under `data/benchmark13`
(not tracked): 13-band before and after images and a change mask for every scene, in three folders. `train` and `val`
together are the 14 development scenes, and `test` holds the 10 official test scenes, which only the single test pass
reads. The scene split is fixed in `docs/data/splits_v2.json`, and a test checks that no scene sits in two splits.
Imagery is `C × H × W` as `.npy` or `.tif`/`.tiff`, and the two dates of a scene are its earliest and latest images.
Anything in a `masks/` folder is ground truth and is never used as imagery.

```text
data/benchmark13/
  train/<scene>/images/<scene>_<YYYYMMDD>.npy   # 13 bands, two dates per scene
  train/<scene>/masks/<scene>.npy               # 0 = unchanged, 1 = changed
  val/...                                       # same layout
  test/...                                      # same layout, scored once
data/pretrained/resnet50_sentinel2_all_moco-df8b932e.pth   # encoder weights, downloaded and hash-checked on first use
```

## Methodology

**Threshold rule (one for every method).** On the development scenes each scene is cut at the pooled-F1-maximising
threshold fitted on the other development scenes (leave one scene out). Heads are cut using out-of-fold scores, so no
threshold is fitted on scenes its own head trained on. For the test pass the threshold is fitted once on all 14
development scenes and applied unchanged. No method is post-processed.

**Cross-validation.** Seven folds, grouped by scene so that no scene appears in both training and scoring of one head, with
three seeds, then one final head per seed on all 14 development scenes for the test pass.

**Comparison rule.** Each comparison resamples scenes (2000 resamples) and reports a 95% interval of the pooled-F1
difference, per seed. Verdicts are "better" (interval above zero), "worse" (below zero) or "inconclusive".

**Release choice.** The head offered for release is the seed with the highest development pooled F1 (seed 44), chosen
without looking at the test scenes.

## Engineering trade-offs

- **Frozen encoder, small head:** it trains on a CPU in about 2 minutes per fold and cannot forget what the encoder
  learned. The price is no adaptation of the encoder to this task. Fine-tuning would likely score higher on more data.
- **Supervised head instead of label-free scoring:** a much stronger score on this benchmark, but it needs masks, and
  it learns OSCD's definition of change, which is urban only.
- **ResNet-50 (SSL4EO-S12) instead of a newer geospatial model:** its weights are public, licensed CC-BY-4.0 and load
  through plain torchvision. Larger models such as Prithvi-EO-2.0 are future work.
- **Cached encoder features:** much faster training, but no image-space augmentation, which a larger run might want.
- **Absolute feature difference:** simple and symmetric. It does not know which image is before and which is after.
- **Whole-scene scoring up to about 2 million pixels,** tiled beyond that. A small scene is scored in one piece, as the
  head was fitted.

## Earlier versions

This repository started as a **self-supervised** change detector, which was the first two versions. They used a small
CNN trained on unlabelled before/after pairs and compared features by cosine distance. They are kept for the record
and are still runnable (`train`, `predict`, `experiment-train`, `experiment-eval`).

**v1, v2 on real data (OSCD, validation-fitted threshold, test scenes scored once):**

<!-- v2:test_combined file=v2_results_final.json base=v2_results.json -->
| Method | AUROC | PR-AUC | F1 | IoU | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 network, as originally built | 0.628 ± 0.005 | 0.075 ± 0.002 | 0.127 ± 0.003 | 0.068 ± 0.002 | 0.079 ± 0.003 | 0.330 ± 0.062 |
| Improved network (after the loop) | 0.785 ± 0.007 | 0.111 ± 0.004 | 0.185 ± 0.004 | 0.102 ± 0.002 | 0.125 ± 0.004 | 0.355 ± 0.002 |
| Improved scoring, untrained network | 0.694 ± 0.003 | 0.085 ± 0.003 | 0.155 ± 0.004 | 0.084 ± 0.002 | 0.092 ± 0.003 | 0.503 ± 0.021 |
| Colour difference, shared stretch | 0.738 | 0.214 | 0.270 | 0.156 | 0.261 | 0.278 |
| Colour difference, raw values | 0.760 | 0.291 | 0.330 | 0.197 | 0.442 | 0.263 |
<!-- /v2 -->

The label-free network did not beat a plain colour difference overall (pooled test F1 0.185 against 0.270 on the shared
stretch, 0.330 on raw values). It confused seasonal change in farmland with real change, and its validation scenes
were all cities, so tuning never saw that failure. These numbers use the earlier protocol (thresholds fitted on five
validation scenes) and were not rerun under the v3 rule, so compare them with the table above only as a rough guide. Earlier
figures in the repository (AUROC 0.98) were measured on training scenes and are withdrawn.

Records of that work: [`docs/research/V2_RESULTS.md`](docs/research/V2_RESULTS.md) (results and failure analysis),
[`docs/research/V2_EXPERIMENTS.md`](docs/research/V2_EXPERIMENTS.md) (every experiment, kept or discarded),
[`docs/research/V2_IMPROVEMENT_SUMMARY.md`](docs/research/V2_IMPROVEMENT_SUMMARY.md) and
[`docs/research/V2_PLAN.md`](docs/research/V2_PLAN.md). Three UAE case studies (Expo 2020, Al Dhafra solar plant, Mohammed
bin Rashid Al Maktoum Solar Park) were run with the v2 network, are unscored and are described in
[`docs/research/CASE_STUDIES.md`](docs/research/CASE_STUDIES.md).

The full README of that version is on the `satellite-pipeline-v2` branch.

## Real satellite data

`python -m sat_change fetch-sentinel2` downloads Sentinel-2 L2A surface reflectance (four 10 m bands, B02, B03, B04, B08)
from Microsoft Planetary Computer, with no account or API key. It was built for the earlier version and the case studies.
**It does not give the 13 bands the head needs**, and L2A is not the L1C data the encoder was trained on, so its output
cannot be used with the head without further work. Install with `pip install -e ".[fetch]"`.

Two things to know when fetching, both found on the UAE case studies:

- **Pairs that straddle January 2022.** Sentinel-2 images processed with baseline 04.00 or later store every value
  1000 higher. The script removes that offset, so both dates share one scale.
- **Bright ground and the cloud mask.** `--limit` composites exclude pixels that Sentinel-2's scene classification
  calls cloud or shadow. Over pale sand, bright roofs and mirror fields it is often wrong. Pass `--no-scl` for such
  scenes and rely on `--cloud-max` and the median instead.

## What is next

Not done yet:

- **Run it on a second labelled dataset.** Everything above rests on OSCD. A clearly licensed second Sentinel-2 change
  dataset would show whether the gain survives a new region and a new definition of change.
- **A larger test set and per-scene reporting.** Ten scenes resolve only large gaps. Weak scenes (valencia, saclay_w,
  norcia) deserve a closer look at what the head gets wrong.
- **Prithvi-EO-2.0 as a second encoder,** and fine-tuning the encoder instead of keeping it frozen.
- **Prove what the pretraining adds.** The random-weight head reaches 0.39 on test, and the test cannot separate it from
  the pretrained one. More test scenes, or a bigger development set, would settle it.
- **Compare with a published OSCD method** under the same protocol.
- **Deploy the API.** The HTTP service exists (see "API" below). Deploying it, and any frontend, is a separate step the
  project owner takes. Plan and open choices: [`docs/research/FASTAPI_PLAN.md`](docs/research/FASTAPI_PLAN.md).
- **A run history.** Recording each request in a database, and asynchronous jobs, are described in that plan as an
  optional second phase.
- **Docker images.** Both images (dashboard and API) are built by CI. Neither has been run as a container locally.

## Limitations

This is a research baseline, not an operational product.

- It is supervised and urban only: it learned OSCD's definition of change (new buildings, roads, construction). Other
  kinds of change are untested and may be missed or marked wrongly.
- The evidence is ten test scenes from one benchmark. Three of them stay below F1 0.2.
- Pretraining is not proven to be the cause of the gain on the test scenes (random-weight head: 0.39).
- The model needs all 13 Sentinel-2 L1C bands, registered to the pixel. Misalignment produces false marks.
- The output is a binary mask. It does not say what changed.
- Scenes above about 2 million pixels are scored tile by tile, which differs from how the head was fitted. Only the OSCD
  scenes have been scored.
- The Docker images and the Kaggle notebook have not been run as such. CI only builds the images.
- The released head should not be quoted for accuracy outside the OSCD setting. Encoder weights keep their CC-BY-4.0
  credit to the SSL4EO-S12 authors.

## Tests and lint

```bash
pip install -e ".[geo,test,lint,dashboard]"
ruff check .
mypy
python -m pytest -q --cov=sat_change
```

CI runs lint, type check and tests (with a coverage floor) on every push and pull request, on Python 3.10 and 3.12, and
builds the Docker image (`.github/workflows/ci.yml`). The suite has 141 tests. It includes an end-to-end run on tiny
synthetic data, checks that the generated result tables match the committed results, checks that no scene sits in two
splits, checks the import direction between subpackages, and tests the dashboard and the HTTP service.

## Dashboard

`python -m sat_change dashboard` lets you choose a method: a trained checkpoint from `outputs/` (a v3 head, which needs 13-band input,
or a v2 self-supervised encoder), or a plain colour difference that needs no model. Upload a before/after pair (`.npy` or
GeoTIFF), and optionally upload a mask. It shows the inputs, the change heatmap, the binary mask, the threshold and the
changed fraction. With a mask, it also shows IoU, F1, precision, recall and AUROC. GeoTIFF inputs with CRS metadata get
a map of changed pixels and GeoTIFF downloads. The dashboard runs locally only, and is not hosted.

## API

A small HTTP service runs the released head, for scripts, notebooks or a separate frontend. It adds no model logic: it
calls the same `detect.run_detection` as the dashboard, and returned scores are identical.

```bash
pip install -e ".[geo,api]"
SAT_CHECKPOINT=outputs/release/head_ssl4eo_seed44.pt SAT_API_KEYS=choose-a-long-random-key \
  python -m uvicorn --factory sat_change.api:create_app --port 8000

curl -H "X-API-Key: choose-a-long-random-key" -F before=@before.npy -F after=@after.npy localhost:8000/detect
curl -H "X-API-Key: ..." -F before=@before.npy -F after=@after.npy "localhost:8000/detect?output=mask" -o mask.png
```

| Endpoint | What it does |
| --- | --- |
| `GET /health` | `{"status": "ok"}`. Never needs a key |
| `GET /model` | Checkpoint SHA-256, default threshold, band order, pixel limit, release credits |
| `POST /detect` | Fields `before` and `after` (13-band `.npy` or GeoTIFF, Sentinel-2 L1C digital numbers), optional `threshold` (0 to 1). `?output=summary` (default, JSON), `mask` (PNG, 0 or 255) or `score` (float32 `.npy`, the change probability) |

Errors are JSON with a `detail` message: 401 missing or wrong key, 413 file or scene too large, 422 invalid input, 429 rate
limit, 503 another scene is being scored. Interactive docs are at `/docs`.

- **Keys.** `SAT_API_KEYS` takes one or more comma-separated keys. When it is set, `/model` and `/detect` need one in the
  `X-API-Key` header, checked before any upload is read. Without it the service runs open, so set it for any public
  deployment, and keep the keys in the host's secret store, never in the repository or the image.
- **Limits.** One scene is scored at a time. A scene is limited to `SAT_MAX_PIXELS` (default 2 000 000, about 2.9 GB of
  memory, so plan for a 4 GB host; 1 000 000 needs about 1.8 GB), a file to `SAT_MAX_UPLOAD_MB` (150), and each key to
  `SAT_RATE_PER_MINUTE` (20). Nothing uploaded is kept. A scoring takes about 2 s for a 0.3 Mpx scene and 9 s for 2 Mpx on two
  CPU cores.
- **Other settings.** `SAT_THREADS` caps torch threads and `SAT_CORS_ORIGINS` allows browser origins. A key placed in
  frontend code is visible to every visitor, so a public frontend should call the API through its own server.
- **Docker.** `docker build -f Dockerfile.api -t sat-change-api .` builds a CPU-only image with the encoder weights baked in.
  The head checkpoint is mounted at run time; the run line is in the Dockerfile's header.

## Project layout

```text
src/sat_change/
  data/          loading, splitting and writing imagery and masks
    io, scenes (benchmark splits), pairs (training pairs), oscd, sentinel2, synthetic
  models/         networks and scorers; no training code
    pretrained (SSL4EO-S12 encoder), head (change head), checkpoint (load a checkpoint), inference (tiled scoring),
    encoder (v2 network), baselines (colour differences)
  training/       fits weights
    fit_head (cross-validated head), features (cached encoder features), pretrain and experiment (v2, self-supervised)
  evaluation/     metrics, thresholds, comparisons, reports
    foundation (dev and test passes), protocol (threshold rule, intervals), metrics, postprocess,
    experiment, single, tables, figures, summary
  __main__.py    the single command line: python -m sat_change <command>
  dashboard.py   Streamlit page (thin layer over detect.py)
  detect.py      checkpoint + two images -> score, mask, metrics (used by the dashboard, the API and tests)
  api.py         FastAPI service (thin layer over detect.py)
  release.py     package a fitted head with its threshold and credits (export-head)
  predict.py, demo.py, reproduce.py, case_studies.py, example_images.py, paths.py
configs/         one JSON file per experiment configuration (head_ssl4eo.json is v3)
notebooks/       kaggle_fit_head.ipynb, the head fit on a GPU notebook
tests/           unit tests, the synthetic end-to-end test, the dashboard test and a layout test
docs/            README images (img/), result data the tables are generated from (data/),
                 and the plans, experiment log and write-ups (research/)
data/            local inputs and encoder weights (not tracked)
outputs/         local checkpoints and run logs (not tracked)
```

Imports run one way: `data` imports nothing from the other subpackages, `models` may import `data`, `training` and
`evaluation` may import `models` and `data`, and `training` and `evaluation` never import each other. A test enforces it.

Logic lives in `src/` so it can be imported and tested. Each command's options are shown by
`python -m sat_change <command> --help`.

## Credits and license

Code: see `LICENSE`. Encoder weights: SSL4EO-S12 (Wang et al., https://arxiv.org/abs/2211.07044), MoCo ResNet-50 on 13
Sentinel-2 bands, converted by TorchGeo, licence CC-BY-4.0. Data: the OSCD benchmark (Daudt et al., IGARSS 2018); terms
and citation in [`docs/research/DATA_SOURCES.md`](docs/research/DATA_SOURCES.md). Contains modified Copernicus Sentinel data.
