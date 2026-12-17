# Frozen SSL4EO-S12 encoder with a supervised change head: results

Plan and decisions: `FOUNDATION_PLAN.md`. Raw numbers: `docs/data/foundation_results.json`. Every table below is
generated from that file by `python -m sat_change tables`.

## What was run

- **Encoder.** The SSL4EO-S12 ResNet-50 (MoCo, 13 Sentinel-2 bands), frozen. Weights are CC-BY-4.0.
- **Head.** 398,529 trainable parameters (a small decoder on the absolute feature differences at five scales); the
  frozen encoder has 23.5 million. It outputs a change probability per pixel.
- **Labels.** The head is supervised. It trains on the OSCD masks of the development scenes.
- **Data.** OSCD, 24 Sentinel-2 pairs. The 14 development scenes are the v2 train and validation scenes. The 10 test
  scenes are OSCD's official test scenes.
- **Training.** Scene-grouped 7-fold cross-validation on the development scenes, three seeds (42, 43, 44), then one final
  head per seed on all 14 development scenes. Locally on a CPU, 800 steps per head.
- **One threshold rule for every method.** On the development scenes each scene is cut at the pooled-F1-maximising
  threshold fitted on the other development scenes (leave one scene out). Heads are cut using out-of-fold scores, so no
  threshold is fitted on scenes its head trained on. For the test pass the threshold is fitted once on all 14 development
  scenes and applied unchanged. No method is post-processed.
- **The bar.** The raw colour difference on the four 10 m bands (B02, B03, B04, B08). It uses no labels except for its
  threshold.
- **Success rule, fixed before the test pass.** A head beats the bar only if the scene-resampled 95% interval of its
  pooled-F1 difference stays above zero for every seed.

## Development scenes (14), cross-validated

<!-- v2:foundation_table file=foundation_results.json split=dev -->
| Method | Pooled F1 | Mean scene F1 | AUROC | PR-AUC | Oracle F1 (upper bound) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Colour difference, raw values (the bar) | 0.214 | 0.179 | 0.760 | 0.145 | 0.223 |
| Colour difference, shared stretch | 0.187 | 0.204 | 0.752 | 0.123 | 0.202 |
| Frozen SSL4EO-S12 encoder + head | 0.367 ± 0.015 | 0.294 ± 0.006 | 0.839 ± 0.024 | 0.318 ± 0.022 | 0.371 ± 0.016 |
| Same architecture, random encoder weights | 0.223 ± 0.025 | 0.197 ± 0.009 | 0.797 ± 0.009 | 0.161 ± 0.020 | 0.229 ± 0.024 |
<!-- /v2 -->

<!-- v2:foundation_compare file=foundation_results.json split=dev -->
| Comparison | Pooled F1 difference [95% interval] | Verdict |
| --- | ---: | ---: |
| head_pretrained vs diff_raw | seed42: +0.137 [+0.066, +0.220]<br>seed43: +0.148 [+0.070, +0.225]<br>seed44: +0.174 [+0.112, +0.232] | better |
| head_pretrained vs diff_shared | seed42: +0.164 [+0.102, +0.229]<br>seed43: +0.174 [+0.081, +0.245]<br>seed44: +0.200 [+0.121, +0.254] | better |
| head_random vs diff_raw | seed42: +0.011 [-0.048, +0.075]<br>seed43: -0.023 [-0.108, +0.086]<br>seed44: +0.039 [-0.033, +0.111] | inconclusive |
| head_pretrained vs head_random | seed42: +0.126 [+0.067, +0.184]<br>seed43: +0.170 [+0.060, +0.230]<br>seed44: +0.135 [+0.043, +0.194] | better |
<!-- /v2 -->

## Test scenes (10), scored once

<!-- v2:foundation_table file=foundation_results.json split=test -->
| Method | Pooled F1 | Mean scene F1 | AUROC | PR-AUC | Oracle F1 (upper bound) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Colour difference, raw values (the bar) | 0.329 | 0.219 | 0.760 | 0.291 | 0.332 |
| Colour difference, shared stretch | 0.261 | 0.219 | 0.738 | 0.214 | 0.271 |
| Frozen SSL4EO-S12 encoder + head | 0.528 ± 0.015 | 0.412 ± 0.012 | 0.890 ± 0.009 | 0.552 ± 0.008 | 0.552 ± 0.003 |
| Same architecture, random encoder weights | 0.390 ± 0.006 | 0.328 ± 0.006 | 0.865 ± 0.006 | 0.410 ± 0.017 | 0.442 ± 0.005 |
<!-- /v2 -->

<!-- v2:foundation_compare file=foundation_results.json split=test -->
| Comparison | Pooled F1 difference [95% interval] | Verdict |
| --- | ---: | ---: |
| head_pretrained vs diff_raw | seed42: +0.215 [+0.137, +0.370]<br>seed43: +0.179 [+0.096, +0.346]<br>seed44: +0.204 [+0.122, +0.375] | better |
| head_pretrained vs diff_shared | seed42: +0.283 [+0.190, +0.376]<br>seed43: +0.246 [+0.152, +0.350]<br>seed44: +0.272 [+0.174, +0.380] | better |
| head_random vs diff_raw | seed42: +0.060 [-0.040, +0.164]<br>seed43: +0.053 [-0.062, +0.203]<br>seed44: +0.069 [-0.093, +0.233] | inconclusive |
| head_pretrained vs head_random | seed42: +0.155 [+0.036, +0.251]<br>seed43: +0.125 [-0.011, +0.232]<br>seed44: +0.135 [-0.039, +0.281] | inconclusive |
<!-- /v2 -->

Learned rows show the mean and standard deviation over three seeds. "Oracle F1" is the best F1 any single threshold
could reach on those scenes. It is an upper bound that uses the labels, not a result.

## What this shows

- **The pretrained head beats the bar.** On the test scenes its pooled F1 is about 0.53 against 0.33 for the raw colour
  difference. The interval stays above zero for all three seeds, and the head wins all 10 scenes in every seed. The gap
  is large, which is the kind a 10-scene test can resolve.
- **The bar reproduces.** Recomputed under the new rule, the raw colour difference scores 0.329 on the test scenes. v2
  reported 0.330 under its old rule, so the baseline did not move.
- **The threshold transfers.** The head's fixed-threshold F1 on the test scenes (0.53) is close to its oracle F1 (0.55),
  so the development-fitted cut is not what limits it.
- **Pretraining helps on the development scenes, not provably on the test scenes.** With random encoder weights the same
  head already reaches about 0.39 on test, and its interval against the bar straddles zero. The pretrained head is
  clearly better than the random one on the development scenes (all three seeds), but on the test scenes the interval
  excludes zero for seed 42 only. Do not read the test result as proof that pretraining is the cause of the gain.
- **Still weak in places.** The lowest test scenes are `valencia`, `saclay_w` and `norcia` (F1 below 0.2). It also
  beat the raw difference there, but a pooled score hides how poor those scenes remain.

## What this does not show

- **It is not an unsupervised result.** The head uses labels and 13 bands, and the bar uses four bands and labels only
  for its threshold. The comparison asks whether a supervised model on a pretrained encoder beats the best simple
  baseline. It does not show that self-supervised pretraining beats a pixel difference. The v2 self-supervised encoder
  scored 0.127 on the test scenes under the v2 protocol (not recomputed here).
- **Ten scenes, one dataset.** The scenes come from one benchmark of urban change. Nothing here says how the model behaves
  on another region, sensor or kind of change.
- **No tuning on the test scenes.** The configuration was fixed before the first out-of-fold run and was not changed
  afterwards. The development numbers are cross-validated but were seen during the work, so treat them as
  development-grade.
- **Code identity.** The run used an uncommitted working tree on top of commit `16fbdf6`, so the commit recorded in the
  results and the ledger carries a `+uncommitted` marker. The configuration file's SHA-256 is recorded in the results.
