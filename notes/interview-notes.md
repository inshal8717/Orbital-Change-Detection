# Project notes

Talking points for this project. Every claim points to something in the repository, so you can show it.

## The 30-second version

Satellites photograph the same place again and again. I wanted a system that marks what changed between two photos
without thousands of hand-labelled examples. I trained a small neural network on unlabelled Sentinel-2 images, then
compared how it describes the before and after photos.

On synthetic scenes it looked excellent, but those scenes were too easy. When I tested on a real benchmark (OSCD, 24
Sentinel-2 pairs) with a threshold fitted on separate validation scenes, the original network was clearly worse than a
plain colour difference. I improved it with experiments that I wrote down before running them, and it got better. It
still does not beat the colour difference overall, because it reads seasonal change on farmland as change. I report
that as the result.

## What to show

1. `python scripts/demo.py --synthetic`: the whole pipeline in about a minute (synthetic data, pipeline check only).
2. The real-data table in the README, and `docs/research/V2_RESULTS.md` for per-scene results and failure pictures.
3. `docs/research/V2_EXPERIMENTS.md`: every experiment, kept or discarded, with its hypothesis written first.
4. `docs/case-studies.html`: before/after slider for three UAE sites (not scored; there is no pixel ground truth).
5. CI and `pytest`: lint, type check, coverage, and the tests that check the README tables against the result files.

## Things I can explain

- **Why my first numbers were wrong.** The AUROC 0.98 was measured on the training scenes. It is withdrawn. Check
  what data a result was measured on before believing it.
- **Why synthetic results say nothing about real accuracy.** The changes are flat, bright patches and every method,
  including a colour difference, scores near 1.0.
- **The evaluation protocol.** Scene-level split (9 train, 5 validation, 10 test). The threshold is fitted on
  validation only. Test scenes are scored once per configuration, and a ledger (`docs/data/v2_test_ledger.json`) refuses
  a second look without a written reason. Train masks are never opened.
- **What the baselines are.** The colour difference is the per-pixel distance between the two images, before any
  network. It is the bar a learned method has to clear.
- **What ground truth I have.** OSCD's hand-drawn change masks, urban change only, 10 test scenes. Nothing for other
  kinds of change.

## The result

Real data, OSCD test scenes, all pixels pooled, three seeds per network:

| Method | AUROC | F1 |
| --- | ---: | ---: |
| v1 network, as originally built | 0.628 | 0.127 |
| Improved network (v2) | 0.785 | 0.185 |
| Colour difference, shared stretch | 0.738 | 0.270 |
| Colour difference, raw values | 0.760 | 0.330 |

Averaged per scene the improved network is ahead (F1 0.273 against 0.241). On three scenes with farmland it marks
seasonal crop change as change, and those false marks decide the pooled score. Validation held only cities, so it never
showed this.

## Why the network loses

Contrastive pretraining does not teach which differences count as change, only nine training scenes are used, and
seasonal farmland is misread. The README section "Why the trained model underperforms the simple baselines" has the
list. One cause is a hypothesis I have not tested (the benchmark labels large, bright urban changes that a colour
difference captures well).

## What I would do next

1. Add a supervised U-Net trained on the same scenes, plus NDVI/NDBI/NDWI difference baselines. Until the supervised
   baseline exists, "label-free is better than labelled" is a hypothesis, not a result.
2. Pretrain on many more unlabelled pairs that include farmland in different seasons, and add farmland to validation.
   That needs a fresh test set, because the current one has now been looked at.
3. Try the untested ideas in `docs/research/V2_EXPERIMENTS.md`.

## Limits to state up front

- Ten test scenes, urban change only.
- The model outputs a mask, not the type of change.
- Inputs must be co-registered at pixel level.
- The UAE case studies apply thresholds fitted on Level-1C imagery to Level-2A imagery and are not scored.
