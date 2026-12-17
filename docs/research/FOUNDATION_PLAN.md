# Foundation-encoder plan (v3)

Branch: `foundation-encoder`, now the default branch (branched from the old default, now `satellite-pipeline-v2`). Written 2026-12-17.
Status: Steps 0 to 5 done and Steps 7 to 10 built. The gate passed (see `FOUNDATION_RESULTS.md`). Step 6 (publishing weights) and Step 8 (hosting) are the user's.

This file is the working plan for a Claude Code session that has no memory of the conversation that produced it.
Read it fully before touching code. Tick boxes and extend the decision log as work proceeds. Do not widen scope.

## 0. Working rules

- Never read test-scene masks or score test scenes while developing. The single test pass happens in Step 5 and is
  recorded in `docs/data/v2_test_ledger.json`.
- Never commit to the default branch (`foundation-encoder`). Work on a new branch and open a PR into it.
- Before every commit: `ruff check .`, `mypy`, `pytest --cov` (CI floor is 55%). Commit only when the user asks.
- Load third-party weights only with `torch.load(..., weights_only=True)` from a pinned file with a recorded SHA-256.
  Never use `trust_remote_code`.
- Steps marked **[USER]** need the user's own accounts (Kaggle, GitHub Releases, a hosting account). Prepare everything
  they need, then stop and say what they must do.
- Report negative results as plainly as positive ones.

## 1. Goal and success rule

**Goal.** Test whether a pretrained Sentinel-2 encoder (SSL4EO-S12 ResNet-50) with a small supervised change head
beats the raw colour-difference baseline on held-out OSCD scenes. If it does, release the weights and build a testing
demo around them. If it does not, document the result and keep the classical pipeline as the deployable tool.

**Bar.** The raw colour difference (`diff_raw`). Its v2 pooled test F1 was 0.330 under the old rule (threshold fitted
on 5 validation scenes). Do not hard-code that number: Step 4 recomputes it under the new threshold rule.

**What counts as beating the bar.** The pooled F1 of the head minus that of `diff_raw`, resampled over scenes
(`protocol.compare`), has a 95% interval whose lower bound is above zero, for each of seeds 42, 43 and 44.
Report AUROC and PR-AUC beside F1 so the verdict does not hinge on one threshold, and report an oracle best-threshold
F1 labelled as an upper bound, never as a result.

**What the test can resolve.** Ten test scenes can show a large gap, not a small one. Say so in the results.

| Outcome | Meaning | Action |
|---|---|---|
| Interval above zero for every seed | Head beats the baseline | Steps 6 to 8 |
| Interval straddles zero for any seed | Inconclusive | Report it; do not deploy the head as "better" |
| Interval below zero for every seed | Baseline wins | Report it; ship the classical pipeline |

## 2. Decisions made

| Decision | Choice | Why |
|---|---|---|
| Bar to beat | Raw colour difference | Hardest baseline measured |
| "Beats" | Scene-resampled 95% interval above zero | Pooled F1 alone is too noisy at 10 scenes |
| Encoder | SSL4EO-S12 ResNet-50, MoCo, all-bands weights, CC-BY-4.0 | Sentinel-2-native, CNN, light to host |
| Encoder training | Frozen first. Fine-tuning only as a later ablation | 9 labelled training scenes overfit easily |
| Head | Small supervised Siamese decoder on feature differences | Gives a probability output |
| Training compute | Free Kaggle GPU notebook, thin front end over this package | No local GPU |
| Evaluation data | OSCD only | No other hand-labelled Sentinel-2 urban set with a clear licence was found |
| Extra data | TERRA-CD only as optional training data later | Labels come from an automatic classifier and its licence is not stated |
| Threshold rule | One rule for every method, fitted out-of-fold on the 14 development scenes, frozen before test | Keeps the comparison equally rigorous |
| Deployment | Testing demo only. FastAPI is optional and last | Personal project, no real users |
| Prithvi-EO-2.0 | Mentioned as future work only | Six-band 30 m input and a 600M-parameter model |
| Image-space augmentation | None. The frozen encoder runs once per scene; the head trains on random 128 px crops of the cached feature maps | Makes cross-validation feasible on a CPU. A flip or colour jitter would need the encoder to run every step |
| Post-processing | None for any method | Equal treatment; v2's small-component filter is not applied |
| Where training ran | Locally on CPU; the Kaggle notebook is optional | Encoding takes about 1 s per scene and a head step 0.16 s, so no GPU is needed |
| Hyperparameters | Fixed in `configs/head_ssl4eo.json` before the first out-of-fold run (file SHA-256 starts `b6a047ee`) | Any later change must be logged below, and the dev phase rerun |

## 3. Open items (verify, do not assume)

- [x] Band order and normalisation. Read from TorchGeo's `ResNet50_Weights.SENTINEL2_ALL_MOCO` (version 0.10.1): 13
      channels B1 to B12 with B8A after B8, top-of-atmosphere, digital numbers divided by 10 000, no mean or standard
      deviation. Weights file `resnet50_sentinel2_all_moco-df8b932e.pth` at revision `da4f3c9d`, SHA-256 `df8b932e...`
      (the file name carries the first eight hex digits). It loads into a torchvision ResNet-50 with a 13-channel stem;
      only the unused classifier layer is missing.
- [x] OSCD's rectified folders hold all 13 bands on one common grid as uint16 digital numbers (checked on `dubai`).
- [ ] Whether a Kaggle notebook can reach the Hugging Face mirror used by `oscd.py`. Untested; only matters if the
      notebook is used.
- [x] Hyperparameters fixed before any out-of-fold run (see the decision log). Change log: none yet.
- [ ] Hosting limits (memory, upload size) of the chosen free host.

## 4. Target layout

Today every module sits in one flat `src/sat_change/` folder, so data, model, training and evaluation code are
mixed. Separate them into four subpackages. The user-facing commands do not change.

```
src/sat_change/
  data/         what goes in: loading and splitting
    io.py              (io.py)
    scenes.py          (benchmark.py: scenes and splits)
    pairs.py           (data.py: training pairs)
    oscd.py            (oscd.py)
    sentinel2.py       (sentinel2.py)
    synthetic.py       (synthetic.py)
  models/       networks and scorers; no training code
    encoder.py         (model.py: SatelliteEncoder)
    checkpoint.py      (runtime.py: load_model)
    inference.py       (runtime.py: tiling and score_pair)
    baselines.py       (baselines.py: colour differences)
    pretrained.py      NEW: SSL4EO-S12 ResNet-50 loader and band mapping
    head.py            NEW: Siamese change head
  training/     fits weights
    pretrain.py        (train.py)
    experiment.py      (experiment_train.py)
    fit_head.py        NEW
  evaluation/   scores and compares
    metrics.py, protocol.py, postprocess.py   (unchanged names)
    experiment.py      (experiment_eval.py)
    single.py          (evaluate.py)
    tables.py, figures.py, summary.py
  __main__.py, paths.py                       entry point and paths
  dashboard.py, detect.py, predict.py         interface layer
  demo.py, reproduce.py, case_studies.py, example_images.py
```

Dependency rule, enforced by a test that scans imports:

- `data` imports nothing from the other three.
- `models` may import `data`.
- `training` may import `data` and `models`.
- `evaluation` may import `data` and `models`, never `training`.
- The top level may import anything.

## 5. Steps

### Step 0: separate the packages (pure move, no behaviour change)
- [x] `git mv` modules per section 4; fix imports; update `__main__.py` command targets.
- [x] Add the import-direction test (`tests/test_layout.py`).
- [x] Update `docs/research/*.md` and README paths that name moved modules.
- [x] Acceptance (met: 82 existing tests pass, `tables --check` passes, `reproduce` matches the committed synthetic results to 1e-6): ruff, mypy and all tests pass; `python -m sat_change tables --check` passes; every command in
      `--help` still works; `reproduce` on synthetic data matches `docs/data/synthetic_results.json`.

### Step 1: data
- [x] Extend the OSCD loader to keep all 13 Sentinel-2 bands (it keeps B02, B03, B04, B08 today) in the band order
      the weights expect.
- [x] Write masks for the development training scenes. Today train scenes get no mask on disk so that pretraining
      cannot see a label. Keep the v2 path unchanged: put supervised masks behind an explicit option and a separate
      output folder.
- [x] Per-band scaling matches the weights' training (`models/pretrained.prepare`: divide by 10 000).
- [x] Acceptance met: `fetch-oscd --supervised` wrote `data/benchmark13` (24 scenes, 13 bands, masks for all splits;
      14 development scenes = 6.5 M pixels, 2.3% changed); band order is asserted against the weights' order in a test;
      SHA-256 checks still enforced. Test masks sit on disk there but dev code reads only train and val.

### Step 2: model
- [x] `models/pretrained.py`: load the ResNet-50 weights (pinned file, SHA-256, `weights_only=True`), return
      multi-scale feature maps (stem, then stages 1 to 4) for any input size.
- [x] `models/head.py`: for each scale take the absolute difference of before and after features, decode with
      upsampling and skip connections to one logit per pixel.
- [x] Random-weight encoder option, for the ablation "does pretraining help".
- [x] Acceptance: shape tests with random weights and no download; one optional test with the real weights, skipped
      when offline.

### Step 3: training
- [x] `training/fit_head.py`, command `fit-head`. Frozen encoder, random 128 px crops of cached feature maps (no
      image-space augmentation, see section 2), weighted binary cross-entropy plus Dice.
- [x] Scene-grouped 7-fold over the 14 development scenes, seeds 42, 43, 44, out-of-fold score maps, then one final
      head on all 14. Runs: `outputs/head/head_ssl4eo/<variant>/seed<seed>/`.
- [x] Same pipeline with a random-weight encoder as the ablation (`--variant random`).
- [x] Resumable: finished folds and cached features are skipped.
- [x] Thin notebook `notebooks/kaggle_fit_head.ipynb` (optional; the run was done locally on CPU). **[USER]** only if
      they want to rerun on a GPU.
- [x] Acceptance met: end-to-end run on tiny synthetic scenes in `tests/test_fit_head.py`.

### Step 4: development evaluation (no test scenes)
- [x] (`evaluation/foundation.py`, command `eval-head --split dev`) Apply the threshold rule to every method from out-of-fold scores: `diff_raw`, `diff_shared`, trained head,
      random-weight head. Also keep the v2 self-supervised encoder as a reference row.
- [x] The config and the success rule are in `configs/head_ssl4eo.json`. Instead of a commit (the user asked for no commits), the
      dev phase records the config's SHA-256 and `eval-head --split test` refuses to run if it changed.
- [x] Acceptance: a development table with pooled F1, per-scene spread, AUROC, PR-AUC and the oracle row, generated
      from a results JSON by `tables`, not typed by hand.

### Step 5: test pass and gate
- [x] One test pass, recorded in the ledger. A second pass needs an explicit reason.
- [x] Apply the section 1 outcome table. Write `docs/research/FOUNDATION_RESULTS.md` with the verdict, the
      resolution limit of 10 scenes, and the worst scenes.
- [x] Stop and report to the user before Step 6.

### Step 6: release (only if the gate passed) **[USER]**
- [x] `export-head` writes `outputs/release/head_ssl4eo_seed44.pt` (seed chosen from the development results) with the
      threshold and metadata: encoder source, licence, SHA-256, config hash, commit.
- [ ] **[USER]** Upload that file to a GitHub Release. Weights never go in git.
- [x] The CC-BY-4.0 credit for the SSL4EO-S12 weights is in the release metadata, the README and the results note.

### Step 7: integrate
- [x] `detect.py` and the dashboard load a trained head (`load_detector`) or run the colour difference.
- [x] The classical method stays selectable as the fallback ("Colour difference (no model)").

### Step 8: testing demo **[USER]**
- [x] `Dockerfile` for the dashboard and a CI job that builds it. **Not built here**: this workspace has no Docker
      daemon, so CI is its first real check.
- [ ] **[USER]** Host on a free CPU service after checking its current limits (section 3), with their own account.

### Step 9 (optional): FastAPI
- [ ] A thin HTTP wrapper around `run_detection`, only for learning and for decoupling the UI from the model.
      Not needed for the testing demo. Deferred by the user until the model is finished.

### Step 10: documentation
- [x] README has a v3 section and status note. Prithvi-EO-2.0 is in its future-work line; TERRA-CD is in section 7 here.

## 5b. Hyperparameter change log

None. `configs/head_ssl4eo.json` is unchanged since before the first out-of-fold run.

## 6. Risks

- **Optimistic thresholds.** A head's threshold must come from out-of-fold scores. Fitting it on scenes the head
  trained on inflates results.
- **Ten test scenes.** Small gaps will read as inconclusive. That is an honest outcome.
- **Class imbalance.** Changed pixels are a small share of each scene, so weight the loss and report precision and
  recall, not accuracy.
- **Label access.** Supervised training breaks the v2 rule that training scenes have no masks. Keep the two paths
  separate so the v2 results stay reproducible.
- **Session limits.** Free notebooks disconnect. Make every run resumable.
- **Licences.** Check the OSCD mirror and each weights file before redistributing anything.

## 7. Future work

- Prithvi-EO-2.0 as a comparison encoder (six Sentinel-2 bands at 30 m, up to 600M parameters).
- Fine-tuning the encoder, once the frozen result is known.
- TERRA-CD as extra training data, with its noisy labels stated.
- Other labelled Sentinel-2 change datasets, if a clearly licensed one appears.
