# What is done, what is next, and where label-free could win

The short version is in the [README](../../README.md).

## v2: what was done, and what is next

The work order was [`V2_PLAN.md`](V2_PLAN.md), followed by the improvement loop in
[`V2_MODEL_IMPROVEMENT.md`](V2_MODEL_IMPROVEMENT.md).

Done:

- **Real-data test** on OSCD with a validation-fitted threshold and a ledger of test passes.
- **Local case studies** on three UAE sites, with sources for each change.
- **Better decision threshold.** A threshold fitted on validation scenes replaces per-scene Otsu for the benchmark.
- **Six improvement experiments,** each with its hypothesis written down before the run.
- **Two fixes to the Sentinel-2 fetch script** (see [`DATA_AND_FETCHING.md`](DATA_AND_FETCHING.md)).

Not done yet:

- **Fix the farmland failure.** Pretrain on more unlabelled pairs that include fields in different seasons, and
  add a farmland scene to validation. That needs a fresh test set, because the current one has now been looked at.
- **Harder synthetic test.** Add seasonal lighting shifts, clouds, small misregistration and sensor noise. On the
  current synthetic scenes a colour difference scores perfectly.
- **More baselines and a bigger evaluation.** Add NDVI/NDBI/NDWI differences and a small supervised U-Net trained on
  the same scenes, and build a larger, more varied validation and test set.
- **The untested experiments** listed at the end of [`V2_EXPERIMENTS.md`](V2_EXPERIMENTS.md).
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
