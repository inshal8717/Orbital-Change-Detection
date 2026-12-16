# Method

How the change detector works, and why it was built this way. The short version is in the [README](../../README.md).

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

## Methodology

Two augmented views of the same patch are positives. All other samples in the batch are negatives. Pretraining never
sees before/after pairs, so it learns from single images. Augmentations are flips, rotations, mild gain and bias
jitter, noise and blur, which keep spatial structure. At inference, the two dates are scaled with one shared stretch,
their features are compared with cosine distance at three scales. The scales are upsampled and averaged, and Otsu
thresholding gives a label-free mask.

v2 adds a second, also label-free loss that matches the same patch at two dates, so the network learns to ignore
differences that do not matter.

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

## The shared-stretch fix

The code used to stretch each photo's brightness using that photo's own percentiles (`normalize_reflectance`). A
large change in one photo shifts its stretch, so the whole scene looked different from the other photo. Both dates now
share one stretch (`normalize_pair`, used by `score_pair`). The same trained weights went from AUROC 0.491 to 0.999 on
the synthetic scenes with no retraining. `stretch="per_photo"` keeps the old behaviour so that comparison stays
reproducible.
