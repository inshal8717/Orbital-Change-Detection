# Data layout and fetching real imagery

Input format, and how to download Sentinel-2 pairs. The short version is in the [README](../../README.md).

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

## Fetching Sentinel-2 imagery

`python -m sat_change fetch-sentinel2` downloads Sentinel-2 L2A surface reflectance from Microsoft Planetary Computer.
It needs no account or API key, and it co-registers both dates onto one 10 m UTM grid. Install the extras first with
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

For the labelled benchmark, `python -m sat_change fetch-oscd` downloads OSCD (about 513 MB) and writes the
train/validation/test folder layout. Sources for every dataset are listed in [`DATA_SOURCES.md`](DATA_SOURCES.md).
