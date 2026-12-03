# Mapping the May 2023 Emilia-Romagna flood from Sentinel-2, and measuring honestly how well it worked

On 16–17 May 2023, after a second extreme rainfall event in two weeks, rivers across Romagna breached
their levees. Six days later Sentinel-2 caught the lower plain around Conselice, Lugo and Bagnacavallo
under clear skies. This project maps the flood from that scene with four methods, from a one-line
threshold to a classifier trained with hand-labelled points. It then measures each method's accuracy and
the flooded area with a **design-based accuracy assessment** (stratified random sample, photo-interpreted
reference labels, Stehman/Olofsson estimators with confidence intervals).

![Overview](results/figures/fig1_overview.png)

## Key results

| Method | Overall acc. | User's acc. (flood) | Producer's acc. (flood) | F1 | Mapped flood |
|---|---|---|---|---:|---:|
| **MNDWI > 0** | **0.972 ± 0.019** | 0.855 ± 0.032 | **0.740 ± 0.189** | **0.79** | 72.8 km² |
| MNDWI Otsu (0.08) | 0.970 ± 0.019 | 0.884 ± 0.034 | 0.686 ± 0.176 | 0.77 | 64.7 km² |
| GBM, weak labels | 0.968 ± 0.019 | **0.921 ± 0.038** | 0.618 ± 0.159 | 0.74 | 57.6 km² |
| GBM, weak + 99 hand labels | 0.952 ± 0.026 | 0.664 ± 0.166 | 0.688 ± 0.176 | 0.68 | 84.0 km² |

± 1 standard error. The sample-based estimate of the true flooded area (standing water that wasn't water
before the event) is **84.5 ± 42.6 km²** (95% CI) inside the 37 × 31 km study area. Another 45 km² is
permanent water (lagoons, basins, canals).

What the numbers say:

* **The simplest method wins.** A fixed MNDWI > 0 threshold has the best overall accuracy and F1. Every
  method finds open floodwater, and what separates them is turbid, shallow water and flooded fields,
  which no spectral rule fully captures at 20 m.
* **Weak supervision collapsed to a threshold.** Training labels made from confident rules are perfectly
  separable (cross-validated agreement 1.000), so the classifier learned one more threshold. It is the most
  precise method (92% of what it maps is flood) but misses the most (finds only 62%).
* **Hand labels didn't rescue it.** Adding 99 hand-labelled points from the ambiguous zone, with feature
  set and weight tuned by cross-validation *on those points only* ([tuning](results/training/tuning.csv)),
  improved agreement on the training points from 0.71 to 0.75, which only matches the plain threshold
  (0.75). On the independent sample it trades misses for false alarms. Its mapped area happens to match
  the sample estimate, but pixel by pixel it's worse. With this little label information, the extra model
  complexity isn't worth it.
* **Omission dominates the uncertainty.** A single missed patch of turbid water among the 50 points in the
  2.7-million-pixel "no method says flood" stratum carries ~22 km² of weight. That's why producer's
  accuracy and area have wide intervals. The next sampling round should add a buffer stratum around mapped
  water, where misses concentrate.
* **Physically plausible:** every method puts flooding in the lowest ground of the Copernicus DEM
  (Fig. 3). The importance analysis shows the hand-label model relies on red-edge and pre-event SWIR,
  that is, on vegetation *and* change.

![Accuracy](results/figures/fig5_accuracy.png)

## Data (all open, streamed, nothing downloaded whole)

* **Sentinel-2 L2A** from the [Element 84 Earth Search](https://earth-search.aws.element84.com/v1) STAC
  catalogue (Cloud-Optimised GeoTIFFs on AWS). The post-event scene is `S2A_32TQQ_20230523`, cloud-free over
  the AOI. Four clear pre-event scenes (Feb–Apr 2023) define permanent water (water in ≥50% of clear
  observations) and a median "before" composite.
* **Copernicus DEM GLO-30**, public COGs on AWS.
* Windowed HTTP range reads fetch only the internal tiles over the AOI. The cached result for 10 bands +
  SCL, 4 pre-event scenes and the DEM is about 150 MB, against several GB of full scenes.

## Method

1. **Cloud-native ingest** ([`stac.py`](src/emiliaflood/stac.py)): STAC search, `WarpedVRT` onto a common
   20 m UTM grid, SCL masking (cloud, shadow, cirrus, saturation), and **processing-baseline-aware
   reflectance**. Scenes from Jan 2022 on carry a +1000 DN offset, which this archive removes and flags
   (`earthsearch:boa_offset_applied`). The code reads the flag instead of assuming.
2. **Features:** NDWI, MNDWI, AWEIsh and NDVI; pre-event composite and change (ΔMNDWI, ΔSWIR); slope and
   height above the local minimum from the DEM.
3. **Water maps:** fixed MNDWI threshold, Otsu threshold, and a gradient-boosted classifier
   (`HistGradientBoosting`) trained on weak labels, then on weak plus hand labels.
   Flood = water now and not permanent water.
4. **Assessment** ([`assess.py`](src/emiliaflood/assess.py)): strata from agreement between methods (all
   say flood / none / disagree), 50/50/100 random points, frozen before evaluation. Labels come from blind
   photo-interpretation of SWIR-NIR-green chips, post- and pre-event side by side
   ([chips](docs/labels/), [labels](labels/reference_points.csv)). The estimators are Stehman (2014), valid
   for strata that aren't map classes.
5. **No leakage:** hand training points come from a different random draw, exclude reference points,
   and model selection never sees the reference sample.

![Methods](results/figures/fig2_methods.png)

| | |
|---|---|
| ![Terrain](results/figures/fig3_flood_vs_height.png) | ![Importance](results/figures/fig4_feature_importance.png) |

## Limitations

* **Reference labels come from the same imagery**, interpreted visually (one interpreter, 200 + 99
  points; 84% of the labels in the "methods disagree" stratum are marked low-confidence). They're independent of the
  algorithms but not of the sensor. Copernicus EMS rapid mapping (activation EMSR664) or aerial photos would
  be a stronger reference. Please review `labels/*.csv`: every label is one line, and changing it reruns
  the whole assessment.
* Optical imagery can't see water under dense canopy or clouds, and it captures one moment. Sentinel-1 SAR
  would add all-weather coverage and the days of peak extent.
* "Flood" here means standing water on 23 May. Saturated soil and mud left by receding water aren't
  counted.

## Reproduce

```bash
conda env create -f environment.yml && conda activate emiliaflood     # or: pip install -e ".[test]"
python -m emiliaflood                 # streams ~150 MB, ~3 min; then python -m emiliaflood --offline
python scripts/tune_human_model.py    # optional, ~10 min: model selection on the training points
pytest                                # 7 tests incl. a simulation check that the area estimator is unbiased
```

## References

Xu (2006) *IJRS* 27 (MNDWI) · Feyisa et al. (2014) *RSE* 140 (AWEI) · Otsu (1979) · Olofsson et al. (2014) *RSE* 148 ·
Stehman (2014) *IJRS* 35 · ESA Sentinel-2 L2A processing baseline 04.00 note (2022).
