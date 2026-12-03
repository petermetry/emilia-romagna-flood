# Explainer: the concepts behind each step

## Cloud-native EO in one paragraph

A **STAC** catalogue is a searchable index of scenes, with one JSON item per scene and one link per band
file. Each band is a **Cloud-Optimised GeoTIFF**: tiled internally, with overviews and the tile index at
the start of the file. GDAL can read just the tiles covering an area of interest with HTTP range
requests. `WarpedVRT` reprojects and resamples on the fly onto your grid. So you search with
`pystac-client`, then open the `href` with `rasterio` and read a window. No downloads, no SAFE archives.

*Likely question: "What would you change at continental scale?"* Use the same logic with `odc-stac` or
`stackstac` building lazy xarray/dask cubes, run on a cluster in the same cloud region as the data, and
write Zarr or COG outputs. Google Earth Engine is the managed alternative.

## The processing-baseline trap

ESA introduced a +1000 DN offset in L2A products from processing baseline 04.00 (25 Jan 2022), so that
negative reflectances could be stored. Mixing scenes from before and after that date without handling it
shifts reflectance by 0.1, enough to turn MNDWI from water to land. Archives differ: some keep the
offset, some remove it and set a flag. Always check.

## Water indices

* NDWI (green vs NIR): good for open water, but confuses built-up surfaces.
* MNDWI (green vs SWIR1): water absorbs SWIR strongly, so it separates water from soil and buildings
  better. This is the workhorse here.
* AWEIsh: designed to suppress shadows.
* Turbid water raises green and red reflectance, and shallow water over vegetation raises NIR. Both push
  the indices toward land, which is why omission (missed flood) dominates.

## Otsu

Otsu's method picks the threshold that maximises the between-class variance of a histogram. It assumes two
modes of comparable size. Here land is 95% of the pixels, so the threshold is pulled into the water mode
(0.08 instead of 0), and Otsu misses more turbid water than the fixed threshold does.

## Weak supervision and why it collapsed

If the labels are "MNDWI > 0.35 → water, MNDWI < −0.35 → land", any classifier can reproduce them
perfectly with one split on MNDWI, so it learns nothing about the ambiguous middle. The model's
cross-validated agreement with its labels was 1.000. That's a warning sign, not a success. A classifier
can't be more informed than its labels.

## Human-in-the-loop labels

The 99 training points were sampled only from the ambiguous MNDWI range and labelled by eye. Model
selection (feature set, label weight) used repeated 5-fold CV **on those points only**. The reference
sample was used exactly once, at the end. The best configuration agreed with the hand labels 75.1% of the
time, against 74.7% for MNDWI > 0: no real gain. Two likely reasons: 99 points is very little
information for the hardest pixels, and some labels in that zone are themselves uncertain (mixed 20 m
pixels).

## Design-based accuracy assessment

* **Why sample at all?** Reporting the map's pixel count as the "flood area" ignores misclassification.
  A probability sample with reference labels gives *unbiased* area and accuracy estimates with confidence
  intervals (Olofsson et al. 2014).
* **Stratification:** rare classes (flood is about 3% of the area) need targeted sampling, or a random
  sample of 200 contains about 6 flood points. The strata here came from agreement between methods,
  which concentrates points where the methods disagree.
* **Estimators:** because the strata aren't the classes of any single map, Stehman (2014) ratio
  estimators are used. Each sample point is weighted by `N_h / n_h`, the number of pixels it represents.
* **Lesson:** one omission found in the huge "no flood" stratum represents about 22 km². Omission
  errors hide in the largest stratum, so put a buffer stratum around mapped water.
* **Unbiasedness test:** `test_stratified_estimators_recover_known_truth` simulates populations, samples
  them and checks that the area estimator averages to the truth.
