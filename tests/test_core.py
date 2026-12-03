import numpy as np
import pandas as pd
import pytest

from emiliaflood import assess, features, stac, water


def test_reflectance_offset_rule():
    dn = np.array([0, 1000, 1500], dtype="uint16")
    harmonised = stac.reflectance(dn, {"s2:processing_baseline": "05.09", "earthsearch:boa_offset_applied": True})
    raw = stac.reflectance(dn, {"s2:processing_baseline": "05.09", "earthsearch:boa_offset_applied": False})
    old = stac.reflectance(dn, {"s2:processing_baseline": "03.01"})
    assert np.isnan(harmonised[0])                        # 0 is nodata
    assert harmonised[2] == pytest.approx(0.15)
    assert raw[2] == pytest.approx(0.05)                  # (1500 - 1000) / 10000
    assert old[1] == pytest.approx(0.10)


def test_otsu_separates_bimodal():
    rng = np.random.default_rng(0)
    land, wet = rng.normal(-0.5, 0.08, 5000), rng.normal(0.4, 0.08, 1000)
    t = features.otsu(np.concatenate([land, wet]))
    assert -0.35 < t < 0.25
    assert (land < t).mean() > 0.97 and (wet > t).mean() > 0.97


def test_indices_on_pure_water_and_vegetation():
    water_px = {"blue": 0.06, "green": 0.08, "red": 0.04, "nir": 0.02, "swir16": 0.01, "swir22": 0.005}
    veg_px = {"blue": 0.03, "green": 0.06, "red": 0.03, "nir": 0.40, "swir16": 0.20, "swir22": 0.10}
    w, v = features.indices(water_px), features.indices(veg_px)
    assert w["mndwi"] > 0.5 and w["ndwi"] > 0.5 and w["aweish"] > 0
    assert v["mndwi"] < -0.4 and v["ndvi"] > 0.8 and v["aweish"] < 0


def test_terrain_relative_elevation():
    dem = np.tile(np.linspace(0, 10, 50), (50, 1))
    t = features.terrain(dem, res_m=20, window_m=200)
    assert np.all(t["rel_elevation"] >= 0)
    assert t["slope"].mean() == pytest.approx(np.degrees(np.arctan((10 / 49) / 20)), rel=1e-3)


def test_weak_labels():
    ix = {"mndwi": np.array([0.6, -0.6, 0.0]), "ndwi": np.array([0.5, -0.5, 0.0]), "ndvi": np.array([0.0, 0.6, 0.1])}
    cfg = {"weak_water": {"mndwi_min": 0.35, "ndwi_min": 0.25}, "weak_land": {"mndwi_max": -0.35, "ndvi_min": 0.15}}
    assert list(water.weak_labels(ix, np.ones(3, bool), cfg)) == [1, 0, -1]


def test_strata_from_maps():
    a = np.array([[1, 0, 1, 0]], bool)
    b = np.array([[1, 0, 0, 0]], bool)
    valid = np.array([[1, 1, 1, 0]], bool)
    assert assess.strata_from_maps({"a": a, "b": b}, valid).tolist() == [[1, 0, 2, -1]]


def test_stratified_estimators_recover_known_truth():
    """Simulate a map/reference population, sample it by strata, and check the estimators are unbiased."""
    rng = np.random.default_rng(1)
    Nh = {"all_flood": 2000, "no_flood": 50000, "disagree": 3000}
    p_ref = {"all_flood": 0.9, "no_flood": 0.01, "disagree": 0.5}
    p_map = {"all_flood": 1.0, "no_flood": 0.0, "disagree": 0.5}
    # true population quantities
    true_ref = sum(Nh[h] * p_ref[h] for h in Nh)
    est = []
    for rep in range(300):
        rows = []
        for h, n in (("all_flood", 50), ("no_flood", 50), ("disagree", 100)):
            ref = rng.random(n) < p_ref[h]
            mp = rng.random(n) < p_map[h]
            rows += [{"stratum": h, "ref_flood": r, "m": m} for r, m in zip(ref, mp)]
        s = pd.DataFrame(rows)
        out = assess.evaluate(s, ["m"], Nh, pixel_area_km2=1.0)
        est.append(out.attrs["reference_flood_km2"])
    assert np.mean(est) == pytest.approx(true_ref, rel=0.05)
