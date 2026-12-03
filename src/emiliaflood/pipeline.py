"""May 2023 Emilia-Romagna flood mapping from Sentinel-2, with a design-based accuracy assessment.

    python -m emiliaflood            # stream imagery, classify, draw the reference sample, assess
    python -m emiliaflood --offline  # reuse data/cache

If labels/reference_points.csv does not exist yet, the run stops after drawing the
sample and writing chip mosaics (docs/labels/) to photo-interpret.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge

from . import assess, features, plotting, stac, water


def ca_bundle():
    for p in (os.environ.get("GDAL_CURL_CA_BUNDLE"), os.environ.get("CURL_CA_BUNDLE"),
              os.path.expanduser("~/.ccr/ca-bundle.crt")):
        if p and os.path.exists(p):
            return p
    return None


def prepare(cfg: dict, cache: Path, offline: bool) -> tuple[dict, np.ndarray, dict, stac.Grid]:
    """Post-event stack, pre-event water frequency, DEM -> cached COGs."""
    grid = stac.make_grid(cfg["aoi"]["bbox"], cfg["aoi"]["crs"], cfg["aoi"]["resolution_m"])
    post_p, pre_p, dem_p = cache / "post_event.tif", cache / "pre_event_water.tif", cache / "dem.tif"
    if offline and all(p.exists() for p in (post_p, pre_p, dem_p)):
        post, grid = stac.load_stack(post_p)
        pre, _ = stac.load_stack(pre_p)
        dem, _ = stac.load_stack(dem_p)
        return post, post.pop("valid").astype(bool), pre | dem, grid
    s = cfg["stac"]
    with stac.gdal_env(ca_bundle()):
        post_item, = stac.get_items(s["url"], s["collection"], [s["post_event"]])
        print(f"Streaming {post_item.id} ({len(s['bands'])} bands) ...")
        post, valid = stac.load_scene(post_item, s["bands"], grid)
        post.pop("scl")
        stac.save_stack(post_p, post | {"valid": valid.astype("float32")}, grid)
        water_count = np.zeros(grid.shape, "float32")
        clear_count = np.zeros(grid.shape, "float32")
        stacks = {b: [] for b in s["pre_bands"]}
        for item in stac.get_items(s["url"], s["collection"], s["pre_event"]):
            print(f"Streaming pre-event {item.id} ...")
            d, v = stac.load_scene(item, s["pre_bands"], grid)
            wet = features.nd(d["green"], d["swir16"]) > 0
            water_count += (wet & v)
            clear_count += v
            for b in s["pre_bands"]:
                stacks[b].append(np.where(v, d[b], np.nan))
        freq = np.where(clear_count > 0, water_count / np.maximum(clear_count, 1), np.nan).astype("float32")
        pre = {"pre_water_freq": freq, "pre_clear_count": clear_count}
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN pixels
            for b in s["pre_bands"]:
                pre[f"pre_{b}"] = np.nanmedian(np.stack(stacks[b]), axis=0).astype("float32")
        stac.save_stack(pre_p, pre, grid)
        print("Reading Copernicus DEM GLO-30 ...")
        dem = {"elevation": read_dem(cfg, grid)}
        stac.save_stack(dem_p, dem, grid)
    return post, valid, pre | dem, grid


def read_dem(cfg: dict, grid: stac.Grid) -> np.ndarray:
    lon0, lat0, lon1, lat1 = cfg["aoi"]["bbox"]
    srcs = []
    for lat in range(int(np.floor(lat0)), int(np.floor(lat1)) + 1):
        for lon in range(int(np.floor(lon0)), int(np.floor(lon1)) + 1):
            url = cfg["dem"]["url"].format(lat=f"N{lat:02d}", lon=f"E{lon:03d}")
            srcs.append(rasterio.open(url))
    arr, transform = merge(srcs, bounds=(lon0 - 0.02, lat0 - 0.02, lon1 + 0.02, lat1 + 0.02))
    profile = {"driver": "GTiff", "height": arr.shape[1], "width": arr.shape[2], "count": 1, "dtype": arr.dtype,
               "crs": srcs[0].crs, "transform": transform}
    for s in srcs:
        s.close()
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / "emiliaflood_dem_mosaic.tif"
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(arr)
    out = stac.read_to_grid(str(tmp), grid)
    tmp.unlink(missing_ok=True)
    return out


def run(config_path: Path, offline: bool = False) -> dict:
    root = config_path.parent
    with open(config_path, "rb") as f:
        cfg = tomllib.load(f)
    cache, out, figs = root / "data" / "cache", root / "results", root / "results" / "figures"
    for p in (cache, out, figs):
        p.mkdir(parents=True, exist_ok=True)
    res = cfg["aoi"]["resolution_m"]
    px_km2 = (res / 1000) ** 2

    # 1. imagery -----------------------------------------------------------------
    post, valid, aux, grid = prepare(cfg, cache, offline)
    pre_freq = aux["pre_water_freq"]
    valid &= np.isfinite(pre_freq)
    permanent = valid & (pre_freq >= cfg["water"]["permanent_min_fraction"])
    ix = features.indices(post)
    terr = features.terrain(np.nan_to_num(aux["elevation"], nan=np.nanmedian(aux["elevation"])), res,
                            cfg["dem"]["relative_window_m"])
    print(f"Grid {grid.shape} at {res} m; valid {valid.mean():.1%}; permanent water {permanent.sum() * px_km2:.1f} km²")

    # 2. water maps ---------------------------------------------------------------
    wcfg = cfg["water"]
    water_maps, info = {}, {}
    water_maps["MNDWI > 0"] = water.threshold_map(ix["mndwi"], valid, wcfg["mndwi_fixed"])
    water_maps["MNDWI Otsu"], t_otsu = water.otsu_map(ix["mndwi"], valid)
    info["otsu_threshold"] = t_otsu
    labels = water.weak_labels(ix, valid, wcfg)
    info["weak_labels"] = {"water_px": int((labels == 1).sum()), "land_px": int((labels == 0).sum()),
                           "unlabelled_px": int(((labels == -1) & valid).sum())}
    spectral = {b: post[b] for b in cfg["stac"]["bands"]} | ix
    clf = {}
    print("Training GBM spectral on weak labels ...")
    r = water.train_predict("GBM weak labels", spectral, valid, labels, res, wcfg)
    water_maps["GBM weak labels"] = valid & (r.proba >= 0.5)
    clf["GBM weak labels"] = r

    # Human-in-the-loop model: weak labels + hand labels in the ambiguous zone,
    # with bi-temporal (change) and terrain features.
    pre_mndwi = features.nd(aux["pre_green"], aux["pre_swir16"])
    change = {"pre_nir": aux["pre_nir"], "pre_swir16": aux["pre_swir16"], "pre_mndwi": pre_mndwi,
              "d_mndwi": ix["mndwi"] - pre_mndwi, "d_swir16": post["swir16"] - aux["pre_swir16"]}
    train_path = root / cfg["training"]["labels"]
    if train_path.exists():
        tl = pd.read_csv(train_path)
        tp = pd.read_csv(out / "training" / "training_points.csv").merge(tl, on="point_id")
        tp["label"] = tp["post_water"]
        print(f"Training GBM + human labels ({len(tp)} hand-labelled points) ...")
        # feature set and weight chosen by CV on the training points only (scripts/tune_human_model.py)
        r = water.train_predict("GBM + human labels", spectral | change, valid, labels, res, wcfg,
                                human=tp[["row", "col", "label"]], human_weight=cfg["training"]["weight"])
        water_maps["GBM + human labels"] = valid & (r.proba >= 0.5)
        clf["GBM + human labels"] = r
        info["human_labels"] = {"n": int(len(tp)), "water": int(tp["label"].sum())}
    for name, r in clf.items():
        info[name] = {"cv_weak_accuracy": r.cv_weak_accuracy, "cv_weak_accuracy_sd": r.cv_weak_accuracy_sd,
                      "top_features": dict(list(r.importances.items())[:6])}
    flood_maps = {k: v & ~permanent for k, v in water_maps.items()}
    areas = {k: float(v.sum() * px_km2) for k, v in flood_maps.items()}
    for k, a in areas.items():
        print(f"  {k:22s} flood area {a:7.1f} km²")
    maps_dir = out / "maps"
    stac.save_stack(maps_dir / "flood_maps.tif", {k.replace(" ", "_"): v.astype("float32") for k, v in flood_maps.items()}
                    | {"permanent_water": permanent.astype("float32")}, grid)

    # 3. reference sample (strata and points are frozen once drawn) -------------------
    acfg = cfg["assessment"]
    adir = out / "assessment"
    adir.mkdir(parents=True, exist_ok=True)
    strata_path, sample_path = adir / "strata.tif", adir / "sample_points.csv"
    if strata_path.exists() and sample_path.exists():
        with rasterio.open(strata_path) as src:
            strata = src.read(1)
        sample = pd.read_csv(sample_path)[["point_id", "stratum", "row", "col", "lon", "lat"]]
    else:
        strata = assess.strata_from_maps(flood_maps, valid)
        stac.save_stack(strata_path, {"strata": strata.astype("float32")}, grid)
        sample = assess.draw_sample(strata, acfg["n_per_stratum"], acfg["seed"])
        x, y = grid.xy(sample["row"], sample["col"])
        from pyproj import Transformer
        lon, lat = Transformer.from_crs(grid.crs, "EPSG:4326", always_xy=True).transform(x, y)
        sample["lon"], sample["lat"] = np.round(lon, 6), np.round(lat, 6)
    Nh = assess.stratum_sizes(strata)
    for k, m in flood_maps.items():
        sample[k] = m[sample["row"], sample["col"]].astype(int)
    sample.to_csv(sample_path, index=False)
    labels_path = root / acfg["labels"]
    chip_dir = root / "docs" / "labels"
    if not (chip_dir / "chips_01.png").exists():
        plotting.label_chips(post, aux, sample, chip_dir, acfg["chip_px"], cfg["stac"]["pre_event"])

    # training points for the human-in-the-loop model: ambiguous pixels, disjoint from the reference sample
    tdir = out / "training"
    if not (tdir / "training_points.csv").exists():
        tcfg = cfg["training"]
        rng = np.random.default_rng(tcfg["seed"])
        pick = []
        for lo, hi in tcfg["mndwi_bins"]:                 # equal draws per MNDWI bin
            amb = valid & ~permanent & (ix["mndwi"] > lo) & (ix["mndwi"] <= hi)
            amb[sample["row"], sample["col"]] = False
            pick.append(rng.choice(np.flatnonzero(amb.ravel()), size=tcfg["n_points"] // len(tcfg["mndwi_bins"]),
                                   replace=False))
        pick = rng.permutation(np.concatenate(pick))
        r_, c_ = np.unravel_index(pick, amb.shape)
        tps = pd.DataFrame({"point_id": [f"T{i:03d}" for i in range(len(pick))], "row": r_, "col": c_})
        tdir.mkdir(parents=True, exist_ok=True)
        tps.to_csv(tdir / "training_points.csv", index=False)
        plotting.label_chips(post, aux, tps, chip_dir / "training", acfg["chip_px"], cfg["stac"]["pre_event"])

    summary = {"aoi": cfg["aoi"], "post_event": cfg["stac"]["post_event"], "valid_fraction": float(valid.mean()),
               "permanent_water_km2": float(permanent.sum() * px_km2), "flood_area_km2": areas,
               "strata_pixels": Nh, "info": info}

    # 4. accuracy assessment ------------------------------------------------------
    acc = None
    if labels_path.exists():
        lab = pd.read_csv(labels_path)
        s = sample.merge(lab[["point_id", "post_water", "pre_water", "confidence"]], on="point_id", how="inner")
        s.to_csv(adir / "sample_with_labels.csv", index=False)
        s["ref_flood"] = (s["post_water"] == 1) & (s["pre_water"] == 0)
        acc = assess.evaluate(s.reset_index(drop=True), list(flood_maps), Nh, px_km2)
        acc["mapped_flood_km2"] = acc["method"].map(areas)
        acc.to_csv(out / "assessment" / "accuracy.csv", index=False, float_format="%.4f")
        summary["accuracy"] = acc.to_dict(orient="records")
        summary["reference_flood_km2"] = acc.attrs["reference_flood_km2"]
        summary["reference_flood_km2_ci95"] = acc.attrs["reference_flood_km2_ci95"]
        summary["n_labelled"] = int(len(s))
        print(f"Reference flood area {acc.attrs['reference_flood_km2']:.1f} ± {acc.attrs['reference_flood_km2_ci95']:.1f} km² "
              f"(95% CI, n = {len(s)})")
        for _, r in acc.iterrows():
            print(f"  {r.method:22s} OA {r.overall_accuracy:.3f}  UA {r.users_accuracy:.3f}  "
                  f"PA {r.producers_accuracy:.3f}  F1 {r.f1:.3f}")
    else:
        print(f"No labels yet: photo-interpret {sample_path} using docs/labels/*.png, save as {labels_path}")

    # 5. figures -------------------------------------------------------------------
    print("Drawing figures ...")
    # show the method with the best F1 against the reference sample (MNDWI > 0 before labels exist)
    best = acc.sort_values("f1").iloc[-1]["method"] if acc is not None else "MNDWI > 0"
    summary["best_method"] = best
    plotting.overview(post, flood_maps[best], permanent, grid, figs / "fig1_overview.png", best)
    plotting.method_maps(post, flood_maps, permanent, figs / "fig2_methods.png")
    plotting.terrain_check(flood_maps, terr["rel_elevation"], valid, figs / "fig3_flood_vs_height.png")
    plotting.importance(clf, figs / "fig4_feature_importance.png")
    if acc is not None:
        plotting.accuracy_figure(acc, figs / "fig5_accuracy.png")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    write_summary_md(out, summary, acc)
    print(f"Done. Results in {out}")
    return summary


def write_summary_md(out: Path, s: dict, acc):
    L = ["# Results summary (auto-generated by `python -m emiliaflood`)", "",
         f"* Post-event scene: `{s['post_event']}` · valid (cloud-free) fraction of AOI: {s['valid_fraction']:.1%}",
         f"* Permanent water (water in ≥50% of clear pre-event scenes): {s['permanent_water_km2']:.1f} km²",
         f"* MNDWI Otsu threshold: {s['info']['otsu_threshold']:.3f}",
         f"* Weak labels: {s['info']['weak_labels']}", "", "## Mapped flood area", "",
         "| Method | Flood area (km²) |", "|---|---:|"]
    L += [f"| {k} | {v:.1f} |" for k, v in s["flood_area_km2"].items()]
    L += ["", "## Classifier agreement with its training labels (spatial-block CV) and permutation importance", ""]
    for k in [k for k in s["info"] if k.startswith("GBM")]:
        i = s["info"][k]
        L.append(f"* {k}: {i['cv_weak_accuracy']:.4f} ± {i['cv_weak_accuracy_sd']:.4f}; top features "
                 + ", ".join(f"{a} ({b:.3f})" for a, b in i["top_features"].items()))
    L += ["", "## Strata (pixels)", "", f"`{s['strata_pixels']}`"]
    if acc is not None:
        L += ["", f"## Accuracy (n = {s['n_labelled']} photo-interpreted points, stratified estimators ±1 SE)", "",
              "| Method | Overall acc. | User's acc. (flood) | Producer's acc. (flood) | F1 | Mapped area (km²) |",
              "|---|---|---|---|---:|---:|"]
        for _, r in acc.iterrows():
            L.append(f"| {r.method} | {r.overall_accuracy:.3f} ± {r.oa_se:.3f} | {r.users_accuracy:.3f} ± {r.ua_se:.3f} | "
                     f"{r.producers_accuracy:.3f} ± {r.pa_se:.3f} | {r.f1:.3f} | {r.mapped_flood_km2:.1f} |")
        L += ["", f"**Reference (sample-based) flood area: {s['reference_flood_km2']:.1f} ± "
                  f"{s['reference_flood_km2_ci95']:.1f} km² (95% CI)**"]
    (out / "summary.md").write_text("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("config.toml"))
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    if not a.config.exists():
        sys.exit(f"Config not found: {a.config} (run from the project root)")
    run(a.config.resolve(), offline=a.offline)


if __name__ == "__main__":
    main()
