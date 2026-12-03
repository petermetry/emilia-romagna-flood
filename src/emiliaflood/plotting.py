"""Figures for the flood-mapping project."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

INK, MUTED = "#1f2328", "#6e7781"
FLOOD = "#0969da"
METHOD_COLORS = {"MNDWI > 0": "#1a7f37", "MNDWI Otsu": "#bf8700", "GBM weak labels": "#8250df",
                 "GBM + human labels": "#0969da"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False,
})


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def false_colour(swir, nir, vis, gains=(0.35, 0.45, 0.20)) -> np.ndarray:
    """SWIR1 / NIR / visible composite: water is dark blue-black, vegetation green, bare soil pink."""
    rgb = np.dstack([swir / gains[0], nir / gains[1], vis / gains[2]])
    return np.clip(np.nan_to_num(rgb), 0, 1) ** 0.85


def overview(post, flood, permanent, grid, path, method_name=""):
    fc = false_colour(post["swir16"], post["nir"], post["red"])
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6))
    ext = [0, fc.shape[1] * grid.transform.a / 1e3, 0, fc.shape[0] * -grid.transform.e / 1e3]
    axes[0].imshow(fc, extent=ext)
    axes[0].set_title("Sentinel-2, 23 May 2023 (SWIR1-NIR-red false colour)", loc="left")
    axes[1].imshow(fc * 0.55 + 0.45, extent=ext)
    over = np.zeros(flood.shape + (4,))
    over[flood] = [0.035, 0.41, 0.85, 0.85]
    over[permanent] = [0.12, 0.14, 0.16, 0.7]
    axes[1].imshow(over, extent=ext)
    axes[1].set_title(f"Mapped flood (blue) and permanent water (dark): {method_name}", loc="left")
    for ax in axes:
        ax.set_xlabel("km")
        ax.set_ylabel("km")
    _save(fig, path)


def method_maps(post, maps, permanent, path):
    base = false_colour(post["swir16"], post["nir"], post["red"]) * 0.5 + 0.5
    n = len(maps)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.4))
    for ax, (name, m) in zip(axes, maps.items()):
        ax.imshow(base)
        over = np.zeros(m.shape + (4,))
        over[m] = matplotlib.colors.to_rgba(METHOD_COLORS.get(name, FLOOD), 0.9)
        over[permanent] = [0.12, 0.14, 0.16, 0.6]
        ax.imshow(over)
        ax.set_title(name, loc="left")
        ax.axis("off")
    fig.tight_layout()
    _save(fig, path)


def terrain_check(maps, rel_elev, valid, path):
    """Physical plausibility: floodwater should sit in the lowest ground."""
    bins = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 20, 40])
    centers = (bins[:-1] + bins[1:]) / 2
    idx = np.digitize(rel_elev, bins) - 1
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, m in maps.items():
        frac = [m[valid & (idx == i)].mean() if (valid & (idx == i)).sum() > 500 else np.nan
                for i in range(len(centers))]
        ax.plot(centers, np.array(frac) * 100, "o-", color=METHOD_COLORS.get(name, FLOOD), label=name, ms=4)
    ax.set_xscale("log")
    ax.set_xlabel("Height above local minimum within 2 km (m, Copernicus DEM)")
    ax.set_ylabel("Pixels mapped as flood (%)")
    ax.set_title("Flooding concentrates in the lowest ground for every method", loc="left")
    ax.legend()
    ax.grid(alpha=0.25, lw=0.5)
    _save(fig, path)


def importance(clf: dict, path):
    fig, axes = plt.subplots(1, len(clf), figsize=(5.5 * len(clf), 4.2))
    for ax, (name, r) in zip(np.atleast_1d(axes), clf.items()):
        items = list(r.importances.items())[:10][::-1]
        ax.barh([k for k, _ in items], [v for _, v in items], color=METHOD_COLORS.get(name, FLOOD))
        ax.set_title(f"{name}: permutation importance", loc="left")
        ax.set_xlabel("Drop in accuracy when shuffled")
    fig.tight_layout()
    _save(fig, path)


def accuracy_figure(acc, path):
    metrics = [("users_accuracy", "ua_se", "User's accuracy\n(1 − commission)"),
               ("producers_accuracy", "pa_se", "Producer's accuracy\n(1 − omission)"),
               ("overall_accuracy", "oa_se", "Overall accuracy")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1, 1, 1, 1.1]})
    y = np.arange(len(acc))
    for ax, (m, se, lab) in zip(axes[:3], metrics):
        cols = [METHOD_COLORS.get(k, FLOOD) for k in acc["method"]]
        lo_lim = 0.5 if m != "overall_accuracy" else 0.85
        lo = np.clip(acc[m] - 1.96 * acc[se], lo_lim, 1)
        hi = np.clip(acc[m] + 1.96 * acc[se], lo_lim, 1)
        ax.barh(y, acc[m] - lo_lim, left=lo_lim, color=cols, height=0.6)
        ax.hlines(y, lo, hi, color=INK, lw=1.1)
        ax.set_yticks(y)
        ax.set_yticklabels(acc["method"] if ax is axes[0] else [])
        ax.set_xlim(lo_lim, 1.0)
        ax.invert_yaxis()
        ax.set_title(lab, loc="left")
        for yi, v in zip(y, acc[m]):
            ax.text(lo_lim + 0.005, yi - 0.22, f"{v:.2f}", va="bottom", fontsize=8, color="white", fontweight="bold")
    ax = axes[3]
    cols = [METHOD_COLORS.get(k, FLOOD) for k in acc["method"]]
    ax.barh(y, acc["mapped_flood_km2"], color=cols)
    ref, ci = acc.attrs["reference_flood_km2"], acc.attrs["reference_flood_km2_ci95"]
    ax.axvspan(ref - ci, ref + ci, color=INK, alpha=0.12)
    ax.axvline(ref, color=INK, lw=1.2)
    ax.text(ref, len(acc) - 0.4, f" sample estimate\n {ref:.0f} ± {ci:.0f} km²", fontsize=8, va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_title("Flood area (km²)", loc="left")
    fig.suptitle("Accuracy against the photo-interpreted stratified sample (95% CI)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    _save(fig, path)


def label_chips(post, aux, sample, out_dir: Path, chip_px: int, pre_ids):
    """Mosaics of post/pre chips around each sample point (blind to map classes) for photo-interpretation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    post_fc = false_colour(post["swir16"], post["nir"], post["green"], gains=(0.35, 0.45, 0.15))
    pre_fc = false_colour(aux["pre_swir16"], aux["pre_nir"], aux["pre_green"], gains=(0.35, 0.45, 0.15))
    h = chip_px // 2
    per_page, ncol = 20, 5
    for page in range(int(np.ceil(len(sample) / per_page))):
        sub = sample.iloc[page * per_page:(page + 1) * per_page]
        nrow = int(np.ceil(len(sub) / ncol))
        fig, axes = plt.subplots(nrow, ncol * 2, figsize=(ncol * 2 * 1.55, nrow * 1.75))
        axes = np.atleast_2d(axes)
        for ax in axes.flat:
            ax.axis("off")
        for k, (_, p) in enumerate(sub.iterrows()):
            r, c = int(p["row"]), int(p["col"])
            for j, (img, tag) in enumerate(((post_fc, "post"), (pre_fc, "pre"))):
                ax = axes[k // ncol, (k % ncol) * 2 + j]
                pad = np.pad(img, ((h, h), (h, h), (0, 0)), constant_values=1)
                ax.imshow(pad[r:r + chip_px, c:c + chip_px], interpolation="nearest")
                ax.plot([h - 0.5, h - 0.5], [h - 6, h - 2], color="red", lw=1)
                ax.plot([h - 0.5, h - 0.5], [h + 1, h + 5], color="red", lw=1)
                ax.plot([h - 6, h - 2], [h - 0.5, h - 0.5], color="red", lw=1)
                ax.plot([h + 1, h + 5], [h - 0.5, h - 0.5], color="red", lw=1)
                ax.set_title(f"{p['point_id']} {tag}", fontsize=7, pad=2)
        fig.suptitle(f"Reference sample, page {page + 1}: centre pixel at the red cross (20 m). "
                     f"SWIR1-NIR-green: water is dark blue/black.", fontsize=8, x=0.01, ha="left")
        fig.tight_layout(pad=0.3)
        fig.savefig(out_dir / f"chips_{page + 1:02d}.png", dpi=110, facecolor="white")
        plt.close(fig)
