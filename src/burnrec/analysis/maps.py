"""
src/burnrec/analysis/maps.py
Publication-quality study-area / strategy / residual maps (RSE-style):
locator inset, main panel zoomed to the data, degree graticule, scale bar,
north arrow. Displayed in geographic lat/lon (EPSG:4326) for readable degree
labels; all ANALYSIS stays in EPSG:3035 elsewhere.
 
_portugal() reads a mainland outline from a GADM GeoPackage (all levels in one
file); level 0 = country. Azores/Madeira are dropped via explode + mainland bbox.
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon as MplPoly
from matplotlib.ticker import FuncFormatter
from shapely.geometry import box
 
DISP = "EPSG:4326"          # display CRS (degrees)
DATA = "EPSG:3035"
LAND = "#EDEBE4"; EDGE = "#6f6f6f"; GRID = "#cccccc"
SEED = "#B2182B"; RESP = "#1B7837"; FIRE = "#B2182B"
GADM = "data/boundaries/gadm41_PRT.gpkg"
FIG = "EPSG:3763"           # PT-TM06: Portugal's national CRS, north is up
 
 
def _list_layers(gpkg):
    try:
        import pyogrio
        return [l[0] for l in pyogrio.list_layers(gpkg)]
    except Exception:
        import fiona
        return list(fiona.listlayers(gpkg))
 
 
def _portugal(level=0, gpkg=GADM, layer=None):
    if layer is None:
        layers = _list_layers(gpkg)
        cand = [l for l in layers if l.endswith(f"ADM_{level}") or l.endswith(f"_{level}")]
        layer = cand[0] if cand else layers[level]
    g = gpd.read_file(gpkg, layer=layer).explode(index_parts=False).reset_index(drop=True)
    mainland = box(-9.6, 36.9, -6.1, 42.2)
    g = g[g.geometry.intersects(mainland)]
    return gpd.clip(g, mainland).to_crs(DISP)
 
 
 
 
NE_URL = ("https://naturalearth.s3.amazonaws.com/"
          "50m_cultural/ne_50m_admin_0_countries.zip")
 
 
def _context(path=None, bbox=(-10.5, 35.4, 4.8, 44.2)):
    """Surrounding countries (Iberia) for the locator inset. Give a local
    countries file via `path` for offline use; else fetch Natural Earth 50m."""
    src = path or NE_URL
    w = gpd.read_file(src)
    return gpd.clip(w, box(*bbox)).to_crs(DISP)
 
 
def _figsize(ext, clat, base_w=6.5):
    A = 1 / np.cos(np.radians(clat))
    ratio = A * (ext[3] - ext[1]) / (ext[2] - ext[0])     # height / width
    return (base_w, float(np.clip(base_w * ratio, 4.5, 9.5)))
 
 
def _nice_km(width_km):
    for v in (10, 20, 25, 50, 100, 150, 200):
        if v >= width_km * 0.28:
            return v
    return 200
 
 
def _lon_fmt(x, _): return f"{abs(x):.1f}\u00b0{'W' if x < 0 else 'E'}"
def _lat_fmt(y, _): return f"{abs(y):.1f}\u00b0{'S' if y < 0 else 'N'}"
 
 
def _style(ax, extent, center_lat):
    ax.set_xlim(extent[0], extent[2]); ax.set_ylim(extent[1], extent[3])
    ax.set_aspect(1 / np.cos(np.radians(center_lat)))     # true proportions
    ax.xaxis.set_major_formatter(FuncFormatter(_lon_fmt))
    ax.yaxis.set_major_formatter(FuncFormatter(_lat_fmt))
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(5)); ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.grid(True, color=GRID, lw=.5, ls=":", zorder=0)
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
 
 
def _scale_bar(ax, length_km, center_lat, loc=(0.06, 0.07)):
    deg = length_km / (111.32 * np.cos(np.radians(center_lat)))
    xr, yr = ax.get_xlim(), ax.get_ylim()
    x = xr[0] + loc[0] * (xr[1] - xr[0]); y = yr[0] + loc[1] * (yr[1] - yr[0])
    h = 0.010 * (yr[1] - yr[0])
    ax.add_patch(Rectangle((x, y), deg, h, facecolor="black", edgecolor="black", zorder=6))
    ax.text(x + deg / 2, y + h * 1.4, f"{length_km} km", ha="center", va="bottom",
            fontsize=7.5, zorder=6)
 
 
def _north_arrow(ax, x=0.94, y=0.93):
    ax.text(x, y + 0.035, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=9, fontweight="bold")
    ax.add_patch(MplPoly([(x, y + 0.028), (x - 0.011, y - 0.008), (x + 0.011, y - 0.008)],
                 transform=ax.transAxes, facecolor="black", edgecolor="black", zorder=7))
 
 
def _locator(ax, portugal, extent, context=None, loc="lower right"):
    pos = {"lower right": [0.63, 0.02, 0.35, 0.34],
           "upper right": [0.63, 0.64, 0.35, 0.34]}[loc]
    ins = ax.inset_axes(pos)
    if context is not None and len(context):
        context.plot(ax=ins, facecolor="#e6e4dd", edgecolor="#b5b5b5", lw=.4)
    portugal.plot(ax=ins, facecolor="#c8c5ba", edgecolor=EDGE, lw=.4)
    ins.add_patch(Rectangle((extent[0], extent[1]), extent[2]-extent[0], extent[3]-extent[1],
                  facecolor="none", edgecolor="red", lw=1.3, zorder=5))
    ib = context if (context is not None and len(context)) else portugal
    b = ib.total_bounds
    ins.set_xlim(b[0], b[2]); ins.set_ylim(b[1], b[3])
    ins.set_aspect(1 / np.cos(np.radians((b[1] + b[3]) / 2)))
    ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_edgecolor("#999"); sp.set_linewidth(.6)
 
 
def _extent(gdf, margin_km=15):
    b = gdf.total_bounds; lat = (b[1] + b[3]) / 2
    mx = margin_km / (111.32 * np.cos(np.radians(lat))); my = margin_km / 111.32
    return [b[0]-mx, b[1]-my, b[2]+mx, b[3]+my]
 
 
def study_area_map(fires, points, out, gpkg=GADM, level=0, world_path=None):
    fires = fires.to_crs(DISP); pol = _portugal(level, gpkg)
    try: ctx = _context(world_path)
    except Exception: ctx = None
    ext = _extent(fires); clat = (ext[1] + ext[3]) / 2
    fig, ax = plt.subplots(figsize=_figsize(ext, clat))
    pol.plot(ax=ax, facecolor=LAND, edgecolor=EDGE, lw=.7, zorder=1)
    fires.plot(ax=ax, facecolor=FIRE, edgecolor="#7a1420", lw=.3, alpha=.9, zorder=3)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=FIRE, edgecolor="#7a1420", label="Fire perimeter")],
              frameon=True, framealpha=.9, edgecolor="none", loc="upper left", fontsize=8.5)
    km = _nice_km((ext[2]-ext[0]) * 111.32 * np.cos(np.radians(clat)))
    _style(ax, ext, clat); _scale_bar(ax, km, clat); _north_arrow(ax)
    _locator(ax, pol, ext, context=ctx)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close()
 
 
def strategy_map(points, out, strat_col="regen_strategy", gpkg=GADM, level=0, world_path=None):
    pts = points.to_crs(DISP); pol = _portugal(level, gpkg)
    try: ctx = _context(world_path)
    except Exception: ctx = None
    ext = _extent(pts); clat = (ext[1] + ext[3]) / 2
    fig, ax = plt.subplots(figsize=_figsize(ext, clat))
    pol.plot(ax=ax, facecolor=LAND, edgecolor=EDGE, lw=.7, zorder=1)
    se = pts[pts[strat_col] == "seeder"]; re = pts[pts[strat_col] == "resprouter"]
    ax.scatter(se.geometry.x, se.geometry.y, s=3, c=SEED, alpha=.35, lw=0, zorder=3,
               label=f"Seeder (pine)  n={len(se)}")
    ax.scatter(re.geometry.x, re.geometry.y, s=9, c=RESP, alpha=.85, lw=0, zorder=4,
               label=f"Resprouter (oak)  n={len(re)}")
    km = _nice_km((ext[2]-ext[0]) * 111.32 * np.cos(np.radians(clat)))
    _style(ax, ext, clat); _scale_bar(ax, km, clat); _north_arrow(ax)
    _locator(ax, pol, ext, context=ctx)
    ax.legend(frameon=True, framealpha=.9, edgecolor="none", markerscale=2.2,
              loc="upper left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close()
 
 
def residual_map(d, resid, out, gpkg=GADM, level=0):
    pts = gpd.GeoDataFrame(d.assign(resid=resid),
                           geometry=gpd.points_from_xy(d.x_3035, d.y_3035),
                           crs=DATA).to_crs(DISP)
    pol = _portugal(level, gpkg); ext = _extent(pts); clat = (ext[1] + ext[3]) / 2
    try: ctx = _context(None)
    except Exception: ctx = None
    fig, ax = plt.subplots(figsize=_figsize(ext, clat))
    pol.plot(ax=ax, facecolor=LAND, edgecolor=EDGE, lw=.7, zorder=1)
    v = np.percentile(np.abs(resid), 95)
    sc = ax.scatter(pts.geometry.x, pts.geometry.y, c=pts.resid, cmap="RdBu_r",
                    vmin=-v, vmax=v, s=6, alpha=.75, lw=0, zorder=3)
    cb = plt.colorbar(sc, ax=ax, shrink=.55, pad=.02)
    cb.set_label("Out-of-fold residual (obs \u2212 pred)", fontsize=8); cb.ax.tick_params(labelsize=7)
    km = _nice_km((ext[2]-ext[0]) * 111.32 * np.cos(np.radians(clat)))
    _style(ax, ext, clat); _scale_bar(ax, km, clat); _north_arrow(ax)
    _locator(ax, pol, ext, context=ctx)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close()
 
 
def main_effect_pdp(rf, X, out, feats=("dNBR", "aridity_p_pet", "NDVI_pre"), labels=None):
    labels = labels or {"dNBR": "Burn severity (dNBR)", "aridity_p_pet": "Aridity (P/PET)",
                        "NDVI_pre": "Pre-fire NDVI"}
    fig, axes = plt.subplots(1, len(feats), figsize=(4 * len(feats), 3.4))
    for ax, f in zip(np.atleast_1d(axes), feats):
        grid = np.linspace(X[f].quantile(.02), X[f].quantile(.98), 30)
        ax.plot(grid, [rf.predict(X.assign(**{f: g})).mean() for g in grid], color="#4C72B0", lw=2)
        ax.set_xlabel(labels.get(f, f)); ax.set_ylabel("Predicted R80P (NDVI)")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(out, dpi=300); plt.close()


# --------------------------------------------------------------------------
# Overview figure for the README: (a) location, (b) study fires by year,
# (c) example fire with sample points by regeneration strategy. Drawn in
# PT-TM06 (EPSG:3763, metres) so north is up and scale bars are exact; colours
# follow analysis.style.
# --------------------------------------------------------------------------
def _nice_len(span_m, frac=0.22):
    """Largest 'nice' length (km) not exceeding frac of the span."""
    target = span_m * frac / 1000
    nice = [v for v in (0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200) if v <= target]
    return nice[-1] if nice else 0.5


def _scale_bar_m(ax, length_km, x_frac=0.05, y_frac=0.05, align="left", color="#333333"):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    L = length_km * 1000; h = 0.011 * (y1 - y0)
    x = x0 + x_frac * (x1 - x0) if align == "left" else x1 - x_frac * (x1 - x0) - L
    y = y0 + y_frac * (y1 - y0)
    ax.add_patch(Rectangle((x, y), L / 2, h, facecolor=color, edgecolor=color, lw=.6, zorder=8))
    ax.add_patch(Rectangle((x + L / 2, y), L / 2, h, facecolor="white", edgecolor=color, lw=.6, zorder=8))
    ax.text(x + L / 2, y + 1.8 * h, f"{length_km:g} km", ha="center", va="bottom",
            fontsize=7, color=color, zorder=8)


def _pad(bounds, frac):
    dx, dy = bounds[2] - bounds[0], bounds[3] - bounds[1]
    return [bounds[0] - frac * dx, bounds[1] - frac * dy, bounds[2] + frac * dx, bounds[3] + frac * dy]


def _fit(ext, ratio):
    """Grow an extent around its centre to height/width = ratio (fills the axes)."""
    cx, cy = (ext[0] + ext[2]) / 2, (ext[1] + ext[3]) / 2
    w, h = ext[2] - ext[0], ext[3] - ext[1]
    if h / w < ratio:
        h = w * ratio
    else:
        w = h / ratio
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def _frame(ax, ext):
    ax.set_xlim(ext[0], ext[2]); ax.set_ylim(ext[1], ext[3]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#9A9A9A"); sp.set_linewidth(.6)


def _hillshade_rgba(dem_path, mask_gdf, land_color, vert_exag=4.0, strength=0.6,
                    azimuth=315, altitude=40):
    """Land colour modulated by a hillshade (light from NW), transparent outside mask_gdf.
    Returns (rgba, extent) or None if the DEM file is missing."""
    import os
    if not dem_path or not os.path.exists(dem_path):
        return None
    import rasterio
    from rasterio.features import geometry_mask
    from matplotlib.colors import to_rgb
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    from rasterio.transform import array_bounds
    with rasterio.open(dem_path) as src:
        z = src.read(1).astype(float)
        if src.nodata is not None:
            z[z == src.nodata] = np.nan
        tr, crs = src.transform, src.crs
        if crs.to_string() != FIG:
            t2, w2, h2 = calculate_default_transform(crs, FIG, src.width, src.height, *src.bounds)
            z2 = np.full((h2, w2), np.nan)
            reproject(z, z2, src_transform=tr, src_crs=crs, dst_transform=t2, dst_crs=FIG,
                      resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
            z, tr, crs = z2, t2, rasterio.crs.CRS.from_string(FIG)
    bt = array_bounds(z.shape[0], z.shape[1], tr)           # (west, south, east, north)
    inside = geometry_mask(list(mask_gdf.to_crs(crs).geometry), out_shape=z.shape,
                           transform=tr, invert=True)
    z = np.nan_to_num(z, nan=0.0) * vert_exag
    dzdx = np.gradient(z, axis=1) / abs(tr.a)                # east
    dzdy = -np.gradient(z, axis=0) / abs(tr.e)               # north (rows run south)
    norm = np.sqrt(dzdx ** 2 + dzdy ** 2 + 1)
    az, alt = np.radians(azimuth), np.radians(altitude)
    light = (np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az), np.sin(alt))
    illum = np.clip((-dzdx * light[0] - dzdy * light[1] + light[2]) / norm, 0, 1)
    shade = ((1 - strength) + strength * illum) / ((1 - strength) + strength * np.sin(alt))
    rgb = np.clip(np.asarray(to_rgb(land_color))[None, None, :] * shade[..., None], 0, 1)
    rgba = np.dstack([rgb, inside.astype(float)])
    return rgba, (bt[0], bt[2], bt[1], bt[3])


def _graticule(ax, color="#CFCFCF", lw=.4, fs=6, tc="#6A6A6A", zorder=0.5, n_target=3):
    """Lon/lat lines with an automatic step on a projected (FIG) axis, drawn under the
    land (zorder) and labelled just inside the bottom and left frame."""
    import matplotlib.patheffects as pe
    from shapely.geometry import LineString, Point
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    edge = [Point(x, y) for x in np.linspace(x0, x1, 9) for y in np.linspace(y0, y1, 9)]
    ll = gpd.GeoSeries(edge, crs=FIG).to_crs(DISP)
    lo0, lo1, la0, la1 = ll.x.min(), ll.x.max(), ll.y.min(), ll.y.max()
    span = min(lo1 - lo0, la1 - la0)
    step = next((v for v in (10, 5, 2, 1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01)
                 if span / v >= n_target), 0.01)
    dec = max(0, int(-np.floor(np.log10(step)))) if step < 1 else 0
    lons = np.arange(np.floor(lo0 / step) * step, lo1 + step, step)
    lats = np.arange(np.floor(la0 / step) * step, la1 + step, step)
    bottom, left = LineString([(x0, y0), (x1, y0)]), LineString([(x0, y0), (x0, y1)])
    halo = [pe.withStroke(linewidth=2, foreground="white")]
    for lon in lons:
        g = gpd.GeoSeries([LineString([(lon, la) for la in np.linspace(la0 - step, la1 + step, 200)])],
                          crs=DISP).to_crs(FIG).iloc[0]
        ax.plot(*g.xy, color=color, lw=lw, zorder=zorder)
        hit = g.intersection(bottom)
        if not hit.is_empty and x0 + 0.10 * (x1 - x0) < hit.centroid.x < x1 - 0.07 * (x1 - x0):
            ax.text(hit.centroid.x, y0 + 0.012 * (y1 - y0),
                    f"{abs(lon):.{dec}f}\u00b0" + ("" if abs(lon) < 1e-9 else ("W" if lon < 0 else "E")),
                    ha="center", va="bottom",
                    fontsize=fs, color=tc, path_effects=halo, zorder=9)
    for lat in lats:
        g = gpd.GeoSeries([LineString([(lo, lat) for lo in np.linspace(lo0 - step, lo1 + step, 200)])],
                          crs=DISP).to_crs(FIG).iloc[0]
        ax.plot(*g.xy, color=color, lw=lw, zorder=zorder)
        hit = g.intersection(left)
        if not hit.is_empty and y0 + 0.06 * (y1 - y0) < hit.centroid.y < y1 - 0.04 * (y1 - y0):
            ax.text(x0 + 0.015 * (x1 - x0), hit.centroid.y, f"{abs(lat):.{dec}f}\u00b0N",
                    ha="left", va="center", fontsize=fs, color=tc, path_effects=halo, zorder=9)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)


def study_area_overview(fires, points, out, example_fire=None, fire_col="Cod_SGIF",
                        point_fire_col="fire_id", year_col="Ano", strat_col="regen_strategy",
                        gpkg=GADM, world_path=None,
                        dem_path="data/boundaries/pt_dem_200m.tif", graticule=True):
    """Three-panel study-area figure; returns the id of the example fire shown."""
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from burnrec.analysis.style import SEED, RESP

    pts = points.to_crs(FIG)
    f = fires.to_crs(FIG)
    f = f[f[fire_col].astype(str).isin(set(pts[point_fire_col].astype(str)))].copy()
    f["_year"] = f[year_col].astype(int)

    # example fire: given id, else the fire with the most balanced strategy mix
    if example_fire is None:
        cnt = (pd.crosstab(pts[point_fire_col].astype(str), pts[strat_col])
               .reindex(columns=["seeder", "resprouter"], fill_value=0))
        example_fire = cnt.min(axis=1).idxmax() if cnt.min(axis=1).max() > 0 else cnt.sum(axis=1).idxmax()
    ex = f[f[fire_col].astype(str) == str(example_fire)]
    ex_pts = pts[pts[point_fire_col].astype(str) == str(example_fire)]

    pol0 = _portugal(0, gpkg).to_crs(FIG)
    try:
        pol1 = _portugal(1, gpkg).to_crs(FIG)
    except Exception:
        pol1 = None
    try:
        ctx = _context(world_path, bbox=(-25, 25, 20, 55)).to_crs(FIG)
    except Exception:
        ctx = None

    LAND_C, LINE_C, TXT = "#F1EFEA", "#7A7A7A", "#333333"
    years = sorted(f["_year"].unique())
    cmap = plt.get_cmap("viridis", max(len(years), 2))
    ycol = {y: cmap(i) for i, y in enumerate(years)}

    fig = plt.figure(figsize=(10, 4.6))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.0, 0.8, 1.0], wspace=0.08,
                  left=0.01, right=0.99, top=0.90, bottom=0.17)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ratio = [a.get_position().height * fig.get_figheight()
             / (a.get_position().width * fig.get_figwidth()) for a in axes]
    axA, axB, axC = axes

    # (a) location
    target = gpd.GeoSeries([box(-12.5, 34.5, 5.5, 45.5)], crs=DISP).to_crs(FIG).total_bounds
    extA = _fit(list(target) if ctx is not None and len(ctx) else _pad(pol0.total_bounds, 0.8), ratio[0])
    if ctx is not None and len(ctx):
        ctx.plot(ax=axA, facecolor="#E3E1DA", edgecolor="white", lw=.5, zorder=1)
    pol0.plot(ax=axA, facecolor="#4D4D4D", edgecolor="#4D4D4D", lw=.4, zorder=2)
    _frame(axA, extA)
    if graticule:
        _graticule(axA)
    _scale_bar_m(axA, _nice_len(extA[2] - extA[0], 0.25), x_frac=0.05, y_frac=0.08, align="right")
    axA.text(0.04, 0.20, "Atlantic\nOcean", transform=axA.transAxes, fontsize=7.5,
             style="italic", color="#8A8A8A", ha="left")
    axA.set_title(r"$\mathbf{a}$  Location", fontsize=9, loc="left", pad=4)

    # (b) study fires by year
    extB = _fit(_pad(pol0.total_bounds, 0.05), ratio[1])
    pol0.plot(ax=axB, facecolor=LAND_C, edgecolor="none", zorder=1)
    hs = _hillshade_rgba(dem_path, pol0, LAND_C)
    if hs is not None:
        axB.imshow(hs[0], extent=hs[1], origin="upper", interpolation="bilinear", zorder=1.5)
    pol0.boundary.plot(ax=axB, color=LINE_C, lw=.6, zorder=2.6)
    if pol1 is not None and len(pol1):
        pol1.boundary.plot(ax=axB, color="#D2CEC4", lw=.35, zorder=2)
    for y in years:
        f[f["_year"] == y].plot(ax=axB, facecolor=ycol[y], edgecolor="#222222", lw=.15, zorder=3)
    if len(ex):
        b = _pad(ex.total_bounds, 0.3)
        axB.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], facecolor="none",
                                edgecolor="black", lw=.9, zorder=5))
        axB.annotate(r"$\mathbf{c}$", xy=(b[0], (b[1] + b[3]) / 2), xytext=(-12, 0),
                     textcoords="offset points", ha="right", va="center", fontsize=8,
                     arrowprops=dict(arrowstyle="-", lw=.6, color="black"), zorder=6)
    _frame(axB, extB)
    if graticule:
        _graticule(axB)
    _scale_bar_m(axB, _nice_len(extB[2] - extB[0], 0.2), x_frac=0.05, y_frac=0.08, align="right")
    axB.legend(handles=[Patch(facecolor=ycol[y], edgecolor="#222222", lw=.3, label=str(y)) for y in years],
               title="Fire year", loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3,
               frameon=False, fontsize=7.5, title_fontsize=7.5, handlelength=1.1,
               columnspacing=1.0, handletextpad=0.4)
    axB.set_title(r"$\mathbf{b}$  Study fires ($n$ = " + f"{len(f)}, {len(pts):,} points)",
                  fontsize=9, loc="left", pad=4)

    # (c) example fire with sample points
    extC = _fit(_pad(ex.total_bounds if len(ex) else ex_pts.total_bounds, 0.08), ratio[2])
    if len(ex):
        ex.plot(ax=axC, facecolor=LAND_C, edgecolor=LINE_C, lw=.6, zorder=1)
    se = ex_pts[ex_pts[strat_col] == "seeder"]; re = ex_pts[ex_pts[strat_col] == "resprouter"]
    axC.scatter(se.geometry.x, se.geometry.y, s=15, marker="o", c=SEED, edgecolors="white",
                linewidths=.4, zorder=3)
    axC.scatter(re.geometry.x, re.geometry.y, s=19, marker="^", c=RESP, edgecolors="white",
                linewidths=.4, zorder=4)
    _frame(axC, extC)
    if graticule:
        _graticule(axC)
    _scale_bar_m(axC, _nice_len(extC[2] - extC[0], 0.3), x_frac=0.05, y_frac=0.08, align="right")
    axC.legend(handles=[Line2D([], [], marker="o", ls="", color=SEED, mec="white", ms=6,
                               label=f"Seeder (pine), n = {len(se)}"),
                        Line2D([], [], marker="^", ls="", color=RESP, mec="white", ms=6.5,
                               label=f"Resprouter (oak), n = {len(re)}")],
               loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False,
               fontsize=7.5, handletextpad=0.3, columnspacing=1.2)
    yr = int(ex["_year"].iloc[0]) if len(ex) else ""
    ha = ex.geometry.area.sum() / 1e4 if len(ex) else float("nan")
    axC.set_title(r"$\mathbf{c}$  Example fire " + f"{example_fire} ({yr}, {ha:,.0f} ha)",
                  fontsize=9, loc="left", pad=4)

    fig.savefig(out, dpi=300, facecolor="white")
    plt.close(fig)
    return example_fire
