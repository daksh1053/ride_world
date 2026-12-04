"""Figure for the deck: Manhattan and Chicago, roads over the real ride-hail pickups per zone.

    .venv/bin/python slides/figures/make_city_maps.py   ->  slides/figures/fig_cities.png

Pickups: average weekday trips starting in each zone (NYC TLC HVFHV March 2025, Chicago TNP
3-30 March 2025; data/<city>/hd/od_counts.parquet from scripts/51_od_prepare.py), per km².
"""

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
BG, NAVY, INK = "#F7F5F0", "#14213D", "#4A5568"
CMAP = LinearSegmentedColormap.from_list("sand_orange", ["#F3EDE3", "#F2C8A8", "#E08A4F", "#B4472A"])
MAJOR = {"motorway", "trunk", "primary", "secondary"}


def panel(ax, key, title, utm):
    d = ROOT / "data" / key
    nodes = pd.read_parquet(d / "nodes.parquet").set_index("node_id")
    edges = pd.read_parquet(d / "edges.parquet")
    z = gpd.read_file(d / "hd" / "od_zones.gpkg").to_crs(utm)
    c = pd.read_parquet(d / "hd" / "od_counts.parquet")
    wk = c[c.dow < 5].groupby("o").trips.sum() / 5          # trips per average weekday
    z["dens"] = z.zone_id.map(wk).fillna(0) / (z.area / 1e6)
    z.plot(ax=ax, column="dens", cmap=CMAP, edgecolor="white", linewidth=0.4,
           vmin=0, vmax=np.percentile(z.dens, 95))
    xy = nodes[["x_m", "y_m"]]
    for major, lw, col, a in ((False, 0.15, "#9AA3B2", 0.6), (True, 0.55, NAVY, 0.9)):
        e = edges[edges.road_class.isin(MAJOR) == major]
        p, q = xy.loc[e.u].to_numpy(), xy.loc[e.v].to_numpy()
        ax.add_collection(LineCollection(np.stack([p, q], 1), linewidths=lw, colors=col, alpha=a))
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=NAVY, pad=6)
    ax.set_axis_off()
    ax.set_aspect("equal")
    return z.dens.max()


fig, axs = plt.subplots(1, 2, figsize=(10, 7.2), facecolor=BG, gridspec_kw={"width_ratios": [0.62, 1]})
panel(axs[0], "nyc_hd", "Manhattan", "EPSG:32618")
panel(axs[1], "chi_hd", "Chicago", "EPSG:32616")
fig.text(0.02, 0.015, "Roads (navy: major) over real ride-hail pickups per km² on an average weekday, March 2025 (darker = more)",
         fontsize=10.5, color=INK)
plt.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.05, wspace=0.02)
out = Path(__file__).with_name("fig_cities.png")
fig.savefig(out, dpi=200, facecolor=BG)
print("wrote", out)
