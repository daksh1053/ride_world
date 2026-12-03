"""Observed Uber + Lyft trips -> zone-to-zone counts per weekday and hour (New York, Chicago).

    .venv/bin/python scripts/51_od_prepare.py --city nyc_hd chi_hd

New York  NYC TLC High Volume For-Hire Vehicle trip records, March 2025
          (data/_external/tlc/fhvhv_tripdata_2025-03.parquet) on the TLC taxi zones;
          only Manhattan zones are kept (the map is Manhattan).
Chicago   City of Chicago "Transportation Network Providers - Trips (2025-)", 3-30 March 2025,
          aggregated server-side per day (data/_external/chicago_tnp/fetch.sh) on the
          77 community areas.

Writes data/<city>/hd/od_zones.gpkg (zone_id, name, geometry) and
data/<city>/hd/od_counts.parquet (dow Mon=0, hour, o, d, trips per average day of that weekday),
trips with both ends inside the map. Also prints how many trips leave the map, which sets the
intercity share in world/cities.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from world import cities  # noqa: E402
from world.cities import DATA  # noqa: E402

EXT = DATA / "_external"


def nyc():
    tlc = EXT / "tlc"
    zdir = tlc / "taxi_zones"
    if not zdir.exists():
        zipfile.ZipFile(tlc / "taxi_zones.zip").extractall(zdir)
    shp = next(zdir.rglob("*.shp"))
    z = gpd.read_file(shp).to_crs("EPSG:4326")
    man = z[z.borough == "Manhattan"]
    zones = gpd.GeoDataFrame({"zone_id": man.LocationID.astype(int).to_numpy(), "name": man.zone.to_numpy()},
                             geometry=man.geometry.to_numpy(), crs="EPSG:4326")
    t = pq.read_table(tlc / "fhvhv_tripdata_2025-03.parquet",
                      columns=["hvfhs_license_num", "pickup_datetime", "PULocationID", "DOLocationID"]).to_pandas()
    t = t[t.hvfhs_license_num.isin(["HV0003", "HV0005"])]          # Uber, Lyft
    inside = set(zones.zone_id)
    po, do = t.PULocationID.isin(inside), t.DOLocationID.isin(inside)
    print(f"  NYC March 2025 Uber+Lyft trips: {len(t):,}; Manhattan origin {po.sum():,}, "
          f"of which leave Manhattan {(po & ~do).sum() / po.sum():.1%}; both ends inside {(po & do).sum():,}")
    t = t[po & do]
    ts = pd.to_datetime(t.pickup_datetime)
    df = pd.DataFrame({"date": ts.dt.date, "dow": ts.dt.weekday, "hour": ts.dt.hour,
                       "o": t.PULocationID.astype(int), "d": t.DOLocationID.astype(int)})
    return zones, df


def chicago():
    src = EXT / "chicago_tnp"
    gj = json.loads((src / "community_areas.geojson").read_text())
    z = gpd.GeoDataFrame.from_features(gj["features"], crs="EPSG:4326")
    zones = gpd.GeoDataFrame({"zone_id": z.area_numbe.astype(int).to_numpy(), "name": z.community.to_numpy()},
                             geometry=z.geometry.to_numpy(), crs="EPSG:4326")
    parts = []
    for f in sorted(src.glob("day_*.csv")):
        d = pd.read_csv(f)
        d["date"] = pd.Timestamp(f.stem[4:]).date()
        parts.append(d)
    a = pd.concat(parts)
    tot = a.n.sum()
    po = a.o.notna()
    both = po & a.d.notna()
    print(f"  Chicago {len(parts)} days, {tot:,} trips; pickup in a community area {a.n[po].sum() / tot:.1%}, "
          f"of those drop-off outside the city {a.n[po & ~a.d.notna()].sum() / a.n[po].sum():.1%}")
    a = a[both]
    # Socrata: dow 0 = Sunday
    df = pd.DataFrame({"date": a.date, "dow": (a.dow.astype(int) + 6) % 7, "hour": a.hh.astype(int),
                       "o": a.o.astype(int), "d": a.d.astype(int), "n": a.n.astype(int)})
    return zones, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", nargs="+", default=["nyc_hd", "chi_hd"])
    args = ap.parse_args()
    for key in args.city:
        city = cities.get(key)
        print(f"== {city.name}")
        zones, df = nyc() if key == "nyc_hd" else chicago()
        if "n" not in df:
            df["n"] = 1
        ndays = df.groupby("dow").date.nunique()
        c = df.groupby(["dow", "hour", "o", "d"]).n.sum().rename("trips").reset_index()
        c["trips"] = c.trips / c.dow.map(ndays)
        out = city.data_dir / "hd"
        out.mkdir(parents=True, exist_ok=True)
        zones.to_file(out / "od_zones.gpkg", driver="GPKG")
        c.to_parquet(out / "od_counts.parquet", index=False)
        day = c.groupby("dow").trips.sum()
        hr = c[c.dow < 5].groupby("hour").trips.sum() / 5
        print(f"  {len(zones)} zones, {len(c):,} (weekday, hour, o, d) cells; days per weekday {dict(ndays)}")
        print("  trips per average day Mon..Sun: " + " ".join(f"{v:,.0f}" for v in day))
        print("  weekday hourly share (%): " + " ".join(f"{100 * v / hr.sum():.1f}" for v in hr))


if __name__ == "__main__":
    main()
