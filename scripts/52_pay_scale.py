"""Budget-neutral scale of the stage-7b per-trip pay scheme for a city, from simulated trips.

    .venv/bin/python scripts/52_pay_scale.py --city nyc_hd chi_hd [--write]

The stage-7b market (outputs/wm3/stage7b/market.json) pays drivers per trip:
scale x (min fare + 0.4 x per-km x km + 0.4 x per-min x minutes). 'scale' makes the total equal to
what the baseline (fare minus commission) pays for the same rides (world/wm3/pay.calibrate). For
SF and Pune it was set on imagined rides of the surge market (scripts/41_wm3_market_tune.py: demand
x3, supply cut 0.5, so surge is high and the fare share is worth more). A normal simulated day gives
a lower scale (SF 0.74 vs 1.10), so a new city gets SF's market scale times the ratio of the two
cities' scales on normal simulated days (data/<city>/hd_runs/pay_day/ vs SF's saved season): this
carries over the tariff difference and keeps SF's surge-market correction. With --write the
city's entry is added to market.json (same market as SF otherwise: supply cut 0.5, demand x3).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from world import cities
from world.wm3 import pay as PY
from world.wm3 import state as S

MARKET = cities.OUTPUTS / "wm3" / "stage7b" / "market.json"


def sim_trips(day_dir: Path) -> pd.DataFrame:
    t = pd.read_parquet(day_dir / "trips.parquet")
    t = t[(t.status == "completed") & (t.external_dest < 0)]
    return pd.DataFrame({"mode": t["mode"].map(S.MODES.index).to_numpy(), "km_in": t.distance_km.to_numpy(),
                         "outside_km": 0.0, "minutes": ((t.t_dropoff - t.t_pickup) / 60).to_numpy(),
                         "surge": t.surge.to_numpy(), "pickup_t": t.t_pickup.to_numpy(), "accept_t": t.t_accept.to_numpy()})


def day_dir(key):
    city = cities.get(key)
    if key == "sf_hd":
        return sorted((city.data_dir / "hd_runs" / "season_2025-03-03_seed0").glob("20*"))[0]
    d = city.data_dir / "hd_runs" / "pay_day"
    have = sorted(d.glob("20*"))
    if have and (have[0] / "trips.parquet").exists():
        return have[0]
    from world.hd.run import Season
    s = Season(key, seed=5, log=lambda *a: None)
    s.run_day(pd.Timestamp("2025-03-05"), out_dir=d)
    return sorted(d.glob("20*"))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", nargs="+", default=["nyc_hd", "chi_hd"])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    m = json.loads(MARKET.read_text())
    tpl = PY.PayScheme(**{**m["sf_hd"]["scheme"], "scale": 1.0})
    sf_sim = None
    for key in ["sf_hd"] + a.city:
        market = cities.get(key).market
        trips = sim_trips(day_dir(key))
        sch = PY.calibrate(tpl, key, market, trips)
        ref = m.get(key, {}).get("scheme", {}).get("scale")
        if key == "sf_hd":
            sf_sim = sch.scale
        else:
            sch = PY.PayScheme(**{**asdict(sch), "scale": m["sf_hd"]["scheme"]["scale"] * sch.scale / sf_sim})
        print(f"{key}: {len(trips):,} trips, normal-day scale {PY.calibrate(tpl, key, market, trips).scale:.3f}, "
              f"market scale {sch.scale:.3f}" + (f" (market.json {ref:.3f})" if ref else ""))
        if a.write and key != "sf_hd":
            e = copy.deepcopy(m["sf_hd"])
            e["scheme"] = asdict(sch)
            m[key] = e
    if a.write:
        MARKET.write_text(json.dumps(m, indent=1))
        print("wrote", MARKET)


if __name__ == "__main__":
    main()
