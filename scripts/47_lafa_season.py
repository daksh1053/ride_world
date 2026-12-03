"""Run a season of the high-detail city with a dispatch policy and log daily metrics.

Policies: "baseline" (HDDispatch: min-ETA Hungarian + greedy rebalancing), "lafa" (proposed,
world/hd/lafa.py), "rec2assign" (the ICDE 2026 paper ported to offer-and-accept) and LAFA
ablations (world/hd/lafa.VARIANTS).

    .venv/bin/python scripts/47_lafa_season.py --city sf_hd --policy lafa --seed 11 --days 14

Output: outputs/lafa/<city>/<policy>_s<seed>.csv, one row per day.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from world import metrics                       # noqa: E402
from world.hd import lafa as L                  # noqa: E402
from world.hd.run import Season                 # noqa: E402
from world.hd.sim import HDDispatch             # noqa: E402

START = {"sf_hd": "2025-03-03", "pune_hd": "2025-07-07", "nyc_hd": "2025-03-03", "chi_hd": "2025-03-03"}


def day_metrics(tb, secs, policy_s):
    r = tb["requests"]
    r = r[r.status != "not_raised"]
    booked = r[r.status != "declined"]
    served = r.t_pickup.notna()
    o = tb["offers"]
    out = metrics.driver_outcomes(tb)
    v = out.hourly.to_numpy()
    vp = np.clip(v, 0, None)
    jain = float(vp.sum() ** 2 / (len(vp) * (vp ** 2).sum())) if len(vp) and (vp ** 2).sum() > 0 else np.nan
    s = np.sort(out.net_earnings.to_numpy())
    gini = float((2 * np.arange(1, len(s) + 1) - len(s) - 1) @ s / (len(s) * s.sum())) if s.sum() > 0 else np.nan
    # assignment success (paper eq. 3 analogue): accepted offers / offers answered
    ans = o[o.response.isin(["accepted", "rejected"])]
    acc_d = ans.groupby("driver_id").response.apply(lambda x: (x == "accepted").mean())
    asr_j = float(acc_d.sum() ** 2 / (len(acc_d) * (acc_d ** 2).sum())) if len(acc_d) else np.nan
    return {
        "requests": len(r), "completed": int((r.status == "completed").sum()),
        "completion": float((r.status == "completed").mean()),
        "completion_of_booked": float((booked.status == "completed").mean()),
        "declined_quote": float((r.status == "declined").mean()),
        "cancel_long_eta": float((r.outcome == "customer_long_eta").mean()),
        "cancel_pre_match": float((r.outcome == "customer_pre_match").mean()),
        "wait_min": float(r.wait_s[served].mean() / 60),
        "wait_p90_min": float(np.percentile(r.wait_s[served], 90) / 60),
        "offers": len(o), "reject_rate": float((o.response != "accepted").mean()),
        "offers_per_trip": float(len(o) / max((r.status == "completed").sum(), 1)),
        "gross_fares": float(r.fare.fillna(0).sum()),
        "drivers_online": len(out), "net_per_hour": float(v.mean()), "net_p10": float(np.percentile(v, 10)),
        "net_p50": float(np.median(v)), "net_min": float(v.min()), "gini_net": gini, "jain_hourly": jain,
        "share_below_half_median": float((v < 0.5 * np.median(v)).mean()),
        "asr_mean": float(acc_d.mean()), "asr_jain": asr_j,
        "pickup_km": float(tb["legs"].query("kind == 'pickup'").length_m.sum() / 1000),
        "repo_km": float(tb["legs"].query("kind == 'reposition'").length_m.sum() / 1000),
        "seconds": round(secs, 1), "policy_seconds": round(policy_s, 1),
    }


class Timed:
    """Wraps a policy and adds up the time spent in act()."""

    def __init__(self, pol):
        self.pol, self.secs = pol, 0.0
        self.name, self.version = pol.name, pol.version

    def act(self, obs):
        t0 = time.perf_counter()
        a = self.pol.act(obs)
        self.secs += time.perf_counter() - t0
        return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="sf_hd")
    ap.add_argument("--policy", default="lafa")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--horizon-h", type=float, default=24.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "outputs" / "lafa" / a.city / f"{a.policy}_s{a.seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.policy == "baseline":
        make = HDDispatch
    else:
        make = L.factory(a.policy, L.build_profile(a.city, ROOT))
    cur = {}

    def fac():
        cur["p"] = Timed(make())
        return cur["p"]

    S = Season(a.city, seed=a.seed, policy_factory=fac, log=lambda *x: None)
    rows = []
    for d in pd.date_range(START[a.city], periods=a.days):
        t0 = time.time()
        tb = S.run_day(d, horizon_h=a.horizon_h)
        m = day_metrics(tb, time.time() - t0, cur["p"].secs)
        m.update(date=str(d.date()), day=len(rows), policy=a.policy, seed=a.seed, city=a.city,
                 quit=int(S._quit), joined=int(S._joined), pool=len(S.drv))
        rows.append(m)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{a.city} {a.policy} s{a.seed} {m['date']} compl {m['completion']:.3f} wait {m['wait_min']:.2f} "
              f"rej {m['reject_rate']:.3f} net/h {m['net_per_hour']:.2f} p10 {m['net_p10']:.2f} "
              f"jain {m['jain_hourly']:.3f} quit {m['quit']} {m['seconds']:.0f}s (policy {m['policy_seconds']:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()
