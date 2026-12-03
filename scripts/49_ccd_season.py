"""Run a season with a matching policy and log rider, earnings and driver-happiness metrics.

Policies: "baseline" (HDDispatch: minimum total pickup time), "ccd" and its variants
(world/hd/ccd.VARIANTS, including "fifo", longest-waiting-first). All use the same
repositioning (HDDispatch._rebalance), so only the choice of who gets which ride differs.

Driver happiness is measured identically for every policy by a wrapper around act():
  envy event      an idle driver who had been free >= 5 min longer than the winner and was
                  within 60 s of the winner's pickup time watches the ride go to the winner
                  (counted at most once per driver per epoch)
  closer skipped  an idle driver >= 60 s closer than the winner is left without a ride
  wait            minutes between becoming free (trip end / log-on) and the next offer

    .venv/bin/python scripts/49_ccd_season.py --city sf_hd --policy ccd --seed 21 --days 10
Output: outputs/ccd/<city>/<policy>_s<seed>.csv (one row per day).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from world import metrics                        # noqa: E402
from world.hd import ccd as C                    # noqa: E402
from world.hd.run import Season                  # noqa: E402
from world.hd.sim import HDDispatch              # noqa: E402

_spec = importlib.util.spec_from_file_location("s47", ROOT / "scripts" / "47_lafa_season.py")
S47 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S47)
START = S47.START


class Happy:
    """Wraps a policy: times act() and records envy, skipped-closer events and waits."""

    def __init__(self, pol, n_hint=20000):
        self.pol, self.secs = pol, 0.0
        self.name, self.version = pol.name, pol.version
        self.clock = C.FreeClock()
        self.envy = np.zeros(n_hint)
        self.closer = np.zeros(n_hint)
        self.waits = []
        self.spell_seen = {}

    def act(self, obs):
        t0 = time.perf_counter()
        a = self.pol.act(obs)
        self.secs += time.perf_counter() - t0
        try:
            self._measure(obs, a)
        except Exception as e:                    # instrumentation must never stop a run
            print("measure failed:", e, flush=True)
        return a

    def _measure(self, obs, a):
        since = self.clock.update(obs)
        if not a.offers or not len(obs.idle):
            return
        idle = obs.idle
        offered = {d for d, _ in a.offers}
        pend = obs.pending.set_index("request_id")
        for d, _ in a.offers:
            if self.spell_seen.get(d) != since[d]:
                self.spell_seen[d] = since[d]
                self.waits.append((obs.t - since[d]) / 60.0)
        losers = idle[~idle.driver_id.isin(offered)]
        if not len(losers):
            return
        win = pd.DataFrame(a.offers, columns=["d", "k"])
        win = win[win.k.isin(pend.index)]
        nodes = dict(zip(idle.driver_id, idle.node))
        mode_of = dict(zip(idle.driver_id, idle["mode"]))
        win["mode"] = win.d.map(mode_of)
        win = win.dropna()
        for j, g in win.groupby("mode"):
            L = losers[losers["mode"] == j]
            if not len(L):
                continue
            kn = pend.loc[g.k, "origin_node"].to_numpy()
            e_l = obs.fleet["eta"](L.node.to_numpy()[:, None], kn[None, :], int(j))
            e_w = obs.fleet["eta"](np.array([nodes[d] for d in g.d]), kn, int(j))
            ld = L.driver_id.to_numpy()
            excl = np.array([[i in pend.at[k, "excluded"] for k in g.k] for i in ld]) if len(ld) * len(g) < 4e6 \
                else np.zeros(e_l.shape, bool)
            f_l = obs.t - since[ld]
            f_w = obs.t - since[g.d.to_numpy()]
            env = (e_l <= e_w[None, :] + 60) & (f_l[:, None] >= f_w[None, :] + 300) & ~excl
            clo = (e_l + 60 < e_w[None, :]) & ~excl
            self.envy[ld[env.any(1)]] += 1
            self.closer[ld[clo.any(1)]] += 1


def happy_metrics(h, tb):
    out = metrics.driver_outcomes(tb)
    ids = out.index.to_numpy().astype(int)
    hours = out.online_h.to_numpy()
    env = h.envy[ids]
    w = np.array(h.waits) if h.waits else np.array([np.nan])
    per_d = env / np.maximum(hours, 0.25)
    return {"envy_per_driver_h": float(env.sum() / hours.sum()),
            "envy_drivers_3plus": float((env >= 3).mean()),
            "envy_p90_per_driver": float(np.percentile(env, 90)),
            "envy_rate_p90": float(np.percentile(per_d, 90)),
            "closer_skipped_per_driver_h": float(h.closer[ids].sum() / hours.sum()),
            "free_wait_mean": float(np.nanmean(w)), "free_wait_p90": float(np.nanpercentile(w, 90)),
            "free_wait_over20": float(np.nanmean(w > 20))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="sf_hd")
    ap.add_argument("--policy", default="ccd")
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--drivers", type=int, default=None, help="driver pool (default: world/hd/run.py HD)")
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "outputs" / "ccd" / a.city / f"{a.policy}_s{a.seed}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    make = HDDispatch if a.policy == "baseline" else C.factory(a.policy)
    cur = {}

    def fac():
        cur["p"] = Happy(make())
        return cur["p"]

    S = Season(a.city, seed=a.seed, policy_factory=fac, log=lambda *x: None, n_drivers=a.drivers)
    rows = []
    for d in pd.date_range(START[a.city], periods=a.days):
        t0 = time.time()
        tb = S.run_day(d)
        m = S47.day_metrics(tb, time.time() - t0, cur["p"].secs)
        m.update(happy_metrics(cur["p"], tb))
        m.update(date=str(d.date()), day=len(rows), policy=a.policy, seed=a.seed, city=a.city,
                 quit=int(S._quit), joined=int(S._joined), pool=len(S.drv))
        rows.append(m)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{a.city} {a.policy} s{a.seed} {m['date']} compl {m['completion']:.3f} wait {m['wait_min']:.2f} "
              f"rej {m['reject_rate']:.3f} envy/h {m['envy_per_driver_h']:.3f} closer/h "
              f"{m['closer_skipped_per_driver_h']:.3f} freewait {m['free_wait_mean']:.1f}/{m['free_wait_p90']:.1f} "
              f"p10 {m['net_p10']:.2f} jain {m['jain_hourly']:.3f} quit {m['quit']} "
              f"{m['seconds']:.0f}s (policy {m['policy_seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
