"""LAFA: Look-Ahead Flow and Fair Assignment. A deterministic dispatch algorithm for the
high-detail ride world (world/hd/sim.py).

Inspired by Rec2Assign (Chen et al., "Balancing Competition for Fairness-aware Task
Recommendation and Assignment in Spatial Crowdsourcing", ICDE 2026). That paper recommends
tasks to workers who then choose. It (i) weights worker-task pairs by the worker's chance of
taking the task, (ii) balances regional supply and demand with a min-cost flow on the
current snapshot, and (iii) favours workers with a low assignment success rate. Ride-hailing
differs: the platform sends one offer per request, the driver accepts or rejects it, a rider
leaves when the wait gets too long, and drivers who earn too little quit. LAFA keeps the three
ideas and changes each one for that setting.

Every 30 s epoch:

  1. Bookkeeping (counts only, no learning). From the platform's own records it tracks
     each driver's offers and acceptances, online time, earnings rate, and, for drivers on a
     trip, the zone and time at which they will be free again.

  2. Look-ahead balance. Per zone it computes demand D_z (pending requests plus the expected
     arrivals in the next H minutes) and supply S_z (free idle drivers, drivers already
     driving there, and drivers who will drop a rider there within H minutes). The forecast
     mixes the recent rate with a fixed historical zone-hour profile, read one H/2 ahead. This
     gives a balance index phi_z = (D_z - S_z) / (D_z + S_z + 1) in [-1, 1].

  3. Acceptance- and fairness-weighted matching. For each mode, a maximum-weight matching
     (Hungarian) of idle drivers to pending requests, with weight
         W(i,k) = p(i,k) * m_i * (V0 - eta_ik + U_k) + gamma * phi(dest_k)
     where
       p(i,k)   acceptance estimate: the driver's smoothed acceptance rate, shifted by
                the pickup time on a logistic scale (paper eq. 1);
       m_i      fairness multiplier 1 + eta_f * clip((e_med - e_i) / e_med, -1, 1), where e_i
                is the driver's net earnings per online hour today (paper eq. 11 uses
                assignment success rate; here income is what makes drivers quit);
       U_k      rider urgency: minutes waited plus a bonus per earlier rejection, so riders
                close to giving up are served first;
       phi      destination bonus: a trip that ends where drivers will be short also moves
                supply where it is needed.
     Pairs over the pickup radius, or with a driver who already turned the request down, are
     excluded. The airport queue (first come, first served) is kept as in the baseline.

  4. Fair look-ahead repositioning. Every R epochs, surplus zones (S_z > D_z) send their
     longest-idle free drivers to deficit zones by an exact transport solution (rectangular
     Hungarian on supply and demand units, cost = travel time, at most T_max). Among
     drivers able to move, low earners go first.

Everything is deterministic: the same observation and history always give the same action.

Variant flags, used for the paper port and the ablations (scripts/47):
  lookahead=False      snapshot balance: pending vs idle only, as in the paper
  fairness="asr"       paper eq. 11 on offers received / available epochs
  fairness="none"      no fairness term
  dest_bonus=False     no gamma * phi(dest) term
  urgency=False        no U_k
  accept="distance"    p = exp(-lambda * pickup km), paper eq. 1 (no per-driver rate)
  value="profit_rate"  paper eq. 5: p * (fare - cost) / (pickup + trip time)
  reposition="flow" | "baseline" | "none"
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..policies import Action, Observation, Policy

OFF, IDLE, OFFERED, PICKUP, OCCUPIED, REPO, OUTSIDE = range(7)
NEG = -1e9


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


class LAFA(Policy):
    name = "lafa"
    version = "1"

    def __init__(self, profile=None, *, V0=15.0, eta_f=0.5, gamma=3.0, horizon_min=15.0, mix=0.5,
                 reposition_every=10, max_moves=60, max_move_s=900.0, min_idle_move_s=300.0,
                 lam_eta=0.15, prior_n=4.0, urg_per_min=1.0, urg_per_reject=2.0,
                 lookahead=True, fairness="income", dest_bonus=True, urgency=True,
                 accept="driver", value="eta", reposition="flow", fair_add=True, fair_min=2.0, tau=1.5, name=None):
        self.profile = profile            # (2, 24, Z) requests per hour per zone, or None
        self.V0, self.eta_f, self.gamma = V0, eta_f, gamma
        self.H = horizon_min * 60.0
        self.mix = mix if profile is not None else 0.0
        self.reposition_every, self.max_moves = reposition_every, max_moves
        self.max_move_s, self.min_idle_move_s = max_move_s, min_idle_move_s
        self.lam_eta, self.prior_n = lam_eta, prior_n
        self.urg_per_min, self.urg_per_reject = urg_per_min, urg_per_reject
        self.lookahead, self.fairness, self.dest_bonus = lookahead, fairness, dest_bonus
        self.urgency, self.accept, self.value, self.reposition = urgency, accept, value, reposition
        self.fair_add, self.fair_min, self.tau = fair_add, fair_min, tau
        if name:
            self.name = name
        self._n = 0
        self._ready = False

    # ------------------------------------------------------------------ state
    def _init(self, n):
        self.offers_n = np.zeros(n)           # offers sent to each driver today
        self.acc_n = np.zeros(n)              # of which accepted
        self.avail_n = np.zeros(n)            # epochs idle while requests of the mode were pending
        self.online_s = np.zeros(n)
        self.free_at = np.full(n, np.inf)     # expected time a busy driver drops off
        self.free_zone = np.full(n, -1)
        self.open = {}                        # driver -> (request, t_sent, eta, origin, dest, external)
        self.req_seen = {}                    # request -> rejections seen
        self._ready = True

    def _book(self, obs):
        st = obs.fleet["status"]
        if not self._ready:
            self._init(len(st))
        dt = obs.fleet.get("epoch_s", 30.0)
        self.online_s[st != OFF] += dt
        # resolve offers sent last epoch: accepted -> the driver is now on the way
        for i, (k, t0, eta, oz, dz, ext) in list(self.open.items()):
            if st[i] == OFFERED:
                continue
            self.offers_n[i] += 1
            if st[i] in (PICKUP, OCCUPIED, OUTSIDE):
                self.acc_n[i] += 1
                trip = obs.zone_tt[oz, dz] if not ext else 3 * 3600.0
                self.free_at[i] = t0 + eta + trip + 60.0
                self.free_zone[i] = -1 if ext else dz
            del self.open[i]
        done = ~np.isin(st, (PICKUP, OCCUPIED, OUTSIDE))
        self.free_at[done] = np.inf
        self.free_zone[done] = -1
        self.st = st

    def _income_rate(self, obs):
        inc = obs.fleet["income"]
        h = self.online_s / 3600.0
        rate = inc / np.maximum(h, 0.5)
        on = (self.st != OFF) & (h >= 1.0)
        med = float(np.median(rate[on])) if on.sum() >= 10 else np.nan
        return rate, h, med

    def _fair_mult(self, obs, drivers):
        if self.fairness == "none":
            return np.ones(len(drivers))
        if self.fairness == "asr":                      # paper eq. 11 on offers / available epochs
            asr = self.offers_n / np.maximum(self.avail_n, 1.0)
            act = self.avail_n > 0
            mean = float(asr[act].mean()) if act.any() else 0.0
            return np.clip(1.0 + mean - asr[drivers], 0.5, 1.5)
        rate, h, med = self._income_rate(obs)
        if not np.isfinite(med) or med <= 0:
            return np.ones(len(drivers))
        f = np.clip((med - rate[drivers]) / med, -1, 1) * np.minimum(1.0, h[drivers])
        return 1.0 + self.eta_f * f

    def _p_accept(self, obs, drivers, eta_min, km):
        if self.accept == "distance":
            return np.exp(-0.1 * km)                    # paper eq. 1, lambda = 0.1 per km
        p0 = self.acc_n.sum() / max(self.offers_n.sum(), 1.0) if self.offers_n.sum() >= 50 else 0.85
        r = (self.acc_n[drivers] + self.prior_n * p0) / (self.offers_n[drivers] + self.prior_n)
        return _sigmoid(_logit(r)[:, None] - self.lam_eta * (eta_min - 4.0))

    # ------------------------------------------------------------------ balance
    def _balance(self, obs, idle_free, Z):
        """Demand and supply per zone over the next H seconds, and phi in [-1, 1]."""
        pend = np.bincount(obs.pending.origin_zone, minlength=Z).astype(float)
        if not self.lookahead:
            D = pend
            S = np.bincount(idle_free.zone, minlength=Z).astype(float)
        else:
            rate = obs.recent_demand / obs.recent_window_s          # per second
            if self.mix > 0:
                h = int(((obs.t + self.H / 2) // 3600) % 24)
                rate = (1 - self.mix) * rate + self.mix * self.profile[obs.fleet["day_type"], h] / 3600.0
            D = pend + rate * self.H
            up = (self.free_at <= obs.t + self.H) & (self.free_zone >= 0)
            S = (np.bincount(idle_free.zone, minlength=Z) + obs.repositioning_to
                 + 0.8 * np.bincount(self.free_zone[up], minlength=Z)).astype(float)
        phi = (D - S) / (D + S + 1.0)
        return D, S, phi

    # ------------------------------------------------------------------ act
    def act(self, obs: Observation) -> Action:
        self._n += 1
        self._book(obs)
        act = Action()
        idle, pend = obs.idle, obs.pending
        Z = len(obs.recent_demand)
        used, taken = set(), set()
        az = obs.fleet.get("airport_zone", -1)
        _, _, phi = self._balance(obs, idle, Z)
        speed = obs.fleet["zone_dist"] / np.maximum(obs.zone_tt, 1.0)       # m/s, this hour
        modes = np.unique(pend["mode"]) if len(pend) else []
        for j in modes:
            I = idle[idle["mode"] == j]
            P = pend[pend["mode"] == j]
            if not len(I) or not len(P):
                continue
            self.avail_n[I.driver_id.to_numpy()] += 1
            if az >= 0:                                              # airport FIFO queue, as baseline
                qd = I[I.zone == az].sort_values("idle_since")
                qr = P[P.origin_zone == az].sort_values("t_request")
                for d, k in zip(qd.driver_id.to_numpy(), qr.request_id.to_numpy()):
                    self._offer(act, obs, int(d), int(k), P, used, taken)
                I = I[~I.driver_id.isin(used)]
                P = P[~P.request_id.isin(taken)]
                if not len(I) or not len(P):
                    continue
            drv = I.driver_id.to_numpy()
            eta = obs.fleet["eta"](I.node.to_numpy()[:, None], P.origin_node.to_numpy()[None, :], j)
            ok = eta <= obs.max_pickup_s
            for c, ex in enumerate(P.excluded):
                if ex:
                    ok[np.isin(drv, list(ex)), c] = False
            if not ok.any():
                continue
            eta_min = eta / 60.0
            oz, dz = P.origin_zone.to_numpy(), P.dest_zone.to_numpy()
            km = eta * speed[I.zone.to_numpy()][:, oz] / 1000.0
            p = self._p_accept(obs, drv, eta_min, km)
            m = self._fair_mult(obs, drv)[:, None]
            if self.value == "profit_rate":                         # paper eq. 5
                kappa = obs.fleet["cost_per_km"][drv][:, None]
                trip_s = obs.zone_tt[oz, dz][None, :]
                trip_km = obs.fleet["zone_dist"][oz, dz][None, :] / 1000.0
                prof = P.quote.to_numpy()[None, :] - kappa * (km + trip_km)
                base = prof / ((eta + trip_s) / 60.0 + 1.0)
                base = base / max(np.abs(base[ok]).mean(), 1e-6) * self.V0     # same scale as V0
            else:
                base = self.V0 - eta_min
            if self.urgency:
                waited = (obs.t - P.t_request.to_numpy()) / 60.0
                nrej = np.array([len(e) for e in P.excluded])
                base = base + (self.urg_per_min * waited + self.urg_per_reject * nrej)[None, :]
            if self.fair_add:
                # expected-delay form: a rejection costs about tau minutes before the next offer
                W = base - (1.0 - p) * self.tau + self.fair_min * (m - 1.0) / max(self.eta_f, 1e-9)
            else:
                W = p * m * base                                    # paper eq. 6/11 form
            if self.dest_bonus:
                W = W + self.gamma * phi[dz][None, :]
            W = np.where(ok, W, NEG)
            r, c = linear_sum_assignment(W, maximize=True)
            for a, b in zip(r, c):
                if ok[a, b]:
                    self._offer(act, obs, int(drv[a]), int(P.request_id.iloc[b]), P, used, taken,
                                eta=float(eta[a, b]))
        free = idle[~idle.driver_id.isin(used)]
        if self.reposition_every and self._n % self.reposition_every == 0 and len(free):
            if self.reposition == "flow":
                act.dispatches = self._flow_moves(obs, free, Z)
            elif self.reposition == "baseline":
                from .sim import HDDispatch
                act.dispatches = HDDispatch._rebalance(HDDispatch(max_moves=self.max_moves), obs, free)
        act.info = {"policy": self.name}
        return act

    def _offer(self, act, obs, d, k, P, used, taken, eta=None):
        act.offers.append((d, k))
        used.add(d)
        taken.add(k)
        row = P[P.request_id == k].iloc[0]
        if eta is None:
            eta = float(obs.intra_zone_s[int(row.origin_zone)])
        self.open[d] = (k, obs.t, eta, int(row.origin_zone), int(row.dest_zone), bool(row.external))

    def _flow_moves(self, obs, free, Z):
        """Transport surplus drivers to deficit zones (exact, by rectangular assignment)."""
        D, S, _ = self._balance(obs, free, Z)
        gap = S - D
        mov = free[obs.t - free.idle_since >= self.min_idle_move_s]
        if not len(mov):
            return []
        prio = self._fair_mult(obs, mov.driver_id.to_numpy())
        mov = mov.assign(prio=prio, idle_s=obs.t - mov.idle_since.to_numpy())
        units = []
        for z in np.flatnonzero(gap >= 1.0):
            g = mov[mov.zone == z].sort_values(["prio", "idle_s"], ascending=False)
            units += [(int(d), int(z)) for d in g.driver_id.to_numpy()[: int(gap[z])]]
        need = [int(z) for z in np.flatnonzero(gap <= -1.0) for _ in range(int(-gap[z]))]
        if not units or not need:
            return []
        src = np.array([z for _, z in units])
        cost = obs.zone_tt[src][:, need].astype(float)
        cost = np.where(cost <= self.max_move_s, cost, 1e7)
        r, c = linear_sum_assignment(cost)
        order = np.argsort(cost[r, c])
        out = []
        for x in order[: self.max_moves]:
            a, b = r[x], c[x]
            if cost[a, b] < 1e7 and need[b] != src[a]:
                out.append((units[a][0], need[b]))
        return out


# ---------------------------------------------------------------------- profile
def build_profile(city_key: str, root: Path) -> np.ndarray:
    """Historical requests per hour per zone, (daytype, hour, zone), from the saved baseline
    season (data/<city>/hd_runs/season_*_seed0). A fixed table: no learning."""
    import pandas as pd
    out = root / "data" / city_key / "lafa_profile.npy"
    if out.exists():
        return np.load(out)
    days = sorted((root / "data" / city_key / "hd_runs").glob("season_*_seed0/20*"))
    from .demand import Geography
    from .. import cities
    Z = len(Geography(cities.get(city_key)).zones)
    prof = np.zeros((2, 24, Z))
    n = np.zeros(2)
    for d in days:
        r = pd.read_parquet(d / "requests.parquet", columns=["t_request", "origin_zone", "status"])
        r = r[r.status != "not_raised"]
        dt = int(pd.Timestamp(d.name).weekday() >= 5)
        h = (r.t_request // 3600).astype(int).clip(0, 23)
        np.add.at(prof[dt], (h.to_numpy(), r.origin_zone.to_numpy()), 1)
        n[dt] += 1
    prof /= np.maximum(n, 1)[:, None, None]
    np.save(out, prof)
    return prof


VARIANTS = {
    # name: kwargs. "lafa" is the proposed method; "rec2assign" ports the paper as closely as
    # the offer-and-accept setting allows; the rest each remove one LAFA component.
    "lafa": {},
    "rec2assign": dict(lookahead=False, fairness="asr", dest_bonus=False, urgency=False,
                       accept="distance", value="profit_rate", reposition="baseline", fair_add=False),
    "lafa_fair_mult": dict(fair_add=False),
    "lafa_fair4": dict(fair_min=4.0),
    "lafa_tau0": dict(tau=0.0),
    "lafa_tau3": dict(tau=3.0),
    "lafa_no_lookahead": dict(lookahead=False),
    "lafa_no_fair": dict(fairness="none"),
    "lafa_asr_fair": dict(fairness="asr"),
    "lafa_no_dest": dict(dest_bonus=False),
    "lafa_no_urgency": dict(urgency=False),
    "lafa_no_accept": dict(accept="distance"),
    "lafa_base_repo": dict(reposition="baseline"),
}


def factory(variant: str, profile):
    kw = dict(VARIANTS[variant])
    return lambda: LAFA(profile=profile, name=variant, **kw)
