"""CCD: Contest-Credit Dispatch. A deterministic matching rule for competing drivers.

The problem. Every epoch several idle drivers can reach the same rider. The platform picks
one; the others keep waiting. The usual rule (minimum total pickup time) is best for riders
but drivers experience it as a lottery decided by a few hundred metres: a driver who just
dropped someone off nearby takes the ride from a driver who has waited 25 minutes one street
further away. Pure first-come-first-served (an airport queue everywhere) is fair to drivers but
sends far drivers and makes riders wait. CCD makes the trade explicit and bounded.

Definitions (per epoch, per vehicle mode):
  eta(i,k)    platform pickup estimate for idle driver i and pending request k
  e*(k)       the best pickup time any feasible driver can give k
  slack(k)    delta * max(0, 1 - waited_k / W): how much extra pickup time k may absorb;
              riders who have already waited W minutes get no slack
  C(k)        the CONTEST of k: drivers with eta(i,k) <= e*(k) + slack(k). These drivers are
              "essentially as good" for the rider, so choosing among them is a driver question.
  free(i)     minutes since driver i last finished a trip or came online (NOT reset by
              rejecting an offer or by repositioning, unlike the simulator's idle clock)
  credit(i)   a zero-sum fare-share account (deficit round robin over contests): when k is
              given to j, every contest member who got nothing earns an equal share of k's
              fare, and j pays the full fare. A driver who keeps losing contests builds credit;
              a driver who keeps winning goes negative. Sum over drivers stays 0.
  like(i,k)   the driver's own revealed preference: smoothed acceptance rate of i for offers
              in the same category as k (pickup <=3 / 3-6 / >6 min x fare below/above the
              epoch's median). Counts only.

Priority and matching:
  pi(i) = free(i) + rho * credit(i) / mean_fare          (minutes)
  W(i,k) = M + pi(i) - beta * eta(i,k)[min]              if i in C(k) and like(i,k) >= theta
         = M - L - beta * eta(i,k)[min]                  otherwise (feasible pair)
  with M > L > max pi. A maximum-weight (Hungarian) assignment on W then, lexicographically,
    1. serves the largest possible number of riders (as many as the min-pickup rule),
    2. uses as few out-of-contest or disliked pairs as possible,
    3. gives contested rides to the drivers with the highest priority,
    4. breaks remaining ties by pickup time.
  Afterwards credits are settled for every contest (above). The airport queue is unchanged.

Guarantees, by construction:
  * riders served per epoch = maximum matching size (same as the min-pickup baseline);
  * a ride given inside a contest costs the rider at most slack(k) <= delta extra pickup time
    over the best available driver, and no extra once they have waited W minutes;
  * credits are conserved (sum 0), so priority cannot inflate.
Everything is deterministic: same observation and history -> same action.

Variants (scripts/49): delta (0 = min-pickup with priority ties only), rho = 0 (no credits),
use_free = False (credits only), theta = 0 (no preference memory), fifo=True (priority for
every feasible pair: pure longest-waiting-first, the queue extreme).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..policies import Action, Observation, Policy

OFF, IDLE, OFFERED, PICKUP, OCCUPIED, REPO, OUTSIDE, BREAK = range(8)
BUSY = (PICKUP, OCCUPIED, OUTSIDE)


class FreeClock:
    """Minutes since each driver last finished a trip or came online (shared by the policy
    and the happiness instrumentation, so every policy is measured the same way)."""

    def __init__(self):
        self.prev = None

    def update(self, obs):
        st = obs.fleet["status"]
        if self.prev is None:
            self.prev = np.full(len(st), OFF)
            self.since = np.full(len(st), obs.t)
        idle_like = np.isin(st, (IDLE, OFFERED, REPO))
        was_away = ~np.isin(self.prev, (IDLE, OFFERED, REPO))
        start = idle_like & was_away
        self.since[start] = obs.t
        self.prev = st.copy()
        return self.since


class CCD(Policy):
    name = "ccd"
    version = "1"

    def __init__(self, delta_s=60.0, wait_cap_min=5.0, rho=1.0, use_free=True, theta=0.0, beta=0.2,
                 prior_n=3.0, fifo=False, assort=True, A=10.0, name=None, rebalance=True):
        self.delta, self.W = delta_s, wait_cap_min
        self.rho, self.use_free, self.theta, self.beta, self.prior_n = rho, use_free, theta, beta, prior_n
        self.fifo, self.rebalance, self.assort, self.A = fifo, rebalance, assort, A
        if name:
            self.name = name
        self.clock = FreeClock()
        self._n = 0
        self.credit = None
        self.open = {}

    # ------------------------------------------------------------ revealed preferences
    @staticmethod
    def _cat(eta_min, fare_hi):
        return np.digitize(eta_min, [3.0, 6.0]) * 2 + fare_hi.astype(int)          # 0..5

    def _book(self, obs):
        st = obs.fleet["status"]
        if self.credit is None:
            n = len(st)
            self.credit = np.zeros(n)
            self.cat_n = np.zeros((n, 6))
            self.cat_a = np.zeros((n, 6))
        for i, c in list(self.open.items()):
            if st[i] == OFFERED:
                continue
            self.cat_n[i, c] += 1
            if st[i] in BUSY:
                self.cat_a[i, c] += 1
            del self.open[i]

    def _like(self, drv, cat):
        n, a = self.cat_n[drv[:, None], cat], self.cat_a[drv[:, None], cat]
        tot_n, tot_a = self.cat_n[drv].sum(1, keepdims=True), self.cat_a[drv].sum(1, keepdims=True)
        own = (tot_a + 2 * 0.85) / (tot_n + 2)                    # driver's overall rate as prior
        return (a + self.prior_n * own) / (n + self.prior_n)

    # ------------------------------------------------------------ act
    def act(self, obs: Observation) -> Action:
        self._n += 1
        self._book(obs)
        free_since = self.clock.update(obs)
        act = Action()
        idle, pend = obs.idle, obs.pending
        used, taken = set(), set()
        az = obs.fleet.get("airport_zone", -1)
        fares = pend.quote.to_numpy()
        mean_fare = float(fares.mean()) if len(fares) else 1.0
        for j in (np.unique(pend["mode"]) if len(pend) else []):
            I = idle[idle["mode"] == j]
            P = pend[pend["mode"] == j]
            if not len(I) or not len(P):
                continue
            if az >= 0:                                           # airport queue, as the baseline
                qd = I[I.zone == az].sort_values("idle_since")
                qr = P[P.origin_zone == az].sort_values("t_request")
                for d, k in zip(qd.driver_id.to_numpy(), qr.request_id.to_numpy()):
                    act.offers.append((int(d), int(k)))
                    used.add(int(d))
                    taken.add(int(k))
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
            e_best = np.where(ok, eta, np.inf).min(0)
            waited = (obs.t - P.t_request.to_numpy()) / 60.0
            slack = self.delta * np.clip(1.0 - waited / self.W, 0.0, 1.0)
            contest = ok & (eta <= (e_best + slack)[None, :] + 1e-6)
            if self.fifo:
                contest = ok.copy()
            fare = P.quote.to_numpy()
            fare_hi = fare >= np.median(fare)
            cat = self._cat(eta / 60.0, np.broadcast_to(fare_hi[None, :], eta.shape))
            if self.theta > 0:
                good = self._like(drv, cat) >= self.theta
                # a disliked pair stays in the contest if nobody in the contest likes the ride
                anyone = (contest & good).any(0)
                contest = contest & (good | ~anyone[None, :])
            pi = np.zeros(len(drv))
            if self.use_free:
                pi += (obs.t - free_since[drv]) / 60.0
            pi += self.rho * self.credit[drv] / max(mean_fare, 1e-6)
            pi = np.clip(pi, -120.0, 240.0)
            L = 1000.0
            M = 1e5
            if self.assort:
                # value allocation: priority rank q in [0, 1] times the ride's relative fare, so
                # inside the contests the longest-waiting / most owed drivers get the best rides
                q = (np.argsort(np.argsort(pi)) + 1.0) / len(pi)
                v = fare / max(float(fare.mean()), 1e-6)
                gain = self.A * q[:, None] * v[None, :]
            else:
                gain = np.broadcast_to(pi[:, None], eta.shape)
            Wt = np.where(contest, M + gain, M - L) - self.beta * eta / 60.0
            Wt = np.where(ok, Wt, -1e9)
            r, c = linear_sum_assignment(Wt, maximize=True)
            matched = {}
            for a, b in zip(r, c):
                if ok[a, b]:
                    d, k = int(drv[a]), int(P.request_id.iloc[b])
                    act.offers.append((d, k))
                    used.add(d)
                    matched[b] = a
                    self.open[d] = int(cat[a, b])
            # settle the contests: zero-sum fare shares
            got = np.zeros(len(drv), bool)
            got[list(matched.values())] = True
            for b, a in matched.items():
                members = np.flatnonzero(contest[:, b] & (~got | (np.arange(len(drv)) == a)))
                if len(members) <= 1:
                    continue
                share = fare[b] / len(members)
                self.credit[drv[members]] += share
                self.credit[drv[a]] -= fare[b]
        free = idle[~idle.driver_id.isin(used)]
        if self.rebalance and self._n % 10 == 0 and len(free):
            from .sim import HDDispatch                               # unchanged, same for all policies
            act.dispatches = HDDispatch._rebalance(HDDispatch(), obs, free)
        act.info = {"policy": self.name}
        return act


VARIANTS = {
    "ccd": {},
    "ccd_d0": dict(delta_s=0.0),
    "ccd_d30": dict(delta_s=30.0),
    "ccd_d90": dict(delta_s=90.0),
    "ccd_d180": dict(delta_s=180.0),
    "ccd_no_credit": dict(rho=0.0),
    "ccd_credit_only": dict(use_free=False),
    "ccd_like": dict(theta=0.5),
    "ccd_no_value": dict(assort=False),
    "fifo": dict(fifo=True, theta=0.0, rho=0.0, assort=False),
}


def factory(variant):
    kw = VARIANTS[variant]
    return lambda: CCD(name=variant, **kw)
