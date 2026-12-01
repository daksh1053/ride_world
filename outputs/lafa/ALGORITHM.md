# LAFA: Look-Ahead Flow and Fair Assignment

A deterministic dispatch algorithm for ride-hailing. Code: `world/hd/lafa.py`.
Evaluation: `scripts/47_lafa_season.py` (seasons) and `scripts/48_lafa_report.py` (report).

## 1. Setting

The platform decides every epoch (30 s) in the simulated city (San Francisco or Pune road network, zones Z).

**What it sees:**
- idle drivers i (position, zone, mode, idle since);
- pending requests k (origin, destination zone, mode, quoted fare, request time, drivers who already rejected k);
- typical zone-to-zone travel times and distances for the hour;
- recent request counts;
- each driver's status, today's net income, and cost per km.

**What it does:**
- sends one offer per request to one idle driver of the same mode. The driver accepts or rejects; the platform does not know the driver's acceptance rule.
- sends repositioning instructions to idle drivers. They comply or not.

**What happens in response:**
- Riders cancel if the pickup takes too long.
- Drivers whose earnings stay below 60% of their reservation wage for 3 days may quit (season dynamics).

**Objectives, in order:**
1. Serve riders: completion, wait, cancellations.
2. Keep total driver income.
3. Make driver earnings fair: Jain index and lowest-10% net income per online hour. This feeds back into 1 through retention.

## 2. Starting point: Rec2Assign (Chen et al., ICDE 2026)

Rec2Assign recommends tasks to workers in spatial crowdsourcing. It does three things:
- **(a) MSPR:** max-weight matching with weight = p(w,s) × profit rate, where p = exp(−λ·distance) (eqs. 1, 5–6).
- **(b) SDFB:** a min-cost max-flow between grid cells with surplus and deficit on the current snapshot. It gives each worker a "suitable region" and up-weights tasks there (eq. 10).
- **(c) Fairness-aware assignment:** multiplies weights by (1 + mean ASR − ASR_w), where ASR is the worker's assignment success rate (eq. 11).

## 3. What LAFA changes, and why

| | Rec2Assign | LAFA | Reason in ride-hailing |
|---|---|---|---|
| Acceptance | p = exp(−λ·km), same for all workers | per-driver smoothed acceptance count, shifted on a logit scale by pickup minutes | drivers differ a lot; a rejection costs the rider ~1–2 min |
| How acceptance enters | multiplies the value: p × profit | **expected delay**: value − (1 − p) × τ | the multiplicative form lets reliable but far drivers win and concentrates trips (measured: Jain .85 → .76 without fairness) |
| Balance | snapshot: current tasks vs idle workers | **look-ahead H = 15 min**: pending + forecast arrivals (recent rate mixed with a fixed zone-hour profile) vs idle + already heading there + **drivers who will drop off there** | demand shifts within minutes, and busy drivers become supply when they drop off |
| Use of the balance | up-weight tasks in the worker's region | (i) **destination bonus** γ·φ(dest) in matching, and (ii) **exact transport repositioning** of surplus drivers | a trip that ends in a short zone fixes imbalance for free; idle drivers can be moved |
| Fairness signal | assignment success rate | **net income per online hour** (today, shrunk for drivers online < 1 h) | income is what drivers experience and what makes them quit |
| How fairness enters | multiplies the weight | **additive tie-break in minutes** (± 2 min) | multiplying by up to 1.5 lets a low earner 10 min away beat a driver 2 min away (measured: long-pickup cancellations doubled) |
| Rider side | none | **urgency** U_k = minutes waited + 2 per earlier rejection | riders close to their patience limit are served first |
| Repositioning order | none | low earners and the longest idle move first | moving into a deficit zone is a better chance of a trip |

## 4. Algorithm

Constants (fixed, no training):
- V0 = 15 min (value of serving a ride)
- τ = 1.5 min (cost of a rejection)
- λ = 0.15 per min
- prior n0 = 4 offers
- H = 15 min, profile mix = 0.5, upcoming supply weight = 0.8
- γ = 3 min
- fairness span ±2 min, η = 0.5
- repositioning every R = 10 epochs, max 60 moves, T_max = 15 min, minimum idle 5 min

```
State per driver i (reset daily): offers_i, accepts_i, online_s_i, free_at_i, free_zone_i
Profile: requests per (daytype, hour, zone), the average of a past baseline season (fixed table)

every epoch t:
  1  BOOKKEEPING
     for each offer sent last epoch to i for request k:
        offers_i += 1
        if i is now on the way: accepts_i += 1
                               free_at_i = t_sent + eta + tt(o_k, d_k) + 60 s
                               free_zone_i = d_k
     online_s_i += 30 s for every driver not offline
     e_i = income_i / max(online_h_i, 0.5);  e_med = median of e_i over drivers online >= 1 h

  2  LOOK-AHEAD BALANCE  (per zone z)
     rate_z = (1 - mix) * recent_z + mix * profile[daytype, hour(t + H/2), z]
     D_z = pending_z + rate_z * H
     S_z = idle_z + heading_to_z + 0.8 * #{i : free_zone_i = z, free_at_i <= t + H}
     phi_z = (D_z - S_z) / (D_z + S_z + 1)                         in [-1, 1]

  3  MATCHING  (per mode; airport zone first come, first served)
     for idle driver i and pending request k with pickup eta_ik <= max radius,
     and i has not rejected k:
        r_i  = (accepts_i + n0 * p0) / (offers_i + n0)            smoothed acceptance rate
        p_ik = sigmoid(logit(r_i) - lambda * (eta_ik[min] - 4))
        f_i  = clip((e_med - e_i) / e_med, -1, 1) * min(1, online_h_i)
        U_k  = waited_k[min] + 2 * rejections_k
        W_ik = V0 - eta_ik + U_k - (1 - p_ik) * tau + 2 * f_i + gamma * phi_{dest_k}
     offers = Hungarian maximum-weight matching on W (infeasible pairs excluded)

  4  REPOSITIONING  (every R epochs)
     recompute D, S over the drivers left free
     surplus units:  in zones with S_z - D_z >= 1, the floor(S_z - D_z) movable drivers
                     (idle >= 5 min), ordered by (f_i desc, idle time desc)
     deficit units:  floor(D_z - S_z) copies of each zone with D_z - S_z >= 1
     cost(u, v) = tt(zone_u, zone_v), or infeasible if > T_max
     moves = rectangular Hungarian (minimum total travel time), keep the 60 cheapest
```

**Deterministic:** for a given observation and history, the action is fixed. There are no random numbers, sampling or learned weights. The only data-derived input is the historical zone-hour profile, which is an average table.

**Complexity per epoch:**
- Matching: O(N³) with N = max(idle, pending) per mode (Hungarian).
- Repositioning: O(U³) with U surplus/deficit units (U ≤ a few hundred).
- Bookkeeping: O(drivers).
- Measured cost (policy time per simulated day, out of 86,400 s of simulated time):
  - San Francisco: about 15 s for LAFA vs 6 s for the baseline.
  - Pune: about 50 s for LAFA vs 38 s for the baseline.

## 5. Claims we can make (to be backed by the results in `lafa_report.html`)

1. **A new problem setting** for Rec2Assign's ideas: offer-and-accept ride-hailing with rider patience and driver churn. In that setting, each of the paper's three components needs a different form:
   - expected-delay acceptance;
   - look-ahead flow with upcoming drop-offs;
   - income fairness as an additive tie-break.
2. **Look-ahead supply–demand transfer:** future demand from a deterministic forecast, and future supply from drivers who will drop off. The balance is used twice: as a destination bonus in matching, and as an exact transport plan for repositioning.
3. **Fairness on income rate with a bounded price:** fairness changes only which of the near drivers gets a ride. Its cost in pickup time is capped by the tie-break span.
4. **Evaluation in a closed-loop simulator with churn:** 14-day seasons in which unfair income makes drivers quit. Comparisons against the simulator's baseline and against a port of Rec2Assign, with ablations of every component.
