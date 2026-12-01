# Contest-Credit Dispatch (CCD)

A deterministic matching algorithm for ride-hailing drivers who compete for the same riders.
Code: `world/hd/ccd.py`. Evaluation: `scripts/49_ccd_season.py` (seasons) and `scripts/50_ccd_report.py` (report).

## 1. The problem: competing drivers

Every 30 s the platform has a set of idle drivers and a set of waiting riders. Often several drivers can reach the same rider about equally fast. The platform gives the ride to one of them, and the others keep waiting.

**Nearest driver (the usual rule, our baseline).** It minimises total pickup time, which is best for riders. Drivers experience it as a lottery decided by a few hundred metres. A driver who has just dropped someone off nearby takes the ride from a driver who has waited 25 minutes one street away. Drivers call this queue-jumping. It is the main complaint in driver surveys, and it pushes income apart. In our simulator, low income makes drivers quit.

**Longest-waiting-first (an airport queue everywhere).** It is fair to drivers, but it sends far-away drivers. In San Francisco, one day: rider wait 2.9 → 5.8 min, completed rides 90% → 82%.

**The question:** how can the platform choose among competing drivers so that drivers feel fairly treated, while riders lose a bounded and small amount?

## 2. Ideas

1. **Contests.** For each rider k, the drivers who are almost as good as the best one form a contest: pickup within a slack of the best available pickup. Inside a contest, the choice does not matter to the rider, so it can be made for the drivers. Outside it, the rider's interest decides. The slack shrinks to zero for riders who have already waited W = 5 min. Contests are defined per driver and per rider, with no zones.
2. **Priority = waiting time + owed value.** A driver's priority is:
   - minutes since their last trip ended. Rejecting an offer or repositioning does not reset this clock, unlike the simulator's own idle clock;
   - plus a credit balance. The balance is a zero-sum account (deficit round robin, as in network packet scheduling). When a contested ride goes to driver j, every contest member left without a ride earns an equal share of its fare, and j pays the whole fare. Drivers who keep losing build credit; drivers who keep winning go negative.
3. **Value allocation.** When several riders and several drivers are in play, many assignments have almost the same total pickup time. Among them, CCD gives the higher-fare rides to the higher-priority drivers. The score uses (priority rank) × (relative fare), so the matching is assortative. Drivers are compensated through what the ride is worth, not only through getting a ride, which costs riders almost nothing.
4. **Lexicographic matching.** A single maximum-weight assignment (Hungarian algorithm) does four things, in order:
   - (i) serves as many riders as possible (as many as the nearest-driver rule);
   - (ii) uses as few out-of-contest pairs as possible;
   - (iii) maximises allocated priority × value inside contests;
   - (iv) breaks ties by pickup time.

## 3. Algorithm (every epoch, per vehicle type)

Parameters:
- slack δ = 60 s (30 s is the low-cost setting)
- W = 5 min
- ρ = 1 (credit weight, in mean fares)
- A = 10
- β = 0.2 per min
- L = 1000, M = 10^5 (lexicographic constants)

```
State per driver i (reset daily): free_since_i (last trip end or log-on), credit_i (sum over drivers = 0)

1  free clock: free_since_i <- t when driver i becomes idle from a trip, log-on or break
               (a rejected offer or a repositioning does not reset it)

2  contests
   for each waiting rider k:
      e*_k    = min over feasible drivers of eta(i, k)    (feasible: within pickup radius, has not rejected k)
      slack_k = delta * max(0, 1 - waited_k / W)
      C_k     = { i feasible : eta(i, k) <= e*_k + slack_k }

3  priority
   pi_i = (t - free_since_i)[min] + rho * credit_i / mean fare
   q_i  = rank of pi_i among the idle drivers, scaled to (0, 1]
   v_k  = fare_k / mean fare

4  matching (Hungarian, maximise)
   W(i, k) = M + A * q_i * v_k - beta * eta(i, k)[min]    if i in C_k
           = M - L - beta * eta(i, k)[min]                 if feasible but i not in C_k
   offers  = argmax over assignments of the sum of W      (infeasible pairs excluded)

5  settle the contests (zero-sum)
   for each offer (j, k) with S = members of C_k who got no offer, plus j, and |S| > 1:
      credit_i += fare_k / |S|   for i in S
      credit_j -= fare_k
```

The airport queue (first come, first served) and the platform's repositioning are left exactly as in the baseline, so the experiment isolates who gets which ride.

## 4. Properties (by construction)

- **Riders served:** each epoch serves the maximum possible number of riders, as many as the nearest-driver rule, because M dominates every other term.
- **Bounded rider cost:** a ride given inside a contest has pickup ≤ best available + slack_k ≤ δ. Riders who have already waited 5 min always get the best available driver.
- **No inflation:** credits are conserved (the sum over drivers is 0), so priorities cannot grow without bound together.
- **One knob:** δ moves the rule from the nearest-driver rule (δ = 0, with value allocation only) towards a driver queue (large δ). The report shows the whole frontier.
- **Deterministic:** the same observation and history always give the same action. There are no random numbers and no learned parameters. The only inputs are counts and clocks the platform already keeps.
- **Cost:** one Hungarian assignment per epoch and vehicle type, O(N³), the same order as the baseline. The measured policy time per simulated day is about 10 s vs 8 s for the baseline in SF.

## 5. How driver happiness is measured (the same for every policy)

A wrapper around the policy records, every epoch:
- **Envy event (queue-jumping):** an idle driver who had been free ≥ 5 min longer than the winner, and whose pickup was within 60 s of the winner's, watches the ride go to the winner. Counted at most once per driver per epoch, and reported per driver-hour.
- **Closer driver skipped:** an idle driver ≥ 60 s closer than the winner gets nothing. This is the price paid by the riders' side.
- **Wait between trips:** minutes from becoming free to the next offer (mean, 90th percentile, share > 20 min).

The tables also give:
- earnings: net per hour (mean, lowest 10%), Jain index, Gini;
- offer rejections;
- quits;
- rider outcomes: completion, wait, 90th-percentile wait.

## 6. What is new

- **The contest abstraction:** "which drivers are interchangeable for this rider" is defined from the rider's own pickup slack. It separates rider-relevant from driver-relevant choices without zones, and gives a hard per-ride bound on the rider's cost.
- **Zero-sum contest credits:** deficit round robin, from packet scheduling, applied to ride contests, so that drivers who keep losing near-ties are paid back later.
- **Fairness through value allocation:** the assortative matching of priority to fare compensates drivers through ride value at almost no pickup cost, instead of only through who gets a ride.
- **Evaluation of driver happiness from the driver's point of view:** envy, skipped-closer events and waits are measured identically for all policies, in a closed-loop simulator where drivers react (they reject and quit) and riders react (they cancel and lose loyalty).

**Related ideas, for context:**
- The airport FIFO queue is the δ → ∞ extreme.
- Fair matching work usually equalises income with a weighted objective. Rec2Assign (ICDE 2026) balances how often workers win under competition, using assignment success rate.
- CCD instead bounds the rider cost per ride and settles near-ties between competing drivers explicitly.
