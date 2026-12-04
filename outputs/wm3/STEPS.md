# World model 3: the world at the level of each driver, rider and road

World model 2 (outputs/wm2/) turned each simulated day into counts per cell of a 64 x 64 grid
and predicted those counts. That is not the world of formulations/01_all_inputs_formulation.md,
where the state is every driver (position on the road graph, status, assignment, history),
every request and every road, and the model predicts their events. World model 3 does that.
The grid models remain as a baseline.

Plan, one stage at a time, each with a script, PNGs and an interactive page:
  1. the entity-level world state and the events to predict, rebuilt from the simulator logs
  2. the model: per-driver and per-request event heads on a graph of drivers, riders and roads
  3. rollouts: sample events, apply the fixed rules (lifecycle, one trip per driver, ledger)
  4. actions: offers and repositioning orders, driver by driver; fairness from trajectories

## Stage 1: the entity-level world (2026-10-18)
    Code: world/wm3/state.py (CityGraph, DayLog), scripts/16_wm3_world.py, world/wm3/viewer.html
    Data: the simulator already logs everything per entity for all 180 SF and 160 Pune days
    (data/<city>/hd_runs/wm2_seed*/<date>/: status changes, driven legs as road-node lists with
    arrival times, offers and answers, requests, all events with t_event and t_available,
    driver profiles, hidden driver traits). Nothing new is simulated and nothing is copied:
    a day is rebuilt in ~2 s (SF) / ~5 s (Pune).
    State every 30 s (the policy epoch), at boundary tau_t:
      drivers   status (8 kinds), exact position (edge u->v + share driven, or a node), current
                leg (pickup / trip / trip to a gateway / reposition / self-reposition / go home),
                its destination and metres left, assigned request, time in status, time online,
                today's trips, income, offers (rejected / unanswered), repositioning orders
                (declined), breaks, profile (mode, cost per km, tenure, rating, home, usual shift)
      requests  every open request: status (pending / offered / accepted / driver waiting),
                origin and destination node, mode, time waited, offers so far, quote
      roads     travel time / free-flow time of every edge (the router's 5-minute refresh,
                recomputed from the day's seeded traffic draw), 27,543 edges SF, 119,369 Pune
      actions   offers (driver -> request) and repositioning orders (driver -> zone) at tau_t
      events    everything in (tau_t, tau_t + 30 s]
    Counters use only events received by tau_t (t_available, eq. 5). Hidden traits are never
    in the state.
    Check against the simulator's own per-zone counts every 5 min of a whole day:
                 idle drivers   busy drivers   pending requests     (share in the right zone)
      SF         99.99%         99.89%         100%
      Pune       99.99%         99.85%         100%
      The few differences are drivers whose status changed in the same instant as the count.
      Two fixes were needed: the simulator counts a moving driver at the node where its leg
      started (kept as DayLog.stop), and Pune requests can expire unserved (request_expired).
    What the model must predict per 30-s step (one training day each):
      SF   69 events per step on average; offers accepted 81%, rejected 15%, unanswered 4%;
           repositioning orders followed 73%, declined 27%; moving drivers cover ~160 m per step
      Pune 113 events per step; offers 74 / 22 / 4%; orders followed 74%; ~190 m per step
    Hidden traits show in the history the state carries: share of offers accepted vs hidden
    accept bias r = .51 SF / .44 Pune; share of orders followed vs hidden compliance r = .53 / .46
    (8 days of one season). So per-driver history is the route to the compliance the grid
    model could not see.
    Viewer self-check: the page rebuilds 48 random driver records itself and all 48 equal
    state.py's.
    Outputs (outputs/wm3/stage1/):
      16_verify.png, 16_snapshot_sf_hd.png, 16_snapshot_pune_hd.png, 16_driver_day.png,
      16_targets.png, 16_hidden.png, 16_stage1.json,
      sf_hd_world.html, pune_hd_world.html (07:00-10:00; pan, zoom, play; click a driver or
      rider for its record, the action it received and its next-30-s events)

## Stage 2: the model (2026-10-18)
    Code: world/wm3/features.py (snapshot -> tokens and targets), world/wm3/data.py,
    world/wm3/model.py (WorldModel3), scripts/17_wm3_dataset.py, scripts/18_wm3_train.py,
    scripts/19_wm3_eval.py, scripts/21_wm3_pred_page.py
    One token per online driver, open request and zone, plus a global token (time, weekday,
    rain, congestion); a 4-layer transformer whose attention is biased by straight-line distance between
    tokens (heads from city-wide to ~300 m). Heads, each a likelihood of the next 30 s:
      online driver   own decision (none / offline / break / head home / self-reposition /
                      break end / re-enter / abandon reposition); answer to an offer (accept /
                      reject / no answer); answer to an order (follow / decline); zone of a
                      self-reposition
      offline driver  comes online
      request         rider cancels; rider boards (driver waiting at the pickup)
      zone            number of new requests per mode; each new request's origin road node,
                      destination zone or gateway, destination node, and whether the rider
                      declines the quote
    Driving, routes, fares and the request lifecycle are fixed rules (stage 3), not learned.
    Data: every 3rd minute of 180 SF + 160 Pune days (data/<city>/wm3v2/<date>.npz);
    train / val / test by date as world model 2. 3.5 M parameters (2.1 M in node tables).

    Leaks found and fixed (the first model, wm3_base, had them; kept in stage2/wm3_base/):
      quote      the simulator applies surge to the stored quote only when the rider accepts,
                 so "quote without surge while surge > 1" meant "declined". Now every request
                 carries the pre-surge quote (features.q_base).
      truncated  when a rider cancels during the pickup, or a shift or the day ends mid-leg,
                 the simulator stores the leg only up to the last node reached, so in the
                 rebuilt world the driver stood still before the event (83% of such requests
                 then cancelled vs 0.4%). state.DayLog._untruncate re-routes those legs with
                 the simulator's own router (it reproduces 190/190 complete pickup legs exactly)
                 and ends them at the cut. Stage 1's busy-driver zone match rose from
                 99.89 / 99.85% to 99.99 / 99.99% (SF / Pune).
    wm3_v2 (data without the leaks): 30,000 steps, 82 min on a 4 GB GPU, val total 15.48.
    Test NLL per instance, model vs historical-rate tables (lower is better), SF / Pune:
      driver decision      .0286 vs .0333   /  .0223 vs .0251
      offer answer         .533 vs .552     /  .616 vs .652
      order answer         .585 vs .591     /  .570 vs .582
      self-reposition zone .22 vs 3.29      /  .83 vs 3.81
      comes online         .0021 vs .0026   /  .0024 vs .0030
      rider cancels        .0332 vs .0360   /  .0365 vs .0474
      rider boards         .546 vs .568     /  .540 vs .565
      new requests         .105 vs .109     /  .231 vs .239
      origin node          3.69 vs 3.71     /  4.78 vs 4.91
      destination zone     4.22 vs 4.40     /  4.24 vs 4.33
      destination node     3.35 vs 3.40     /  4.69 vs 4.81
      quote declined       .212 vs .212     /  .211 vs .221
    Calibration (deciles) close to the diagonal for every binary head in both cities.
    Hidden traits: correlation of the model's per-driver acceptance / order-follow
    probability with the hidden trait, vs the driver's observed share so far:
      SF offer .31 vs .23, order .41 vs .37; Pune offer .19 vs .20, order .35 vs .30.
    (Numbers above are wm3_v2; the final model wm3_exo is at the end of this file.)
    Outputs (outputs/wm3/stage2/): 19_heads.png, 19_calibration.png, 19_hidden.png,
      19_eval.json, train_wm3_v2.csv, sf_hd_predictions.html, pune_hd_predictions.html;
      stage2/wm3_base/ the same for the leaky first model.

## Stage 3: rollouts (2026-10-18)
    Code: world/wm3/rollout.py (CityRules, ImaginedWorld), scripts/20_wm3_rollout.py,
    scripts/24_wm3_hourly.py, world/wm3/duo.html
    From the true state at 07:30, 12:00 and 17:30 of 6 test days per city, the model runs the
    next hour on its own samples (3 draws each); the platform is the simulator's own dispatch
    policy, run on the imagined state. Rules: routes on the live road times, pickup, trip and
    reposition legs, fares and surge, one trip per driver, the request lifecycle.
    Rollout mismatches found and fixed before wm3_v2's run:
      offer ETA  the simulator answers offers with a GPS-style ETA, the rollout used the zone
                 table (7.8 vs 3.3 min): Pune offers were rejected 1.7x too often
      modes      offers between different vehicle modes are dropped by the simulator
      online_s   time online today was frozen at the start; now counted every step
    Error after 60 min (mean abs. error / true value), wm3_base -> wm3_v2, persistence:
                           SF                      Pune
      online drivers       .048 -> .043  (.093)    .022 -> .029  (.068)
      idle                 .19  -> .24   (.49)     .070 -> .098  (.29)
      with rider           .114 -> .109  (.116)    .047 -> .041  (.139)
      repositioning        .23  -> .17   (.32)     .17  -> .17   (.24)
      on break             .40  -> .31   (.51)     .41  -> .32   (.31)
      riders waiting       .37  -> .34   (.44)     .41  -> .35   (.37)
      pickups (cum.)       .067 -> .089  (.095)    .069 -> .078  (.075)
      completed trips      .066 -> .082  (.113)    .064 -> .067  (.122)
      cancellations        .67  -> .19   (.35)     .66  -> .10   (.24)
      offers rejected      .30  -> .22   (.17)     1.04 -> .14   (.16)
      drivers going online 1.90 -> 2.06  (1.78)    .36  -> .35   (1.98)
    Drivers: AUC of "online at +60 min" .69 / .67; per-driver trips r .64 / .66, income r
    .74 / .86. Fairness: income Gini of the hour, mean abs. error .025 / .017 (true .51 / .77);
    share of online drivers with no income .031 / .025.
    Remaining gap, SF drivers coming online at noon and 17:30 (model ~20, simulator ~2): log-ons
    come in waves (usual shift start +- 45 min, once a day); the per-driver hazard is right on
    the waves but too high 2-3 h before a wave (24_hourly.png). Tried: Gaussian time bumps into
    the driver heads, fine-tuned 10k steps (wm3_tf) -> sharper tails but peaks too low and
    worse hourly sums; rejected, wm3_v2 stays.
    Outputs (outputs/wm3/stage3/): 20_kpis_sf_hd.png, 20_kpis_pune_hd.png, 20_errors.png,
      20_drivers.png, 20_fairness.png, 20_rollout.json, 20_drivers.csv, 24_hourly.png,
      24_hourly.json, sf_hd_imagined_vs_real.html, pune_hd_imagined_vs_real.html;
      stage3/wm3_base/ the first model's run.

## Stage 4: actions — does the model respond to a platform order as the world does? (2026-10-18)
    Code: scripts/22_wm3_twins.py (simulator twins), scripts/23_wm3_counterfactual.py,
    world/wm3/rollout.py (common random numbers), world/wm3/model.py (exogenous demand path)
    Twins: 13 SF and 12 Pune fresh seasons (new drivers and riders, never in training), 3
    warm-up days so the platform can read each driver's history, then one test-split day run 3
    times from the same copied state: the usual dispatch, and the same plus one extra order of
    30 / 60 (SF) or 100 / 200 (Pune) idle drivers near a busy zone to a zone 10-25 min away,
    at a random time 11:00-13:00. The arms are identical until the order (checked: first
    differing step = the order's step). Data: data/<city>/wm3_twins/.
    Test: from the base run's state just before the order the model imagines the next 90 min
    with and without the same order (4 draws, same seed per pair); effect = difference.
    Compared with the simulator's effect (twin minus base) step by step.
    Three problems found and fixed on the way:
      shared random stream  one random stream for the whole world: as soon as the order changed
                 how many things were sampled, the two imagined arms drew unrelated luck and
                 city-wide counts differed by +-45 pickups from noise alone. Now every driver,
                 rider and zone gets its own uniform number per step from (seed, step, kind,
                 entity) (rollout.keyed_uniform; new requests keyed by step, zone, mode, index):
                 two identical arms are now identical, noise per draw 45 -> 3 pickups.
      demand saw supply  the request-rate and origin/destination heads read zone tokens that
                 include idle and busy drivers. Watching the world, "few idle drivers here" does
                 precede more requests (drivers were used up by demand), so moving drivers away
                 made the model invent demand: +10-17% requests in the source zones, while the
                 simulator's requests are identical in both arms (838 = 838). Fix: a separate
                 zone encoder from exogenous inputs only (place, POIs, time, weather, congestion,
                 recent requests; not idle / busy / pending / repositioning / surge) feeds the
                 demand heads; the quote-decline head keeps the full state (riders do react to
                 ETA and price). Fine-tuned 10k steps from wm3_v2 -> wm3_exo, the final model.
                 Request-count NLL .102 -> .104 SF, .231 -> .231 Pune.
      (wm3_tf, time bumps into the driver heads, was rejected; see stage 3.)
    Results, wm3_exo, 26 SF and 24 Pune pairs; r between model and simulator effects, mean abs.
    error of the model vs of "no effect":
                                              SF                    Pune
      idle drivers in target zone, +30 min    r .93, 4.4 vs 18.5    r .97, 5.2 vs 85
      idle drivers in source zones, +30 min   r .57, 5.6 vs 6.7     r .97, 6.1 vs 83
      drivers still repositioning, +30 min    r .40 (all ~0)        r .87, 3.7 vs 7.8
      ordered drivers who follow              r .96, 2.9 vs 33      r .99, 4.5 vs 111
      ordered drivers' trips in 90 min        r .79, 10 vs 37       r .81, 9 vs 35
      ordered drivers' net income in 90 min   r .73, 85 vs 282      r .84, 872 vs 3529
      all pickups, +60 min                    r .49, 8.3 vs 8.3     r .05, 17 vs 17
      cancellations, +60 min                  r .32, 4.8 vs 4.9     r -.07, 10 vs 10
    Pooled over both cities: target idle r .99, source idle r .99, movers' income r .94.
    City-wide pickups and cancellations hardly change in the simulator either (within its own
    twin noise); the model now also predicts ~0 there (before the demand fix: +9 vs +5 SF).
    Before the fixes (wm3_v2 with one random stream): pickups +60 min MAE 30 vs 8 for "no
    effect", draw s.d. 45 (stage4/wm3_v2/).
    Followers per pair: model 3.7 drivers mean abs. error, population rate 3.4: with 30-200
    orders the count is mostly binomial noise. Per driver (who follows), AUC: model .56 SF /
    .50 Pune, the driver's observed follow rate .58 / .54, the hidden trait .72 / .71 — with
    only 3 days of history the model knows about as much as the observed rate (on the
    long-history test days of stage 2 the order head beats the observed rate, r .41 vs .37).
    Outputs (outputs/wm3/stage4/):
      23_effects.png    effect over 90 min for the largest order per seed, model draws + mean
                        vs simulator twins
      23_scatter.png    every pair, model vs true effect, 8 quantities
      23_followers.png  followers per pair: model vs population-average compliance
      23_counterfactual.json, 23_pairs.csv, 23_drivers.csv
      wm3_v2/           the same before the two fixes

## Final model: wm3_exo (data/wm3_models/wm3_exo.pt)
    Stage 2 and 3 outputs in outputs/wm3/stage2/ and stage3/ are wm3_exo's; wm3_v2's are in
    the wm3_v2/ subfolders. Test NLL vs historical rates: better on every head except the
    origin node within a zone in SF (3.73 vs 3.71). Rollout error after 60 min (SF / Pune):
    online drivers .023 / .026, idle .14 / .07, pickups .065 / .083, completed trips .060 / .051,
    cancellations .33 / .13, new requests .074 / .106 (persistence .09/.07, .49/.29, .10/.08,
    .11/.12, .35/.24, .10/.08). Fairness: income Gini mean abs. error .023 / .013,
    share of drivers with no income .034 / .020; per-driver income r .74 / .86.
    Hourly sums of rare events (24_hourly.png): log-ons per day 1315 vs 1274 SF, 3075 vs 3060
    Pune; rider cancellations 608 vs 628, 2090 vs 2090.

## Stage 5: the world model chooses — RL (GRPO) on repositioning, executed in the simulator (2026-10-27)
    Goal: turn the world model from a predictor into a decision maker: it orders idle drivers
    where to go, the orders are carried out in the real simulator, and two starting points are
    compared: RL on the pretrained world model (wm3_exo) vs the same network from random weights.

    The agent (world/wm3/agent.py): a head on WorldModel3's token states. Every 5 min each
    deciding driver (idle >= 5 min, not just offered a ride) gets a choice over
    [stay, zone_1..zone_Z]: move logits = query(driver state) . key(zone state) + travel-time
    term, only zones within 15 min; stay logit = MLP(driver state) + bias + logsumexp(moves).
    Matching stays the platform's rule (HDDispatch). Reward = riders picked up + drivers'
    proportional-fairness welfare (sum over drivers of log(1 + net earnings / median fare), net
    of km driven). AgentWorld imagines the city with the frozen wm3_exo and the agent's orders;
    step_many batches many imagined worlds on the GPU (identical to single-world stepping).
    Start states: 120 train + 24 val per city from real days (scripts/25_wm3_rl_starts.py).

    Execution (scripts/27_wm3_rl_execute.py): fresh seasons on test days, 2-h windows at
    8/12/17 h, 20 SF + 12 Pune seeds. LiveAgentPolicy rebuilds the entity state from the
    simulator's own logs every 5 min (stage-1 DayLog, leak-checked) and the agent decides; the
    simulator carries the orders out. Every arm is also imagined by the world model from the
    same start (3 draws).

    How the method was arrived at (28_versions.png, stage5/v*/):
      v0  GRPO, 16 drivers varied per copy, 30 min      Pune worse every eval (-14.6 -> -18.2)
      v1  one driver varied per copy, 30 min             no signal: 28 comparisons/iter, noise >> effect
      probe (scripts/29_wm3_rl_probe.py): one driver's move changes the imagined reward by
          ~-0.03 (its driving cost) with s.d. 0.07-0.7 up to 20 min, but 3.0 at 30 min and 7.2
          at 60 min (SF): one changed match ripples through later matches. Riders and quotes are
          identical across the copies (demand is exogenous); it is who-gets-whom.
      v2  GRPO group = ONE driver's choices (stay + 7 destinations drawn from the agent), same
          world otherwise, reward after 20 min; probability-weighted advantages -> Pune learns,
          slowly (stay bias moved ~lr per Adam step)
      v3  + fast learning rate for the stay bias: both cities collapse to "never move"
          (Pune right, SF loses the rule's gain); destination learning was scaled by P(move)
      v4  + destination credit not scaled by P(move): still converges to (almost) never moving.
          Final held-out imagined reward minus none (60 min): pretrained +0.7 SF / +0.4 Pune,
          scratch +0.1 / +0.8; rule +8.2-8.9 / -2.6.
    Why: the rule's gain is ~+0.1 pickup per move and appears after ~1 h; a single choice
    cannot be credited over 1 h (noise 3-7), and over 20 min the average move is a small loss.
    So, as language models are fine-tuned on demonstrations before RL:
      imitation (scripts/30_wm3_rl_bc.py): the rule's choices in imagination (72k SF, 473k Pune
          decisions; all its orders are expressible as agent actions) -> cross-entropy + the
          world model's own loss (aux). Held-out accuracy .87 SF / .99 Pune.
      then GRPO (v4 credit) from the imitation agent, KL to it with beta 0.1, 40 iterations.

    Results in the simulator, 2-h window, minus no repositioning (mean +- s.e. over seeds):
                                        SF reward      moved   Pune reward    moved
      platform rule                     +25.0 +- 6.8    196     +7.7 +- 7.0     230
      RL only, pretrained (v4)           +0.5 +- 3.9      5     +0.9 +- 6.0       8
      RL only, scratch (v4)              -1.7 +- 1.0      0     -1.7 +- 3.0       1
      imitation, pretrained             +19.4 +- 4.7    199     -3.4 +- 7.1     189
      imitation, scratch                +16.0 +- 5.2    173    +11.6 +- 7.4     254
      imitation + RL, pretrained        +23.8 +- 5.7    113     -1.0 +- 6.2      13
      imitation + RL, scratch           +13.6 +- 5.1     65     -1.0 +- 5.2      33
    Paired over seeds (28_paired.txt): SF imitation+RL pretrained vs rule -1.2 +- 4.6 (the
    rule's gain with 42% fewer moves and positive drivers' welfare, +0.5 vs -0.3); RL added
    +4.4 +- 3.6 to the pretrained imitation agent and -2.4 +- 2.7 to the scratch one;
    pretrained vs scratch after imitation + RL +10.2 +- 3.5 (15 of 20 seeds). Pune: no arm
    differs from no repositioning beyond the noise (rule +7.7 +- 7.0); RL again learns to move
    little there (13 vs 230), because over 20 min a Pune move costs and brings no rider.
    The world model's imagined effects track the real ones: r .61 reward, .64 pickups over
    seeds and arms (28_scatter.png); imagined rule effect +28.8 SF / +7.5 Pune vs real
    +25.0 / +7.7. The pretrained world model also stays a world model under RL (validation
    NLL 14.89 -> 15.12), the scratch network ends at 17.6.
    Outputs (outputs/wm3/stage5/):
      28_training.png   held-out imagined reward, pickups, welfare, moves and world-model NLL
                        during GRPO, for RL-only and imitation + RL, pretrained and scratch
      28_versions.png   every method version, and the noise-vs-horizon probe
      28_execute.png    all arms executed in the simulator (bars) and imagined (diamonds)
      28_scatter.png    imagined vs real effect per seed and arm
      28_execute.csv, 28_summary.json, 28_paired.txt, 30_bc_*.csv (imitation curves),
      train_*.csv / eval_*.csv (GRPO logs), v0_group16/ v1_pairwise/ v2_driver_lr3e-4/
      v3_collapse/ (earlier versions), probe/
    Models (data/wm3_models/): rl_pre, rl_scratch (RL only, v4), bc_pre, bc_scratch
    (imitation), rl_bc_pre, rl_bc_scratch (imitation + RL).

## Stage 6: the world model also matches riders to drivers (2026-10-28)
    Goal: the agent decides not only where idle drivers go (stage 5) but which driver gets which
    rider, and its offers are carried out in the simulator.

    Matching head (world/wm3/agent.py, Agent.match_logits): every 30-s epoch the pending requests,
    oldest first, each choose one idle driver (same mode, pickup ETA within the platform's limit,
    not one who declined that request, not one taken by an earlier request) or "hold":
        driver j  qm(h_request) . km(h_driver) / sqrt(d) + w_eta * pickup minutes
        hold      MLP(h_request) + b_hold
    so a whole assignment has a probability (product of the requests' choices). Same code in
    imagination and in the simulator (LiveAgentPolicy match="agent"). The simulator's state is now
    rebuilt every epoch: state.DayLog takes the simulator's tables in memory and, in live mode,
    skips re-routing (every cut is in the past) and fills positions only for legs being driven:
    ~1 s per rebuild in SF instead of 2-8 s, features identical to the full rebuild at every
    check. With the rule matching, the refactored stepping reproduces stage 5 exactly.

    Imitation (scripts/31_wm3_match_bc.py): the rule's offers (HDDispatch min-ETA assignment per
    mode, airport queue) recorded in imagination every 2nd epoch from the 120+24 start states:
    SF 15.4k train choices (100% of rule offers expressible), Pune 25.8k (99.3%; the rest are
    airport-queue offers beyond the pickup limit). Cross-entropy + KL to the stage-5 agent's
    repositioning (so it is kept) + the world model's own loss. Held-out: exact-driver accuracy
    .86 SF / .90 Pune (pretrained, from rl_bc_pre), .87 / .90 (scratch, from rl_bc_scratch);
    chosen pickup ETA 2.00 vs rule 1.96 min SF, 3.81 vs 3.84 Pune; repositioning KL < 0.01.
    GRPO on matching (scripts/32_wm3_match_grpo.py): group = one pending request at one moment,
    copies differing only in its choice (hold + 5 drivers from the agent), 20 imagined min,
    reward pickups + welfare. The choice does matter (reward spread ~1.3 SF) but 40 iterations
    did not improve the imitation agent (held-out imagined reward minus none, SF +4.2 -> +4.3,
    Pune +0.4 -> -2.3): starting from min-ETA, which driver one rider gets changes little.
    The scratch GRPO run was skipped; pretrained vs scratch is compared on the imitation agents.

    Results in the simulator (20 SF + 12 Pune seeds, 2-h windows; 34_execute.png), reward minus
    rule matching with no repositioning:
                                              SF reward      pickups    Pune reward   pickups
      platform rule (matching + rebalancing)  +25.0 +- 6.8   +25.4     +7.7 +- 7.0   +11.7
      stage 5: rule matches, agent moves      +23.8 +- 5.7   +23.3     -1.0 +- 6.2    -1.0
      agent matches + moves, pretrained       +22.7 +- 6.0   +22.4     -0.7 +- 6.0    -4.1
      agent matches + moves, scratch          +11.5 +- 4.5   +11.4     +3.1 +- 6.2    +3.8
    Paired (34_execute_paired.txt): the pretrained agent's own matching vs stage 5 (rule's
    matching, same repositioning) -1.1 +- 3.9 SF, +0.3 +- 5.5 Pune: the world model matches as
    well as the platform; drivers rejected fewer of its offers in SF (-10.7 +- 5.3 per 2 h;
    Pune -19 +- 11). Pretrained vs scratch: +11.3 +- 3.5 SF (15 of 20 seeds), as in stage 5;
    Pune -3.7 +- 5.4 (noise). Pune's rule beats both agents (-8.3 +- 4.5) through its
    rebalancing, not its matching (stage 5 shows the same gap).
    Models: data/wm3_models/mbc_pre.pt, mbc_scratch.pt (imitation), mrl_pre.pt (+ GRPO).

## Stage 7: drivers as small agents that maximise their own earnings (2026-10-28)
    Goal: the drivers become agents; the platform's world model gives each a menu of options with
    the fare it will get, and each driver chooses to maximise its own earnings over its shift.

    world/wm3/drivers.py. Every 30-s epoch the platform (mbc_pre) scores every allowed
    (request, idle driver) pair; each idle driver sees its K = 4 best requests with, per option:
    platform rank, pickup min, trip min, fare to the driver (quote incl. surge minus commission),
    fare per engaged hour, km cost, net per hour, intercity, surge, the drop-off zone's requests
    per idle driver and minutes to the driver's home. Own features: hours online, hours since
    usual shift start, today's earnings, minutes idle, own zone's demand, cost per km, mode.
    One small policy (two MLPs, ~10k weights) shared by every driver picks an option or declines;
    drivers choose simultaneously and a request taken by several goes to the platform's best-scored
    one. Chosen rides are accepted rides (imagination: rollout preaccept; simulator: HDWorld
    preaccepted). Start policy: take the platform's first option (decline 4%).
    GRPO (scripts/33_wm3_driver_grpo.py): group = one driver's menu at one moment (a driver who
    would win at least one of its options -- otherwise its choice changes nothing; a first run that
    sampled any driver got zero signal in Pune), copies = decline + each option, reward = that
    driver's own net earnings over 30 imagined min (fares after commission minus km cost, a ride in
    progress counted at its fare), in median fares. Declining cost the driver ~0.4 fares, the best
    option beat the mean by ~0.5-0.9. Learned in ~20 iterations: never decline, take the
    platform's first (nearest) option (P = .98 SF, 1.00 Pune) -- unpaid pickup time is what a
    driver loses most, so self-interest agrees with the platform's ranking.

    Results in the simulator (same seeds; 34_execute.png), minus single offers answered by the
    simulator's people (same platform mbc_pre):
                                    SF pickups   SF wait min   Pune pickups   Pune wait min  net/h
      menus, start policy           -1.0 +- 4.2  -0.18 +- .03  +31.8 +- 4.3   -0.23 +- .03   +0.006 Pune
      menus, earning-max. agents    -1.5 +- 3.1  -0.25 +- .04  +21.8 +- 6.6   -0.15 +- .02   +0.005 Pune
    Menus with drivers who never reject cut rider waits in both cities and add ~1-2% pickups in
    Pune (where people reject 22% of offers); drivers' earnings per online hour are unchanged in SF
    and +1% in Pune (rides are limited by riders, not drivers). Trained vs start policy, paired:
    drivers' own earnings per hour equal (SF +0.001, Pune -0.001 +- 0.002), the 10th-percentile
    driver slightly up (SF +0.03 +- 0.02, Pune +0.003 +- 0.002), but in Pune riders lose (pickups
    -10.1 +- 5.1, wait +0.08 +- 0.04 min; 3 of 12 seeds up): each driver gains by never passing,
    the city does slightly worse. The world model predicted the same direction in imagination
    (Pune -6 pickups per hour, 34_drivers_training.png). In SF the trained drivers shorten waits
    (-0.07 +- 0.03 min).
    Outputs: stage6/ 34_imitation.png, 34_training.png, 34_execute.png (+ .csv, _paired.txt),
    31_*.csv, train_/eval_mrl_pre.csv; stage7/ 34_drivers_training.png, 34_execute.png (+ .csv,
    _paired.txt), train_/eval_drv_pre.csv. Models: data/wm3_models/drv_pre.pt (driver policy).

## Stage 8: is it a world model? (2026-10-29)
    Question: how close is wm3_exo (with its agents) to what the literature calls a world model
    (Ha & Schmidhuber 2018, Dreamer, MuZero, LeCun's JEPA/world-model view)? Ten criteria, each
    tested against the simulator on held-out days. Scripts 35-37; outputs in stage8/.

    8a. Long imagination (scripts/35_wm3_long_rollout.py). Start from the real state at 06:30 on
    the stage-4 twin days (fresh seasons the model never saw: SF 13 days, Pune 8), imagine 8 h
    (960 steps) with 8 draws, the platform's rule in charge, typical-day traffic, no future info.
    Compare every 5 min to the real day; baselines: persistence (counts stay as at 06:30, events at
    the last 30 min's rate) and historical average (other seasons, same clock time).
      relative error at 1 h / 4 h / 8 h    model              persistence        historical avg
      SF pickups (cumulative)              .087 .077 .096     .286 .502 .497     .247 .194 .115
      SF drivers online                    .044 .066 .109     .193 .421 .266     .115 .121 .134
      SF cancellations                     .296 .710 .531     .356 .564 .481     .405 .347 .210
      Pune pickups                         .037 .062 .073     .178 .342 .338     .085 .088 .049
      Pune drivers online                  .060 .053 .038     .309 .509 .514     .143 .133 .122
      Pune cancellations                   .161 .277 .297     .226 .519 .469     .263 .278 .167
    8 h: beats persistence on 9/10 (SF) and 10/10 (Pune) quantities, the historical average on
    6/10 in both. It stays on track (no blow-up after 960 steps of its own predictions), but
    drifts high from ~3 h: signed bias of the draws' mean at 1 h / 4 h / 8 h
      SF   requests -4% +11% +11%, pickups -3% +6% +9%, online -1% +4% +12%, cancels -10% +69% +53%
      Pune requests  0%  +9%  +8%, pickups  0% +5% +5%, online -1% -3% +2%, cancels  -5% +24% +21%
    Not a demand shift (fresh-season demand matches training: SF 3947 vs 3983 requests, Pune 8058
    vs 7505 over the window). Likely cause (untested): the demand encoder's "recent requests"
    input is fed by the model's own requests in imagination, a small self-reinforcing loop.
    Uncertainty: truth inside the 8 draws' range 51% SF / 33% Pune (ideal 7/9 = 78%); the rank
    histogram piles at 0 (truth below every draw) -- the draws share one day-level demand level,
    the model has no day-level latent, so the spread is too narrow.
    Per driver over 8 h: online at the end AUC .55 SF / .68 Pune, income r .39 / .68, trips
    r .30 / .52; driver-income Gini error .024 / .021.
    Outputs: 35_long.json, 35_long_errors.png, 35_long_fan.png, 35_long_rank.png.

    8b. Shocks it never saw (scripts/36_wm3_shock.py). Stage-5 execution days (SF 20 seeds,
    Pune 8), real warm state, a 2 h window at 08/12/17 h. Arms: 30% or 60% of idle/break drivers
    log off and stay off; or the surge floor is held at x1.5. Same shock in the simulator and in
    imagination (4 draws, common random numbers); every real arm is identical to the base day
    before the shock (checked: 28/28). Effect = arm minus no shock, over the 2 h.
                         pickups real vs model   declined        wait min       online mean     net/online h
      SF  -30% drivers    -40 vs  -33 (r .80)   +21 vs +14     +.48 vs +.50   -41 vs -41 (.99)  +.24 vs +.23
      SF  -60% drivers   -102 vs  -80 (r .76)   +48 vs +34    +1.24 vs +1.22  -82 vs -81        +.52 vs +.52
      SF  price x1.5      -84 vs  -28 (r .27)  +113 vs +50     -.43 vs -.06    -2 vs  -3        +.17 vs +.62
      Pune -30% drivers   -78 vs  -78 (r .84)   +36 vs +33     +.47 vs +.51  -261 vs -261       +.10 vs +.09
      Pune -60% drivers  -203 vs -219 (r .83)   +88 vs +93    +1.33 vs +1.35 -525 vs -527       +.24 vs +.23
      Pune price x1.5    -492 vs -124 (r .64)  +666 vs +259    -.67 vs -.08    -3 vs -11        +.04 vs +.15
    Supply shocks: right in size in both cities (Pune almost exact), including the knock-on
    effects (more cancellations, longer waits, higher earnings per driver). Price shock: right in
    sign everywhere but only 1/4-1/3 of the size; riders decline far more at x1.5 than the model
    learned (surge in the logs is mostly 1.0-1.3, the model extrapolates), and the shorter waits
    under surge (drivers accept more) are missed. Fix: training days with randomised prices.
    Outputs: 36_shock.json, 36_shock_pairs.csv, 36_shock_effects.png, 36_shock_scatter.png,
    36_shock_traj.png.

    8c. Do decisions made in imagination hold in the world? (scripts/37_wm3_scorecard.py, and
    script 27 run once more to imagine the stage 6-7 policies.) Each policy's effect vs no
    repositioning, imagined vs in the simulator, same seeds:
      SF   (11 policies, 20 seeds): rank corr. .72, arm means r .90, seed x arm r .68; of the 27
           pairs whose real difference is clear (|t| > 2), 26 have the same order in imagination.
           Best real: the rule (+25.0); imagination overrates the stage-7 menus (+33 vs +20) and
           the imitation agents (+28 vs +19), and puts the menus first.
      Pune (7 policies, 12 seeds): rank corr. .39, clear pairs 2/2 (real effects mostly noise).
    Outputs: 37_ranking.png, 37_ranking.csv.

    Scorecard (37_scorecard.png, 37_scorecard.json):
      1 State             met      every driver, rider, road; zone counts match the sim 99.99%
      2 Next step         met      beats historical rates on 11/12 (SF), 12/12 (Pune) heads, calibrated
      3 Long rollouts     partly   8 h stable, beats persistence; +6-12% drift, cancellations +20-50%
      4 Uncertainty       not met  draws too narrow (51% / 33% inside, ideal 78%)
      5 Actions           met      repositioning orders r .93 / .97 (stage 4)
      6 What-if           partly   supply shocks right; price shock 1/4-1/3 of the size
      7 Decisions         met      policies trained in imagination work in the sim; clear pairs 26/27
      8 Knowledge         met      pretrained beats scratch +10-11 reward (SF)
      9 Generalise        partly   new days and seasons yes; new city / network / fleet not tried
      10 Learned          partly   human behaviour and demand learned; roads, fares, surge, lifecycle coded
    Verdict: close. wm3 is a hybrid (structured) world model -- a learned model of every person's
    decisions and of demand, inside coded rules of the platform and the road network. It does what
    a world model is for: simulate the city from any state, respond to actions and to supply shocks
    it never saw, and train policies in imagination that work in the real world. What keeps it
    from the full definition: (a) slow drift over hours, (b) too little spread (no day-level
    uncertainty), (c) weak extrapolation to prices it never saw, (d) the mechanics are coded not
    learned, (e) not tested on a new city.
    Next fixes, in order of value: a day-level latent inferred from the first hour (spread + drift);
    stop the demand encoder from feeding on its own imagined requests (drift); collect days with
    randomised surge (price); then learn travel times instead of the road graph's rule.

## Reports for stages 6-8 (2026-10-29)
    scripts/38_wm3_reports.py (+ 38_wm3_reports_text.py, template world/wm3/report.html) writes one self-contained
    HTML page per stage: stage6/stage6_report.html, stage7/stage7_report.html, stage8/stage8_report.html.
    Each: what the stage does in plain words, the result table, a one-hour map replay (seed 700, 12:00-13:00, both
    cities) with two synced maps, and every figure with "what it shows / what to take from it".
      stage 6  platform rule vs world-model agent in the simulator; offers drawn driver -> rider (accepted /
               rejected / unanswered), move orders as arrows (followed / declined)
      stage 7  single offers to simulated people vs menus + trained drivers; each menu's options drawn, the taken
               ride bold, lost picks faint; side panel shows a driver's menu (pickup, trip, fare, net/hour, choice).
               Re-run of seed 700 with a menu recorder (SF 11.4k menus/h, Pune 35.5k).
      stage 8  each shock (60% / 30% drivers off, prices x1.5): simulator vs world model imagining from the 12:00
               state; removed drivers and declined prices marked.
    Side panels: driver in focus (click any driver), actions in the last 2 minutes, live left-vs-right charts.
    URL hash deep links: #city=1&pair=2&t=1800.

## Run scripts (2026-10-31)
    run/0_init.sh sets up .venv, packages and the GPU check and shows what is done; rerunning it changes nothing (~10 s).
    run/1_build_world.sh ... run/5_is_it_a_world_model.sh follow the five phases of the slides.
    Each prints a live line (elapsed / estimate, CPU and GPU use, last log line and its age), logs every step to
    logs/run/<phase>/, skips steps whose outputs exist and resumes after a failure or Ctrl-C.
    Estimates (16 cores, 4 GB RTX 3050), from the logged run times: phase 1 ~7 h, 2 ~16.5 h, 3 ~8 h, 4 ~44 h, 5 ~6.5 h;
    --eval-only (figures and scores from existing data and models): 5 min, 25 min, 1 h 40 min, 6 min, 30 min.

## Run scripts: three modes (2026-10-31)
    Each phase script takes a mode: full-run (compute into runs/full_run/), eval-full-run (evaluate runs/full_run/
    in runs/eval_full_run/), eval-precomputed (evaluate the shipped precomputed/ in runs/eval_precomputed/).
    world/cities.py reads RIDE_WORLD_DATA / RIDE_WORLD_OUTPUTS (default data/, outputs/); 11_wm2_train and 18_wm3_train
    take their model folder from it, so a full run never touches the original folders.
    The files each evaluation reads were found by tracing every eval script's file opens (strace); they are EVAL_INPUTS
    in each phase script. Tests on held-out days read 0.4-32 GB (wm2 stores 12 GB, wm2 plans 1.6 GB, wm2 twins 0.4 GB,
    wm3 seasons/test days/twins), so they run in full-run; their small JSON scores feed scripts/39_saved_results.py.
    precomputed/ = run/make_precomputed.sh from-original: 415 files, 207 MB (largest 23 MB).
    Check: all five phases in eval-precomputed run in ~2 min; 04_results.md, cities_summary.md, wm/results.md,
    35_long.json, 36_shock.json, 37_scorecard.json, 37_ranking.csv identical to outputs/. 28_summary.json and
    34_summary.json gain the imagined stage 6-7 arms, which the stage 8 run (10-29) added to the simulator records
    after those summaries were made (10-28).
    Fixed: rasterio (land use) was missing from requirements.txt; SFCTA counts now in the repo, GHSL tiles downloaded
    by run/0_init.sh (checked identical to the files used).

## Stage 7b: tuning the market so that "take the first ride at once" is not best; richer drivers (2026-11-09)
    Goal: tune driver pay and availability so that accepting ASAP is no longer a driver's best
    choice, and make the driver agents more complex.

    Why ASAP won in stage 7: a request was on several drivers' menus and went to the platform's
    best-scored taker, so a driver's options after the first were mostly ones it would lose anyway.

    New pieces (riders keep paying the same fares, so the world model stays valid):
      world/wm3/pay.py       driver pay schemes separate from rider fares, made budget-neutral
                             (drivers paid in total what 'fare minus commission' pays); priced
                             from trip records, so imagination and simulator use the same scheme.
      exclusive menus        each request on the menus of its `share` best drivers (default 1), sent
                             every `batch` epochs; a declined request is never shown to the same driver
                             again (before this fix declining looked free: the same request came back
                             30 s later).
      availability           ImaginedWorld.cut_supply: a share of idle/break drivers log off and stay off.
      world/wm3/drivers2.py  richer drivers: private types (daily income target with money above it
                             worth less, shift length, pull home at shift end, cost per km); actions
                             wait / take any of 6 options / drive to one of 3 busy nearby zones; idle
                             drivers without a menu decide every 5 min; transformer policy over the
                             driver, option and move tokens; aim = own utility over 45 imagined min.

    Probe (scripts/40_wm3_market_probe.py, 41_wm3_market_tune.py): one driver's choice branched
    (decline / each option), everyone else ASAP, 45 imagined min, priced under 8 pay schemes.
    Gain of a cross-fitted learned choice over ASAP, median fares per choice (75-80 SF, 56-59 Pune choices):
                                       options/menu   SF best scheme             Pune best
      exclusive, no supply cut          1.1 / 1.1      ~0 (all schemes)          ~0
      exclusive, 50% of idle cut        1.2 / 1.0      per_trip +0.06 +- 0.04    time_heavy +0.03 +- 0.02
      shared by 3, 50% cut              1.7 / 1.2      per_trip +0.05 +- 0.05    time_heavy +0.02 +- 0.02
      batched (2 min), 50% cut          1.4 / 1.1      per_trip +0.09 +- 0.03    km_heavy +0.02 +- 0.01
    Declining always cost 0.13-0.57 fares. Menus almost never hold more than one ride, so pay
    schemes barely matter; SF batched + per-trip pay is the one clear (3 s.e.) edge over ASAP.

    Training (scripts/42_wm3_driver2_grpo.py, 591k-weight transformer, 4 layers x 128, 40 rounds):
      run 1 (exclusive menus every 30 s, 50% cut, SF per_trip / Pune time_heavy, lr 1e-3): stopped at
            round 20, agents worse than ASAP (SF -0.035 net/h); data/wm3_models/drv2_big_run1.pt.
      run 2 (batched menus, 50% cut, SF per_trip / Pune km_heavy, lr 3e-3): data/wm3_models/drv2_big.pt.
      25% of drivers on the agent vs the same drivers under ASAP, per online hour, median fares (+- s.e., 12 held-out starts):
                       SF utility        SF net pay       Pune utility      Pune net pay
        round 0       -0.038 +- .018    -0.043 +- .019   -0.015 +- .006    -0.018 +- .004
        round 20      -0.018 +- .012    -0.024 +- .012   +0.004 +- .003    -0.007 +- .002
        round 30      -0.001 +- .016    -0.004 +- .015   -0.006 +- .003    -0.011 +- .003
        round 40      -0.023 +- .023    -0.028 +- .023   -0.012 +- .004    -0.015 +- .001
      Batching itself costs riders ~5% of pickups in SF (599 -> 566 per hour) and ~3% in Pune.
    Result: not met. The agents learn to match ASAP in SF (round 30) but not to beat it; in Pune
    they stay slightly below. The market offers too few real choices: even with half the idle
    drivers off the road, menus hold about one ride, so the edge a perfect chooser could get is a
    few hundredths of a fare per hour, below the noise of the training signal.
    Lessons: a decline must exclude the driver from that request, or declining looks free; the
    best-of-several-branches gain is biased upward (use averages); per-round 'gains' swing a lot.
    Simulator test (scripts/43_wm3_driver2_execute.py) is ready but was not run for this result.

    Stage 7b, demand surge (2026-11-11). Menus held about one ride, so give drivers more requests:
    the world model's new-request rates times a demand factor (world/wm3/rollout.py demand_mult;
    scripts/40_wm3_market_probe.py --demand). Batched exclusive menus (every 2 min), 60 SF / 40 Pune
    branched choices each; gains over ASAP in median fares per choice (+- s.e.), from 41_tune.csv:
      setting                 rides/menu SF/Pune  first ride best SF/Pune   SF best rule                 Pune best
      50% cut, demand x2      2.1 / 1.2           0.52 / 0.77               km_heavy, rate +0.21 +- 0.10  ~0
      50% cut, demand x3      2.9 / 1.5           0.40 / 0.50               per_trip, rate +0.32 +- 0.10  per_trip learned +0.04 +- 0.02
                                                                            (learned +0.21 +- 0.10;
                                                                             km_heavy rate +0.44 +- 0.19,
                                                                             learned +0.40 +- 0.19)
      70% cut, demand x3      - / 1.9             - / 0.53                  -                            per_trip learned +0.05 +- 0.04
    With demand x3, taking the first ride is no longer the best choice in SF: it is the best branch
    only 40% of the time, and a simple rule (take the option with the most net pay per engaged
    minute) beats it by +0.32 +- 0.10 fares per choice, a cross-fitted value model by +0.21 +- 0.10.
    Pune's rides are short and similar, so choosing gains little there even with 1.5-1.9 rides per menu.
    market.json now: both cities 50% cut, demand x3, per-trip pay (budget-neutral scale 1.10 SF, 1.13 Pune).
    The ×3 probes ran out of GPU memory with both cities at once (4 GB GPU); run one city at a time.
    Training on this market: scripts/42_wm3_driver2_grpo.py --tag drv2_d3 --workers 2 1 (running).

    Training on the demand-x3 market (scripts/42_wm3_driver2_grpo.py --tag drv2_d3 --workers 2 1,
    DRV2_CHUNK=4,4; the first try ran out of GPU memory in round 2, log 42_drv2_d3_oom.log).
    25% of drivers on the agent vs the same drivers under ASAP, per online hour, median fares (+- s.e., 12 held-out starts):
                     SF utility       SF net pay       Pune utility     Pune net pay     others' net pay SF / Pune
      round 0      -0.043 +- .024   -0.044 +- .024   -0.007 +- .006   -0.007 +- .002   -0.014 / -0.000
      round 10     +0.342 +- .046   +0.396 +- .049   +0.050 +- .008   +0.036 +- .006   -0.018 / -0.005
    Round 10: the agents beat ASAP on all 12 held-out starts in both cities (SF +9% of ASAP's 4.45
    net per hour, Pune +4% of 0.93). Taking the first ride is no longer the best a driver can do.
    When every driver uses the agent: SF pickups 1169 -> 1267 per 2 h (+8%), rider wait 4.85 -> 5.35 min;
    Pune pickups 1606 -> 1641 (+2%), wait 8.16 -> 8.53 min, more expired requests (156 -> 220).
    The round-10 policy is saved as data/wm3_models/drv2_d3_it10.pt; training continues to round 40.
      round 20     +0.752 +- .075   +0.878 +- .085   +0.098 +- .011   +0.069 +- .008   -0.051 / -0.012
    (Rounds 12+ resumed from the round-11 weights after a reboot, scripts/42 --resume; fresh optimizer.)
    Round 20: 12/12 starts positive in both cities; SF +20% of ASAP's net per hour, Pune +7%. The agent
    now almost never declines (SF 4 declines per 2 h when all drivers use it); it takes a ride other
    than the first. All drivers on the agent: SF pickups 1173 -> 1365 (+16%), wait 4.87 -> 5.84 min;
    Pune 1607 -> 1658 (+3%), wait 8.16 -> 9.00 min. Saved as data/wm3_models/drv2_d3_it20.pt.
      round 30     +0.765 +- .083   +0.887 +- .095   +0.096 +- .009   +0.067 +- .008   -0.074 / -0.012
    Round 30: level with round 20 (training has levelled off); declines back up (SF 209 per 2 h with
    all drivers on it), rider wait 4.84 -> 6.13 min in SF. Saved as data/wm3_models/drv2_d3_it30.pt.
    Training stopped in round 33 (GPU out of memory); round 32 saved; gains had levelled off by round 20.

    Simulator test (scripts/43_wm3_driver2_execute.py --drivers drv2_d3_it20, 6 unseen days per city,
    2 h from t0, half the idle drivers off and demand x3 from t0, per-trip pay):
                         SF pickups  wait   net/h      Pune pickups  wait   net/h
      single offers        1422      6.12   3.02         2772        9.24   0.484
      all take first       1501      5.07   3.19         2848        7.99   0.507
      all on the agent     1688      5.36   3.54         2982        8.44   0.548
      25% on the agent: their net pay vs the same drivers taking the first ride, per online hour:
        SF +0.499 +- 0.043 (6/6 days), Pune +0.054 +- 0.007 (6/6); the others: SF -0.106 +- 0.021, Pune -0.007 +- 0.003.
    Result: met in the simulator too. With this market, taking the first ride is not the best a
    driver can do; the agent trained only in the world model beats it on unseen simulator days
    (SF +16%, Pune +11% of net per hour), and with all drivers on it pickups rise (SF +12%, Pune +5%)
    at a cost of ~0.3-0.45 min more rider wait. The world model overstated the SF gain (+0.88 vs +0.50)
    and understated the cost to other drivers (-0.05 vs -0.11).

### Stage 7b — larger driver policy, drv2_30m (30.2M weights), round 10
- Run: outputs/wm3/stage7b/logs/run_big.sh (h768, 6 layers, lr 3e-4, DRV2_CHUNK=3,3, workers 1 1, --policy-device cuda). Rounds take ~27 min; no out-of-memory errors.
- Round-10 focal net gain per hour (25% of drivers on the agent, 12 starts): SF +0.291±0.054 (12/12), Pune +0.015±0.004 (10/12).
- The 0.6M drv2_d3 at round 10: SF +0.396±0.049, Pune +0.036±0.006. The larger model is learning more slowly so far: it still takes the first ride 83% (SF) and 96% (Pune) of the time, vs 75% and 88% for the 0.6M model.
- Round 20 (drv2_30m): SF +0.864±0.054 (12/12), others −0.085; Pune +0.067±0.008 (12/12), others −0.012. The 0.6M model at round 20 had SF +0.878±0.085 and Pune +0.069±0.008, so the 30M model has caught up but is not better. Its SF spread is smaller (s.e. 0.054 vs 0.085). Its first-ride share fell to 57% (SF) and 88% (Pune) at round 20.
- Round 30 (drv2_30m): **collapsed**. SF −0.284±0.109 (1/12), Pune −0.145±0.014 (0/12); every-driver-on-agent SF arm made 676 repositioning moves. Training log: from round 22 the surrogate reached −1e13 … −1e27 and KL to the start policy rose to 2–3.
  - Cause: GRPO here tries every action, so actions the rollout policy almost never picked (p_old ≈ 1e-20) are in the sum. With A < 0 the PPO term ratio·A is unbounded, so a single such action dominated the clipped gradient. The 0.6M run had the same blow-ups (surrogate −1e21 at round 32) but survived.
  - Fix (scripts/42 `_clipped`): log-ratio clamped to ±20 and dual clipping (c = 3) for A < 0. Each evaluated round is now also kept as `data/wm3_models/<tag>_it<N>.pt`.
  - Collapsed run kept as eval/train_drv2_30m_collapsed.csv, logs/42_drv2_30m_collapsed.log, data/wm3_models/drv2_30m_collapsed.pt. The round-10/20 numbers above are from that run.
  - Restarted drv2_30m from scratch with the fix (2026-11-22), then drv2_60m. The first 60M attempt was stopped during its round-0 evaluation (logs/42_drv2_60m_aborted.log).
- Fixed drv2_30m, round 10: SF +0.291±0.054 (12/12), Pune +0.015±0.004 (10/12). This is identical to the collapsed run, because the seeds are fixed and the new bound on the surrogate never comes into play before round 10. The surrogate stayed between −0.03 and +0.02 and KL ≤ 0.13. The two runs should only part from about round 17, where the old run's surrogate started to blow up.
- 2026-11-22/23: both runs ran out of GPU memory and used up all 12 restarts. drv2_30m failed in round 18 every time (stuck at 17 rounds; its round-17 KL was 1.28 but the surrogate stayed bounded at −0.13). drv2_60m failed in round 1 every time, after repeating the round-0 evaluation (logs/42_drv2_60m_oom12.log). The cause is that the SF and Pune workers share the 4 GB GPU.
  - Fix (scripts/42): an out-of-memory error during a group's rollouts now redoes them with half the batch, down to 1, and waits when it is already at 1. Warm-up and evaluation rerun the start after a 30 s wait (up to 20 times). run_big.sh allows 30 restarts.
  - 2026-11-24: restarted. drv2_30m resumed from round 17.
- 2026-11-24, fixed drv2_30m round 20: **collapsed again**. SF −0.192±0.113 (2/12), Pune −0.084±0.016 (1/12). With every driver on the agent it made 430 (SF) and 931 (Pune) repositioning moves. The surrogate stayed bounded (≥ −0.30), but KL to the start policy rose 0.4 → 1.3 → 2.4 over rounds 16–19. So the surrogate cap was not enough on its own: each round moved the large policy too far (lr 3e-4, 4 epochs).
  - Fix (scripts/42): `--target-kl` stops a round's epochs once the mean KL(rollout policy ‖ policy) per decision passes the target. The train CSV now logs `kl_step` and `epochs`. On `--resume`, the lr comes from this run's arguments rather than the saved optimizer.
  - Restarted drv2_30m from its round-10 checkpoint (identical to the first run up to round 10) with lr 1e-4 and target-kl 0.03. drv2_60m will use lr 7e-5 and target-kl 0.03. The second collapse is kept as *_drv2_30m_collapsed2*.
- 2026-11-24, drv2_30m restarted from round 10 (lr 1e-4, target-kl 0.03), round 20: **healthy**. SF +0.669±0.057 (12/12), others −0.059; Pune +0.044±0.007 (12/12), others −0.008. With every driver on the agent: SF 1314 pickups (ASAP ≈ 1175), 0.2 moves; Pune 1649 pickups (ASAP ≈ 1608), 0.5 moves. The per-round KL stayed between 0.002 and 0.024, so the early stop never cut a round short; KL to the start policy is ≤ 0.61. It is behind the 0.6M model's round 20 (SF +0.878, Pune +0.069) but still improving.
- drv2_30m round 30 (final): SF +0.644±0.055 (12/12), others −0.056; Pune +0.057±0.008 (12/12), others −0.009. Every driver on the agent: SF 1327 pickups, 5.89 min wait, 0 moves; Pune 1651 pickups, 9.05 min wait. SF levelled off after round 20 (+0.669), while Pune kept rising. The early stop cut a round short once (round 27: 2 epochs). **Result: 50× the weights did not beat the 0.6M model** (round 30: SF +0.887±0.095, Pune +0.067±0.008). With safe step sizes the larger model learns more slowly, and the gain looks limited by the market and the reward rather than by model size. Weights: data/wm3_models/drv2_30m_it{10,20,30}.pt.
- drv2_60m started 2026-11-24 ~11:40 (lr 7e-5, target-kl 0.03).
- drv2_60m round 10 (lr 7e-5): no learning. SF −0.028±0.020 (3/12), Pune −0.007±0.003 (3/12); KL to the start policy 0.014, per-round KL ~0.001; first-ride share still about 0.91 (SF) and 0.94 (Pune). Rounds take ~32 min. The out-of-memory retries fired (22 errors in the log) without crashing the run. Resumed from round 10 with lr 2e-4; target-kl 0.03 still caps each round.
- drv2_60m round 20 (lr 2e-4 from round 10): SF +0.393±0.067 (12/12), others −0.019; Pune +0.038±0.006 (12/12), others −0.006. With every driver on the agent: SF 1277 pickups and 19 moves, Pune 1649 pickups and 16 moves. The per-round KL limit cut rounds 18–20 short (1–2 epochs, KL per round 0.04–0.06), and KL to the start policy stayed ≤ 0.38. That is about where the 0.6M model was at round 10.
- drv2_60m round 30 (final): SF +0.902±0.071 (12/12), others −0.068; Pune +0.036±0.010 (10/12), others −0.009. Every driver on the agent: SF 1369 pickups (most of any model), 5.68 min wait, 0.25 moves; Pune 1538 pickups (fewer than ASAP's ≈ 1608), 8.85 min wait, 0 moves. Warning: in rounds 26–30 the per-round KL reached 0.27–1.77 even with 1 epoch. The early stop cannot cut the first epoch, so lr 2e-4 is near the edge for 60M.
- **Size comparison, round 30 (scripts/45_wm3_driver_size_compare.py → outputs/wm3/stage7b/45_size_compare.png, 45_size_compare.csv):**

  | model | SF | Pune |
  |---|---|---|
  | 0.6M | +0.887±0.095 | +0.067±0.008 |
  | 30M | +0.644±0.055 | +0.057±0.008 |
  | 60M | +0.902±0.071 | +0.036±0.010 |

  Larger driver policies do not do clearly better. The 60M model matches the 0.6M model in SF (difference well inside the error) and is worse in Pune, and 30M is below both. The large models need small, carefully chosen learning rates (two 30M collapses at lr 3e-4) and cost 50–100× more compute per decision. So the limit is the market/reward and the imagined-rollout signal, not model size; the 0.6M policy stays the default.
- 2026-11-26 figures and report for the size comparison: scripts/46_wm3_driver_size_report.py writes outputs/wm3/stage7b/46_gain.png (gain by round), 46_training.png (first-ride share and KL to the start policy), 46_collapse.png (the three 30M runs), 46_outcomes.png (round 30, every driver on the policy: pickups +15.2 / +13.6 / +17.9% in SF and +3.0 / +2.8 / −3.7% in Pune; wait +1.29 / +1.03 / +0.85 min in SF), 46_summary.csv, and stage7b_sizes.html (self-contained).

### Stage 7b, part 3 — a 105M driver policy with a richer, more realistic view (2026-12-01)
- Why: the 30M and 60M policies saw exactly the inputs of the 0.6M one (16 per option, 9 per move, 19 for the driver), so size alone had nothing new to learn from.
- New feature version 3 (world/wm3/drivers2.py, `configure(..., feat=3)`). The v2 inputs come first and the new columns are appended, so v2 policies and the ASAP rule still read their own part.
  - per option (+8): the world model's demand forecast and the idle drivers where the ride ends, surge there, pay per km, how long the rider has waited, time left in the shift after the ride, ending near home late in the shift, and net per minute against the menu's best.
  - per move (+3): forecast and idle drivers in the target zone, and forecast compared with the current zone.
  - driver (+16): time of day (sin/cos), weekend, when the next menu comes, earnings rate this shift, time since its last trip, its acceptance rate, recent declines and moves (decayed over 30 min), idle drivers here and within 10 min, waiting riders within 5/10/15 min, and the forecast here and within 10 min.
  - local heat map: 12 zone tokens (the nearest zones), each with travel time, waiting riders, recent requests per idle driver, idle drivers, forecast, surge, time to home, own-zone flag and supply–demand gap.
  - The forecast is the world model's own expected new requests per zone (rollout.py `last_rate`, ×20 = per 10 min), which plays the part of the platform's demand heat map.
  - DriverPolicy3: driver, option, move and zone tokens with self-attention; h 1024, 8 layers, 16 heads, feed-forward 4h → 105.1M weights.
- scripts/42: `--feat 3`, `--learn-device cuda` (update on the GPU), a `DRV2_GPU_FRAC` memory cap per process, `make_policy`, and weights-only snapshots per evaluated round.
- Runs on the shared server 'audio', GPU 1 (A100 80 GB, shared with other jobs), in ~/daksh_ride_world with a small venv (system torch 2.11 plus numpy 2.5.3 / pandas 3.0.6 / numba 0.67 to read the start states). It copies only the ~630 MB it needs.
- Launcher: outputs/wm3/stage7b/logs/run_v3.sh. drv3_100m uses lr 1e-4, target-kl 0.03, DRV2_CHUNK 8,4, workers 2 SF + 1 Pune, a 2.4 GB cap per process, and 30 rounds. Started 2026-12-01 19:24 IST, using ~4.9 GB of GPU 1 during the round-0 evaluation.

## Deterministic dispatch for the semester-1 claim: CCD (2026-12-02)
- Professor asked for something new to claim (the simulator and the ML models use existing tools). A first design, LAFA
  (world/hd/lafa.py: zone look-ahead flow + fair assignment, after Rec2Assign, ICDE 2026), was rejected as too close to
  that paper and zone-based; its runs were stopped.
- CCD, Contest-Credit Dispatch (world/hd/ccd.py; write-up outputs/ccd/ALGORITHM.md): per rider, a contest of drivers within
  best pickup + slack (60 s, shrinking to 0 after the rider has waited 5 min); priority = minutes since last trip (not reset
  by rejections) + zero-sum contest credits (deficit round robin over fares); assortative value allocation (priority rank x
  relative fare); one lexicographic Hungarian matching. Repositioning unchanged, so only who gets which ride differs.
- Driver happiness measured identically for all policies (scripts/49_ccd_season.py wrapper): envy events (a driver free >= 5 min
  longer and within 60 s watches the ride go to the winner), closer-driver-skipped, wait between trips.
- One SF day (tuning seed 11): nearest driver wait 2.90 min, envy 0.99 per driver-hour; CCD 30 s 2.98 / 0.47; CCD 60 s 3.13 / 0.21;
  longest-waiting-first 5.82 / 0.00 with riders served .903 -> .815. Preference filter and multiplicative fairness hurt; dropped.
- Running: 11 policies x SF, Pune x seeds 21-23 x 7 days (outputs/ccd/run_all.sh); report scripts/50_ccd_report.py.
- Slides: /home/daksh/Desktop/btp/BTP Semester 1 - Fair Dispatch and World Model.pptx (generator slides/build.js), with
  placeholders for the CCD seasons and the 105M v3 driver policy.

### CCD held-out seasons (2026-12-02, main runs done)

`scripts/49_ccd_season.py` × 24 (baseline, ccd δ=60, ccd_d30, fifo × SF/Pune × seeds 21–23 × 7 days), report `scripts/50_ccd_report.py`
→ `outputs/ccd/50_summary.csv`, `50_frontier.png`, `50_season.png`, `50_bars.png`, `ccd_report.html`. Paired by seed vs nearest driver:

| | SF ccd 30 s | SF ccd 60 s | SF queue | Pune ccd 30 s | Pune ccd 60 s | Pune queue |
|---|---|---|---|---|---|---|
| envy / driver-h (base 1.20 / 0.32) | −51% | −80% | −100% | −46% | −73% | −91% |
| rider wait, min | +0.06 | +0.23 | +2.57 | +0.02 | +0.09 | +3.57 |
| riders served, pts | −0.1 | −0.2 | −7.7 | 0.0 | −0.1 | −22.0 |
| net/h lowest 10% | +4.6% | +7.8% | −0.4% | +8.7% | +12.9% | −32% |
| Jain | +.010 | +.015 | +.022 | +.009 | +.013 | −.075 |
| closer driver skipped / h | 0 | 0 | 14.3 | 0 | 0 | 11.0 |
| quits / 7 days | +0.4 | +0.2 (n.s.) | +0.9 | −0.8 | −0.8 | +23.7 |

All CCD envy/wait/income/Jain/Gini differences are beyond 2 s.e. Closer-skipped is zero by construction (δ = 60 s bound).
Deck: slides 16–17 filled (frontier + table, season plot), slide 41 CCD column filled; ablations (42 runs) still running.

### drv3_100m on audio (2026-12-02)

7 attempts (12-01 19:24 → 12-02 02:59) never finished round 1: workers capped at 1.5 GB OOMed in warm-up world steps
(SF at demand ×3) and the group retry gave up after 20 tries. Restarted 03:10 with workers 1+1 at 2.2 GB
(`DRV2_GPU_FRAC=0.028`), learner 5 GB; ~6.7 GB used, no OOM in the first 15 min.

### Deck revision for Google Slides and readability (2026-12-02)

- Title and closing slides use a placeholder-free COVER layout (Google Slides showed empty "Click to add title" boxes).
- New explanatory diagrams: CCD at a glance (inputs → 4 steps → outputs), CCD worked example (2 riders × 3 drivers: contests, priority, match, settle with numbers), Solution B at a glance (simulator → world model → imagination → test, with IN/OUT per stage), world-model input (one driver/request as tokens), the 30 s imagination loop, the driver agent (sees → policy → decision, GRPO signal).
- Every matplotlib figure except the maps was replaced by native charts with the claim written above them, or stat callouts: CCD seasons (envy, wait, riders served, lowest-10% income; daily envy lines; 21/21 seed-days lower envy, 20/21 higher p10 income in both cities), WM1/WM2 action tests, RL rewards, probe gains, policy sizes, 8 h error and shocks, ranking flow, a native 10-criterion scorecard. The one-day preliminary CCD slide was removed (superseded).

### CCD ablations, architecture figures, placeholders filled (2026-12-02 evening)

Ablations (seeds 21–23 × 7 days, envy change vs nearest driver, SF / Pune): full CCD −80% / −73%; no value allocation −79% / −74%;
no credits −81% / −75%; credits only (no free clock) +1% / +8%; preference filter −53% / −56%. Slack sweep (SF): δ 0/30/60/90/180 s →
envy 1.15/0.59/0.24/0.15/0.07 (nearest 1.20), extra rider wait 2/3/14/25/67 s; δ ≥ 90 s starts skipping closer drivers (0.41, 2.3 per driver-h)
and δ 180 s loses 1.2 points of riders served. **Conclusion: contests + the free clock carry the effect; credits and value allocation are
neutral on these metrics.** Deck "What is new" and next steps updated accordingly.

Figures: `slides/figures/make_figures.py` → `fig_ccd.png` (Figure 1, CCD in the platform loop), `fig_wm.png` (Figure 2, world model step +
GRPO decision layer). Deck now 49 slides; no placeholders left (105M slide shows round 0 + status; joint table states what is not comparable).

drv3_100m: the SF worker looped on OOM at chunk 1 for 15 h at 2.2 GB (Pune worker idle) → restarted 18:55 with 3.2 GB workers
(`DRV2_GPU_FRAC=0.04`) and a log line every 30 chunk-1 OOM retries (`scripts/42_wm3_driver2_grpo.py`).

### drv3_100m progress (2026-12-02 22:09 IST)
- Restart at 18:55 (3.2 GB workers) works: round 1 finished after 191.8 min (39 groups, kl 0.0003, SF best-in-group gain +1.25 u/h, p_first 0.88).
- Chunk-1 OOM messages still appear on the shared GPU (others use ~60 GB) but the worker waits and recovers.
- At ~3.2 h/round, round 10 is ~1.3 days away and round 30 ~4 days; slides 40-41 stay "in progress" until then.

## New York (Manhattan) and Chicago: both approaches tested (2026-12-03)

Supervisor request: "can you test these two algo in Newyork and Chickago dataset".

### Cities (new: `nyc_hd`, `chi_hd`)
- Road graphs from OSM: Manhattan, h3 res 8, 87 zones, 4,546 nodes. Chicago, h3 res 7, 134 zones, 29,559 nodes. Population from GHSL: 1.65 M / 2.75 M.
  TTI congestion calibrated to within 0.05.
- Demand replays real OD per (weekday, hour), with 2% gravity-Furness smoothing (`world/hd/demand.py` ODDemand).
  - `scripts/51_od_prepare.py` builds this from NYC TLC HVFHV March 2025 (Uber/Lyft, 5.15 M Manhattan-internal trips) and Chicago TNP 2025 (Socrata 6dvr-xwnh, 7.26 M trips, 3–30 March).
  - Off-map trips (NYC 32%, Chicago 10.5%) go to external gateways.
- Fleets sized on day 1: NYC 2700 drivers (completion 0.82, wait 4.1 min); Chicago 2200 drivers (~0.82, 4.4 min).
- Tariffs: NYC base 3.0, 1.20/km, 0.55/min, min fare 10, booking 4. Chicago 1.85, 0.75/km, 0.33/min, 7.5, booking 3.5.

### Solution A: CCD (deterministic)
Setup: `outputs/ccd/run_queue.sh` with `queue_nyc_chi.txt`. Seeds 21–23 × 7 days (2025-03-03…09). Report: `scripts/50_ccd_report.py` → `outputs/ccd/ccd_report.html`.

| city | policy | completion | wait min | envy / driver-h | net p10 $/h | Jain hourly | quits |
|---|---|---|---|---|---|---|---|
| NYC | nearest (baseline) | 0.833 | 3.77 | 0.794 | 12.38 | 0.893 | 4.6 |
| NYC | CCD δ30 | 0.828 | 3.86 | 0.355 (−55%) | 12.82 | 0.902 | 4.0 |
| NYC | **CCD δ60** | 0.828 | 3.93 | **0.164 (−79%)** | 12.95 | 0.903 | 3.8 |
| NYC | FIFO | 0.758 | 6.16 | 0.005 | 12.11 | 0.912 | 5.3 |
| Chicago | nearest (baseline) | 0.836 | 4.16 | 0.640 | 5.99 | 0.842 | 6.9 |
| Chicago | CCD δ30 | 0.833 | 4.20 | 0.215 (−66%) | 6.82 | 0.859 | 6.2 |
| Chicago | **CCD δ60** | 0.834 | 4.25 | **0.081 (−87%)** | 6.87 | 0.861 | 6.9 |
| Chicago | FIFO | 0.770 | 6.34 | 0.013 | 6.77 | 0.881 | 8.0 |

Conclusion: the result carries over to both new cities, with the same pattern as SF (−80%) and Pune (−73%).
- CCD δ60 removes most envy (NYC −79%, Chicago −87%) for ≤ 0.5 points of riders served and +6–10 s of wait.
- It raises the lowest-10% driver income: NYC +5%, Chicago +15%.
- FIFO removes envy but costs 7 points of riders served and +2.2 min of wait.

### Solution B: world model + driver agent (in progress)
1. Dataset seasons: `scripts/10_hd_dataset.py`, 2 seeds × 36 days per city → `data/<city>/hd_runs/wm2_seed{1,3}`.
   `scripts/17_wm3_dataset.py --cities nyc_hd chi_hd` → 72 days per city (split 75/10/15 by date).
2. Pay scheme: `scripts/52_pay_scale.py --write`. scale = SF market scale × city/SF normal-day ratio → NYC 1.300, Chicago 1.405 (SF 1.101). Written into `outputs/wm3/stage7b/market.json`.
3. World-model fine-tune on 4 cities:
   `WM3_CITIES=sf_hd,pune_hd,nyc_hd,chi_hd scripts/18_wm3_train.py --init wm3_exo --exo --steps 10000 --lr 2e-4 --tag wm3_exo4`.
   157/167 tensors copied; the new per-city node tables start fresh.
   Result (73 min, 4 GB GPU): val total 16.12 at step 1000 → 14.59 at step 9000 (best).
   Per-city losses for NYC and Chicago are in the SF/Pune range; for example, origin-node NLL is SF 3.61, Pune 5.17, NYC 3.68, Chicago 4.69.
   Model: `data/wm3_models/wm3_exo4.pt`.
4. RL start states: `scripts/25_wm3_rl_starts.py --cities nyc_hd chi_hd --val-days 7` gives NYC 135 and Chicago 141 starts.
   This needed `data/<city>/wm2/split.json`, written from the 75/10/15 split of step 1.
5. Driver policy, 0.6M (same architecture as drv2_d3):
   `WM3_CITIES=sf_hd,pune_hd,nyc_hd,chi_hd DRV2_CHUNK=4,4 scripts/42_wm3_driver2_grpo.py --tag drv2_nc --cities nyc_hd chi_hd --env wm3_exo4 --hidden 128 --layers 4 --heads 8 --iters 20 --eval-every 10 --workers 2 1`
   Log: `outputs/wm3/stage7b/logs/42_drv2_nc.log`. The platform agent is the 2-city `mbc_pre`.
   Round 10 (254 min): 25% of drivers on the agent vs the same drivers under ASAP, per online hour.
   Values are medians over 12 held-out starts (validation days 2025-03-01…07), in fares.

                  utility           net pay           others' net pay   starts positive
     NYC r0       −0.045            −0.050 ± .016     +0.002            2/12
     NYC r10      +0.257            +0.307 ± .025     −0.015            12/12
     CHI r0       −0.037            −0.030 ± .013     +0.009            2/12
     CHI r10      +0.229            +0.239 ± .020     −0.016            12/12

   The agent beats ASAP on every held-out start in both new cities by round 10: NYC +10% of ASAP's 2.95 net per hour, Chicago +8% of 2.89.
   This is the same pattern as SF at round 10 (+9%). Saved as `data/wm3_models/drv2_nc_it10.pt`.
   With all drivers on the agent: NYC pickups 1375 → 1595 (+16%), wait 5.52 → 5.98 min; Chicago 1032 → 1145 (+11%), wait 6.12 → 6.58 min.
   Round 20 (finished 06:48, 485 min of training). Columns as for round 10:

                  utility           net pay           others' net pay   starts positive
     NYC r20      +0.325            +0.386 ± .023     −0.030            12/12
     CHI r20      +0.277            +0.299 ± .025     −0.024            12/12

   NYC +13% and Chicago +10% of ASAP's net per hour; still rising from round 10 (+10% / +8%).
   With all drivers on the agent: NYC pickups 1380 → 1638 (+19%), wait 5.51 → 6.18 min; Chicago 1031 → 1160 (+13%), wait 6.13 → 6.75 min. No declines.
   Saved as `data/wm3_models/drv2_nc_it20.pt` (final `drv2_nc.pt`).
   The text log stops at round 12: a `git stash` at 03:50 replaced the file while the run was appending to it.
   `train_drv2_nc.csv` and `eval_drv2_nc.csv` are complete.
6. Simulator test of `drv2_nc_it20`.
   Command: `scripts/43_wm3_driver2_execute.py --city {nyc_hd,chi_hd} --seed0 700 --n-seeds 6`.
   Setup: 6 test-split days per city, with fresh drivers and riders and a 3-day warm-up. Same market as training: from t0 half the idle drivers log off and demand is ×3, with per-trip pay. Measured over 2 h.
   Fix needed first: warm-up caches failed to pickle (`_quiet` lived in the importlib module 'ex27'); script 43 now pickles it as `__main__._quiet`, like the old caches.
   Seeds 700 and 705 both drew 2025-03-10, with different warm-up states.

                         NYC pickups  wait   net/h      Chicago pickups  wait   net/h
      single offers        2383       7.76   2.141        1771         7.97   2.084
      all take first       2209       5.38   2.025        1808         6.09   2.091
      all on the agent     2463       5.58   2.210        1975         6.52   2.240

   25% of drivers on the agent, their net pay vs the same drivers taking the first ride, per online hour:
   - NYC +0.280 ± 0.029 (6/6 days, +14%); others −0.032 ± 0.009.
   - Chicago +0.194 ± 0.042 (6/6 days, +9%); others −0.023 ± 0.009.

   Result: holds in the simulator too, as in SF (+0.50, 6/6) and Pune (+0.05, 6/6).
   - With every driver on the agent, pickups rise: NYC +11.5% and Chicago +9% over "all take first", for +0.2–0.4 min of wait.
   - In NYC the one-offer-at-a-time platform picks up more riders than "all take first" (2383 vs 2209), but riders wait 2.4 min longer. The agent beats both.

### drv3_100m round 20 (evaluated 2026-12-04 19:18 on audio)
25% of drivers on the agent vs the same drivers taking the first ride: mean net-pay gain per online hour, 12 held-out starts.

| | round 0 | round 10 | round 20 |
|---|---|---|---|
| SF, 105M | −0.083 | −0.042 | **+0.177 ± 0.041** (11/12 starts) |
| SF, 0.6M at the same round | −0.044 | +0.396 | +0.878 |
| Pune, 105M | −0.012 | −0.007 | **+0.016 ± 0.005** (9/12) |
| Pune, 0.6M at the same round | −0.007 | +0.036 | +0.069 |

- The 105M policy now beats ASAP, but at round 20 it has about a fifth (SF) and a quarter (Pune) of the 0.6M gain. Others' net pay: SF −0.043.
- The run was restarted around 17:00 after a worker ran out of GPU memory on the shared GPU. Rounds 21–30 are running at 1.5–3 h each.

Deck (`slides/build.js`):
- New section 05 "Both solutions in New York and Chicago": data with `slides/figures/fig_cities.png`, CCD, and driver agents.
- The 105M results slide now shows rounds 0/10/20 against the 0.6M policy.
- Chart categories are written as plain `strRef`, so Google Slides shows the labels.
