"""Report for CCD (world/hd/ccd.py) from the seasons of scripts/49_ccd_season.py.

Comparisons are paired by seed (same people, same demand draws): per-seed differences against
the baseline, then mean +- standard error over seeds.

    .venv/bin/python scripts/50_ccd_report.py

Writes outputs/ccd/50_frontier.png, 50_bars.png, 50_season.png, 50_summary.csv and the
self-contained page outputs/ccd/ccd_report.html.
"""

from __future__ import annotations

import base64
import html as H
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "ccd"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CITY = {"sf_hd": "San Francisco", "pune_hd": "Pune", "nyc_hd": "New York (Manhattan)", "chi_hd": "Chicago"}
DAYS = 7
# policy, label, colour, marker
POL = [("baseline", "Baseline: nearest driver (min total pickup)", "#6b7280", "s"),
       ("ccd_d0", "CCD, slack 0 s (value allocation only)", "#93c5fd", "o"),
       ("ccd_d30", "CCD, slack 30 s", "#60a5fa", "o"),
       ("ccd", "CCD, slack 60 s (default)", "#2a6fdb", "o"),
       ("ccd_d90", "CCD, slack 90 s", "#1d4ed8", "o"),
       ("ccd_d180", "CCD, slack 180 s", "#1e3a8a", "o"),
       ("fifo", "Longest-waiting-first (queue)", "#c2410c", "D")]
ABL = [("ccd_no_value", "no value allocation (priority only)"), ("ccd_no_credit", "no contest credits"),
       ("ccd_credit_only", "credits only (no waiting time)"), ("ccd_like", "with preference filter")]
MET = [("completion", "Completed share of requests", 1, "{:.3f}"),
       ("wait_min", "Rider wait to pickup (min)", -1, "{:.2f}"),
       ("wait_p90_min", "Rider wait, 90th percentile (min)", -1, "{:.2f}"),
       ("reject_rate", "Offers not accepted (share)", -1, "{:.3f}"),
       ("envy_per_driver_h", "Envy events per driver-hour", -1, "{:.3f}"),
       ("envy_drivers_3plus", "Drivers with 3+ envy events a day", -1, "{:.3f}"),
       ("closer_skipped_per_driver_h", "Closer driver skipped, per driver-hour", -1, "{:.3f}"),
       ("free_wait_mean", "Driver wait between trips (min)", -1, "{:.2f}"),
       ("free_wait_p90", "Driver wait between trips, p90 (min)", -1, "{:.1f}"),
       ("free_wait_over20", "Waits over 20 min (share)", -1, "{:.3f}"),
       ("net_per_hour", "Driver net per online hour", 1, "{:.2f}"),
       ("net_p10", "Driver net per hour, lowest 10%", 1, "{:.2f}"),
       ("jain_hourly", "Jain fairness of net per hour", 1, "{:.3f}"),
       ("gini_net", "Gini of daily net earnings", -1, "{:.3f}"),
       ("gross_fares", "Gross fares per day", 1, "{:,.0f}"),
       ("quit", "Drivers quitting per day", -1, "{:.2f}"),
       ("pickup_km", "Pickup km per day", -1, "{:,.0f}")]


def load(city, pol):
    runs = {}
    for f in sorted((OUT / city).glob(f"{pol}_s*.csv")):
        d = pd.read_csv(f)
        if len(d) >= DAYS:
            runs[int(d.seed.iloc[0])] = d.head(DAYS)
    return runs


def rmean(d):
    return d[[k for k, *_ in MET]].mean()


def paired(city, pol, ref="baseline"):
    A, B = load(city, pol), load(city, ref)
    s = sorted(set(A) & set(B))
    if not s:
        return None
    return pd.DataFrame([rmean(A[x]) - rmean(B[x]) for x in s])


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8)


def fig_frontier():
    pairs = [("envy_per_driver_h", "Envy events per driver-hour  (lower = happier drivers)"),
             ("net_p10", "Net per hour of the lowest-earning 10% of drivers")]
    cs = [c for c in CITY if load(c, "baseline")]
    fig, axes = plt.subplots(len(cs), 2, figsize=(11, 4.2 * len(cs)), squeeze=False)
    for r, city in enumerate(cs):
        for c, (k, lab) in enumerate(pairs):
            ax = axes[r, c]
            style(ax)
            xs, ys = [], []
            for p, name, col, mk in POL:
                runs = load(city, p)
                if not runs:
                    continue
                m = pd.DataFrame([rmean(d) for d in runs.values()])
                x, y = m.wait_min.mean(), m[k].mean()
                xe = m.wait_min.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else 0
                ye = m[k].std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else 0
                ax.errorbar(x, y, xerr=xe, yerr=ye, color=col, marker=mk, ms=8, lw=1.2, capsize=3,
                            label=name, mec="white", mew=1.2)
                if p.startswith("ccd") or p == "baseline":
                    xs.append(x), ys.append(y)
            if len(xs) > 1:
                o = np.argsort(xs)
                ax.plot(np.array(xs)[o], np.array(ys)[o], color="#2a6fdb", lw=1, alpha=0.4, zorder=0)
            ax.set_xlabel("Mean rider wait to pickup (min)", fontsize=8.5, color=INK2)
            ax.set_title(f"{CITY[city]}: {lab}", fontsize=9, color=INK)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.suptitle("Rider wait vs driver happiness: one point per policy (mean over 3 seeds x 7 days, ±1 s.e.)",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(OUT / "50_frontier.png", dpi=130)
    plt.close(fig)


def fig_bars():
    keys = ["completion", "wait_min", "envy_per_driver_h", "free_wait_p90", "net_p10", "jain_hourly"]
    show = [p for p in POL if p[0] in ("baseline", "ccd_d30", "ccd", "fifo")]
    cs = [c for c in CITY if load(c, "baseline")]
    fig, axes = plt.subplots(len(cs), len(keys), figsize=(3.0 * len(keys), 3.15 * len(cs)), squeeze=False)
    for r, city in enumerate(cs):
        for c, k in enumerate(keys):
            ax = axes[r, c]
            style(ax)
            ax.grid(False, axis="x")
            vals = []
            for x, (p, name, col, _) in enumerate(show):
                runs = load(city, p)
                if not runs:
                    continue
                v = np.array([rmean(d)[k] for d in runs.values()])
                vals += list(v)
                ax.bar(x, v.mean(), color=col, width=0.62)
                ax.plot(x + np.linspace(-0.12, 0.12, len(v)), v, "o", color=INK, ms=3)
            if vals:
                lo, hi = min(vals), max(vals)
                pad = (hi - lo) * 0.5 + 1e-9
                ax.set_ylim(max(0, lo - pad) if k not in ("envy_per_driver_h",) else 0, hi + pad)
            ax.set_xticks(range(len(show)), ["base", "CCD 30s", "CCD 60s", "queue"], fontsize=7.5)
            ax.set_title(f"{CITY[city]}\n" + next(l for kk, l, *_ in MET if kk == k), fontsize=8.5, color=INK)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=p[2]) for p in show], [p[1] for p in show],
               loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "50_bars.png", dpi=130)
    plt.close(fig)


def fig_season():
    keys = [("envy_per_driver_h", "Envy events per driver-hour"), ("net_p10", "Net/h, lowest 10%"),
            ("completion", "Completed share"), ("pool", "Driver pool")]
    show = [p for p in POL if p[0] in ("baseline", "ccd_d30", "ccd", "fifo")]
    cs = [c for c in CITY if load(c, "baseline")]
    fig, axes = plt.subplots(len(cs), len(keys), figsize=(3.3 * len(keys), 3.0 * len(cs)), squeeze=False)
    for r, city in enumerate(cs):
        for c, (k, lab) in enumerate(keys):
            ax = axes[r, c]
            style(ax)
            for p, name, col, mk in show:
                runs = load(city, p)
                if not runs:
                    continue
                y = np.mean([d[k].to_numpy() for d in runs.values()], 0)
                ax.plot(np.arange(1, len(y) + 1), y, color=col, lw=2, marker=mk, ms=4, label=name)
            ax.set_title(f"{CITY[city]}: {lab}", fontsize=8.5, color=INK)
            ax.set_xlabel("day of season", fontsize=8, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "50_season.png", dpi=130)
    plt.close(fig)


def _img(n):
    p = OUT / n
    return f'<img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}" alt="{n}">' if p.exists() else ""


def _diff_cell(diff, k, fmt, better):
    if diff is None:
        return "<td></td>"
    m = diff[k].mean()
    se = diff[k].std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
    sig = not np.isnan(se) and abs(m) > 2 * se
    cls = ("good" if np.sign(m) * better > 0 else "bad") if sig else ""
    return f'<td class="{cls}">{fmt.format(m)} ± {fmt.format(se) if not np.isnan(se) else "-"}</td>'


def main():
    rows = []
    for city in CITY:
        for p, name, *_ in POL + [(a, n, None, None) for a, n in ABL]:
            runs = load(city, p)
            if not runs:
                continue
            m = pd.DataFrame([rmean(d) for d in runs.values()]).mean()
            diff = paired(city, p)
            row = {"city": city, "policy": p, "seeds": len(runs), **m.to_dict()}
            if diff is not None and p != "baseline":
                for k, *_ in MET:
                    row[f"d_{k}"] = diff[k].mean()
                    row[f"se_{k}"] = diff[k].std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
            rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "50_summary.csv", index=False)
    if summ.empty:
        print("no finished runs yet")
        return
    fig_frontier()
    fig_bars()
    fig_season()
    tables = ""
    for city in CITY:
        cols = [(p, n) for p, n, *_ in POL if load(city, p)]
        if not cols:
            continue
        head = "".join(f"<th>{H.escape(n)}</th>" for _, n in cols)
        body = ""
        for k, lab, better, fmt in MET:
            cells = ""
            for p, _ in cols:
                v = summ[(summ.city == city) & (summ.policy == p)][k].iloc[0]
                cells += f"<td>{fmt.format(v)}</td>"
            body += (f"<tr><td>{lab}</td>{cells}{_diff_cell(paired(city, 'ccd_d30'), k, fmt, better)}"
                     f"{_diff_cell(paired(city, 'ccd'), k, fmt, better)}</tr>")
        tables += (f"<h3>{CITY[city]}</h3><table><tr><th>metric (mean over 7 days, 3 seeds)</th>{head}"
                   f"<th>CCD 30 s − baseline</th><th>CCD 60 s − baseline</th></tr>{body}</table>")
    abl = ""
    keys = ["completion", "wait_min", "envy_per_driver_h", "free_wait_p90", "net_p10", "jain_hourly", "reject_rate"]
    for city in CITY:
        body = ""
        for a, n in ABL:
            d = paired(city, a, "ccd")
            if d is None:
                continue
            body += f"<tr><td>{n}</td>" + "".join(
                _diff_cell(d, k, next(f for kk, _, _, f in MET if kk == k), next(b for kk, _, b, _ in MET if kk == k))
                for k in keys) + "</tr>"
        if body:
            abl += (f"<h3>{CITY[city]}</h3><table><tr><th>variant − full CCD (60 s)</th>" +
                    "".join(f"<th>{next(l for kk, l, *_ in MET if kk == k)}</th>" for k in keys) +
                    f"</tr>{body}</table>")
    alg = (OUT / "ALGORITHM.md").read_text() if (OUT / "ALGORITHM.md").exists() else ""
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Contest-Credit Dispatch</title><style>
:root{{--bg:#fbfaf7;--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df;--good:#dcfce7;--bad:#fee2e2}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#16161a;--ink:#ededea;--ink2:#a8a7a2;--line:#33332f;--good:#14532d;--bad:#7f1d1d}}}}
:root[data-theme=dark]{{--bg:#16161a;--ink:#ededea;--ink2:#a8a7a2;--line:#33332f;--good:#14532d;--bad:#7f1d1d}}
body{{background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,sans-serif;max-width:1150px;margin:auto;padding:16px}}
img{{max-width:100%;background:#fff;border-radius:6px;margin:8px 0}}
table{{border-collapse:collapse;font-size:12.5px;margin:8px 0 22px;display:block;overflow-x:auto}}
td,th{{border-bottom:1px solid var(--line);padding:4px 8px;text-align:right;vertical-align:bottom}}
td:first-child,th:first-child{{text-align:left}} .good{{background:var(--good)}} .bad{{background:var(--bad)}}
pre{{white-space:pre-wrap;font-size:13px;color:var(--ink2)}}
</style></head><body>
<h1>Contest-Credit Dispatch (CCD)</h1>
<p>A deterministic rule for drivers who compete for the same riders, tested in simulated San Francisco, Pune, New York (Manhattan) and Chicago
over 7-day seasons (drivers who earn too little may quit). Only the choice of who gets which ride changes; repositioning
is the same for every policy. Differences are paired by seed and shown as mean ± standard error over 3 seeds; green / red
cells are more than 2 standard errors better / worse than the baseline.</p>
<h2>Trade-off</h2>{_img('50_frontier.png')}
<h2>Main comparison</h2>{tables}{_img('50_bars.png')}
<h2>Over the season</h2>{_img('50_season.png')}
<h2>Ablations</h2>{abl}
<h2>Algorithm</h2><pre>{H.escape(alg)}</pre></body></html>"""
    (OUT / "ccd_report.html").write_text(page)
    print(summ[["city", "policy", "seeds", "completion", "wait_min", "envy_per_driver_h", "net_p10",
                "jain_hourly", "quit"]].round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
