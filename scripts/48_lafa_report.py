"""Report for LAFA (world/hd/lafa.py) from the seasons of scripts/47_lafa_season.py.

Every comparison is paired by seed: the same seed gives the same drivers, riders and demand
draws, so differences are taken per seed and then averaged (mean +- standard error over seeds).

    .venv/bin/python scripts/48_lafa_report.py

Writes outputs/lafa/48_main.png, 48_season.png, 48_ablation.png, 48_summary.csv,
48_ablation.csv and lafa_report.html (self-contained).
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "lafa"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
POL = [("baseline", "Baseline (min-ETA)", "#9ca3af"), ("rec2assign", "Rec2Assign port (ICDE'26)", "#c2410c"),
       ("lafa", "LAFA (proposed)", "#2a6fdb")]
CITY = {"sf_hd": "San Francisco", "pune_hd": "Pune"}
# metric, label, better (+1 higher, -1 lower), format
MET = [("completion", "Completed share of requests", 1, "{:.3f}"),
       ("wait_min", "Mean rider wait to pickup (min)", -1, "{:.2f}"),
       ("cancel_long_eta", "Cancelled for long pickup (share)", -1, "{:.4f}"),
       ("reject_rate", "Offers not accepted (share)", -1, "{:.3f}"),
       ("net_per_hour", "Driver net per online hour (mean)", 1, "{:.2f}"),
       ("net_p10", "Driver net per hour, lowest 10%", 1, "{:.2f}"),
       ("jain_hourly", "Jain fairness of net per hour", 1, "{:.3f}"),
       ("gini_net", "Gini of daily net earnings", -1, "{:.3f}"),
       ("share_below_half_median", "Drivers below half the median rate", -1, "{:.3f}"),
       ("gross_fares", "Gross fares per day", 1, "{:,.0f}"),
       ("quit", "Drivers who quit per day", -1, "{:.2f}"),
       ("pool", "Driver pool at season end", 1, "{:.0f}"),
       ("asr_jain", "Jain fairness of acceptance rate", 1, "{:.3f}"),
       ("pickup_km", "Pickup km per day", -1, "{:,.0f}"),
       ("repo_km", "Repositioning km per day", -1, "{:,.0f}")]
ABL = [("lafa_no_lookahead", "no look-ahead (snapshot balance)"), ("lafa_no_fair", "no fairness term"),
       ("lafa_asr_fair", "fairness on acceptance rate (paper)"), ("lafa_no_dest", "no destination bonus"),
       ("lafa_no_urgency", "no rider urgency"), ("lafa_no_accept", "distance acceptance (paper eq. 1)"),
       ("lafa_base_repo", "baseline repositioning, not flow")]


def load(city, pol, days=None):
    out = {}
    for f in sorted((OUT / city).glob(f"{pol}_s*.csv")):
        d = pd.read_csv(f)
        if days:
            if len(d) < days:
                continue
            d = d.head(days)
        out[int(d.seed.iloc[0])] = d
    return out


def run_mean(d):
    m = d[[k for k, *_ in MET if k != "pool"]].mean()
    m["pool"] = d.pool.iloc[-1]
    return m


def paired(city, pol, ref, days=None):
    A, B = load(city, pol, days), load(city, ref, days)
    seeds = sorted(set(A) & set(B))
    if not seeds:
        return None, seeds
    diff = pd.DataFrame([run_mean(A[s]) - run_mean(B[s]) for s in seeds])
    return diff, seeds


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.6, axis="y")
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8)


def fig_main(rows):
    keys = ["completion", "wait_min", "net_p10", "jain_hourly", "quit", "gross_fares"]
    fig, axes = plt.subplots(2, len(keys), figsize=(3.0 * len(keys), 6.2))
    for r, city in enumerate(CITY):
        for c, k in enumerate(keys):
            ax = axes[r, c]
            style(ax)
            for x, (p, lab, col) in enumerate(POL):
                runs = load(city, p, 14)
                if not runs:
                    continue
                v = np.array([run_mean(d)[k] for d in runs.values()])
                ax.bar(x, v.mean(), color=col, width=0.62)
                ax.plot(np.full(len(v), x) + np.linspace(-0.12, 0.12, len(v)), v, "o", color=INK, ms=3)
            lab = next(l for kk, l, *_ in MET if kk == k)
            ax.set_title(f"{CITY[city]}\n{lab}", fontsize=8.5, color=INK)
            ax.set_xticks(range(len(POL)), ["base", "R2A", "LAFA"], fontsize=8)
            vals = [run_mean(d)[k] for p, *_ in POL for d in load(city, p, 14).values()]
            if vals:
                lo, hi = min(vals), max(vals)
                pad = (hi - lo) * 0.6 + 1e-9
                ax.set_ylim(max(0, lo - pad) if k != "quit" else 0, hi + pad)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in POL]
    fig.legend(handles, [l for _, l, _ in POL], loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("14-day seasons, 3 seeds (dots); bars = mean over seeds", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(OUT / "48_main.png", dpi=130)
    plt.close(fig)


def fig_season():
    keys = [("net_p10", "Net per hour, lowest 10%"), ("jain_hourly", "Jain fairness of net per hour"),
            ("completion", "Completed share"), ("pool", "Driver pool (after quits/joins)")]
    fig, axes = plt.subplots(2, len(keys), figsize=(3.3 * len(keys), 6.0))
    for r, city in enumerate(CITY):
        for c, (k, lab) in enumerate(keys):
            ax = axes[r, c]
            style(ax)
            for p, name, col in POL:
                runs = load(city, p, 14)
                if not runs:
                    continue
                y = np.mean([d[k].to_numpy() for d in runs.values()], 0)
                ax.plot(np.arange(1, len(y) + 1), y, color=col, lw=2, label=name)
            ax.set_title(f"{CITY[city]}: {lab}", fontsize=8.5, color=INK)
            ax.set_xlabel("day of season", fontsize=8, color=INK2)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "48_season.png", dpi=130)
    plt.close(fig)


def fig_ablation(abl):
    keys = [("completion", "Completed share (x100)", 100), ("wait_min", "Wait (min)", 1),
            ("net_p10", "Net/h lowest 10%", 1), ("jain_hourly", "Jain fairness (x100)", 100)]
    fig, axes = plt.subplots(2, len(keys), figsize=(3.4 * len(keys), 6.4), sharey=True)
    for r, city in enumerate(CITY):
        a = abl[abl.city == city]
        for c, (k, lab, sc) in enumerate(keys):
            ax = axes[r, c]
            style(ax)
            ax.grid(color=GRID, lw=0.6, axis="x")
            names = [n for _, n in ABL]
            y = np.arange(len(names))
            m = np.array([a[(a.variant == v)][f"{k}_mean"].squeeze() if (a.variant == v).any() else np.nan
                          for v, _ in ABL]) * sc
            se = np.array([a[(a.variant == v)][f"{k}_se"].squeeze() if (a.variant == v).any() else np.nan
                           for v, _ in ABL]) * sc
            good = next(b for kk, _, b, _ in MET if kk == k)
            cols = ["#15803d" if np.sign(v) * good < 0 else "#c2410c" for v in np.nan_to_num(m)]
            # removing a component: if the metric gets worse, the component helps (green bar = helps)
            ax.barh(y, m, xerr=se, color=cols, height=0.6, error_kw=dict(ecolor=INK2, lw=0.8))
            ax.axvline(0, color=INK, lw=0.8)
            ax.set_yticks(y, names, fontsize=8)
            ax.invert_yaxis()
            ax.set_title(f"{CITY[city]}: {lab}", fontsize=8.5, color=INK)
    fig.suptitle("Ablations: change vs full LAFA when one part is removed or replaced (7 days, 3 seeds).\n"
                 "Green = the metric gets worse without the part (the part helps); orange = it gets better.",
                 fontsize=9.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "48_ablation.png", dpi=130)
    plt.close(fig)


def main():
    rows = []
    for city in CITY:
        for p, lab, _ in POL:
            runs = load(city, p, 14)
            if not runs:
                continue
            m = pd.DataFrame([run_mean(d) for d in runs.values()])
            row = {"city": city, "policy": p, "seeds": len(runs)}
            for k, *_ in MET:
                row[k] = m[k].mean()
            for ref in ("baseline", "rec2assign"):
                if p == ref:
                    continue
                diff, seeds = paired(city, p, ref, 14)
                if diff is None:
                    continue
                for k, *_ in MET:
                    row[f"d_{ref}_{k}"] = diff[k].mean()
                    row[f"se_{ref}_{k}"] = diff[k].std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
            rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "48_summary.csv", index=False)
    abl = []
    for city in CITY:
        for v, name in ABL:
            diff, seeds = paired(city, v, "lafa", 7)
            if diff is None:
                continue
            r = {"city": city, "variant": v, "name": name, "seeds": len(seeds)}
            for k, *_ in MET:
                r[f"{k}_mean"] = diff[k].mean()
                r[f"{k}_se"] = diff[k].std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
            abl.append(r)
    abl = pd.DataFrame(abl)
    abl.to_csv(OUT / "48_ablation.csv", index=False)
    if len(summ):
        fig_main(summ)
        fig_season()
    if len(abl):
        fig_ablation(abl)
    html(summ, abl)
    print(summ[["city", "policy", "seeds", "completion", "wait_min", "net_p10", "jain_hourly", "quit", "pool"]]
          .to_string(index=False))


def _img(name):
    p = OUT / name
    if not p.exists():
        return ""
    return f'<img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}" alt="{name}">'


def _cell(row, ref, k, fmt, better):
    d, se = row.get(f"d_{ref}_{k}"), row.get(f"se_{ref}_{k}")
    if d is None or pd.isna(d):
        return "<td></td>"
    sig = abs(d) > 2 * se if se and not pd.isna(se) else False
    good = np.sign(d) * better > 0
    cls = ("good" if good else "bad") if sig else ""
    return f'<td class="{cls}">{fmt.format(d) if abs(d) >= 1e-12 else "0"} ± {fmt.format(se) if not pd.isna(se) else "-"}</td>'


def html(summ, abl):
    parts = []
    for city in CITY:
        s = summ[summ.city == city].set_index("policy")
        if s.empty:
            continue
        head = "".join(f"<th>{lab}</th>" for p, lab, _ in POL if p in s.index)
        body = ""
        for k, lab, better, fmt in MET:
            cells = "".join(f"<td>{fmt.format(s.loc[p, k])}</td>" for p, *_ in POL if p in s.index)
            dl = _cell(s.loc["lafa"], "baseline", k, fmt, better) if "lafa" in s.index else "<td></td>"
            dr = _cell(s.loc["lafa"], "rec2assign", k, fmt, better) if "lafa" in s.index else "<td></td>"
            body += f"<tr><td>{lab}</td>{cells}{dl}{dr}</tr>"
        parts.append(f"<h3>{CITY[city]}</h3><table><tr><th>metric (mean over days and seeds)</th>{head}"
                     f"<th>LAFA − baseline</th><th>LAFA − Rec2Assign</th></tr>{body}</table>")
    abl_t = ""
    if len(abl):
        for city in CITY:
            a = abl[abl.city == city]
            if a.empty:
                continue
            rows = "".join(
                f"<tr><td>{r['name']}</td>" + "".join(
                    f"<td>{fmt.format(r[f'{k}_mean'])} ± {fmt.format(r[f'{k}_se'])}</td>"
                    for k, _, _, fmt in MET if k in ("completion", "wait_min", "net_p10", "jain_hourly", "reject_rate"))
                + "</tr>" for _, r in a.iterrows())
            abl_t += (f"<h3>{CITY[city]}</h3><table><tr><th>variant (vs full LAFA)</th><th>completion</th>"
                      f"<th>wait (min)</th><th>reject rate</th><th>net/h lowest 10%</th><th>Jain</th></tr>{rows}</table>")
    doc = (ROOT / "outputs" / "lafa" / "ALGORITHM.md").read_text() if (OUT / "ALGORITHM.md").exists() else ""
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LAFA dispatch results</title><style>
:root{{--bg:#fbfaf7;--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df;--good:#dcfce7;--bad:#fee2e2}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#16161a;--ink:#ededea;--ink2:#a8a7a2;--line:#33332f;--good:#14532d;--bad:#7f1d1d}}}}
:root[data-theme=dark]{{--bg:#16161a;--ink:#ededea;--ink2:#a8a7a2;--line:#33332f;--good:#14532d;--bad:#7f1d1d}}
body{{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:auto;padding:16px}}
img{{max-width:100%;background:#fff;border-radius:6px}} table{{border-collapse:collapse;font-size:13px;margin:8px 0 20px;display:block;overflow-x:auto}}
td,th{{border-bottom:1px solid var(--line);padding:4px 8px;text-align:right}} td:first-child,th:first-child{{text-align:left}}
.good{{background:var(--good)}} .bad{{background:var(--bad)}} pre{{white-space:pre-wrap;color:var(--ink2);font-size:13px}}
</style></head><body>
<h1>LAFA: Look-Ahead Flow and Fair Assignment</h1>
<p>A deterministic dispatch algorithm for the simulated cities (San Francisco, Pune), compared with the simulator's
baseline platform and with a port of Rec2Assign (Chen et al., ICDE 2026). Each run is a 14-day season: drivers who
earn below 60% of their reservation wage for 3 days may quit, riders who wait too long lose loyalty. Differences
are paired by seed (same people and demand draws) and shown as mean ± standard error over 3 seeds; green/red cells
are more than 2 standard errors from zero.</p>
<h2>Main comparison</h2>{''.join(parts)}{_img('48_main.png')}
<h2>Over the season</h2>{_img('48_season.png')}
<h2>Ablations</h2>{abl_t}{_img('48_ablation.png')}
<h2>Algorithm</h2><pre>{doc}</pre>
</body></html>"""
    (OUT / "lafa_report.html").write_text(page)


if __name__ == "__main__":
    sys.exit(main())
