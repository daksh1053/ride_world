"""Research-paper style architecture figures (SVG -> PNG via headless Chrome).
fig_ccd.png: Contest-Credit Dispatch.  fig_wm.png: entity world model + decision layer."""
import pathlib, subprocess, html

OUT = pathlib.Path(__file__).parent
NAVY, ORANGE, BLUE, INK, MUTED, LINE, CARD, ICE, PEACH, GREEN = "#14213D", "#A9431A", "#2B5EA8", "#2D3748", "#6B7280", "#9CA3AF", "#FFFFFF", "#EEF2F8", "#FBEDE4", "#15803D"
FONT = "Calibri, 'Carlito', 'Helvetica Neue', Arial, sans-serif"


class Fig:
    def __init__(s, w, h):
        s.w, s.h, s.el = w, h, []

    def box(s, x, y, w, h, title=None, lines=(), fill=CARD, stroke=NAVY, dash=False, tc=NAVY, lc=INK, ts=19, ls=16, r=8, sw=1.6, mono=()):
        d = ' stroke-dasharray="7 5"' if dash else ""
        s.el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')
        yy = y + 28
        if title:
            s.el.append(f'<text x="{x+14}" y="{yy}" font-size="{ts}" font-weight="700" fill="{tc}">{html.escape(title)}</text>')
            yy += ts + 6
        for i, t in enumerate(lines):
            st = ' font-style="italic"' if i in mono else ""
            t = t.replace("  ", "\u00a0\u00a0")
            s.el.append(f'<text x="{x+14}" y="{yy}" font-size="{ls}" fill="{lc}"{st} xml:space="preserve">{t}</text>')
            yy += ls + 6
        return (x, y, w, h)

    def text(s, x, y, t, size=15, color=MUTED, weight=400, anchor="start", italic=False):
        it = ' font-style="italic"' if italic else ""
        s.el.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{it}>{t}</text>')

    def arrow(s, pts, color=NAVY, sw=2, dash=False, label=None, lx=None, ly=None, lc=None):
        d = ' stroke-dasharray="6 5"' if dash else ""
        p = " ".join(f"{x},{y}" for x, y in pts)
        mid = {"#14213D": "an", "#A9431A": "ao", "#2B5EA8": "ab", "#6B7280": "am"}[color]
        s.el.append(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{sw}"{d} marker-end="url(#{mid})"/>')
        if label:
            s.text(lx, ly, label, 14, lc or color, 600)

    def save(s, name):
        defs = "".join(f'<marker id="{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                       for k, c in {"an": NAVY, "ao": ORANGE, "ab": BLUE, "am": MUTED}.items())
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{s.w}" height="{s.h}" viewBox="0 0 {s.w} {s.h}" font-family="{FONT}">'
               f'<defs>{defs}</defs><rect width="100%" height="100%" fill="white"/>' + "".join(s.el) + "</svg>")
        svgp = OUT / f"{name}.svg"
        svgp.write_text(svg)
        htmlp = OUT / f"{name}.html"
        htmlp.write_text(f'<html><body style="margin:0;background:white">{svg}</body></html>')
        subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        f"--window-size={s.w},{s.h}", f"--screenshot={OUT / (name + '.png')}", htmlp.as_uri()],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        htmlp.unlink()


def fig_ccd():
    f = Fig(1700, 820)
    # environment
    f.box(20, 150, 230, 470, "Ride-hailing city", ["(simulator: the", "environment)", "", "drivers accept or", "reject offers, take", "trips, log on/off;", "riders wait,", "cancel, ride"], fill=ICE, stroke=NAVY)
    # observation
    f.box(300, 150, 300, 240, "Observation oₜ (every 30 s)", ["waiting riders k:", "  pickup, wait wₖ, fare fₖ", "idle drivers i:", "  position", "pickup-time matrix", "  η(i, k) in minutes", "trip ends, log-ons"], fill=CARD, stroke=BLUE, tc=BLUE)
    f.arrow([(250, 300), (296, 300)], NAVY)
    # CCD core frame
    f.box(640, 40, 1040, 640, None, fill="#FCFAF6", stroke=ORANGE, dash=True, r=14, sw=2)
    f.text(660, 72, "Contest-Credit Dispatch (deterministic, no learned parameters)", 20, ORANGE, 700)
    W, top = 190, 100
    mods = [("① Contests", ["e*ₖ = minᵢ η(i,k)", "sₖ = δ·max(0, 1−wₖ/W)", "Cₖ = {i : η(i,k) ≤", "       e*ₖ + sₖ}"]),
            ("② Priority", ["πᵢ = τᵢ + ρ·cᵢ / f̄", "qᵢ = rank(πᵢ) ∈ (0,1]", "vₖ = fₖ / f̄"]),
            ("③ Weights", ["i ∈ Cₖ:", " M + A·qᵢ·vₖ − βη", "i ∉ Cₖ:", " M − L − βη", "M ≫ L ≫ A"]),
            ("④ Assignment", ["max Σ Wᵢₖ xᵢₖ", "one driver per", "rider (Hungarian)"]),
            ("⑤ Settlement", ["Sₖ = losers of Cₖ", "      ∪ {winner j}", "cᵢ += fₖ/|Sₖ|", "cⱼ −= fₖ"])]
    for i, (t, ls) in enumerate(mods):
        x = 660 + i * 203
        f.box(x, top, W, 175, t, ls, fill=CARD, stroke=NAVY, ls=15)
        if i < 4:
            f.arrow([(x + W, top + 88), (x + 203, top + 88)], ORANGE)
    f.arrow([(600, 270), (636, 270), (636, 188), (656, 188)], BLUE)
    # memory
    f.box(860, 400, 560, 120, "Driver state (memory, reset daily)", ["free clock τᵢ: minutes since last trip end or log-on (not reset by rejections or repositioning)",
                                                                       "credit cᵢ: zero-sum balance, Σᵢ cᵢ = 0"], fill=PEACH, stroke=ORANGE, tc=ORANGE, ls=14.5)
    f.arrow([(960, 400), (960, 279)], ORANGE, label="read", lx=968, ly=385)
    f.arrow([(1555, 275), (1555, 460), (1424, 460)], ORANGE, label="update credits", lx=1440, ly=452)
    f.arrow([(135, 620), (135, 700), (1150, 700), (1150, 524)], MUTED, dash=True, label="trip ends / log-ons reset τᵢ", lx=300, ly=692, lc=MUTED)
    # outputs
    f.box(1270, 560, 400, 100, "Output aₜ", ["offers xᵢₖ: one driver per waiting rider"], fill=CARD, stroke=NAVY, ls=15)
    f.arrow([(1600, 275), (1600, 556)], NAVY)
    f.arrow([(1270, 640), (600, 640), (600, 580), (254, 580)], NAVY, label="offers", lx=640, ly=632)
    f.box(300, 420, 300, 80, "Unchanged", ["airport FIFO queue, repositioning"], fill="#F3F4F6", stroke=LINE, tc=MUTED, lc=MUTED, ls=14)
    f.arrow([(300, 460), (254, 460)], MUTED)
    # metrics
    f.box(20, 740, 1660, 60, None, fill="white", stroke=LINE, dash=True)
    f.text(40, 777, "Evaluation wrapper (identical for every policy): envy events (a driver free ≥ 5 min longer, within 60 s, loses), closer driver skipped (≥ 60 s closer, gets nothing), wait between trips, income per hour, quits, rider wait", 15.5, INK)
    f.text(660, 560, "Guarantees", 15, NAVY, 700)
    f.text(660, 582, "\u2460+\u2462: an in-contest ride costs the rider \u2264 s\u2096 \u2264 \u03b4 extra pickup", 15, NAVY)
    f.text(660, 604, "M: as many riders served as nearest-driver;  \u2464: \u03a3c = 0", 15, NAVY)
    f.save("fig_ccd")


def fig_wm():
    f = Fig(1760, 900)
    f.text(20, 34, "(a) World model: one imagined 30-second step", 21, NAVY, 700)
    # state / tokens
    f.box(20, 60, 260, 380, "State sₜ", ["every online driver", "every open request", "every zone + global", "road travel times", "", "built from what the", "platform had received", "by time t"], fill=ICE, stroke=NAVY)
    toks = [("Driver tokens (Nᵈ)", ["road position, status, leg,", "today's trips/income, history,", "offer/order just received"]),
            ("Request tokens (Nʳ)", ["origin, destination,", "wait, pre-surge quote"]),
            ("Zone / global tokens", ["place, time, rain, congestion"])]
    for i, (t, ls) in enumerate(toks):
        f.box(320, 60 + i * 128, 290, 115, t, ls, fill=CARD, stroke=BLUE, tc=BLUE, ls=14.5)
        f.arrow([(280, 250), (300, 250), (300, 117 + i * 128), (316, 117 + i * 128)], NAVY)
    f.box(650, 60, 270, 380, "Encoder", ["type-specific MLP", "embeddings", "", "Transformer × 4", "self-attention with", "a road-distance bias", "(city-wide → ~300 m)", "", "3.9 M parameters"], fill=NAVY, stroke=NAVY, tc="white", lc="#D6DCE8")
    for i in range(3):
        f.arrow([(610, 117 + i * 128), (646, 117 + i * 128)], NAVY)
    heads = [("Driver event heads", ["p(accept | offer), p(follow | order),", "p(break), p(log off), p(go home)"]),
             ("Rider event heads", ["p(cancel), p(board), p(decline price)"]),
             ("Demand head (supply-blind)", ["new requests: count, origin and", "destination junction"])]
    for i, (t, ls) in enumerate(heads):
        f.box(960, 60 + i * 128, 330, 115, t, ls, fill=CARD, stroke=NAVY, ls=14.5)
        f.arrow([(920, 117 + i * 128), (956, 117 + i * 128)], NAVY)
    f.box(1330, 60, 190, 170, "Sampler", ["one uniform uₑ", "per entity (common", "random numbers", "for what-ifs)"], fill=PEACH, stroke=ORANGE, tc=ORANGE, ls=14.5)
    f.box(1330, 250, 190, 190, "Coded rules", ["routing along roads,", "fares, surge,", "request lifecycle", "(known exactly)"], fill="#F3F4F6", stroke=MUTED, tc=INK, ls=14.5)
    for i in range(3):
        f.arrow([(1290, 117 + i * 128), (1310, 117 + i * 128), (1310, 145), (1326, 145)], NAVY)
    f.arrow([(1425, 230), (1425, 246)], NAVY)
    f.box(1560, 60, 180, 380, "State sₜ₊₁", ["", "events applied,", "cars moved,", "fares set", "", "120 steps", "= 1 imagined", "hour"], fill=ICE, stroke=NAVY)
    f.arrow([(1520, 345), (1556, 345)], NAVY)
    f.arrow([(1650, 440), (1650, 470), (150, 470), (150, 444)], MUTED, dash=True, label="autoregressive rollout: sₜ₊₁ becomes the next input", lx=640, ly=462, lc=MUTED)
    # (b) decision layer
    f.text(20, 528, "(b) Decision layer trained inside the world model (GRPO), then executed in the simulator", 21, NAVY, 700)
    f.box(20, 550, 330, 300, "Driver d's view", ["driver token: time, earnings,", "  acceptance, recent luck (v3)", "6 option tokens: pay, pickup,", "  trip, drop-off demand (v3)", "3 move tokens: busy zones", "12 zone tokens: local heat", "  map (v3 only)"], fill=CARD, stroke=BLUE, tc=BLUE, ls=14.5)
    f.box(390, 550, 280, 300, "Driver policy πθ", ["transformer over the", "driver's tokens", "", "v2: 0.6 M – 60 M weights", "v3: 105 M (1024 wide,", "8 layers, 16 heads)", "", "shared by all drivers"], fill=NAVY, stroke=NAVY, tc="white", lc="#D6DCE8", ls=14.5)
    f.arrow([(350, 700), (386, 700)], NAVY)
    f.box(710, 550, 230, 300, "Action a", ["take option 1..6", "wait", "drive to zone 1..3"], fill=CARD, stroke=NAVY, ls=15)
    f.arrow([(670, 700), (706, 700)], NAVY)
    f.box(980, 550, 420, 300, "GRPO in imagination", ["1. pick a driver d at a menu epoch", "2. branch: every legal action a₁..aₙ", "3. roll the world model 45 min", "    (same random numbers uₑ)", "4. U(a) = d's utility: pay − cost,", "    income target, pull home", "5. advantage = U(a) − mean group U", "6. clamped-ratio update, KL limit"], fill=PEACH, stroke=ORANGE, tc=ORANGE, ls=14.5)
    f.arrow([(940, 700), (976, 700)], NAVY)
    f.arrow([(1190, 550), (1190, 500), (1425, 500), (1425, 444)], ORANGE, label="rollouts in (a)", lx=1235, ly=492)
    f.arrow([(1190, 850), (1190, 880), (530, 880), (530, 854)], ORANGE, label="update θ", lx=820, ly=874)
    f.box(1440, 550, 300, 300, "Test in the simulator", ["trained πθ runs for 25%", "(or all) of the drivers on", "unseen days", "", "compared with the same", "drivers taking the first", "ride (paired by day)"], fill=ICE, stroke=NAVY, ls=14.5)
    f.arrow([(1400, 700), (1436, 700)], NAVY)
    f.save("fig_wm")


if __name__ == "__main__":
    fig_ccd()
    fig_wm()
