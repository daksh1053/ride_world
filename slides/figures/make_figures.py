"""Paper-style architecture figures (SVG -> PNG via headless Chrome).
fig_ccd.png: Contest-Credit Dispatch.   fig_wm.png: entity world model (a; its platform heads trained with imitation then GRPO) + driver policy trained with GRPO (b)."""
import math, pathlib, subprocess

OUT = pathlib.Path(__file__).parent
NAVY, ORANGE, BLUE, INK, MUTED, GRID = "#14213D", "#C2552A", "#3366B0", "#2D3748", "#8A8F98", "#D9D6CF"
LBLUE, LORANGE, LGREEN, LGRAY, LPURP = "#DCE6F5", "#FBE3D6", "#DDF0E1", "#EEEDEA", "#E9E3F3"
GREEN, PURP = "#2E8B57", "#6B4FA0"
SANS = "'Helvetica Neue', Helvetica, Arial, sans-serif"
SERIF = "'Times New Roman', Times, 'Liberation Serif', serif"


def mix(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


class Fig:
    def __init__(s, w, h):
        s.w, s.h, s.el = w, h, []

    def rect(s, x, y, w, h, fill="white", stroke=NAVY, sw=1.4, r=10, dash=None, op=1):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        s.el.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" fill-opacity="{op}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def circ(s, x, y, r, fill, stroke="white", sw=1.5):
        s.el.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def t(s, x, y, txt, size=16, color=INK, anchor="middle", weight=400, math=False, italic=False):
        fam = SERIF if math else SANS
        st = ' font-style="italic"' if (italic or math) else ""
        s.el.append(f'<text x="{x}" y="{y}" font-family="{fam}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}"{st}>{txt}</text>')

    def line(s, pts, color=MUTED, sw=1.2, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        s.el.append(f'<polyline points="{" ".join(f"{x},{y}" for x, y in pts)}" fill="none" stroke="{color}" stroke-width="{sw}"{d}/>')

    def arrow(s, pts, color=NAVY, sw=1.8, dash=None, curve=False):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        mk = {NAVY: "an", ORANGE: "ao", MUTED: "am", BLUE: "ab", GREEN: "ag", PURP: "ap"}[color]
        if curve:
            (x1, y1), (cx, cy), (x2, y2) = pts
            s.el.append(f'<path d="M{x1},{y1} Q{cx},{cy} {x2},{y2}" fill="none" stroke="{color}" stroke-width="{sw}"{d} marker-end="url(#{mk})"/>')
        else:
            s.el.append(f'<polyline points="{" ".join(f"{x},{y}" for x, y in pts)}" fill="none" stroke="{color}" stroke-width="{sw}"{d} marker-end="url(#{mk})"/>')

    def grid(s, x, y, rows, cols, cell, color_fn, stroke="white", dot_fn=None, outline_fn=None):
        for i in range(rows):
            for j in range(cols):
                s.el.append(f'<rect x="{x + j * cell}" y="{y + i * cell}" width="{cell}" height="{cell}" fill="{color_fn(i, j)}" stroke="{stroke}" stroke-width="1.5"/>')
                if outline_fn and outline_fn(i, j):
                    s.el.append(f'<rect x="{x + j * cell + 2}" y="{y + i * cell + 2}" width="{cell - 4}" height="{cell - 4}" fill="none" stroke="{ORANGE}" stroke-width="2.2"/>')
                if dot_fn and dot_fn(i, j):
                    s.circ(x + j * cell + cell / 2, y + i * cell + cell / 2, cell * 0.22, NAVY, "white", 1)

    def stack(s, x, y, w, h, n, fill, stroke=NAVY, dx=7, dy=-7):
        for k in reversed(range(n)):
            s.rect(x + k * dx, y + k * dy, w, h, fill=fill, stroke=stroke, sw=1.2, r=8)

    def tokens(s, x, y, colors, size=22, gap=5):
        for k, c in enumerate(colors):
            s.rect(x + k * (size + gap), y, size, size, fill=c, stroke="white", sw=1.2, r=4)

    def bars(s, x, y, vals, w=12, hmax=50, color=BLUE, gap=4):
        for k, v in enumerate(vals):
            h = v * hmax
            s.rect(x + k * (w + gap), y - h, w, h, fill=color, stroke="none", sw=0, r=2)
        s.line([(x - 3, y), (x + len(vals) * (w + gap), y)], MUTED, 1)

    def save(s, name):
        defs = "".join(f'<marker id="{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                       for k, c in {"an": NAVY, "ao": ORANGE, "am": MUTED, "ab": BLUE, "ag": GREEN, "ap": PURP}.items())
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{s.w}" height="{s.h}" viewBox="0 0 {s.w} {s.h}">'
               f'<defs>{defs}</defs><rect width="100%" height="100%" fill="white"/>' + "".join(s.el) + "</svg>")
        (OUT / f"{name}.svg").write_text(svg)
        htmlp = OUT / f"{name}.html"
        htmlp.write_text(f'<html><body style="margin:0;background:white">{svg}</body></html>')
        subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        f"--window-size={s.w},{s.h}", f"--screenshot={OUT / (name + '.png')}", htmlp.as_uri()],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        htmlp.unlink()


# --------------------------------------------------------------------------- CCD
ETA = [[3.1, 3.0, 7.5], [3.0, 3.1, 6.0], [6.0, 3.5, 4.2], [8.0, 7.0, 2.6]]      # drivers i x riders k (minutes)
CON = [[1, 1, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1]]
ASSIGN = [[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1]]
TAU, CRED = [25, 2, 10, 6], [0, 0, 0, 0]


def fig_ccd():
    f = Fig(1600, 640)
    C = 34
    # (1) city
    f.rect(30, 70, 250, 330, fill="#F7F6F2", stroke=GRID, sw=1.2, r=14)
    for yy in (150, 250, 340):
        f.line([(45, yy), (265, yy)], "#E1DED6", 7)
    for xx in (100, 190):
        f.line([(xx, 85), (xx, 385)], "#E1DED6", 7)
    riders = [(150, 120), (215, 205), (75, 330)]
    drivers = [(105, 175), (205, 140), (165, 280), (60, 300)]
    for k, (x, y) in enumerate(riders):
        f.circ(x, y, 13, ORANGE)
        f.t(x, y + 5, f"k{k + 1}", 12, "white", weight=700)
    for i, (x, y) in enumerate(drivers):
        f.rect(x - 13, y - 10, 26, 20, fill=NAVY, stroke="white", sw=1.5, r=5)
        f.t(x, y + 5, f"i{i + 1}", 12, "white", weight=700)
    f.t(155, 50, "City at time t", 19, NAVY, weight=700)
    f.t(60, 430, "o<tspan baseline-shift='sub' font-size='13'>t</tspan> : riders k (wait w<tspan baseline-shift='sub' font-size='13'>k</tspan>, fare f<tspan baseline-shift='sub' font-size='13'>k</tspan>), idle drivers i", 15, INK, "start", math=True)
    f.arrow([(285, 235), (335, 235)])
    # (2) eta matrix
    gx, gy = 360, 165
    f.grid(gx, gy, 4, 3, C, lambda i, j: mix("#FFFFFF", BLUE, max(0, 1 - (ETA[i][j] - 2.5) / 6)))
    f.t(gx + 1.5 * C, 130, "η ∈ ℝ<tspan baseline-shift='super' font-size='12'>N×K</tspan>", 20, NAVY, math=True)
    f.t(gx + 1.5 * C, 312, "pickup times", 14, MUTED)
    for j in range(3):
        f.t(gx + j * C + C / 2, gy - 8, f"k{j + 1}", 12, MUTED)
    for i in range(4):
        f.t(gx - 12, gy + i * C + C / 2 + 4, f"i{i + 1}", 12, MUTED)
    f.arrow([(470, 235), (530, 235)])
    # (3) contests
    cx = 555
    f.grid(cx, gy, 4, 3, C, lambda i, j: LORANGE if CON[i][j] else "#F1F0EC", outline_fn=lambda i, j: CON[i][j])
    f.t(cx + 1.5 * C, 118, "① Contests", 18, NAVY, weight=700)
    f.t(cx + 1.5 * C, 145, "C<tspan baseline-shift='sub' font-size='12'>k</tspan> = { i : η<tspan baseline-shift='sub' font-size='12'>ik</tspan> ≤ e*<tspan baseline-shift='sub' font-size='12'>k</tspan> + s<tspan baseline-shift='sub' font-size='12'>k</tspan> }", 16, INK, math=True)
    f.t(cx + 1.5 * C, 330, "s<tspan baseline-shift='sub' font-size='12'>k</tspan> = δ·(1 − w<tspan baseline-shift='sub' font-size='12'>k</tspan>/W)<tspan baseline-shift='super' font-size='12'>+</tspan>", 16, INK, math=True)
    f.t(cx + 1.5 * C, 352, "rider's slack", 13, MUTED)
    # memory + priority (below)
    mx, my = 520, 470
    f.rect(mx - 25, my - 45, 330, 160, fill="#FBF8F3", stroke=GRID, sw=1.2, r=12, dash="5 4")
    f.t(mx + 140, my - 22, "driver memory", 14, MUTED)
    f.grid(mx + 10, my, 4, 1, 26, lambda i, j: mix("#FFFFFF", GREEN, TAU[i] / 25))
    f.t(mx + 23, my + 125, "τ", 20, NAVY, math=True)
    f.grid(mx + 70, my, 4, 1, 26, lambda i, j: "#F1F0EC")
    f.t(mx + 83, my + 125, "c", 20, NAVY, math=True)
    f.t(mx + 52, my + 58, "+ρ", 16, INK, math=True)
    f.arrow([(mx + 105, my + 52), (mx + 160, my + 52)])
    f.t(mx + 210, my + 22, "② π = τ + ρc/f̄", 16, NAVY, math=True)
    f.bars(mx + 170, my + 95, [1, 0.08, 0.4, 0.24], w=16, hmax=55, color=GREEN, gap=6)
    f.t(mx + 215, my + 112, "priority rank q", 12, MUTED)
    f.arrow([(mx + 215, my - 45), (mx + 215, 372), (738, 372), (738, 285), (756, 285)], GREEN)
    f.arrow([(670, 235), (735, 235)])
    # (4) weights
    wx = 760
    W = [[2.0 * 1 if CON[i][j] else -1 for j in range(3)] for i in range(4)]
    f.grid(wx, gy, 4, 3, C, lambda i, j: mix("#FFFFFF", ORANGE, 0.25 + 0.75 * [[1, .27, 0], [.67, .09, 0], [0, .36, 0], [0, 0, .5]][i][j]) if CON[i][j] else "#E7E5E0")
    f.t(wx + 1.5 * C, 118, "③ Weights", 18, NAVY, weight=700)
    f.t(wx + 1.5 * C, 145, "W = M + A·q v<tspan baseline-shift='super' font-size='12'>⊤</tspan>⊙C − L(1−C) − βη", 15, INK, math=True)
    f.t(wx + 1.5 * C, 330, "v<tspan baseline-shift='sub' font-size='12'>k</tspan> = f<tspan baseline-shift='sub' font-size='12'>k</tspan> / f̄", 16, INK, math=True)
    f.t(wx + 1.5 * C, 352, "M ≫ L ≫ A", 14, MUTED, math=True)
    f.arrow([(870, 235), (950, 235)])
    f.t(910, 222, "Hungarian", 13, MUTED)
    f.t(910, 258, "max Σ W x", 14, INK, math=True)
    # (5) assignment
    ax = 975
    f.grid(ax, gy, 4, 3, C, lambda i, j: "#F7F6F2", dot_fn=lambda i, j: ASSIGN[i][j], outline_fn=lambda i, j: CON[i][j])
    f.t(ax + 1.5 * C, 118, "④ Assignment", 18, NAVY, weight=700)
    f.t(ax + 1.5 * C, 145, "x ∈ {0,1}<tspan baseline-shift='super' font-size='12'>N×K</tspan>", 16, INK, math=True)
    f.t(ax + 1.5 * C, 330, "one driver per rider", 13, MUTED)
    # (6) settlement
    f.arrow([(1085, 235), (1150, 235)])
    sx = 1175
    f.rect(sx, 150, 200, 170, fill=LGREEN, stroke=GREEN, sw=1.3, r=12)
    f.t(sx + 100, 180, "⑤ Settle credits", 17, NAVY, weight=700)
    f.t(sx + 100, 218, "losers of C<tspan baseline-shift='sub' font-size='12'>k</tspan>:  c<tspan baseline-shift='sub' font-size='12'>i</tspan> += f<tspan baseline-shift='sub' font-size='12'>k</tspan>/|S<tspan baseline-shift='sub' font-size='12'>k</tspan>|", 15, INK, math=True)
    f.t(sx + 100, 246, "winner j:  c<tspan baseline-shift='sub' font-size='12'>j</tspan> −= f<tspan baseline-shift='sub' font-size='12'>k</tspan>", 15, INK, math=True)
    f.t(sx + 100, 280, "Σ<tspan baseline-shift='sub' font-size='11'>i</tspan> c<tspan baseline-shift='sub' font-size='12'>i</tspan> = 0", 17, GREEN, math=True)
    f.arrow([(sx + 100, 320), (sx + 100, 520), (835, 520)], GREEN)
    # offers back to city
    f.arrow([(1375, 235), (1440, 235), (1440, 30), (262, 30), (262, 66)], NAVY, sw=2)
    f.t(800, 22, "offers  a<tspan baseline-shift='sub' font-size='12'>t</tspan> = x   (as many riders served as nearest-driver; in-contest pickup ≤ e*<tspan baseline-shift='sub' font-size='12'>k</tspan> + δ)", 15, NAVY, math=True)
    f.arrow([(45, 400), (45, 610), (533, 610), (533, 586)], MUTED, dash="5 4")
    f.t(300, 602, "trip end / log-on resets τ<tspan baseline-shift='sub' font-size='11'>i</tspan>", 13, MUTED)
    # legend
    lx, ly = 1060, 560
    f.rect(lx, ly, 520, 70, fill="white", stroke=GRID, sw=1, r=10)
    f.circ(lx + 25, ly + 22, 9, ORANGE)
    f.t(lx + 42, ly + 27, "waiting rider k", 14, INK, "start")
    f.rect(lx + 14, ly + 40, 22, 17, fill=NAVY, stroke="white", sw=1, r=4)
    f.t(lx + 42, ly + 54, "idle driver i", 14, INK, "start")
    f.rect(lx + 270, ly + 11, 20, 20, fill=LORANGE, stroke=ORANGE, sw=2, r=2)
    f.t(lx + 300, ly + 27, "pair inside a contest", 14, INK, "start")
    f.circ(lx + 280, ly + 49, 7, NAVY)
    f.t(lx + 300, ly + 54, "chosen pair (offer)", 14, INK, "start")
    f.save("fig_ccd")


# --------------------------------------------------------------------------- world model
def fig_wm():
    f = Fig(1700, 795)
    f.t(20, 32, "(a) Entity world model: one imagined 30-second step", 20, NAVY, "start", 700)
    # tokens
    D, R, Z = [BLUE] * 6, [ORANGE] * 3, ["#9AA3AE"] * 3
    f.t(140, 92, "s<tspan baseline-shift='sub' font-size='13'>t</tspan>", 24, NAVY, math=True)
    f.tokens(40, 115, D[:3] + R[:1], 26)
    f.tokens(40, 147, D[3:] + R[1:2], 26)
    f.tokens(40, 179, R[2:] + Z, 26)
    f.t(140, 240, "one token per driver,", 13, MUTED)
    f.t(140, 257, "request, zone", 13, MUTED)
    f.arrow([(175, 160), (225, 160)])
    # transformer stack
    f.stack(240, 95, 170, 140, 4, LBLUE)
    f.t(346, 140, "Transformer", 16, NAVY, weight=700)
    f.t(346, 162, "attention + road-", 13, INK)
    f.t(346, 178, "distance bias", 13, INK)
    f.t(346, 205, "× 4", 16, NAVY, math=True)
    f.t(346, 300, "a<tspan baseline-shift='sub' font-size='12'>t</tspan>  platform action", 15, PURP, math=True)
    f.t(340, 320, "own match + move heads:", 12, PURP)
    f.t(340, 336, "imitation, then GRPO", 12, PURP)
    f.arrow([(346, 285), (346, 245)], PURP)
    # bias inset
    f.grid(440, 255, 5, 5, 10, lambda i, j: mix("#FFFFFF", NAVY, max(0, 1 - abs(i - j) / 3)))
    f.t(465, 325, "bias(d<tspan baseline-shift='sub' font-size='10'>ij</tspan>)", 12, MUTED, math=True)
    f.line([(445, 255), (410, 220)], MUTED, 1, "3 3")
    f.arrow([(440, 160), (500, 160)])
    # heads
    hx = 520
    heads = [("driver events", [0.8, 0.15, 0.3, 0.1], BLUE, 105), ("rider events", [0.2, 0.6, 0.1], ORANGE, 188), ("new requests", [0.3, 0.5, 0.9, 0.4, 0.2], "#7C8794", 271)]
    for name, vals, c, yy in heads:
        f.rect(hx, yy - 40, 225, 66, fill="white", stroke=GRID, sw=1, r=8)
        f.bars(hx + 15, yy + 12, vals, w=13, hmax=40, color=c)
        f.t(hx + 105, yy + 2, name, 13, INK, "start")
        f.arrow([(500, 160), (510, yy - 10)], NAVY, 1.2)
    f.t(hx + 112, 50, "p<tspan baseline-shift='sub' font-size='12'>θ</tspan>(e | s<tspan baseline-shift='sub' font-size='12'>t</tspan>, a<tspan baseline-shift='sub' font-size='12'>t</tspan>)", 20, NAVY, math=True)
    f.arrow([(750, 160), (775, 160)])
    # sampler (die)
    f.rect(785, 125, 70, 70, fill="white", stroke=NAVY, sw=1.6, r=12)
    for px, py in ((805, 145), (835, 145), (820, 160), (805, 175), (835, 175)):
        f.circ(px, py, 5, NAVY, NAVY, 0)
    f.t(820, 225, "sample with u<tspan baseline-shift='sub' font-size='11'>e</tspan>", 14, INK, math=True)
    f.t(820, 243, "one per entity", 12, MUTED)
    f.arrow([(860, 160), (910, 160)])
    # coded rules (gear-like)
    gx, gy, R0 = 960, 160, 34
    pts = []
    for k in range(24):
        a = k * math.pi / 12
        rr = R0 if k % 2 == 0 else R0 - 8
        pts.append((gx + rr * math.cos(a), gy + rr * math.sin(a)))
    f.el.append(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="{LGRAY}" stroke="{MUTED}" stroke-width="1.4"/>')
    f.circ(gx, gy, 10, "white", MUTED, 1.4)
    f.t(gx, 222, "coded rules", 14, INK)
    f.t(gx, 240, "roads, fares, surge", 12, MUTED)
    f.arrow([(1000, 160), (1050, 160)])
    # next state
    f.t(1150, 92, "s<tspan baseline-shift='sub' font-size='13'>t+1</tspan>", 24, NAVY, math=True)
    f.tokens(1065, 115, D[:3] + R[:1], 26)
    f.tokens(1065, 147, D[3:] + R[1:2], 26)
    f.tokens(1065, 179, [ORANGE, "#9AA3AE", "#9AA3AE", "#9AA3AE"], 26)
    f.arrow([(1150, 215), (1150, 360), (110, 360), (110, 265)], MUTED, 1.5, "6 4")
    f.t(630, 352, "autoregressive: 120 steps = one imagined hour", 14, MUTED)
    # side note (a)
    f.rect(1260, 55, 410, 320, fill="#FBF8F3", stroke=GRID, sw=1, r=12)
    f.t(1280, 84, "Learned", 15, NAVY, "start", 700)
    f.t(1280, 106, "every human decision and all demand", 14, INK, "start")
    f.t(1280, 138, "Coded", 15, NAVY, "start", 700)
    f.t(1280, 160, "driving, routing, fares, request lifecycle", 14, INK, "start")
    f.t(1280, 192, "Common random numbers", 15, NAVY, "start", 700)
    f.t(1280, 214, "two imagined futures differ only by", 14, INK, "start")
    f.t(1280, 232, "the decision, not by luck", 14, INK, "start")
    f.t(1280, 264, "Platform decisions: GRPO on the world model", 15, PURP, "start", 700)
    f.t(1280, 286, "heads on the same transformer match riders", 14, INK, "start")
    f.t(1280, 304, "and move idle drivers; imitation of the", 14, INK, "start")
    f.t(1280, 322, "platform's rule, then GRPO in imagination", 14, INK, "start")
    f.t(1280, 346, "the pretrained model beat one from scratch", 13, MUTED, "start")
    # (b)
    f.line([(20, 400), (1680, 400)], GRID, 1)
    f.t(20, 440, "(b) Driver policy trained inside the world model with GRPO", 20, NAVY, "start", 700)
    f.t(130, 500, "driver d's view", 14, MUTED)
    f.tokens(40, 515, [BLUE], 26)
    f.t(53, 565, "self", 12, MUTED)
    f.tokens(80, 515, [ORANGE] * 6, 26)
    f.t(160, 565, "6 ride options", 12, MUTED)
    f.tokens(80, 580, [GREEN] * 3, 26)
    f.t(120, 630, "3 busy zones", 12, MUTED)
    f.arrow([(275, 555), (325, 555)])
    f.stack(340, 495, 150, 120, 3, LPURP, PURP)
    f.t(429, 545, "π<tspan baseline-shift='sub' font-size='13'>θ</tspan>", 26, PURP, math=True)
    f.t(429, 575, "0.6 M – 105 M", 13, INK)
    f.arrow([(510, 555), (560, 555)])
    f.bars(575, 590, [0.15, 0.55, 0.3, 0.1, 0.05, 0.08, 0.2, 0.1, 0.12, 0.05], w=12, hmax=70, color=PURP, gap=3)
    f.t(650, 615, "π<tspan baseline-shift='sub' font-size='11'>θ</tspan>(a | view)", 14, INK, math=True)
    f.t(650, 633, "take ride · wait · move", 12, MUTED)
    f.arrow([(735, 555), (790, 555)])
    # GRPO tree
    rx, ry = 815, 555
    f.circ(rx, ry, 14, NAVY)
    f.t(rx, ry + 40, "s", 18, NAVY, math=True)
    ys = [470, 515, 555, 595, 640]
    for k, yy in enumerate(ys):
        f.line([(rx + 14, ry), (900, yy)], MUTED, 1.3)
        f.circ(900, yy, 7, PURP, "white", 1)
        wav = [(908 + q * 6, yy + 5 * math.sin(q * 1.3 + k)) for q in range(40)]
        f.line(wav, BLUE, 1.6)
        f.t(1175, yy + 5, f"U(a<tspan baseline-shift='sub' font-size='11'>{k + 1 if k < 4 else 'n'}</tspan>)", 15, INK, "start", math=True)
    f.t(1035, 455, "roll the world model 45 min, same u<tspan baseline-shift='sub' font-size='11'>e</tspan>", 13, MUTED)
    f.t(860, 675, "every legal action from the same moment", 13, MUTED, "start")
    f.arrow([(1250, 555), (1300, 555)])
    f.rect(1315, 495, 355, 125, fill=LPURP, stroke=PURP, sw=1.3, r=12)
    f.t(1492, 532, "Â<tspan baseline-shift='sub' font-size='12'>i</tspan> = U(a<tspan baseline-shift='sub' font-size='12'>i</tspan>) − mean U", 18, NAVY, math=True)
    f.t(1492, 566, "clipped ratio · KL limit", 14, INK)
    f.t(1492, 594, "U = driver's own pay − cost, target, home", 13, MUTED)
    f.arrow([(1492, 620), (1492, 720), (430, 720), (430, 625)], PURP, 1.6)
    f.t(960, 712, "update θ", 15, PURP, math=True)
    f.t(850, 772, "then: run π<tspan baseline-shift='sub' font-size='11'>θ</tspan> for drivers in the simulator on unseen days, compared with the same drivers taking the first ride", 14, MUTED)
    f.save("fig_wm")


if __name__ == "__main__":
    fig_ccd()
    fig_wm()
