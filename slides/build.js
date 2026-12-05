// Builds the BTP deck: problem -> why -> prior work -> two solutions (CCD, learned world model) -> evals.
const pptxgen = require("pptxgenjs");
const path = require("path");
const fs = require("fs");
const { applyTheme } = require("./apply_theme.js");

const OUT = process.argv[2] || "deck.pptx";
const IMG = path.join(__dirname, "img");
const SIZES = JSON.parse(fs.readFileSync(path.join(__dirname, "sizes.json")));

const NAVY = "14213D", INK2 = "4A5568", MUTED = "6B7280", BG = "F7F5F0", CARD = "FFFDF8", LINE = "E5E3DE",
  RULE = "C5C4BF", ORANGE = "A9431A", PEACH = "F2A57E", BLUE = "2B5EA8", ICE = "E4E8F0", GREEN = "15803D",
  SAND = "DDD6C8", WHITE = "FFFFFF";
const FONT = "Calibri";

const THEME = {
  name: "Ride World", headFontFace: FONT, bodyFontFace: FONT,
  colors: { dk1: NAVY, lt1: WHITE, dk2: INK2, lt2: BG, accent1: ORANGE, accent2: BLUE, accent3: PEACH,
    accent4: MUTED, accent5: GREEN, accent6: RULE, hlink: BLUE, folHlink: MUTED },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.author = "Daksh";
pres.title = "Fair dispatch for competing drivers";
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

pres.defineSlideMaster({
  title: "CONTENT", background: { color: BG },
  objects: [
    { placeholder: { options: { name: "kicker", type: "body", x: 0.6, y: 0.32, w: 12.1, h: 0.32, fontSize: 11, bold: true,
      color: ORANGE, charSpacing: 1.5, margin: 0, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.62, w: 12.1, h: 0.95, fontSize: 26, bold: true,
      color: NAVY, margin: 0, valign: "top", align: "left", fontFace: FONT }, text: "" } },
  ],
  slideNumber: { x: 12.25, y: 7.02, w: 0.6, h: 0.3, fontSize: 10, color: MUTED, align: "right" },
});
pres.defineSlideMaster({
  title: "SECTION", background: { color: NAVY },
  objects: [
    { placeholder: { options: { name: "num", type: "body", x: 0.9, y: 2.2, w: 3, h: 0.9, fontSize: 48, bold: true, color: PEACH, margin: 0, align: "left" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 3.15, w: 11, h: 0.9, fontSize: 36, bold: true, color: WHITE, margin: 0, align: "left", fontFace: FONT }, text: "" } },
    { placeholder: { options: { name: "sub", type: "body", x: 0.9, y: 4.1, w: 9.5, h: 1.0, fontSize: 16, color: "BFC8D8", margin: 0, valign: "top", align: "left" }, text: "" } },
  ],
});

pres.defineSlideMaster({ title: "COVER", background: { color: NAVY }, objects: [] });

// ------------------------------------------------------------------ helpers
let SEC = "Opening";
function section(title) { SEC = title; pres.addSection({ title }); }

function content(kicker, title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: SEC });
  s.addText(kicker.toUpperCase(), { placeholder: "kicker" });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function divider(num, title, sub, notes) {
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: SEC });
  s.addText(num, { placeholder: "num" });
  s.addText(title, { placeholder: "title" });
  s.addText(sub, { placeholder: "sub" });
  if (notes) s.addNotes(notes);
  return s;
}
function foot(s, text) {
  s.addText(text, { x: 0.6, y: 7.02, w: 11, h: 0.3, fontSize: 10, color: MUTED, margin: 0, isTextBox: true });
}
function txt(s, text, o) {
  s.addText(text, Object.assign({ fontSize: 14, color: INK2, margin: 0, valign: "top", isTextBox: true, fontFace: FONT }, o));
}
function card(s, x, y, w, h, head, body, o = {}) {
  const dark = o.dark;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.06, fill: { color: dark ? NAVY : (o.fill || CARD) },
    line: { color: dark ? NAVY : (o.line || LINE), width: 0.75 } });
  const hs = o.headSize || 15, bs = o.bodySize || 13;
  if (head) txt(s, head, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: 0.4, fontSize: hs, bold: true, color: dark ? WHITE : (o.headColor || NAVY) });
  if (body) txt(s, body, { x: x + 0.2, y: y + (head ? 0.55 : 0.18), w: w - 0.4, h: h - (head ? 0.65 : 0.3), fontSize: bs,
    color: dark ? "D6DCE8" : INK2 });
}
function bullets(s, items, o) {
  const arr = items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 6 } }));
  s.addText(arr, Object.assign({ fontSize: 14, color: INK2, margin: 0, valign: "top", isTextBox: true }, o));
}
function stat(s, x, y, w, big, label, color = ORANGE) {
  txt(s, big, { x, y, w, h: 0.6, fontSize: 30, bold: true, color });
  txt(s, label, { x, y: y + 0.62, w, h: 0.6, fontSize: 12, color: INK2 });
}
function img(s, file, x, y, maxW, maxH, alt, align = "center") {
  const [iw, ih] = SIZES[file];
  let w = maxW, h = (maxW * ih) / iw;
  if (h > maxH) { h = maxH; w = (maxH * iw) / ih; }
  const dx = align === "left" ? 0 : (maxW - w) / 2;
  s.addImage({ path: path.join(IMG, file), x: x + dx, y: y + (maxH - h) / 2, w, h, altText: alt || file });
}
function table(s, rows, o) {
  const head = rows[0].map((c) => ({ text: c, options: { bold: true, color: NAVY, fill: { color: SAND } } }));
  const body = rows.slice(1).map((r) => r.map((c, j) => ({ text: String(c), options: { color: j === 0 ? NAVY : INK2, bold: false } })));
  s.addTable([head, ...body], Object.assign({ fontSize: 12, fontFace: FONT, border: { type: "solid", pt: 0.5, color: RULE },
    fill: { color: CARD }, margin: [3, 6, 3, 6], valign: "middle" }, o));
}
function placeholder(s, x, y, w, h, label, detail) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.06, fill: { color: "FBF3EE" },
    line: { color: ORANGE, width: 1.25, dashType: "dash" } });
  txt(s, "PLACEHOLDER", { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: 0.3, fontSize: 11, bold: true, color: ORANGE, charSpacing: 1.5 });
  txt(s, label, { x: x + 0.2, y: y + 0.45, w: w - 0.4, h: 0.45, fontSize: 15, bold: true, color: NAVY });
  if (detail) txt(s, detail, { x: x + 0.2, y: y + 0.92, w: w - 0.4, h: h - 1.05, fontSize: 12, color: INK2 });
}
function arrow(s, x1, y1, x2, y2, o = {}) {
  const x = Math.min(x1, x2), y = Math.min(y1, y2), w = Math.abs(x2 - x1), h = Math.abs(y2 - y1);
  s.addShape(pres.shapes.LINE, { x, y, w: Math.max(w, 0.001), h: Math.max(h, 0.001), flipH: x2 < x1, flipV: y2 < y1,
    line: { color: o.color || MUTED, width: o.width || 1.5, dashType: o.dash || "solid", endArrowType: o.noHead ? undefined : "triangle" } });
}
function node(s, x, y, d, label, fill, color = WHITE, size = 13) {
  s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: WHITE, width: 1.5 } });
  s.addText(label, { x, y, w: d, h: d, fontSize: size, bold: true, color, align: "center", valign: "middle", margin: 0, isTextBox: true });
}
function chip(s, x, y, w, h, t, fill, color = WHITE, size = 12, bold = true) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.05, fill: { color: fill }, line: { color: fill, width: 0.5 } });
  s.addText(t, { x, y, w, h, fontSize: size, bold, color, align: "center", valign: "middle", margin: 2, isTextBox: true });
}

function claim(s, x, y, w, text, color = NAVY) {
  txt(s, text, { x, y, w, h: 0.4, fontSize: 14, bold: true, color });
}
function bars(s, x, y, w, h, labels, series, o = {}) {
  const many = series.length > 1;
  s.addChart(pres.charts.BAR, series.map(([name, values]) => ({ name, labels, values })), Object.assign({
    x, y, w, h, barDir: o.dir || "col", showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: o.lab || 12,
    dataLabelColor: NAVY, dataLabelFontFace: "+mn-lt", dataLabelFontBold: true, dataLabelFormatCode: o.fmt || "0.00",
    catAxisLabelColor: INK2, catAxisLabelFontSize: o.cat || 12, catAxisLabelFontFace: "+mn-lt", catAxisLineShow: true,
    catAxisLineColor: RULE, valAxisHidden: true, valAxisLineShow: false, valGridLine: { style: "none" }, catGridLine: { style: "none" },
    showLegend: many, legendPos: "t", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: INK2,
    chartColors: o.colors || (many ? [BLUE, ORANGE] : [BLUE]), barGapWidthPct: o.gap || 60, barGrouping: "clustered",
  }, series.every(([, v]) => v.every((x) => x >= 0)) ? { valAxisMinVal: 0 } : {}, o.extra || {}));
}
function lines(s, x, y, w, h, labels, series, o = {}) {
  s.addChart(pres.charts.LINE, series.map(([name, values]) => ({ name, labels, values })), Object.assign({
    x, y, w, h, lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 7, showLegend: true, legendPos: "t",
    legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: INK2, catAxisLabelColor: INK2, catAxisLabelFontSize: 11,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelColor: MUTED, valAxisLabelFontSize: 10, valAxisLabelFontFace: "+mn-lt",
    valAxisLabelFormatCode: o.fmt || "0.0", valGridLine: { color: "E5E3DE", size: 0.5 }, catGridLine: { style: "none" },
    chartColors: o.colors || [MUTED, BLUE], valAxisMinVal: o.min ?? 0, showTitle: !!o.title, title: o.title,
    titleFontSize: 12, titleColor: NAVY, titleFontFace: "+mn-lt",
  }, o.extra || {}));
}
function box(s, x, y, w, h, head, body, o = {}) {   // flow box: dark or light, head + body
  const dark = !!o.dark;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.06, fill: { color: dark ? NAVY : (o.fill || CARD) },
    line: { color: dark ? NAVY : (o.line || LINE), width: o.lw || 0.75 } });
  txt(s, head, { x: x + 0.15, y: y + 0.12, w: w - 0.3, h: 0.4, fontSize: o.hs || 14, bold: true, color: dark ? WHITE : (o.hc || NAVY) });
  if (body) txt(s, body, { x: x + 0.15, y: y + 0.52, w: w - 0.3, h: h - 0.6, fontSize: o.bs || 12, color: dark ? "D6DCE8" : INK2 });
}

// ================================================================== OPENING
section("Opening");
{
  const s = pres.addSlide({ masterName: "COVER", sectionTitle: SEC });
  s.addImage({ path: path.join(IMG, "map.jpg"), x: 6.4, y: 0, w: 6.93, h: 7.5, sizing: { type: "cover", w: 6.93, h: 7.5 },
    transparency: 55, altText: "Road networks of the simulated cities" });
  txt(s, "B.TECH PROJECT · SEMESTER 1 EVALUATION", { x: 0.7, y: 0.7, w: 6, h: 0.35, fontSize: 12, bold: true, color: PEACH, charSpacing: 1.5 });
  txt(s, "Fair dispatch for competing ride-hailing drivers", { x: 0.7, y: 1.9, w: 5.9, h: 1.9, fontSize: 38, bold: true, color: WHITE, fontFace: FONT });
  txt(s, "A deterministic matching rule, and a learned world model of the city used to train the platform's and drivers' decisions",
    { x: 0.7, y: 3.95, w: 5.6, h: 1.2, fontSize: 17, color: "D6DCE8" });
  txt(s, "Daksh · github.com/daksh1053/ride_world", { x: 0.7, y: 6.5, w: 6, h: 0.4, fontSize: 13, color: "BFC8D8" });
  s.addNotes("The talk: the problem of drivers competing for the same riders, why it matters, what exists, and two solutions: a new deterministic rule (CCD) and a learned world model in which decisions are trained. Both are tested in a simulated city on real road networks.");
}

// ---------------- THE PROBLEM
{
  const s = content("The problem", "Every 30 seconds, several drivers compete for the same rider, and the platform picks one",
    "The platform batches requests every 30 seconds and assigns one driver to each. Often two or three drivers are almost equally close. The usual rule picks the closest by a few hundred metres, regardless of how long each driver has been waiting. Riders want short pickups; drivers want a fair chance at rides and a fair income. The question of this project: how should the platform handle competing drivers so that drivers are treated fairly while riders lose little?");
  bullets(s, [
    "Every 30 s the platform matches idle drivers to waiting riders. Only one driver per rider; the others keep waiting.",
    "The standard rule (nearest driver, minimum total pickup time) is best for riders.",
    "For drivers it is a lottery decided by a few hundred metres: a driver who just dropped someone nearby takes the ride from one who has waited 25 minutes a street away.",
    "Question: how can the platform resolve competition between drivers so they feel fairly treated, while riders lose only a small, bounded amount?",
  ], { x: 0.6, y: 1.75, w: 5.6, h: 4.8, fontSize: 15 });
  // diagram
  const ox = 6.7, oy = 1.75;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: ox, y: oy, w: 6.0, h: 4.9, rectRadius: 0.08, fill: { color: CARD }, line: { color: LINE, width: 0.75 } });
  // faint streets
  [[ox + 0.3, oy + 1.4, 5.4, 0], [ox + 0.3, oy + 3.3, 5.4, 0], [ox + 2.0, oy + 0.3, 0, 4.3], [ox + 4.2, oy + 0.3, 0, 4.3]].forEach(([x, y, w, h]) =>
    s.addShape(pres.shapes.LINE, { x, y, w: w || 0.001, h: h || 0.001, line: { color: SAND, width: 6 } }));
  node(s, ox + 2.75, oy + 2.0, 0.75, "Rider", ORANGE, WHITE, 12);
  node(s, ox + 1.35, oy + 1.05, 0.62, "A", NAVY);
  node(s, ox + 4.0, oy + 0.75, 0.62, "B", NAVY);
  node(s, ox + 4.6, oy + 3.6, 0.62, "C", NAVY);
  arrow(s, ox + 1.95, oy + 1.4, ox + 2.78, oy + 2.15, { color: ORANGE, width: 2.5 });
  arrow(s, ox + 4.05, oy + 1.33, ox + 3.45, oy + 2.05, { color: MUTED, dash: "dash" });
  arrow(s, ox + 4.65, oy + 3.65, ox + 3.4, oy + 2.65, { color: MUTED, dash: "dash" });
  txt(s, "A · 2.0 min away · free for 1 min", { x: ox + 0.25, y: oy + 0.35, w: 2.9, h: 0.3, fontSize: 12, bold: true, color: NAVY });
  txt(s, "B · 2.4 min · free for 25 min", { x: ox + 3.25, y: oy + 0.3, w: 2.6, h: 0.3, fontSize: 12, bold: true, color: NAVY });
  txt(s, "C · 6 min · free for 40 min", { x: ox + 3.4, y: oy + 4.3, w: 2.5, h: 0.3, fontSize: 12, bold: true, color: NAVY });
  chip(s, ox + 0.3, oy + 3.75, 3.0, 0.75, "Nearest-driver rule: A gets the ride.\nB waited 24 min longer and was 24 s farther.", ICE, NAVY, 11, false);
  foot(s, "Times are illustrative; the same pattern is measured in the simulator on the next slide");
}

// ---------------- WHY IT MATTERS
{
  const s = content("Why it matters", "Unfair competition costs drivers income, drives them away, and then costs riders",
    "Numbers are from the simulator's nearest-driver baseline on a San Francisco day and a Pune day. Envy events are counted the same way for every policy (defined in the CCD section). The simulator closes the loop: drivers who earn too little for three days may quit, riders who wait too long lose loyalty, so fairness to drivers and service to riders are linked over a season.");
  stat(s, 0.6, 1.85, 2.8, "≈ 1 / h", "times per online hour a driver watches a newer driver, no farther away, take the ride (SF baseline)");
  stat(s, 3.65, 1.85, 2.8, "2.1×", "the lowest-earning 10% of drivers earn less than half the mean per hour (SF: 6.2 vs 13.2)");
  stat(s, 6.7, 1.85, 2.8, ".29 / .40", "Gini of daily driver earnings, SF / Pune");
  stat(s, 9.75, 1.85, 2.9, "20–26%", "of offers rejected; every rejection delays a rider (SF / Pune)");
  // loop diagram
  const y = 3.95;
  const boxes = [["Lottery-like dispatch", "rides go by a few hundred metres, not by who waited"], ["Unequal income", "some drivers wait long and earn little"],
    ["Drivers quit", "below 60% of their reservation wage for 3 days"], ["Fewer drivers", "longer pickups, cancellations, lost riders"]];
  boxes.forEach(([h, b], i) => {
    const x = 0.6 + i * 3.15;
    card(s, x, y, 2.75, 1.55, h, b, { headSize: 15, bodySize: 12.5 });
    if (i < 3) arrow(s, x + 2.78, y + 0.78, x + 3.12, y + 0.78, { color: ORANGE, width: 2 });
  });
  txt(s, "Real platforms depend on keeping drivers; in our simulated seasons this loop is built in (driver churn, rider loyalty), so it can be measured.",
    { x: 0.6, y: 5.85, w: 12.1, h: 0.6, fontSize: 14, color: NAVY, italic: true });
  foot(s, "Simulator baseline (world/hd/sim.py HDDispatch) · outputs/ccd/test · season rules in world/hd/run.py");
}

// ---------------- WHAT HAS BEEN DONE
{
  const s = content("What has been done", "Existing approaches either favour riders, favour drivers, or need a model of the city",
    "Industry practice is batched nearest-driver matching. Fairness work mostly reweights a global objective by income, which trades rider service for fairness without a per-ride bound. We reimplemented two fairness papers (no code was released) and ran them in our cities: both lost riders on real roads. Rec2Assign (ICDE 2026) is the closest idea about competition, but it targets recommend-then-choose crowdsourcing on grids. World models learn an environment so decisions can be trained in imagination, but have not been built for a city of many interacting people.");
  table(s, [
    ["Approach", "Idea", "Limit for competing drivers"],
    ["Nearest driver (industry)", "Batch every 30 s, minimise total pickup time", "Ignores who waited; income becomes a lottery"],
    ["Airport queue (FIFO)", "Longest-waiting driver first", "Far pickups; SF test: riders served 90% → 82%"],
    ["Long-term fairness RL (Kang et al.)", "Multi-objective Q-learning on income", "Our reproduction: 92% vs 95% riders served (SF), 74% vs 84% (Pune)"],
    ["Fair dispatch (Shi et al., VFDCFMVD)", "Value-function dispatch with fairness term", "Our reproduction: 58% of riders served"],
    ["Rec2Assign (Chen et al., ICDE 2026)", "Recommend tasks to many workers; favour low assignment success", "Recommend-then-choose crowdsourcing, grid flows; no rider wait bound"],
    ["World models (Ha & Schmidhuber, Dreamer, MuZero)", "Learn the environment, train decisions in imagination", "Single-agent games; not a city of interacting drivers and riders"],
  ], { x: 0.6, y: 1.75, w: 12.1, colW: [3.3, 4.2, 4.6], fontSize: 12.5, rowH: 0.52 });
  txt(s, "Gap: a dispatch rule that settles competition between drivers explicitly, with a hard bound on what each rider gives up, and a realistic simulated city to test such rules (and learned ones) in.",
    { x: 0.6, y: 5.75, w: 12.1, h: 0.7, fontSize: 15, bold: true, color: NAVY });
  foot(s, "reproduce/paper1_ltf, reproduce/paper2_vfdcfmvd · scripts/04_papers.py · Balancing_Competition_for_Fairness-Aware_Task_Recommendation (ICDE 2026)");
}

// ---------------- OVERVIEW
{
  const s = content("Overview", "Two solutions, one testbed: a deterministic rule and a learned world model",
    "Solution A is new and fully deterministic: Contest-Credit Dispatch. It needs no data or training and comes with guarantees by construction. Solution B is the learned route: a world model of every driver, rider and road, learned from logs, in which the platform's and the drivers' decisions are trained by reinforcement learning. Both are judged in the same simulated cities, which play the role of reality.");
  // A
  card(s, 0.6, 1.8, 3.9, 4.6, null, null, { fill: CARD });
  chip(s, 0.85, 2.0, 0.7, 0.45, "A", ORANGE, WHITE, 16);
  txt(s, "Contest-Credit Dispatch", { x: 1.7, y: 2.02, w: 2.7, h: 0.45, fontSize: 17, bold: true, color: NAVY });
  bullets(s, ["Deterministic rule, no training", "Contests: drivers who are almost equally good for a rider",
    "Priority by waiting time and owed value", "Hard bound on each rider's extra pickup", "The new contribution"],
    { x: 0.85, y: 2.7, w: 3.45, h: 3.5, fontSize: 14 });
  // middle
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.95, y: 2.35, w: 3.45, h: 3.5, rectRadius: 0.08, fill: { color: NAVY }, line: { color: NAVY } });
  txt(s, "Ride World simulator", { x: 5.15, y: 2.55, w: 3.05, h: 0.4, fontSize: 17, bold: true, color: WHITE });
  txt(s, "SF and Pune, plus New York and Chicago from real trip data · people with hidden habits · offers, rejections, cancellations · 7–14 day seasons where drivers quit",
    { x: 5.15, y: 3.05, w: 3.05, h: 1.6, fontSize: 13, color: "D6DCE8" });
  txt(s, "Every method is tested here", { x: 5.15, y: 4.95, w: 3.05, h: 0.6, fontSize: 13, bold: true, color: PEACH });
  arrow(s, 4.5, 4.1, 4.93, 4.1, { color: ORANGE, width: 2.5 });
  arrow(s, 8.85, 4.1, 8.42, 4.1, { color: BLUE, width: 2.5 });
  // B
  card(s, 8.85, 1.8, 3.9, 4.6, null, null, { fill: CARD });
  chip(s, 9.1, 2.0, 0.7, 0.45, "B", BLUE, WHITE, 16);
  txt(s, "Learned world model", { x: 9.95, y: 2.02, w: 2.7, h: 0.45, fontSize: 17, bold: true, color: NAVY });
  bullets(s, ["Learn pΘ(future | now, actions) from logs", "Every driver, rider and road as a token",
    "Train platform and driver agents inside it", "Run them in the simulator", "Three versions of the model"],
    { x: 9.1, y: 2.7, w: 3.45, h: 3.5, fontSize: 14 });
  txt(s, "Same yardstick for both: riders served, rider wait, driver envy, income of the lowest earners, fairness, quits",
    { x: 0.6, y: 6.55, w: 12.1, h: 0.4, fontSize: 13, color: NAVY, italic: true, align: "center" });
}

// ================================================================== TESTBED
section("The testbed");
divider("01", "The testbed: Ride World", "A ride company simulated on real road networks, with hidden human behaviour, every event logged, and seasons in which people react",
  "The simulator is not the contribution; it is where both solutions are tested, and for solution B it is the source of training data.");
{
  const s = content("Testbed · maps", "Real road networks from OpenStreetMap; SF and Pune as the core pair",
    "SF and Pune differ in almost everything: grid versus organic streets, US versus Indian demand, three vehicle types in Pune. Every road gets an hourly travel time calibrated to published congestion levels (peak travel-time index 1.95 SF, 2.14 Pune).");
  img(s, "map.jpg", 0.6, 1.7, 7.6, 5.1, "Road maps of the simulated cities");
  card(s, 8.6, 1.75, 4.1, 1.35, "San Francisco", "3,111 km of road · 9,975 junctions · 156 zones · one cab product");
  card(s, 8.6, 3.3, 4.1, 1.35, "Pune", "5,903 km of road · 32,995 junctions · 83 zones · bike, auto, cab");
  card(s, 8.6, 4.85, 4.1, 1.7, "Traffic", "Gravity demand + traffic assignment with delay curves per road class; each day draws its own demand, rain and incidents");
  foot(s, "scripts/01_import_maps.py, 02_traffic.py · 15 cities built; SF and Pune used here");
}
{
  const s = content("Testbed · the ride company", "An event-driven platform with people who have hidden habits",
    "Hidden traits: how often a driver accepts, whether they follow move orders, how patient each rider is, reservation wage. They are never shown to any model or policy. Driver acceptance depends on pickup time, fare, surge and, near the end of a shift, whether the trip leads away from home.");
  img(s, "image-8-1.png", 0.6, 1.7, 5.6, 5.0, "Snapshot of every cab in San Francisco");
  card(s, 6.6, 1.75, 6.1, 1.25, "Platform, every 30 s", "Offers (driver → rider) and move orders (driver → zone). Baseline: nearest-driver matching + rebalancing every 5 min.");
  card(s, 6.6, 3.15, 6.1, 1.25, "People react", "Drivers accept or reject offers, take breaks, chase surge, go home; riders decline prices or cancel after long waits.");
  card(s, 6.6, 4.55, 6.1, 1.95, "Seasons (whole weeks, people persist)", "A driver earning below 60% of their hidden reservation wage for 3 days may quit; new drivers join. A rider who waited over 10 min or was declined loses loyalty and rides less. This is where unfair dispatch has a cost.");
  foot(s, "world/sim.py, world/hd/sim.py, world/hd/run.py · outputs/sf/03_snapshot.png");
}

// ================================================================== SOLUTION A
section("Solution A: CCD");
divider("02", "Solution A: Contest-Credit Dispatch", "A deterministic rule that decides between competing drivers without making riders wait more than a fixed bound",
  "CCD is the part that is new and claimable. It is a matching rule only; repositioning is left as in the baseline so the comparison isolates who gets which ride.");

{
  const s = content("CCD · at a glance", "What goes in, what CCD does every 30 seconds, and what comes out",
    "CCD replaces only the matching step of the platform. Its inputs are things the platform already keeps: the waiting riders, each idle driver's pickup time to each rider, a free clock per driver and a credit balance per driver. Every 30 seconds it runs four steps and outputs one offer per rider, plus updated credits. The airport queue and repositioning are left unchanged so the experiment isolates who gets which ride.");
  card(s, 0.6, 1.8, 3.55, 4.85, "Inputs", null);
  [["Waiting riders", "pickup point, minutes waited, fare", BLUE], ["Idle drivers", "pickup time (ETA) to each rider", BLUE],
    ["Free clock", "minutes since each driver's last trip", ORANGE], ["Credit", "what earlier contests owe each driver", ORANGE]].forEach(([h, b, c], i) => {
    const y = 2.45 + i * 1.02;
    s.addShape(pres.shapes.OVAL, { x: 0.82, y: y + 0.05, w: 0.24, h: 0.24, fill: { color: c }, line: { color: c } });
    txt(s, h, { x: 1.2, y, w: 2.8, h: 0.34, fontSize: 15, bold: true, color: NAVY });
    txt(s, b, { x: 1.2, y: y + 0.34, w: 2.8, h: 0.55, fontSize: 12.5, color: INK2 });
  });
  txt(s, "blue: what every platform has · orange: kept by CCD", { x: 0.8, y: 6.2, w: 3.2, h: 0.3, fontSize: 10.5, color: MUTED });
  arrow(s, 4.2, 4.22, 4.72, 4.22, { color: ORANGE, width: 2.5 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.78, y: 1.8, w: 3.95, h: 4.85, rectRadius: 0.06, fill: { color: NAVY }, line: { color: NAVY } });
  txt(s, "CCD, every 30 s", { x: 5.0, y: 1.95, w: 3.5, h: 0.4, fontSize: 17, bold: true, color: WHITE });
  [["1  Contests", "for each rider: the drivers almost as close as the closest"], ["2  Priority", "free minutes + credit, ranked"],
    ["3  Match", "serve every rider possible; inside contests give better rides to higher priority"], ["4  Settle", "contest losers earn a share of the fare; the winner pays it"]].forEach(([h, b], i) => {
    const y = 2.5 + i * 1.02;
    txt(s, h, { x: 5.0, y, w: 3.5, h: 0.34, fontSize: 15, bold: true, color: PEACH });
    txt(s, b, { x: 5.0, y: y + 0.34, w: 3.55, h: 0.6, fontSize: 12.5, color: "D6DCE8" });
  });
  arrow(s, 8.78, 4.22, 9.3, 4.22, { color: ORANGE, width: 2.5 });
  card(s, 9.35, 1.8, 3.35, 4.85, "Outputs", null);
  [["Offers", "one driver per rider; as many riders served as the nearest-driver rule"], ["New credits", "drivers who lost near-ties are owed more next time"],
    ["Unchanged", "airport queue and repositioning stay as today"]].forEach(([h, b], i) => {
    const y = 2.45 + i * 1.3;
    txt(s, h, { x: 9.55, y, w: 3.0, h: 0.34, fontSize: 15, bold: true, color: NAVY });
    txt(s, b, { x: 9.55, y: y + 0.34, w: 3.0, h: 0.85, fontSize: 12.5, color: INK2 });
  });
  foot(s, "No training and no data: the same inputs always give the same offers · world/hd/ccd.py");
}
{
  const s = content("CCD · architecture", "Figure 1. Contest-Credit Dispatch inside the platform's 30-second loop",
    "Figure 1 reads left to right. Every 30 s the city produces an observation: waiting riders with how long they have waited and their fare, idle drivers, and the pickup-time matrix. CCD runs five modules: contests, priority, weights, assignment, settlement. It keeps a small memory per driver, a free clock and a credit, which priority reads and settlement updates; trip ends and log-ons reset the free clock. The output is one offer per waiting rider. The airport queue and repositioning are unchanged. The evaluation wrapper measures every policy the same way.");
  img(s, "fig_ccd.png", 0.6, 1.6, 12.1, 5.3, "Architecture of Contest-Credit Dispatch");
  foot(s, "Figure 1 · slides/figures/make_figures.py · world/hd/ccd.py");
}
// contests diagram
{
  const s = content("CCD · idea 1: contests", "For each rider, the drivers who are almost equally good form a contest",
    "e* is the best pickup any feasible driver can give the rider. Drivers within e* plus a slack are interchangeable for the rider, so the choice among them can be made for the drivers. The slack shrinks linearly with how long the rider has already waited and is zero after 5 minutes, so riders close to giving up always get the nearest driver. Outside the contest, the rider's interest decides.");
  const x0 = 0.9, x1 = 8.4, y0 = 2.15, unit = (x1 - x0) / 8; // 0..8 min
  const rows = [["Rider just requested", 60], ["Rider has waited 4 min", 12], ["Rider has waited ≥ 5 min", 0]];
  const drivers = [2.0, 2.4, 2.75, 3.9, 5.6];
  rows.forEach(([lab, slack], r) => {
    const y = y0 + r * 1.45;
    txt(s, lab, { x: x0, y: y - 0.05, w: 4, h: 0.3, fontSize: 13, bold: true, color: NAVY });
    const bx = x0 + 2.0 * unit, bw = Math.max((slack / 60) * unit, 0.04);
    s.addShape(pres.shapes.RECTANGLE, { x: bx, y: y + 0.35, w: bw, h: 0.62, fill: { color: PEACH, transparency: 35 }, line: { color: ORANGE, width: 1 } });
    s.addShape(pres.shapes.LINE, { x: x0, y: y + 0.66, w: x1 - x0, h: 0.001, line: { color: RULE, width: 1.5 } });
    drivers.forEach((d, i) => {
      const inC = d <= 2.0 + slack / 60 + 1e-6;
      node(s, x0 + d * unit - 0.17, y + 0.49, 0.34, "", inC ? ORANGE : NAVY);
    });
    txt(s, slack > 0 ? `contest: best + ${slack} s` : "contest: nearest only", { x: bx + bw + 0.1, y: y + 0.05, w: 2.6, h: 0.3, fontSize: 12, color: ORANGE, bold: true });
  });
  for (let m = 0; m <= 8; m += 2) txt(s, `${m}`, { x: x0 + m * unit - 0.2, y: y0 + 3 * 1.45 + 0.02, w: 0.4, h: 0.3, fontSize: 11, color: MUTED, align: "center" });
  txt(s, "pickup time (min)", { x: x0, y: y0 + 3 * 1.45 + 0.3, w: 7.5, h: 0.3, fontSize: 12, color: MUTED, align: "center" });
  card(s, 9.0, 1.85, 3.7, 4.75, "Definition", "e*(k) = best pickup any feasible driver offers rider k\n\nslack(k) = δ · max(0, 1 − waited_k / 5 min)\n\nC(k) = { i : eta(i,k) ≤ e*(k) + slack(k) }\n\nδ = 60 s by default (30 s = low-cost setting). Contests come from each rider's own pickup times: no zones.", { bodySize: 13 });
  foot(s, "world/hd/ccd.py · orange dots = drivers in the contest");
}

// priority + credits
{
  const s = content("CCD · idea 2: priority", "Priority = how long a driver has waited + what earlier contests owe them",
    "The free clock counts minutes since the last trip ended or the driver logged on. Unlike the simulator's idle clock, it is not reset when a driver rejects an offer or is repositioned, so a driver keeps their place. Credits work like deficit round robin in network packet scheduling: every time a contested ride goes to someone, the members who got nothing earn an equal share of its fare and the winner pays the whole fare. Credits always sum to zero, so priorities cannot inflate.");
  // free clock timeline
  card(s, 0.6, 1.8, 6.0, 2.25, "Free clock (minutes since last trip)", null);
  const tx = 0.95, tw = 5.3, ty = 3.05;
  s.addShape(pres.shapes.LINE, { x: tx, y: ty, w: tw, h: 0.001, line: { color: RULE, width: 2 } });
  [["10:00", "drop-off", 0], ["10:12", "rejects an offer", 0.36], ["10:18", "repositioned", 0.66], ["10:25", "priority = 25 min", 1]].forEach(([t, l, f]) => {
    const x = tx + f * tw;
    node(s, x - 0.1, ty - 0.1, 0.2, "", f === 1 ? ORANGE : NAVY);
    txt(s, t, { x: x - 0.6, y: ty - 0.55, w: 1.2, h: 0.3, fontSize: 12, bold: true, color: NAVY, align: "center" });
    txt(s, l, { x: x - 0.7, y: ty + 0.18, w: 1.4, h: 0.5, fontSize: 11, color: INK2, align: "center" });
  });
  // credits ledger
  card(s, 6.9, 1.8, 5.8, 4.8, "Contest credits (zero-sum)", null);
  txt(s, "A contested ride with fare 12 goes to A; contest members A, B, C, D", { x: 7.1, y: 2.35, w: 5.4, h: 0.5, fontSize: 13, color: INK2 });
  const cols = [["A (winner)", "+3 − 12", -9], ["B", "+3", 3], ["C", "+3", 3], ["D", "+3", 3]];
  cols.forEach(([n, op, v], i) => {
    const res = v > 0 ? `+${v}` : `−${-v}`;
    const x = 7.15 + i * 1.35;
    chip(s, x, 3.0, 1.2, 0.5, n, i === 0 ? ORANGE : NAVY, WHITE, 12);
    txt(s, op, { x, y: 3.6, w: 1.2, h: 0.3, fontSize: 13, color: INK2, align: "center" });
    const h = Math.abs(v) * 0.11, base = 4.75;
    s.addShape(pres.shapes.RECTANGLE, { x: x + 0.3, y: v < 0 ? base : base - h, w: 0.6, h,
      fill: { color: v > 0 ? GREEN : ORANGE }, line: { color: WHITE, width: 0.5 } });
    txt(s, res, { x, y: v > 0 ? base - h - 0.32 : base + h + 0.02, w: 1.2, h: 0.3, fontSize: 13, bold: true, color: NAVY, align: "center" });
  });
  s.addShape(pres.shapes.LINE, { x: 7.1, y: 4.75, w: 5.4, h: 0.001, line: { color: NAVY, width: 1 } });
  txt(s, "sum of credits = 0", { x: 7.1, y: 6.15, w: 5.4, h: 0.3, fontSize: 12, color: MUTED, align: "right" });
  card(s, 0.6, 4.3, 6.0, 2.3, "Priority", "π(i) = free minutes(i) + ρ · credit(i) / mean fare\n\nDrivers who keep losing near-ties build credit; drivers who keep winning go negative, so the next near-tie goes the other way.", { bodySize: 13 });
  foot(s, "world/hd/ccd.py FreeClock, credit settlement · deficit round robin: Shreedhar & Varghese, 1996");
}

// value allocation
{
  const s = content("CCD · idea 3: value allocation", "When pickups tie, give the better ride to the driver who is owed more",
    "With several riders and drivers in a batch, many assignments have almost the same total pickup time. CCD uses priority rank times the ride's relative fare as the score inside contests, which makes the matching assortative: higher priority gets the higher-value ride. Drivers are compensated through what a ride is worth, which costs riders nothing measurable.");
  const ox = 0.9, oy = 2.0;
  node(s, ox, oy, 0.8, "A", NAVY); txt(s, "waited 25 min", { x: ox - 0.3, y: oy + 0.85, w: 1.4, h: 0.3, fontSize: 12, color: NAVY, align: "center", bold: true });
  node(s, ox, oy + 2.4, 0.8, "B", NAVY); txt(s, "waited 2 min", { x: ox - 0.3, y: oy + 3.25, w: 1.4, h: 0.3, fontSize: 12, color: NAVY, align: "center", bold: true });
  node(s, ox + 4.6, oy, 0.8, "R1", ORANGE); txt(s, "airport · fare 30", { x: ox + 4.2, y: oy + 0.85, w: 1.6, h: 0.3, fontSize: 12, color: ORANGE, align: "center", bold: true });
  node(s, ox + 4.6, oy + 2.4, 0.8, "R2", ORANGE); txt(s, "short hop · fare 8", { x: ox + 4.2, y: oy + 3.25, w: 1.6, h: 0.3, fontSize: 12, color: ORANGE, align: "center", bold: true });
  arrow(s, ox + 0.82, oy + 0.4, ox + 4.58, oy + 0.4, { color: GREEN, width: 3, noHead: true });
  arrow(s, ox + 0.82, oy + 2.8, ox + 4.58, oy + 2.8, { color: GREEN, width: 3, noHead: true });
  arrow(s, ox + 0.82, oy + 0.55, ox + 4.58, oy + 2.65, { color: RULE, width: 1.5, dash: "dash", noHead: true });
  arrow(s, ox + 0.82, oy + 2.65, ox + 4.58, oy + 0.55, { color: RULE, width: 1.5, dash: "dash", noHead: true });
  txt(s, "3.1 min", { x: ox + 2.2, y: oy + 0.05, w: 1, h: 0.3, fontSize: 12, color: GREEN, bold: true, align: "center" });
  txt(s, "3.0 min", { x: ox + 2.2, y: oy + 2.85, w: 1, h: 0.3, fontSize: 12, color: GREEN, bold: true, align: "center" });
  chip(s, ox, oy + 3.85, 5.4, 0.85, "Both assignments total 6.1 min of pickup.\nCCD (green) gives the airport ride to A, who has waited longest.", ICE, NAVY, 12, false);
  card(s, 7.1, 1.85, 5.6, 4.75, "Score inside a contest", "W(i,k) = M + A · q(i) · v(k) − β · eta(i,k)\n\nq(i) = priority rank of driver i among idle drivers, in (0, 1]\nv(k) = fare of ride k / mean fare\n\nThe product q·v makes the optimal assignment pair high priority with high value (assortative), while β·eta breaks remaining ties by pickup time.\n\nA = 10, β = 0.2 per minute.", { bodySize: 13 });
  foot(s, "world/hd/ccd.py (assort=True)");
}

// pipeline + guarantees
{
  const s = content("CCD · the algorithm", "One deterministic matching per epoch, with guarantees by construction",
    "M is far larger than L, which is larger than any priority term. So the maximum-weight assignment first serves as many riders as possible (exactly as many as the nearest-driver rule), then avoids out-of-contest pairs, then allocates priority times value, then breaks ties by pickup. The airport queue and the platform's repositioning are unchanged. Complexity is one Hungarian assignment per vehicle type per epoch, the same order as the baseline.");
  const steps = [["1", "Free clocks", "time since last trip, kept through rejections"], ["2", "Contests", "drivers within best pickup + slack"],
    ["3", "Priority", "free minutes + owed credit, ranked"], ["4", "Match", "Hungarian on lexicographic weights"], ["5", "Settle", "zero-sum fare shares to contest losers"]];
  steps.forEach(([n, h, b], i) => {
    const x = 0.6 + i * 2.48;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.8, w: 2.2, h: 1.75, rectRadius: 0.06, fill: { color: i === 3 ? NAVY : CARD }, line: { color: i === 3 ? NAVY : LINE, width: 0.75 } });
    node(s, x + 0.15, 1.95, 0.45, n, ORANGE, WHITE, 13);
    txt(s, h, { x: x + 0.7, y: 1.98, w: 1.45, h: 0.4, fontSize: 15, bold: true, color: i === 3 ? WHITE : NAVY });
    txt(s, b, { x: x + 0.15, y: 2.55, w: 1.95, h: 0.9, fontSize: 12, color: i === 3 ? "D6DCE8" : INK2 });
    if (i < 4) arrow(s, x + 2.21, 2.67, x + 2.46, 2.67, { color: ORANGE, width: 2 });
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 3.8, w: 12.1, h: 0.95, rectRadius: 0.06, fill: { color: ICE }, line: { color: ICE } });
  txt(s, "W(i,k) = M + A·q(i)·v(k) − β·eta(i,k)   if i ∈ C(k)            W(i,k) = M − L − β·eta(i,k)   otherwise            (M ≫ L ≫ A)",
    { x: 0.8, y: 3.95, w: 11.7, h: 0.65, fontSize: 15, bold: true, color: NAVY, valign: "middle", align: "center" });
  const g = [["Same riders served", "Each epoch serves the maximum number of riders, as many as the nearest-driver rule."],
    ["Bounded rider cost", "A ride given inside a contest costs at most δ extra pickup; nothing extra after 5 min of waiting."],
    ["No inflation, fully deterministic", "Credits sum to zero. Same observation and history give the same action; no training, no random numbers."]];
  g.forEach(([h, b], i) => card(s, 0.6 + i * 4.1, 5.0, 3.9, 1.65, h, b, { bodySize: 13 }));
  foot(s, "world/hd/ccd.py · outputs/ccd/ALGORITHM.md");
}

{
  const s = content("CCD · worked example", "Two riders, three drivers: who gets which ride, and why",
    "Both riders have just requested, so the slack is the full 60 s. R1 is an airport ride (fare 30), R2 a short hop (fare 8); mean fare 15. Drivers A, B, C have been free 25, 2 and 10 minutes, with no credit yet. The nearest-driver rule gives R1 to B and R2 to A (6.0 min of pickup in total). CCD gives the airport ride to A, who has waited longest, and R2 to C; total pickup 6.6 min, each rider within the 60 s bound. B lost both near-ties and is now owed 19 in credit; credits sum to zero.");
  const P = (i) => 0.6 + i * 3.08, W = 2.85, Y = 1.75, H = 4.15;
  ["Contests", "Priority", "Match", "Settle"].forEach((h, i) => {
    card(s, P(i), Y, W, H, null, null);
    node(s, P(i) + 0.15, Y + 0.13, 0.42, String(i + 1), ORANGE, WHITE, 13);
    txt(s, h, { x: P(i) + 0.65, y: Y + 0.15, w: 2.1, h: 0.4, fontSize: 16, bold: true, color: NAVY });
    if (i < 3) arrow(s, P(i) + W + 0.02, Y + 2.0, P(i + 1) - 0.02, Y + 2.0, { color: ORANGE, width: 2 });
  });
  // 1 contests: ETA table
  txt(s, "Pickup time, minutes. Shaded: within 1 min of the best = in the contest", { x: P(0) + 0.15, y: Y + 0.65, w: 2.55, h: 0.55, fontSize: 11.5, color: INK2 });
  const eta = [["", "R1", "R2"], ["A", "3.1", "3.0"], ["B", "3.0", "3.1"], ["C", "6.0", "3.5"]];
  const inC = [[0, 0, 0], [0, 1, 1], [0, 1, 1], [0, 0, 1]];
  s.addTable(eta.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: i === 0 || j === 0, color: NAVY, align: "center",
    fill: { color: i === 0 || j === 0 ? SAND : (inC[i][j] ? "F6CDB4" : CARD) } } }))),
    { x: P(0) + 0.3, y: Y + 1.3, w: 2.25, colW: [0.55, 0.85, 0.85], rowH: 0.4, fontSize: 13, fontFace: FONT, border: { type: "solid", pt: 0.5, color: RULE } });
  txt(s, "R1 (airport, fare 30): contest A, B\nR2 (short hop, fare 8): contest A, B, C\nC is 3 min worse for R1: out", { x: P(0) + 0.15, y: Y + 3.0, w: 2.6, h: 1.0, fontSize: 11.5, color: INK2 });
  // 2 priority bars
  txt(s, "Minutes since last trip (+ credit, 0 so far)", { x: P(1) + 0.15, y: Y + 0.65, w: 2.55, h: 0.55, fontSize: 11.5, color: INK2 });
  [["A", 25], ["C", 10], ["B", 2]].forEach(([d, m], i) => {
    const y = Y + 1.35 + i * 0.6;
    node(s, P(1) + 0.15, y, 0.4, d, NAVY, WHITE, 12);
    s.addShape(pres.shapes.RECTANGLE, { x: P(1) + 0.65, y: y + 0.08, w: Math.max(0.05, (m / 25) * 1.55), h: 0.26, fill: { color: ORANGE }, line: { color: ORANGE } });
    txt(s, `${m} min`, { x: P(1) + 0.7 + (m / 25) * 1.55, y: y + 0.06, w: 0.75, h: 0.3, fontSize: 12, bold: true, color: NAVY });
  });
  txt(s, "rank q: A 1.0 · C 0.67 · B 0.33\nride value v = fare / 15:\nR1 2.0 · R2 0.53", { x: P(1) + 0.15, y: Y + 3.2, w: 2.6, h: 0.9, fontSize: 11.5, color: INK2 });
  // 3 match
  txt(s, "Nearest driver", { x: P(2) + 0.15, y: Y + 0.7, w: 2.6, h: 0.3, fontSize: 13, bold: true, color: MUTED });
  txt(s, "B → R1, A → R2\npickup 6.0 min", { x: P(2) + 0.15, y: Y + 1.0, w: 2.6, h: 0.6, fontSize: 12.5, color: INK2 });
  txt(s, "CCD (largest q · v inside contests)", { x: P(2) + 0.15, y: Y + 1.75, w: 2.6, h: 0.5, fontSize: 13, bold: true, color: ORANGE });
  txt(s, "A → R1   1.0 × 2.0 = 2.0\nC → R2   0.67 × 0.53 = 0.36\n(B → R1, A → R2 scores only 1.2)\npickup 6.6 min: R1 +6 s, R2 +30 s", { x: P(2) + 0.15, y: Y + 2.25, w: 2.65, h: 1.6, fontSize: 12, color: INK2 });
  // 4 settle
  txt(s, "Each contest's fare is shared by the drivers left without a ride and the winner; the winner pays it all", { x: P(3) + 0.15, y: Y + 0.65, w: 2.6, h: 0.8, fontSize: 11.5, color: INK2 });
  txt(s, "R1 (30): B +15, A +15 − 30\nR2 (8): B +4, C +4 − 8", { x: P(3) + 0.15, y: Y + 1.5, w: 2.6, h: 0.6, fontSize: 12, color: NAVY, bold: true });
  [["A", "−15", ORANGE], ["B", "+19", GREEN], ["C", "−4", ORANGE]].forEach(([d, v, c], i) => {
    const x = P(3) + 0.2 + i * 0.85;
    chip(s, x, Y + 2.35, 0.7, 0.4, d, NAVY, WHITE, 12);
    txt(s, v, { x, y: Y + 2.8, w: 0.7, h: 0.35, fontSize: 15, bold: true, color: c, align: "center" });
  });
  txt(s, "sum = 0 · B moves up for the next near-tie", { x: P(3) + 0.15, y: Y + 3.3, w: 2.6, h: 0.6, fontSize: 11.5, color: INK2 });
  card(s, 0.6, 6.05, 12.1, 0.8, null, "Riders: each pickup at most 30 s longer (bound 60 s). Drivers: the one who waited 25 min gets the airport fare; B, free only 2 min, gets nothing now but is owed 19.", { dark: true, bodySize: 13 });
}
// measuring happiness
{
  const s = content("CCD · measuring driver happiness", "Driver happiness is measured from the driver's point of view, the same way for every policy",
    "A wrapper around any policy records these events from the platform's observation and the action, so the baseline, the queue and every CCD variant are measured identically. An envy event is queue-jumping as a driver experiences it. The closer-skipped count is the price on the riders' side. Earnings, rejections and quits come from the simulator's ledgers.");
  const ox = 0.6, oy = 1.85;
  card(s, ox, oy, 6.2, 3.1, "Envy event (queue-jumping)", null);
  node(s, ox + 0.5, oy + 0.85, 0.7, "j", NAVY); txt(s, "winner: free 2 min, pickup 2.0 min", { x: ox + 1.35, y: oy + 1.0, w: 4.6, h: 0.35, fontSize: 13, color: NAVY, bold: true });
  node(s, ox + 0.5, oy + 1.85, 0.7, "i", ORANGE); txt(s, "idle, no ride: free 15 min, pickup 2.6 min", { x: ox + 1.35, y: oy + 2.0, w: 4.6, h: 0.35, fontSize: 13, color: ORANGE, bold: true });
  txt(s, "i waited ≥ 5 min longer and was within 60 s → one envy event for i", { x: ox + 0.3, y: oy + 2.6, w: 5.7, h: 0.35, fontSize: 12.5, color: INK2 });
  card(s, 7.1, 1.85, 5.6, 3.1, "Also recorded per day", null);
  bullets(s, ["Closer driver skipped: an idle driver ≥ 60 s closer gets nothing (the rider-side cost)", "Wait between trips: mean, 90th percentile, share over 20 min",
    "Income per online hour: mean, lowest 10%, Jain index, Gini", "Offer rejections, quits, rider wait, riders served"], { x: 7.3, y: 2.45, w: 5.2, h: 2.4, fontSize: 13 });
  card(s, 0.6, 5.15, 12.1, 1.45, "Experiment", "11 policies (nearest driver, longest-waiting-first, CCD with slack 0/30/60/90/180 s, 4 ablations) × San Francisco and Pune × 3 held-out seeds × 7-day seasons with driver churn. Comparisons are paired by seed: same people, same demand draws.", { bodySize: 13 });
  foot(s, "scripts/49_ccd_season.py (Happy wrapper) · outputs/ccd/queue.txt");
}

// preliminary results
{
  const s = content("CCD · held-out evaluation", "Seven-day seasons: queue-jumping falls 73–80%, riders keep the same service",
    "Held-out seeds 21-23, 7-day seasons with driver churn, means over 3 seeds; comparisons are paired by seed against the nearest-driver rule (same people, same demand). CCD 60 s: envy -80% SF, -73% Pune; rider wait +0.23 min SF (14 s), +0.09 min Pune (5 s); riders served unchanged (-0.2 / -0.1 points); lowest-10% net per hour +7.8% SF, +12.9% Pune. All of these differences are beyond 2 standard errors. Longest-waiting-first removes envy but loses 8 (SF) to 22 (Pune) points of riders served and lowers Pune's lowest incomes by a third. Quits: no measurable change with CCD (SF +0.2, Pune -0.8 of ~1300 / ~4000 drivers).");
  const L = ["Nearest driver", "CCD 30 s", "CCD 60 s", "Queue"];
  const cw = 5.95, ch = 2.2;
  claim(s, 0.6, 1.7, cw, "Queue-jumping events per driver-hour: −80% SF, −73% Pune");
  bars(s, 0.6, 2.05, cw, ch, L, [["San Francisco", [1.20, 0.59, 0.24, 0.00]], ["Pune", [0.32, 0.17, 0.09, 0.03]]]);
  claim(s, 6.75, 1.7, cw, "Rider wait (min): +14 s SF, +5 s Pune; the queue adds 2.5–3.5 min");
  bars(s, 6.75, 2.05, cw, ch, L, [["San Francisco", [3.00, 3.05, 3.22, 5.57]], ["Pune", [4.69, 4.71, 4.78, 8.26]]]);
  claim(s, 0.6, 4.4, cw, "Riders served (%): unchanged with CCD; the queue loses 8–22 points");
  bars(s, 0.6, 4.75, cw, ch, L, [["San Francisco", [89.8, 89.7, 89.6, 82.1]], ["Pune", [82.4, 82.4, 82.4, 60.5]]], { fmt: "0.0" });
  claim(s, 6.75, 4.4, cw, "Net pay per hour, lowest-earning 10%: +7.8% SF, +12.9% Pune");
  bars(s, 6.75, 4.75, cw, ch, L, [["San Francisco", [8.70, 9.11, 9.39, 8.67]], ["Pune", [20.9, 22.7, 23.6, 14.3]]], { fmt: "0.0" });
  foot(s, "outputs/ccd/50_summary.csv · seeds 21–23 × 7 days, paired by seed · all CCD differences shown are beyond 2 s.e.");
}
{
  const s = content("CCD · every day, every seed", "Less queue-jumping on every day: 21 of 21 seed-days in both cities",
    "Daily envy averaged over the 3 held-out seeds. Under the nearest-driver rule envy rises during the week as the driver pool grows; under CCD it stays flat and low. Counting seed-days (3 seeds × 7 days per city): CCD has less envy on 21 of 21 in both cities, and a higher lowest-10% income on 20 of 21 in both cities. The price is paid every day too: rider wait is higher on 21 of 21 (SF) and 20 of 21 (Pune) seed-days, by 5-15 s. Quits did not change measurably. Closer drivers are never skipped by more than 60 s, by construction.");
  const D = ["1", "2", "3", "4", "5", "6", "7"];
  claim(s, 0.6, 1.7, 6.0, "San Francisco: queue-jumping per driver-hour, by day");
  lines(s, 0.6, 2.05, 6.0, 2.75, D, [["Nearest driver", [0.99, 0.98, 1.19, 1.11, 1.55, 1.65, 0.94]], ["CCD 60 s", [0.20, 0.20, 0.24, 0.24, 0.30, 0.32, 0.21]]], { fmt: "0.0" });
  claim(s, 6.75, 1.7, 6.0, "Pune: queue-jumping per driver-hour, by day");
  lines(s, 6.75, 2.05, 5.95, 2.75, D, [["Nearest driver", [0.26, 0.29, 0.33, 0.33, 0.37, 0.40, 0.25]], ["CCD 60 s", [0.07, 0.08, 0.08, 0.09, 0.10, 0.11, 0.07]]], { fmt: "0.0" });
  stat(s, 0.6, 5.0, 2.9, "21 / 21", "seed-days with less queue-jumping, both cities", GREEN);
  stat(s, 3.6, 5.0, 2.9, "20 / 21", "seed-days with higher income for the lowest 10%, both cities", GREEN);
  stat(s, 6.6, 5.0, 2.9, "+5 to 15 s", "rider wait on almost every day: the price", ORANGE);
  stat(s, 9.6, 5.0, 3.1, "0", "times a driver ≥ 60 s closer was passed over (CCD 60 s), by construction", GREEN);
  foot(s, "outputs/ccd/{sf_hd,pune_hd}/{baseline,ccd}_s21–23.csv · day 1–7 of the season");
}
{
  const s = content("CCD · what does the work", "Ablations: contests + the free clock do the work; credits and value allocation add nothing measurable",
    "Same protocol: 3 held-out seeds x 7-day seasons per city, paired with the nearest-driver rule. Removing value allocation or credits leaves every metric within noise (SF envy -79% and -81% vs -80% for full CCD). Using credits without the free clock removes the whole effect (SF +1%, Pune +8% envy). The preference filter (only offer rides a driver tends to accept) weakens it (-53% / -56%). The slack is the one knob: 0 s barely helps, 30 s halves envy for 3 s of wait, 60 s removes 80% for 14 s, 90 s and 180 s go further but start skipping closer drivers and losing riders (180 s: -1.2 points, +67 s wait in SF).");
  claim(s, 0.6, 1.7, 6.0, "Reduction in queue-jumping vs nearest driver (%)");
  bars(s, 0.6, 2.05, 6.0, 3.3, ["Full CCD", "No value alloc.", "No credits", "Credits only", "Pref. filter"],
    [["San Francisco", [80, 79, 81, -1, 53]], ["Pune", [73, 74, 75, -8, 56]]], { fmt: "0", cat: 11 });
  claim(s, 6.75, 1.7, 5.95, "The slack δ (SF): queue-jumping per driver-hour");
  const K = ["Nearest", "δ 0 s", "δ 30 s", "δ 60 s", "δ 90 s", "δ 180 s"];
  bars(s, 6.75, 2.05, 5.95, 1.95, K, [["envy", [1.20, 1.15, 0.59, 0.24, 0.15, 0.07]]], { fmt: "0.00", colors: [BLUE], cat: 11, lab: 11 });
  claim(s, 6.75, 4.05, 5.95, "… and what riders pay: extra wait (seconds)");
  bars(s, 6.75, 4.4, 5.95, 1.95, K, [["wait", [0, 2, 3, 14, 25, 67]]], { fmt: "0", colors: [ORANGE], cat: 11, lab: 11 });
  card(s, 0.6, 5.5, 6.0, 1.15, null, "Choice: δ = 60 s. Simpler CCD (contests + free clock) gives the same result; credits stay as a safeguard to test in harder markets.", { dark: true, bodySize: 12.5 });
  foot(s, "outputs/ccd/50_summary.csv · ccd_no_value, ccd_no_credit, ccd_credit_only, ccd_like, ccd_d0–d180 · seeds 21–23 × 7 days");
}

// ================================================================== SOLUTION B
section("Solution B: world model");
divider("03", "Solution B: a learned world model", "Learn how the city responds to decisions, then train the platform's and the drivers' decisions inside it. The model went through three versions, each fixing a problem with the one before",
  "This section follows the project in order, with the reason for each design choice.");
{
  const s = content("Solution B · at a glance", "Learn the city from logs, train decisions in the learned model, test them in the simulator",
    "Four stages. The simulator plays reality and produces logs. The world model learns from those logs what each person does in the next 30 seconds, given the platform's action. Agents (the platform's matching or repositioning, or the drivers themselves) are trained by trying actions inside the world model, which is fast and can replay the same moment with different decisions. Finally, every trained agent is carried out in the simulator on unseen days, which is the real test.");
  const st = [["1 · Simulator", "plays reality", "road maps; people with hidden habits", "logs of every offer, answer, trip and cancel", false],
    ["2 · World model", "learned from the logs", "state of every driver, rider, road + the platform's action", "probability of each event in the next 30 s", true],
    ["3 · Imagination", "train decisions inside it", "a start state; the agent tries actions for 45–90 min", "a trained policy (platform or drivers)", true],
    ["4 · Test", "back in the simulator", "the trained policy on unseen days", "pickups, waits, earnings vs today's rule", false]];
  st.forEach(([h, sub, inp, out, learned], i) => {
    const x = 0.6 + i * 3.1, w = 2.8;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.8, w, h: 4.1, rectRadius: 0.06, fill: { color: CARD }, line: { color: learned ? BLUE : LINE, width: learned ? 1.75 : 0.75 } });
    s.addShape(pres.shapes.RECTANGLE, { x: x + 0.02, y: 1.82, w: w - 0.04, h: 0.95, fill: { color: learned ? BLUE : NAVY }, line: { color: learned ? BLUE : NAVY } });
    txt(s, h, { x: x + 0.18, y: 1.9, w: w - 0.3, h: 0.4, fontSize: 17, bold: true, color: WHITE });
    txt(s, sub, { x: x + 0.18, y: 2.3, w: w - 0.3, h: 0.35, fontSize: 12.5, color: "D6DCE8" });
    txt(s, "IN", { x: x + 0.18, y: 2.95, w: 1, h: 0.3, fontSize: 11, bold: true, color: ORANGE, charSpacing: 1.5 });
    txt(s, inp, { x: x + 0.18, y: 3.25, w: w - 0.35, h: 1.0, fontSize: 13, color: NAVY });
    txt(s, "OUT", { x: x + 0.18, y: 4.35, w: 1, h: 0.3, fontSize: 11, bold: true, color: ORANGE, charSpacing: 1.5 });
    txt(s, out, { x: x + 0.18, y: 4.65, w: w - 0.35, h: 1.1, fontSize: 13, color: NAVY });
    if (i < 3) arrow(s, x + w + 0.02, 3.85, x + 3.08, 3.85, { color: ORANGE, width: 2.5 });
  });
  card(s, 0.6, 6.05, 12.1, 0.8, null, "Blue = learned. Driving along roads, routes, fares and surge stay coded rules (known exactly); people's decisions and demand are learned. A hybrid world model.", { bodySize: 13 });
}
{
  const s = content("Solution B · architecture", "Figure 2. The entity world model (a) and the decision layer trained inside it (b)",
    "(a) One imagined step: the state is tokenised (one token per driver, request, zone), a distance-biased transformer encodes it, event heads give each entity's probabilities, a sampler draws events with one random number per entity, coded rules move cars and set fares, and the new state is fed back. The platform action a_t comes from heads on the same transformer that match riders and move idle drivers; they were trained by imitating the platform's rule and then with GRPO in imagination (stages 5-6), and the pretrained model beat one trained from scratch. (b) The driver policy reads one driver's tokens and picks an action; GRPO branches every action from the same moment, rolls the world model 45 minutes with the same random numbers, and pushes the policy toward the actions with higher utility for that driver. The trained policy is then run in the simulator on unseen days.");
  img(s, "fig_wm.png", 0.6, 1.6, 12.1, 5.3, "Architecture of the world model (its platform heads trained with imitation then GRPO) and the driver decision layer trained with GRPO");
  foot(s, "Figure 2 · slides/figures/make_figures.py · world/wm3/model.py, rollout.py, drivers2.py · scripts/42");
}
{
  const s = content("World model · the objective", "Learn the distribution of the city's future given what is known now and the platform's actions",
    "A world model in the ML sense, following formulation 01: the state is every entity, and the model predicts the events that happen next, conditioned on the platform's actions. It is judged on three abilities: predict, respond to actions as the real world would, and support decisions that work in the real city.");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.85, w: 12.1, h: 1.15, rectRadius: 0.08, fill: { color: NAVY }, line: { color: NAVY } });
  txt(s, "pΘ( future observations, events  |  everything known now,  platform actions )", { x: 0.8, y: 1.95, w: 11.7, h: 0.95, fontSize: 24, bold: true, color: WHITE, align: "center", valign: "middle" });
  [["1 · Predict", "what every driver and rider does next, and hours ahead"], ["2 · Respond", "to the platform's actions as the real city would"],
    ["3 · Decide", "train policies inside it that work in the real city"]].forEach(([h, b], i) => card(s, 0.6 + i * 4.1, 3.3, 3.9, 1.4, h, b));
  card(s, 0.6, 4.95, 12.1, 1.65, "Why a simulator first", "Real trip data (e.g. NYC taxis) has no persistent driver identities, no offers or rejections and no platform actions, and cannot replay the same morning with another decision. The simulator generates the training logs; the model never sees its code; and every what-if is checked in it.", { bodySize: 13 });
  foot(s, "formulations/01_all_inputs_formulation.md");
}
// timeline
{
  const s = content("World model · how it evolved", "How the work progressed, in seven steps",
    "Model 1 (zone counts) was stable but blind to actions. Model 2 (a fine grid) was sharp for 20 minutes but its action effects were 10 times too small. Model 3 models each person and fixed that. Then decisions were trained in it: repositioning, matching, and drivers as agents. Making drivers' choices matter needed a redesigned market, then larger and finally more realistic driver policies.");
  const st = [["Sep 27 – Oct 5", "The world", "Simulator on real cities; two fairness papers reproduced"], ["Oct 5", "Model 1", "Counts per zone (GRU): stable, ignores actions"],
    ["Oct 15 – 17", "Model 2", "64 × 64 grid transformer: action effects ~10× too small"], ["Oct 18", "Model 3", "Every driver, rider, road: responds to orders correctly"],
    ["Oct 27 – 29", "Decisions", "Repositioning, matching, drivers as agents; scorecard"], ["Nov 7 – 25", "Driver market", "Market where choosing pays; 0.6M / 30M / 60M policies"],
    ["Dec 1 →", "Realistic drivers", "105M policy with a richer view (in progress)"]];
  s.addShape(pres.shapes.LINE, { x: 0.8, y: 2.62, w: 11.8, h: 0.001, line: { color: RULE, width: 2 } });
  st.forEach(([d, h, b], i) => {
    const x = 0.6 + i * 1.75;
    node(s, x + 0.12, 2.47, 0.3, "", i === 6 ? ORANGE : NAVY);
    txt(s, d, { x, y: 1.95, w: 1.65, h: 0.3, fontSize: 11, bold: true, color: ORANGE });
    txt(s, h, { x, y: 2.95, w: 1.65, h: 0.35, fontSize: 15, bold: true, color: NAVY });
    txt(s, b, { x, y: 3.35, w: 1.6, h: 1.4, fontSize: 12, color: INK2 });
  });
  card(s, 0.6, 5.0, 12.1, 1.55, "Why each step came next", "Zone counts could not show which drivers follow an order, so model 3 models each person. The RL agent learned to never move, so it imitated the platform's rule first. Drivers learned to always take the first ride, so the market was changed until choosing paid, and then drivers were given a more realistic view.", { bodySize: 13 });
  foot(s, "outputs/wm2/STEPS.md, outputs/wm3/STEPS.md · scripts/01–49");
}
// WM1
{
  const s = content("World model 1 · zone counts", "Counting drivers and riders per zone: stable, but blind to actions",
    "Every 5 minutes, per zone: new requests, pickups, cancellations, idle and busy drivers, waiting riders. Best variant: a GRU that conserves the fleet and is trained on its own rollouts. It halves the error of persistence. But removing the platform's actions from the input barely changed the loss (.341 vs .344): it had learned the city's rhythm, not what decisions do.");
  claim(s, 0.6, 1.75, 6.0, "It predicts well: error vs 'nothing changes' (lower is better)");
  bars(s, 0.6, 2.15, 6.0, 3.1, ["Next 5 min", "1 hour ahead"], [["GRU model", [0.338, 0.456]], ["Persistence", [0.678, 1.006]]], { fmt: "0.00", colors: [BLUE, RULE] });
  claim(s, 6.85, 1.75, 5.85, "But it ignores decisions: error with and without actions");
  bars(s, 6.85, 2.15, 5.85, 3.1, ["With actions", "Actions removed"], [["error", [0.341, 0.344]]], { fmt: "0.000", colors: [ORANGE] });
  card(s, 0.6, 5.45, 12.1, 1.2, "What came next", "If removing the actions changes nothing, the model cannot answer 'what if we do X'. Next: a much finer grid and a transformer, to see if action effects show up at higher resolution.", { bodySize: 13 });
  foot(s, "world/wm_models.py, scripts/06_wm_experiments.py · 15 cities, 405 simulated days · error = negative log-likelihood on held-out days");
}
// WM2 + wall
{
  const s = content("World model 2 · grid transformer", "A 64 × 64 grid transformer: sharp for 20 minutes, but orders barely register",
    "22 channels per grid cell, one spatio-temporal transformer for both cities. Next 5 min error .095 vs climatology .115 in SF. The test: the simulator replays the same morning with and without an order moving 80 drivers (Pune). In reality 40 more idle drivers arrive at the target; the best grid model predicts 4, in the right place but about ten times too small. Reason: 30% of orders are declined and who follows is a hidden trait of each driver; a count per cell cannot know it.");
  claim(s, 0.6, 1.75, 6.4, "Order to move 80 drivers (Pune): extra idle drivers at the target");
  bars(s, 0.6, 2.15, 6.4, 3.6, ["Simulator (truth)", "Grid world model"], [["drivers", [40, 4]]], { fmt: "0", colors: [NAVY], extra: { chartColors: [NAVY, ORANGE] } });
  card(s, 7.3, 1.8, 5.4, 1.45, "It learned the city", "Next 5 min error .095 vs .115 for the historical average (SF).", { bodySize: 13 });
  card(s, 7.3, 3.4, 5.4, 1.45, "But not the actions", "Right place, about 10× too small. Planning with it never beat simple rules.", { bodySize: 13 });
  card(s, 7.3, 5.0, 5.4, 1.65, "Why it failed, and what came next", "30% of orders are declined, and whether a driver follows is a habit of that driver. A count per grid cell cannot capture this, so the next model tracks each person.", { dark: true, bodySize: 13 });
  foot(s, "world/wm2/, scripts/11–14 · outputs/wm2/step4d_cf2");
}
// WM3 state
{
  const s = content("World model 3 · the input", "The whole city rebuilt every 30 seconds: every driver, rider and road",
    "Each driver: exact position on a road, status, current leg, today's trips and income, offers and orders received. Each open request, each zone, the travel time of every road. Rebuilt from the logs in 2 to 5 seconds per day. Hidden traits are never given to the model, but they show up in history: a driver's past acceptance share correlates with the hidden trait (r .51 SF, .44 Pune). The values on the slide are an illustrative example of one driver and one request.");
  card(s, 0.6, 1.8, 4.0, 4.85, "One driver, as the model sees it", null);
  bullets(s, ["Where: on Market St, 40% along the road", "Status: idle for 6 min", "Today: 7 trips, 112 earned, online 5 h",
    "Habit so far: accepted 82% of offers", "Just received: an offer, pickup 3 min, fare 14"], { x: 0.8, y: 2.4, w: 3.65, h: 4.1, fontSize: 13.5 });
  card(s, 4.8, 1.8, 3.7, 2.35, "One open request", null);
  bullets(s, ["Pickup and drop-off junction", "Waited 1.5 min", "Quoted fare 14 (before surge)"], { x: 5.0, y: 2.4, w: 3.35, h: 1.7, fontSize: 13.5 });
  card(s, 4.8, 4.3, 3.7, 2.35, "Each zone, the whole city", null);
  bullets(s, ["Travel time of every road now", "Time of day, weekday, rain", "Surge level"], { x: 5.0, y: 4.9, w: 3.35, h: 1.7, fontSize: 13.5 });
  stat(s, 8.9, 1.9, 3.8, "99.99%", "of drivers in the same zone as the simulator's own count");
  stat(s, 8.9, 3.3, 3.8, "278 + 27", "drivers and requests in SF at 08:00, one token each");
  card(s, 8.9, 4.75, 3.8, 1.9, "Design choice", "Only what the platform had received by that moment (delayed telemetry), so the model never sees the future.", { bodySize: 13 });
  foot(s, "world/wm3/state.py, scripts/16_wm3_world.py · example values illustrative");
}
// WM3 model diagram
{
  const s = content("World model 3 · the model", "One token per entity, one probability for every event it could cause",
    "A 4-layer transformer with attention biased by road distance, 3.9M parameters (2.1M are per-junction tables for where requests start and end). Driving, routes, fares, surge and the request lifecycle are coded rules, because they are known exactly. To imagine the future: sample events, apply the rules, let the platform act, repeat. That makes it a hybrid world model.");
  const tok = [["Online driver", "road position, status, leg, today, history, offer or order just received"], ["Open request", "origin, destination, wait, quote"],
    ["Zone, global", "place, time, rain, congestion"]];
  tok.forEach(([h, b], i) => card(s, 0.6, 1.8 + i * 1.45, 3.9, 1.3, h, b, { bodySize: 12 }));
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.0, y: 2.3, w: 3.0, h: 3.2, rectRadius: 0.08, fill: { color: NAVY }, line: { color: NAVY } });
  txt(s, "Transformer", { x: 5.2, y: 2.5, w: 2.6, h: 0.4, fontSize: 18, bold: true, color: WHITE });
  txt(s, "4 layers · attention biased by distance, from city-wide to ~300 m · 3.9M parameters · demand encoder that sees no supply",
    { x: 5.2, y: 3.0, w: 2.6, h: 2.2, fontSize: 13, color: "D6DCE8" });
  arrow(s, 4.55, 3.9, 4.98, 3.9, { color: ORANGE, width: 2.5 });
  arrow(s, 8.02, 3.9, 8.45, 3.9, { color: ORANGE, width: 2.5 });
  const ev = [["Driver events", "accept / reject offer, follow / decline order, break, log off, go home"], ["Rider events", "cancel, board, decline the price"],
    ["Demand", "new requests with exact pickup and drop-off junctions"]];
  ev.forEach(([h, b], i) => card(s, 8.5, 1.8 + i * 1.45, 4.2, 1.3, h, b, { bodySize: 12 }));
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 6.2, w: 12.1, h: 0.6, rectRadius: 0.06, fill: { color: ICE }, line: { color: ICE } });
  txt(s, "Coded rules: driving along roads, routes, fares, surge, request lifecycle  →  sample events · apply rules · platform acts · repeat",
    { x: 0.8, y: 6.25, w: 11.7, h: 0.5, fontSize: 13, bold: true, color: NAVY, valign: "middle" });
  foot(s, "world/wm3/features.py, model.py, rollout.py · scripts/17, 18 · trained in ~80 min on a 4 GB laptop GPU");
}
// next step + bugs
{
  const s = content("World model 3 · next 30 s, and four data bugs", "It beats each person's historical rate, once four label leaks were fixed",
    "11 of 12 event heads beat historical rate tables in SF and 12 of 12 in Pune, and probabilities are calibrated. Each bug was found by a check against the simulator, not by the training loss. The first two are leaks from how data is logged; the last two only appear when comparing two imagined futures that differ by one action.");
  table(s, [["Test NLL (lower is better)", "SF model", "rates", "Pune model", "rates"], ["Answer to an offer", ".533", ".552", ".616", ".652"],
    ["Where it repositions", ".22", "3.29", ".83", "3.81"], ["Rider cancels", ".0332", ".0360", ".0365", ".0474"], ["New requests", ".105", ".109", ".231", ".239"]],
    { x: 0.6, y: 1.8, w: 6.0, colW: [2.2, 0.95, 0.95, 0.95, 0.95], fontSize: 12.5, rowH: 0.42 });
  const bugs = [["The price leaked the answer", "Surged quote stored only if accepted → every request now carries the pre-surge quote"],
    ["Drivers froze before cancels", "Cut-off legs looked like parked drivers → re-route the cut legs"],
    ["One dice for the whole city", "Two futures drew unrelated luck (±45 pickups) → a random number per entity (noise 3)"],
    ["Demand watched the drivers", "Moving drivers invented 10–17% more requests → demand encoder that sees no supply"]];
  bugs.forEach(([h, b], i) => card(s, 6.9 + (i % 2) * 2.95, 1.8 + Math.floor(i / 2) * 2.45, 2.8, 2.3, h, b, { headSize: 14, bodySize: 12 }));
  card(s, 0.6, 4.15, 6.0, 2.4, "Design choice", "Every fix was checked against the simulator. Giving each entity its own random numbers is what makes what-if comparisons work; without it, one action's effect is lost in random noise.", { bodySize: 13 });
  foot(s, "scripts/19_wm3_eval.py · features.q_base, state.DayLog._untruncate, rollout.keyed_uniform, model exo flag");
}
// imagination + actions
{
  const s = content("World model 3 · imagining the future", "Each 30 s step: predict, sample, apply the rules, let the platform act, repeat",
    "How a rollout works: the model reads the state, gives every possible event a probability, events are sampled with one random number per entity (so two imagined futures differ only by the decision), coded rules move cars and set fares, the platform or driver policy acts, and the new state is the input of the next step. 120 steps is one hour. Evidence: left alone for an hour the error is 3 to 7 times below persistence; per-driver income r .74 SF / .86 Pune; given a repositioning order of 30 to 200 drivers on fresh seasons, the predicted number of idle drivers at the target matches the simulator with r .93 SF / .97 Pune, where the grid model was about 10 times too small.");
  const steps = [["State at t", "every driver, request, road"], ["World model", "probability of each event"], ["Sample events", "accept, reject, cancel, new request, log off"],
    ["Coded rules", "drive along roads, fares, surge"], ["Policy acts", "offers, orders, or drivers' choices"]];
  steps.forEach(([h, b], i) => {
    const x = 0.6 + i * 2.5;
    box(s, x, 1.85, 2.1, 1.4, h, b, { dark: i === 1, bs: 12.5 });
    if (i < 4) arrow(s, x + 2.12, 2.55, x + 2.48, 2.55, { color: ORANGE, width: 2.5 });
  });
  s.addShape(pres.shapes.LINE, { x: 11.65, y: 3.27, w: 0.001, h: 0.3, line: { color: ORANGE, width: 2 } });
  s.addShape(pres.shapes.LINE, { x: 1.65, y: 3.57, w: 10.0, h: 0.001, line: { color: ORANGE, width: 2 } });
  arrow(s, 1.65, 3.57, 1.65, 3.28, { color: ORANGE, width: 2 });
  txt(s, "state at t + 30 s  ·  120 steps = one imagined hour", { x: 3.5, y: 3.62, w: 6.3, h: 0.3, fontSize: 12, bold: true, color: ORANGE, align: "center" });
  const ev = [["Left alone for 1 hour", "3–7×", "lower error than 'nothing changes' after 60 min"], ["Who earns what", "r .74 / .86", "each driver's imagined vs real income, SF / Pune"],
    ["Given an order", "r .93 / .97", "idle drivers arriving at the target, model vs simulator; the grid model was ~10× too small"]];
  ev.forEach(([h, big, lab], i) => {
    const x = 0.6 + i * 4.1;
    card(s, x, 4.2, 3.9, 2.45, h, null);
    txt(s, big, { x: x + 0.2, y: 4.75, w: 3.5, h: 0.65, fontSize: 32, bold: true, color: ORANGE });
    txt(s, lab, { x: x + 0.2, y: 5.45, w: 3.5, h: 1.1, fontSize: 13, color: INK2 });
  });
  foot(s, "world/wm3/rollout.py · scripts/20_wm3_rollout.py, 22_wm3_twins.py, 23_wm3_counterfactual.py");
}
// decisions divider
divider("04", "Training decisions in the world model", "Train decisions inside the world model, then carry them out in the simulator: repositioning, matching, and drivers as agents",
  "The world model becomes the place where decisions are trained by reinforcement learning (GRPO), and every trained decision is executed in the real simulator.");
{
  const s = content("Decisions · repositioning with RL", "RL alone learned to never move; imitation first, then RL, worked",
    "A head on the model's tokens chooses, every 5 minutes, whether each idle driver stays or goes to a zone within 15 minutes. Reward: pickups plus drivers' fair-earnings welfare, measured in the simulator on unseen days. Why pure RL collapsed: one driver's move changes the reward by about 0.03 over 20 minutes, but the noise is 3 to 7, because one changed match ripples through later matches. As with language models: imitate the platform's rule first, then fine-tune with GRPO kept close to it.");
  claim(s, 0.6, 1.75, 7.2, "Reward in the simulator, SF unseen days (higher is better)");
  bars(s, 0.6, 2.15, 7.2, 3.3, ["RL only", "Imitation + RL", "Platform's rule"], [["reward", [0.5, 23.8, 25.0]]], { fmt: "0.0", colors: [BLUE] });
  card(s, 8.1, 1.8, 4.6, 1.75, "Why RL alone failed", "One move's effect (≈ 0.03) is much smaller than the noise (3–7), so the agent learns that not moving is safest.", { bodySize: 13 });
  card(s, 8.1, 3.7, 4.6, 1.75, "Pretraining helps", "Built on the world model's network: +10 reward over the same network from random weights.", { bodySize: 13 });
  card(s, 0.6, 5.65, 12.1, 1.0, null, "Lesson: when rewards are delayed and noisy, start from imitation. Imitation + RL matches the platform's rule with fewer moves (113 vs 196), but does not beat it.", { dark: true, bodySize: 13 });
  foot(s, "world/wm3/agent.py, scripts/26–30 · executed in the simulator on 20 SF and 12 Pune unseen days");
}
{
  const s = content("Decisions · matching and drivers as agents", "The model can match riders to drivers; drivers trained on their own earnings take the first ride",
    "Matching: the agent imitated the platform's minimum-pickup matching and tied with it in the simulator; RL on top added nothing; drivers rejected fewer of its offers. Drivers as agents: the platform shows each idle driver its 4 best rides; one small shared policy is trained on each driver's own net earnings. It learned never to decline and to take the nearest ride, because unpaid pickup time costs a driver most.");
  card(s, 0.6, 1.8, 6.0, 4.85, "Matching agent (the platform's side)", null);
  [["86% / 90%", "of riders get the same driver the rule would pick (SF / Pune)"], ["−1.1 ± 3.9", "pickups vs the rule in the simulator: a tie"], ["−10.7", "rejected offers per 2 h: drivers like its offers more"]].forEach(([b, l], i) =>
    stat(s, 0.85, 2.4 + i * 1.4, 5.5, b, l, BLUE));
  card(s, 6.75, 1.8, 5.95, 4.85, "Driver agents (each driver's side)", null);
  [["98% / 100%", "of choices take the first ride on the menu (SF / Pune)"], ["−10 ± 5", "pickups in Pune when every driver chooses selfishly"], ["→ redesign", "choice did not matter; the market had to change first"]].forEach(([b, l], i) =>
    stat(s, 7.0, 2.4 + i * 1.4, 5.5, b, l, ORANGE));
  foot(s, "scripts/31–34 · outputs/wm3/stage6, stage7 · simulator, unseen days");
}
// 7b why ASAP won + design choices
{
  const s = content("Driver market · why 'take the first ride' won", "Drivers had no real choice, so the market was redesigned step by step",
    "A request sat on several drivers' menus and went to the platform's best-scored taker, so a driver's options after the first were mostly rides it would lose anyway. Each change below was made for a specific reason, and riders always pay the same fares, so the world model stays valid.");
  // left mini diagram
  const ox = 0.7, oy = 1.95;
  node(s, ox + 1.8, oy + 1.1, 0.7, "R", ORANGE);
  ["D1", "D2", "D3"].forEach((d, i) => {
    node(s, ox, oy + i * 1.1, 0.6, d, NAVY, WHITE, 12);
    arrow(s, ox + 0.62, oy + 0.3 + i * 1.1, ox + 1.78, oy + 1.45, { color: i === 0 ? ORANGE : RULE, width: i === 0 ? 2.5 : 1.5, dash: i === 0 ? "solid" : "dash" });
  });
  txt(s, "One request on three menus; the platform gives it to its best-scored taker. Waiting or declining rarely pays.", { x: 0.6, y: 5.3, w: 3.3, h: 1.2, fontSize: 12.5, color: INK2 });
  const steps = [["Exclusive menus", "each request on one driver's menu", "else options are rides you lose anyway"],
    ["A decline is final", "a declined request never returns to that driver", "else declining is free (it came back in 30 s)"],
    ["Driver pay ≠ rider fare", "budget-neutral pay schemes from trip records", "test per-trip / per-km / per-minute pay"],
    ["Fewer idle drivers", "half of idle drivers log off", "more requests per driver"],
    ["Demand × 3", "2.9 rides per menu in SF (was 1.1)", "only a surge gave drivers a real choice"]];
  steps.forEach(([h, what, why], i) => {
    const y = 1.8 + i * 0.98;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.2, y, w: 8.5, h: 0.85, rectRadius: 0.05, fill: { color: i === 4 ? NAVY : CARD }, line: { color: i === 4 ? NAVY : LINE, width: 0.75 } });
    node(s, 4.35, y + 0.2, 0.45, String(i + 1), ORANGE, WHITE, 13);
    txt(s, h, { x: 4.95, y: y + 0.12, w: 2.4, h: 0.6, fontSize: 14, bold: true, color: i === 4 ? WHITE : NAVY, valign: "middle" });
    txt(s, what, { x: 7.4, y: y + 0.12, w: 2.7, h: 0.6, fontSize: 12, color: i === 4 ? "D6DCE8" : INK2, valign: "middle" });
    txt(s, "why: " + why, { x: 10.15, y: y + 0.12, w: 2.45, h: 0.6, fontSize: 12, italic: true, color: i === 4 ? PEACH : ORANGE, valign: "middle" });
  });
  foot(s, "world/wm3/pay.py, drivers2.py, rollout.py demand_mult · scripts/40–41 market probes");
}
{
  const s = content("Driver market · the probe", "Only a demand surge makes choosing better than taking the first ride",
    "Test: one driver's choice is branched (decline, or each option) while everyone else takes the first ride, 45 imagined minutes. With demand ×3 in SF, menus hold 2.9 rides instead of 1.1, the first ride is the best branch only 40% of the time, and choosing by pay per engaged minute gains +0.32 ± 0.10 fares per choice (a fitted value model +0.21 ± 0.10). Pune's rides are short and similar, so choosing gains little (+0.04 ± 0.02).");
  stat(s, 0.6, 1.8, 3.4, "1.1 → 2.9", "rides on a driver's menu, SF, after demand × 3");
  stat(s, 4.1, 1.8, 3.4, "40%", "of the time the first ride is the best choice (SF, demand × 3)");
  claim(s, 0.6, 3.35, 7.0, "Gain per choice over taking the first ride (fares)");
  bars(s, 0.6, 3.75, 7.0, 2.9, ["SF: most pay per minute", "SF: learned value", "Pune: learned value"], [["gain", [0.32, 0.21, 0.04]]], { fmt: "+0.00", colors: [BLUE] });
  card(s, 7.9, 1.8, 4.8, 2.4, "Richer drivers", "Private goals: daily income target, shift length, pull home late in the shift, cost per km. Actions: wait, take one of 6 rides, or drive to one of 3 busy nearby zones.", { bodySize: 13 });
  card(s, 7.9, 4.4, 4.8, 2.25, "Design choice", "Only train once drivers have a real choice: the most a driver could gain by choosing well must be larger than the noise in training.", { bodySize: 13, dark: true });
  foot(s, "scripts/40_wm3_market_probe.py, 41_wm3_market_tune.py");
}
{
  const s = content("Driver market · the driver agent", "Trained only in imagination, driver agents beat 'take the first ride' on unseen simulator days",
    "What the agent is: one 591k-weight transformer shared by all drivers. Input: the driver's menu (up to 6 rides with pay, pickup and trip length), its own state, and 3 busy nearby zones. Output: take one ride, wait, or drive to a zone. Training (GRPO): from the same moment every action is imagined for 45 minutes in the world model, and the policy moves toward the actions that earned that driver more. Result in the simulator, 6 unseen days per city: the 25% of drivers on the agent earn SF +16% and Pune +11% more per online hour than the same drivers taking the first ride; with every driver on it pickups rise (SF +12%, Pune +5%) at 0.3 to 0.45 min more rider wait. The world model overstated the SF gain (+0.88 vs +0.50) and understated the cost to other drivers.");
  box(s, 0.6, 1.8, 2.55, 3.4, "Driver sees", "• menu: up to 6 rides (pay, pickup, trip)\n• own state: time online, earnings, shift\n• 3 busy zones nearby", { bs: 12.5 });
  arrow(s, 3.18, 3.5, 3.55, 3.5, { color: ORANGE, width: 2.5 });
  box(s, 3.6, 2.3, 1.95, 2.4, "Policy", "591k-weight transformer, shared by all drivers", { dark: true, bs: 12.5 });
  arrow(s, 5.58, 3.5, 5.95, 3.5, { color: ORANGE, width: 2.5 });
  box(s, 6.0, 1.8, 1.95, 3.4, "Decision", "• take ride k\n• wait\n• drive to a busy zone", { bs: 12.5 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 5.4, w: 7.35, h: 1.25, rectRadius: 0.06, fill: { color: ICE }, line: { color: ICE } });
  txt(s, "Training: from the same moment, every action is imagined for 45 min in the world model; the policy moves toward the actions that earned this driver more (GRPO).",
    { x: 0.8, y: 5.5, w: 7.0, h: 1.05, fontSize: 13, color: NAVY, valign: "middle" });
  stat(s, 8.3, 1.85, 2.1, "+16%", "agent drivers' net per hour, SF (6 of 6 days)");
  stat(s, 10.6, 1.85, 2.1, "+11%", "same, Pune (6 of 6 days)");
  stat(s, 8.3, 3.3, 2.1, "+12% / +5%", "pickups with every driver on it");
  stat(s, 10.6, 3.3, 2.1, "−0.11", "others' net per hour, SF: the agents compete");
  card(s, 8.3, 4.8, 4.4, 1.85, "What this shows", "When choice matters, drivers compete for rides and some gain at others' expense. This is the competition CCD is designed to handle.", { bodySize: 13 });
  foot(s, "scripts/42_wm3_driver2_grpo.py, 43_wm3_driver2_execute.py · round-20 agent, simulator");
}
{
  const s = content("Driver market · bigger policies", "50 to 100 times more weights did not help: 0.6M, 30M and 60M policies",
    "Gain of the 25% of drivers on the agent over taking the first ride after 30 training rounds, 12 held-out starts, mean ± standard error: SF +0.887 ± .095 / +0.644 ± .055 / +0.902 ± .071, Pune +0.067 / +0.057 / +0.036. Large policies collapsed twice at learning rate 3e-4: GRPO tries every action, so near-impossible actions entered the PPO sum with an unbounded ratio; fixed with a log-ratio clamp and dual clipping, then a per-round KL limit and learning rate 1e-4 to 2e-4.");
  const L = ["0.6M", "30M", "60M"];
  claim(s, 0.6, 1.75, 6.0, "SF: gain over taking the first ride (net per hour)");
  bars(s, 0.6, 2.15, 6.0, 2.8, L, [["SF", [0.887, 0.644, 0.902]]], { fmt: "+0.00", colors: [BLUE] });
  claim(s, 6.75, 1.75, 5.95, "Pune: gain over taking the first ride (net per hour)");
  bars(s, 6.75, 2.15, 5.95, 2.8, L, [["Pune", [0.067, 0.057, 0.036]]], { fmt: "+0.000", colors: [ORANGE] });
  card(s, 0.6, 5.15, 6.0, 1.5, "Fixes needed to train large policies", "Bounded update (log-ratio ±20, dual clip c = 3); a limit on how far each round may move the policy; out-of-memory retries.", { bodySize: 13 });
  card(s, 6.75, 5.15, 5.95, 1.5, "Why size did not help", "All three saw the same inputs (16 numbers per ride, 9 per move, 19 about the driver). A bigger model had nothing new to learn from.", { bodySize: 13, dark: true });
  foot(s, "scripts/45, 46 · outputs/wm3/stage7b · differences between sizes are within noise");
}
{
  const s = content("Driver market · why drivers still take the first rider", "Waiting rarely pays, and the policy cannot see when it would",
    "Even in the tuned market, menus hold 1.5 to 3 rides, declining always cost 0.13 to 0.57 fares, and after training the first ride is still taken 57 to 91% of the time. A real driver decides to wait from things the policy never saw: a demand forecast, how many drivers compete nearby, time left in the shift, its own recent luck. So the next step: a larger policy with a richer, more realistic view.");
  const reasons = [["Waiting costs", "a declined ride is gone; idle minutes earn nothing; declining cost 0.13–0.57 fares"],
    ["Few real alternatives", "1.5–3 rides per menu, and the next menu may be worse"], ["Blind to the future", "no forecast, no view of nearby competition, no shift clock"]];
  reasons.forEach(([h, b], i) => card(s, 0.6, 1.8 + i * 1.6, 5.4, 1.45, h, b, { bodySize: 13 }));
  table(s, [["What the policy sees", "v2 (0.6M–60M)", "v3 (105M)"], ["Per ride option", "16 numbers", "+8: forecast and idle drivers at drop-off, surge, pay per km, rider wait, shift time left, near home, vs menu best"],
    ["Per move", "9", "+3: forecast and idle drivers at target, gap vs here"], ["Driver", "19", "+16: time, weekday, next menu, earnings rate, time since trip, acceptance, recent declines/moves, nearby idle and riders, forecast"],
    ["Local heat map", "—", "12 nearest zones × 10: travel time, riders, demand per driver, idle, forecast, surge, time home"]],
    { x: 6.3, y: 1.8, w: 6.4, colW: [1.5, 1.2, 3.7], fontSize: 11.5, rowH: 0.62 });
  foot(s, "world/wm3/drivers2.py (feature version 3)");
}
// v3 placeholder: design
{
  const s = content("Realistic drivers · the 105M policy", "A 105M-weight driver policy that sees what a real driver's app and experience show",
    "Architecture of the v3 policy. It is the last model step before the evaluations. Training runs on a shared A100 server GPU within an 8 to 10 GB budget; the round-0 evaluation alone took 3 hours. Results will replace the placeholder on the next slide.");
  const groups = [["Driver token", "time, earnings rate, acceptance, recent declines, nearby idle drivers and riders, forecast"], ["6 option tokens", "pay, pickup, trip, drop-off demand and competition, surge, shift time left"],
    ["3 move tokens", "busy nearby zones: forecast, idle drivers, gap vs here"], ["12 zone tokens", "local heat map: riders, drivers, forecast, surge, time home"]];
  groups.forEach(([h, b], i) => card(s, 0.6, 1.75 + i * 1.05, 4.1, 0.95, h, b, { headSize: 14, bodySize: 11.5 }));
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 5.2, y: 2.3, w: 3.0, h: 3.3, rectRadius: 0.08, fill: { color: NAVY }, line: { color: NAVY } });
  txt(s, "Transformer", { x: 5.4, y: 2.5, w: 2.6, h: 0.4, fontSize: 18, bold: true, color: WHITE });
  txt(s, "width 1024 · 8 layers · 16 heads\n105.1M weights\nself-attention over all tokens\ntrained with GRPO in the world model", { x: 5.4, y: 3.0, w: 2.6, h: 2.4, fontSize: 13, color: "D6DCE8" });
  arrow(s, 4.75, 3.95, 5.18, 3.95, { color: ORANGE, width: 2.5 });
  arrow(s, 8.22, 3.95, 8.65, 3.95, { color: ORANGE, width: 2.5 });
  card(s, 8.7, 2.3, 4.0, 3.3, "Action each decision", "wait\ntake one of 6 rides\ndrive to one of 3 busy zones\n\nAim: the driver's own utility over 45 imagined minutes (income target, cost, pull home).", { bodySize: 13 });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 6.1, w: 12.1, h: 0.7, rectRadius: 0.06, fill: { color: "FBF3EE" }, line: { color: ORANGE, width: 1.25, dashType: "dash" } });
  txt(s, [{ text: "IN PROGRESS   ", options: { bold: true, color: ORANGE, charSpacing: 1.5, fontSize: 11 } },
    { text: "Status (Dec 4): rounds 0, 10 and 20 evaluated (next slide); rounds 21–30 running on a shared A100", options: { bold: true, color: NAVY } }],
    { x: 0.8, y: 6.15, w: 11.7, h: 0.6, fontSize: 13, valign: "middle" });
  foot(s, "world/wm3/drivers2.py DriverPolicy3 · scripts/42 --feat 3 · outputs/wm3/stage7b/logs/run_v3.sh");
}
{
  const s = content("Realistic drivers · results so far", "By round 20 the 105M policy beats 'take the first ride', but learns far slower than the 0.6M policy",
    "Same protocol at every round: 25% of drivers on the agent vs the same drivers taking the first ride, 12 held-out starts per city, mean gain in net pay per online hour. 105M v3: round 0 SF -0.083, Pune -0.012; round 10 SF -0.042, Pune -0.007; round 20 SF +0.177 +- 0.041 (11 of 12 starts positive), Pune +0.016 +- 0.005 (9 of 12). The 0.6M v2 policy at the same rounds: SF -0.044, +0.396, +0.878; Pune -0.007, +0.036, +0.069. So at round 20 the 105M policy has a fifth of the 0.6M gain in SF and a quarter in Pune. Rounds take 1.5 to 3 hours on the shared A100 (out-of-memory restarts when other jobs fill the GPU); rounds 21-30 are running. Whether the richer view pays off is not yet answered: the larger model may simply need more rounds, and the ablation with v3 inputs on the 0.6M policy is still to run.");
  claim(s, 0.6, 1.7, 6.0, "SF: gain over taking the first ride, by training round");
  lines(s, 0.6, 2.05, 6.0, 3.0, ["round 0", "round 10", "round 20"], [["0.6M (v2)", [-0.044, 0.396, 0.878]], ["105M (v3)", [-0.083, -0.042, 0.177]]],
    { fmt: "0.0", colors: [MUTED, BLUE], min: -0.2 });
  claim(s, 6.75, 1.7, 5.95, "Pune: gain over taking the first ride, by training round");
  lines(s, 6.75, 2.05, 5.95, 3.0, ["round 0", "round 10", "round 20"], [["0.6M (v2)", [-0.007, 0.036, 0.069]], ["105M (v3)", [-0.012, -0.007, 0.016]]],
    { fmt: "0.00", colors: [MUTED, ORANGE], min: -0.02 });
  stat(s, 0.6, 5.3, 2.9, "+0.18", "105M round 20, SF (11 of 12 starts); 0.6M: +0.88", BLUE);
  stat(s, 3.7, 5.3, 2.9, "+0.016", "105M round 20, Pune (9 of 12 starts); 0.6M: +0.069", ORANGE);
  card(s, 6.75, 5.25, 5.95, 1.45, "Status (Dec 4)", "Rounds 21–30 running (1.5–3 h per round on a shared GPU). Open question: does the richer view need more rounds, or does it not help? Next: v3 inputs on the 0.6M policy.", { bodySize: 12.5, dark: true });
  foot(s, "outputs/wm3/stage7b/eval_drv3_100m.csv, eval_drv2_d3.csv · 12 held-out starts per city · mean net pay per online hour");
}

// ================================================================== EVALS
section("New cities: New York and Chicago");
divider("05", "Both solutions in New York and Chicago", "Two new cities built from real ride-hail trips, then the same tests: CCD seasons, and the driver agent trained in a world model that has learned the new cities",
  "Requested by the supervisor: test both algorithms on New York and Chicago data. Nothing in either method was tuned for these cities; the world model was fine-tuned on their simulator logs, as it was for SF and Pune.");
{
  const s = content("New cities · the data", "Manhattan and Chicago: real road maps and the real ride-hail trips of March 2025",
    "Demand replays the observed trips for every (weekday, hour, origin zone, destination zone), with 2% smoothing by a gravity model so empty cells are not impossible. New York: NYC TLC high-volume for-hire trips (Uber and Lyft), March 2025, 5.15 million trips inside Manhattan, about 168 thousand on a Wednesday; 32% of Manhattan pickups leave the borough and go to gateways (airports, New Jersey, Bronx). Chicago: City of Chicago transportation network trips, 3-30 March 2025, 7.26 million trips, about 191 thousand on a Wednesday; 10.5% leave the city. Road maps from OpenStreetMap, congestion calibrated as for SF. Fleet size chosen so that day 1 serves about 82% of riders with about 4 minutes of wait, close to SF and Pune. Tariffs are estimates of local Uber fares.");
  img(s, "fig_cities.png", 0.5, 1.65, 6.9, 5.2, "Manhattan and Chicago road networks over real ride-hail pickup density");
  card(s, 7.7, 1.75, 5.0, 1.55, "New York (Manhattan)", "4,546 junctions · 87 zones · 2,700 drivers\nNYC TLC Uber/Lyft trips, March 2025: 5.15 M inside Manhattan; 32% leave it", { bodySize: 12.5 });
  card(s, 7.7, 3.45, 5.0, 1.55, "Chicago", "29,559 junctions · 134 zones · 2,200 drivers\nCity of Chicago ride-hail trips, 3–30 March 2025: 7.26 M; 10.5% leave the city", { bodySize: 12.5 });
  card(s, 7.7, 5.15, 5.0, 1.55, "Demand = the observed trips", "Each weekday hour replays the real origin → destination counts (98%), with 2% gravity smoothing. Day 1: ~82% of riders served, ~4 min wait.", { bodySize: 12.5, dark: true });
  foot(s, "scripts/51_od_prepare.py · world/hd/demand.py ODDemand · world/cities.py nyc_hd, chi_hd · slides/figures/make_city_maps.py");
}
{
  const s = content("New cities · CCD", "CCD works unchanged in the new cities: queue-jumping −79% in New York and −87% in Chicago",
    "Same protocol as SF and Pune: held-out seeds 21-23, 7-day seasons from 3 March 2025 with driver churn, paired by seed with the nearest-driver rule; delta = 60 s. Queue-jumping (envy) per driver-hour: New York 0.794 -> 0.164 (-79%), Chicago 0.640 -> 0.081 (-87%); lower on 21 of 21 seed-days in both cities. Riders served -0.5 / -0.2 points; rider wait +0.16 min (9 s) / +0.10 min (6 s). Lowest-10% net pay per hour +4.8% New York (higher on 17 of 21 days), +15.5% Chicago (21 of 21). The queue (longest-waiting-first) again removes envy but loses 6-7 points of riders served and adds 2.2 minutes of wait.");
  const L = ["Nearest driver", "CCD 30 s", "CCD 60 s", "Queue"];
  const cw = 5.95, ch = 2.2;
  claim(s, 0.6, 1.7, cw, "Queue-jumping per driver-hour: −79% NYC, −87% Chicago");
  bars(s, 0.6, 2.05, cw, ch, L, [["New York", [0.794, 0.355, 0.164, 0.005]], ["Chicago", [0.640, 0.215, 0.081, 0.013]]]);
  claim(s, 6.75, 1.7, cw, "Rider wait (min): +9 s NYC, +6 s Chicago; the queue adds 2.2 min");
  bars(s, 6.75, 2.05, cw, ch, L, [["New York", [3.77, 3.86, 3.93, 6.16]], ["Chicago", [4.16, 4.20, 4.25, 6.34]]]);
  claim(s, 0.6, 4.4, cw, "Riders served (%): −0.5 / −0.2 points with CCD; the queue loses 6–8");
  bars(s, 0.6, 4.75, cw, ch, L, [["New York", [83.3, 82.8, 82.8, 75.8]], ["Chicago", [83.6, 83.3, 83.4, 77.0]]], { fmt: "0.0" });
  claim(s, 6.75, 4.4, cw, "Net pay per hour, lowest-earning 10%: +4.8% NYC, +15.5% Chicago");
  bars(s, 6.75, 4.75, cw, ch, L, [["New York", [12.38, 12.82, 12.95, 12.11]], ["Chicago", [5.99, 6.82, 6.87, 6.77]]], { fmt: "0.0" });
  foot(s, "outputs/ccd/{nyc_hd,chi_hd} · seeds 21–23 × 7 days, paired by seed · envy lower on 21 of 21 seed-days in both cities");
}
{
  const s = content("New cities · driver agents", "The 0.6M driver agent, trained in the world model, beats 'take the first ride' on unseen New York and Chicago days",
    "Pipeline, as for SF and Pune: 72 simulator days per city -> world model fine-tuned on all four cities (10,000 steps; the new cities' errors land in the SF-Pune range) -> 0.6M policy trained by GRPO for 20 rounds in imagination, same market (half the idle drivers log off, demand x3, per-trip pay scaled to each city's fares). Imagined, 12 held-out starts: round 0 NYC -0.058 / Chicago -0.041; round 10 +0.289 / +0.250; round 20 +0.374 +- 0.023 / +0.293 +- 0.025, 12 of 12 starts. Simulator, 6 unseen test days per city, 2 hours: the 25% of drivers on the agent earn NYC +0.280 +- 0.029 (+14%) and Chicago +0.194 +- 0.042 (+9%) more per online hour than the same drivers taking the first ride, on 6 of 6 days; other drivers lose 0.03 / 0.02. With every driver on the agent, pickups NYC 2209 -> 2463 (+11.5%), Chicago 1808 -> 1975 (+9%), at +0.2 / +0.4 min of rider wait. As in SF, imagination slightly overstates the gain (+0.37 vs +0.28 in NYC).");
  claim(s, 0.6, 1.7, 6.0, "Gain over taking the first ride, in imagination, by round");
  lines(s, 0.6, 2.05, 6.0, 2.6, ["round 0", "round 10", "round 20"], [["New York", [-0.058, 0.289, 0.374]], ["Chicago", [-0.041, 0.250, 0.293]]],
    { fmt: "0.0", colors: [BLUE, ORANGE], min: -0.1 });
  claim(s, 6.75, 1.7, 5.95, "In the simulator, 6 unseen days per city (2 h)");
  table(s, [["", "NYC pickups", "NYC wait", "Chicago pickups", "Chicago wait"],
    ["Single offers", "2383", "7.8 min", "1771", "8.0 min"], ["All take first", "2209", "5.4 min", "1808", "6.1 min"],
    ["All on the agent", "2463", "5.6 min", "1975", "6.5 min"]],
    { x: 6.75, y: 2.15, w: 5.95, colW: [1.75, 1.05, 1.0, 1.15, 1.0], fontSize: 12, rowH: 0.45 });
  stat(s, 6.75, 4.2, 2.9, "+14% / +9%", "agent drivers' net per hour, NYC / Chicago (6 of 6 days each)", BLUE);
  stat(s, 9.8, 4.2, 2.9, "−0.03 / −0.02", "other drivers' net per hour: the agents compete", ORANGE);
  card(s, 0.6, 4.95, 6.0, 1.75, "Same pipeline, new cities", "72 simulator days per city → world model fine-tuned on 4 cities → 0.6M policy, 20 GRPO rounds in imagination → tested in the simulator. Nothing was tuned per city except the pay scale.", { bodySize: 12.5 });
  card(s, 6.75, 5.55, 5.95, 1.15, null, "As in SF and Pune, part of the agents' gain comes from other drivers. This is the competition CCD is designed to handle.", { dark: true, bodySize: 12.5 });
  foot(s, "scripts/17, 18 (wm3_exo4), 25, 42 (drv2_nc), 43 · outputs/wm3/stage7b/eval_drv2_nc.csv · data/{nyc_hd,chi_hd}/wm3_rl/exec7b");
}

section("Evaluations");
divider("06", "Evaluations", "Is the learned model really a world model? And how do the two solutions compare on the same yardstick?",
  "Ten world-model criteria from the literature, each tested against the simulator on unseen days, followed by the joint evaluation of both solutions.");
{
  const s = content("Evaluation · 8-hour rollouts and shocks", "Stays close for 8 hours but drifts; supply shocks about right, price shocks a third of the true size",
    "960 steps on its own predictions from 06:30 on fresh seasons: error of SF pickups after 8 hours .096 against .115 for the historical average and .497 for persistence; it drifts +6 to 12% after about 3 hours, and its futures spread too little. Shocks never seen in training (SF): 60% of idle drivers logging off, pickups -102 in the simulator vs -80 predicted; prices x1.5, -84 vs -28, because training prices were mostly 1.0 to 1.3x.");
  claim(s, 0.6, 1.75, 6.0, "Error after 8 imagined hours, SF pickups (lower is better)");
  bars(s, 0.6, 2.15, 6.0, 3.0, ["World model", "Historical average", "Persistence"], [["error", [0.096, 0.115, 0.497]]], { fmt: "0.000", colors: [BLUE] });
  claim(s, 6.75, 1.75, 5.95, "Change in pickups after a shock never seen (SF)");
  bars(s, 6.75, 2.15, 5.95, 3.0, ["60% of idle drivers log off", "Prices × 1.5"], [["Simulator (truth)", [-102, -84]], ["World model", [-80, -28]]], { fmt: "0", colors: [NAVY, BLUE] });
  card(s, 0.6, 5.35, 6.0, 1.3, null, "Beats persistence on 9 of 10 quantities (SF) and 10 of 10 (Pune) after 8 h, but drifts 6–12% after ~3 h and its futures spread too little.", { bodySize: 13 });
  card(s, 6.75, 5.35, 5.95, 1.3, null, "Supply shock: right size. Price shock: right direction, a third of the size; training prices were mostly 1.0–1.3×.", { bodySize: 13 });
  foot(s, "scripts/35_wm3_long_rollout.py, 36_wm3_shock.py · outputs/wm3/stage8");
}
{
  const s = content("Evaluation · decisions", "When the world model ranks one policy above another, the simulator almost always agrees",
    "Test: 11 policies (the platform's rule and trained agents) are each scored in imagination and in the simulator on the same unseen SF days. Of the 27 pairs whose real difference is clear, 26 are ordered the same way in imagination; the correlation between imagined and real policy means is .90. Imagination overrates some policies (menus +33 imagined vs +20 real), so use it to rank, then confirm in the real city.");
  box(s, 0.6, 2.2, 2.6, 1.6, "11 policies", "platform's rule and trained agents", { bs: 12.5 });
  arrow(s, 3.22, 2.6, 3.75, 2.15, { color: ORANGE, width: 2 });
  arrow(s, 3.22, 3.4, 3.75, 3.85, { color: ORANGE, width: 2 });
  box(s, 3.8, 1.95, 2.6, 0.7, "Score in imagination", null, { dark: true });
  box(s, 3.8, 3.35, 2.6, 0.7, "Score in the simulator", null);
  arrow(s, 6.42, 2.35, 6.95, 2.8, { color: ORANGE, width: 2 });
  arrow(s, 6.42, 3.7, 6.95, 3.25, { color: ORANGE, width: 2 });
  box(s, 7.0, 2.2, 2.0, 1.6, "Same order?", "every pair of policies", { bs: 12.5 });
  stat(s, 9.5, 1.85, 3.2, "26 of 27", "clearly different policy pairs ranked as the real city ranks them (SF)", GREEN);
  stat(s, 9.5, 3.3, 3.2, "r .90", "imagined vs real policy means");
  card(s, 0.6, 4.75, 12.1, 1.85, "How to use it", "Imagination is right about which decision is better, but not always by how much (menus: +33 imagined vs +20 real). Rank candidate policies in imagination, then confirm the winner in the real city.", { bodySize: 14 });
  foot(s, "scripts/37_wm3_scorecard.py · 20 unseen SF days per policy");
}
{
  const s = content("Evaluation · the scorecard", "Ten world-model criteria: five met, four partly, one not met",
    "Each criterion is tested against the simulator on unseen days. Knowledge transfer means the agent built on the pretrained world model learned decisions far better than the same network from random weights. Uncertainty is the one criterion not met: the imagined futures spread too little.");
  const rows = [["State", "met", "every driver, rider, road; 99.99% match"], ["Next 30 s", "met", "beats historical rates on 11/12 (SF), 12/12 (Pune) events"],
    ["Actions", "met", "order effects r .93 / .97"], ["Decisions", "met", "26 of 27 policy pairs ranked right"], ["Knowledge transfer", "met", "pretrained agent +10 reward vs scratch"],
    ["8-hour rollouts", "partly", "beats persistence, drifts after ~3 h"], ["What-if shocks", "partly", "supply right size; price a third"],
    ["Generalise", "partly", "unseen days and seasons: yes; new city: not tested"], ["How much is learned", "partly", "people and demand learned; driving coded"],
    ["Uncertainty", "not met", "truth inside the imagined range 51% / 33% (ideal 78%)"]];
  const col = { met: GREEN, partly: ORANGE, "not met": "B91C1C" };
  rows.forEach(([c, v, e], i) => {
    const x = 0.6 + (i >= 5 ? 6.15 : 0), y = 1.8 + (i % 5) * 0.98;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 5.95, h: 0.85, rectRadius: 0.05, fill: { color: CARD }, line: { color: LINE, width: 0.75 } });
    chip(s, x + 0.12, y + 0.2, 1.05, 0.45, v, col[v], WHITE, 12);
    txt(s, c, { x: x + 1.35, y: y + 0.08, w: 4.5, h: 0.35, fontSize: 14, bold: true, color: NAVY });
    txt(s, e, { x: x + 1.35, y: y + 0.43, w: 4.5, h: 0.35, fontSize: 12, color: INK2 });
  });
  foot(s, "outputs/wm3/stage8/37_scorecard.json · verdict: a hybrid world model, close; not met: uncertainty");
}
{
  const s = content("Evaluation · comparing both solutions", "CCD, the driver agents and the nearest-driver rule side by side",
    "What exists so far for each solution, and where they are not yet comparable. Values are SF / Pune. The 0.6M agent column comes from the demand x3 menu market, single days; its envy, fairness and quit metrics were not measured.");
  table(s, [["Metric (season, held-out seeds)", "Nearest driver", "CCD (δ = 60 s)", "Driver agents (0.6M)", "Driver agents (105M v3)"],
    ["Riders served", "baseline", "−0.2 / −0.1 pts (SF / Pune)", "pickups +12% / +5% (all drivers on it)", "simulator test after round 30"],
    ["Rider wait", "baseline", "+0.23 / +0.09 min", "+0.3 to 0.45 min", "—"],
    ["Envy events per driver-hour", "1.20 / 0.32", "−80% / −73%", "not measured", "—"],
    ["Net per hour", "baseline", "lowest 10%: +7.8% / +12.9%", "agents +16% / +11%; others −0.11 (SF)", "round 20 (imagined): +0.18 / +0.02"],
    ["Fairness of income (Jain, Gini)", "baseline", "Jain +.015 / +.013", "not measured", "—"],
    ["Drivers quitting over the season", "baseline", "+0.2 / −0.8 (n.s.)", "single days: no seasons", "—"]],
    { x: 0.6, y: 1.75, w: 12.1, colW: [3.1, 2.0, 2.3, 2.5, 2.2], fontSize: 12.5, rowH: 0.45 });
  card(s, 0.6, 5.3, 12.1, 1.45, "Not yet directly comparable", "CCD was tested in 7-day seasons of the normal market (seeds 21–23); the driver agents on single unseen days of the demand × 3 menu market. Both also work in New York and Chicago (CCD envy −79% / −87%; agents +14% / +9%). Next: run the agents through the same season harness (envy, lowest-10% income, quits).", { bodySize: 13 });
  foot(s, "outputs/ccd/ccd_report.html · outputs/wm3/stage7b");
}

// ================================================================== CLOSING
section("Closing");
{
  const s = content("What is new", "What this semester contributes",
    "The simulator and the learning methods (transformers, GRPO) are existing tools. The claims are the CCD algorithm and its happiness measurement, and the entity-level hybrid world model with decisions trained in imagination and verified in the simulator, including the market redesign that made driver choice matter.");
  card(s, 0.6, 1.8, 6.0, 4.8, "A · Contest-Credit Dispatch (new algorithm)", null);
  bullets(s, ["Contests: interchangeable drivers defined from each rider's own pickup slack; a hard per-ride bound on rider cost, zero after 5 min",
    "Priority by a free clock that is kept through rejections and repositioning: together with contests, this gives all of the effect in ablations",
    "Ablations show that zero-sum credits and value allocation make no measurable difference",
    "Driver-centred measurement: envy, skipped-closer and waiting events, identical for all policies, in seasons with churn",
    "Holds in four cities: envy −80% SF, −73% Pune, −79% New York, −87% Chicago"],
    { x: 0.85, y: 2.4, w: 5.55, h: 4.1, fontSize: 13.5 });
  card(s, 6.75, 1.8, 5.95, 4.8, "B · Learned world model and agents", null);
  bullets(s, ["Entity-level hybrid world model of a ride city: learned people and demand, coded mechanics; responds to orders at the right size",
    "Decisions trained in imagination and verified in the simulator: repositioning, matching, driver agents",
    "A market design where driver choice matters, and agents that beat 'take the first ride' on unseen days in SF, Pune, New York and Chicago",
    "Driver-policy scaling study (0.6M to 105M) and the training fixes it required"],
    { x: 7.0, y: 2.4, w: 5.5, h: 4.1, fontSize: 13.5 });
}
{
  const s = content("Next steps", "From here to the final evaluation",
    "Ordered by what the semester evaluation needs first: finish the CCD seasons and the 105M run, then compare both on one yardstick, then fix the world model's known gaps.");
  table(s, [["#", "Step", "Why"], ["1", "Simplify CCD to contests + free clock; test credits where contests repeat more", "Ablations: credits and value allocation added nothing measurable"],
    ["2", "Finish the 105M v3 driver policy (round 20 of 30: +0.18 SF); simulator test; v3 inputs on 0.6M", "Does the richer input help drivers learn when to wait, or does it just need more rounds?"],
    ["3", "Joint evaluation: CCD vs driver agents vs nearest driver", "One yardstick for both solutions"],
    ["4", "CCD inside the world model: train drivers against CCD", "How drivers adapt when competition is settled fairly"],
    ["5", "Day-level hidden factor; demand that stops reading its own imagined requests", "World model: spread of futures and drift"],
    ["6", "Randomised-price training days; a city never seen", "World model: price shocks and generalisation"]],
    { x: 0.6, y: 1.8, w: 12.1, colW: [0.5, 6.4, 5.2], fontSize: 13, rowH: 0.55 });
  foot(s, "outputs/ccd/ALGORITHM.md · outputs/wm3/STEPS.md");
}
{
  const s = pres.addSlide({ masterName: "COVER", sectionTitle: SEC });
  s.addImage({ path: path.join(IMG, "map.jpg"), x: 6.4, y: 0, w: 6.93, h: 7.5, sizing: { type: "cover", w: 6.93, h: 7.5 }, transparency: 55, altText: "Road networks" });
  txt(s, "Thank you", { x: 0.7, y: 2.3, w: 5.6, h: 1.0, fontSize: 40, bold: true, color: WHITE });
  txt(s, "A deterministic rule that settles driver competition with a bounded rider cost, and a learned world model used to train the platform's and drivers' decisions, both tested in a simulated city on real roads.",
    { x: 0.7, y: 3.45, w: 5.4, h: 1.6, fontSize: 16, color: "D6DCE8" });
  txt(s, "github.com/daksh1053/ride_world · Questions?", { x: 0.7, y: 6.4, w: 6, h: 0.4, fontSize: 14, color: PEACH, bold: true });
}

// pptxgenjs writes chart categories as a one-level <c:multiLvlStrRef>; Google Slides cannot read that
// and shows 1, 2, 3 ... on the axis. Rewrite it as the plain <c:strRef> every viewer reads.
async function flatCategories(file) {
  const JSZip = require("jszip");
  const zip = await JSZip.loadAsync(fs.readFileSync(file));
  let n = 0;
  for (const name of Object.keys(zip.files).filter((f) => /^ppt\/charts\/chart\d+\.xml$/.test(f))) {
    const xml = await zip.file(name).async("string");
    const out = xml.replace(/<c:multiLvlStrRef>([\s\S]*?)<\/c:multiLvlStrRef>/g, (m, inner) => {
      const f = (inner.match(/<c:f>[\s\S]*?<\/c:f>/) || [""])[0];
      const cnt = (inner.match(/<c:ptCount[^>]*\/>/) || [""])[0];
      const lvls = inner.match(/<c:lvl>[\s\S]*?<\/c:lvl>/g) || [];
      if (lvls.length !== 1) return m;
      n++;
      return `<c:strRef>${f}<c:strCache>${cnt}${lvls[0].replace(/<\/?c:lvl>/g, "")}</c:strCache></c:strRef>`;
    });
    if (out !== xml) zip.file(name, out);
  }
  const flat = new JSZip();   // files only: folder entries break cloud viewers (zip.remove(dir) would drop its files)
  for (const [name, e] of Object.entries(zip.files)) if (!e.dir) flat.file(name, await e.async("nodebuffer"), { createFolders: false });
  fs.writeFileSync(file, await flat.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log(`flattened ${n} category lists`);
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  await flatCategories(OUT);
  console.log("wrote", OUT);
})();
