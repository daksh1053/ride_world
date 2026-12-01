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

// ================================================================== OPENING
section("Opening");
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: SEC });
  s.addImage({ path: path.join(IMG, "map.jpg"), x: 6.4, y: 0, w: 6.93, h: 7.5, sizing: { type: "cover", w: 6.93, h: 7.5 },
    transparency: 55, altText: "Road networks of the simulated cities" });
  txt(s, "B.TECH PROJECT · SEMESTER 1 EVALUATION", { x: 0.7, y: 0.7, w: 6, h: 0.35, fontSize: 12, bold: true, color: PEACH, charSpacing: 1.5 });
  txt(s, "Fair dispatch for competing ride-hailing drivers", { x: 0.7, y: 1.9, w: 5.9, h: 1.9, fontSize: 38, bold: true, color: WHITE, fontFace: FONT });
  txt(s, "A deterministic matching rule, and a learned world model of the city in which platform and drivers learn to decide",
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
  txt(s, "Gap: a dispatch rule that settles competition between drivers explicitly, with a hard bound on what each rider gives up, and a way to test such rules (and learned ones) in a faithful city.",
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
    "Priority by waiting time and owed value", "Hard bound on each rider's extra pickup", "New: what we can claim"],
    { x: 0.85, y: 2.7, w: 3.45, h: 3.5, fontSize: 14 });
  // middle
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 4.95, y: 2.35, w: 3.45, h: 3.5, rectRadius: 0.08, fill: { color: NAVY }, line: { color: NAVY } });
  txt(s, "Ride World simulator", { x: 5.15, y: 2.55, w: 3.05, h: 0.4, fontSize: 17, bold: true, color: WHITE });
  txt(s, "San Francisco and Pune on real roads · people with hidden habits · offers, rejections, cancellations · 7–14 day seasons where drivers quit",
    { x: 5.15, y: 3.05, w: 3.05, h: 1.6, fontSize: 13, color: "D6DCE8" });
  txt(s, "The referee: every method is run here", { x: 5.15, y: 4.95, w: 3.05, h: 0.6, fontSize: 13, bold: true, color: PEACH });
  arrow(s, 4.5, 4.1, 4.93, 4.1, { color: ORANGE, width: 2.5 });
  arrow(s, 8.85, 4.1, 8.42, 4.1, { color: BLUE, width: 2.5 });
  // B
  card(s, 8.85, 1.8, 3.9, 4.6, null, null, { fill: CARD });
  chip(s, 9.1, 2.0, 0.7, 0.45, "B", BLUE, WHITE, 16);
  txt(s, "Learned world model", { x: 9.95, y: 2.02, w: 2.7, h: 0.45, fontSize: 17, bold: true, color: NAVY });
  bullets(s, ["Learn pΘ(future | now, actions) from logs", "Every driver, rider and road as a token",
    "Train platform and driver agents inside it", "Carry them out in the simulator", "Story: three model generations"],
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
  const s = content("CCD · first results (one SF day, tuning seed)", "One knob trades a few seconds of rider wait for far less queue-jumping",
    "Preliminary: one San Francisco day on the tuning seed. With 30 s of slack, envy halves for about 5 seconds of extra rider wait; with 60 s it falls by about 80% for about 15 seconds. Riders served stay at 90%. Longest-waiting-first removes envy but loses 9 points of riders served and doubles waits. The held-out seasons on the next slide replace these numbers.");
  const cats = ["Nearest", "CCD 0 s", "CCD 30 s", "CCD 60 s", "CCD 90 s", "Queue"];
  const chartBase = (title) => ({ x: 0, y: 0, w: 0, h: 0, showTitle: true, title, titleFontSize: 13, titleColor: NAVY, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelColor: INK2, dataLabelFontFace: "+mn-lt",
    catAxisLabelColor: INK2, catAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false, barGapWidthPct: 45 });
  s.addChart(pres.charts.BAR, [{ name: "Envy events per driver-hour", labels: cats, values: [0.99, 0.94, 0.47, 0.21, 0.13, 0.0] }],
    Object.assign(chartBase("Envy events per driver-hour (lower is better)"), { x: 0.6, y: 1.75, w: 6.0, h: 3.3, chartColors: [ORANGE], dataLabelFormatCode: "0.00" }));
  s.addChart(pres.charts.BAR, [{ name: "Rider wait (min)", labels: cats, values: [2.90, 2.92, 2.98, 3.13, 3.36, 5.82] }],
    Object.assign(chartBase("Rider wait to pickup, minutes (lower is better)"), { x: 6.7, y: 1.75, w: 6.0, h: 3.3, chartColors: [BLUE], dataLabelFormatCode: "0.00" }));
  table(s, [["", "Nearest", "CCD 0 s", "CCD 30 s", "CCD 60 s", "CCD 90 s", "Queue"],
    ["Riders served", ".903", ".902", ".903", ".904", ".902", ".815"],
    ["Net/h, lowest 10%", "6.18", "6.59", "7.41", "6.82", "7.64", "7.01"],
    ["Jain fairness of income", ".866", ".866", ".878", ".877", ".886", ".899"]],
    { x: 0.6, y: 5.2, w: 12.1, colW: [2.5, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6], fontSize: 12, rowH: 0.36 });
  foot(s, "outputs/ccd/test/sf_*.csv · preliminary, one day; the season results follow");
}
{
  const s = content("CCD · held-out evaluation", "Seven-day seasons: envy falls 73–80% for 5–14 s of rider wait",
    "Held-out seeds 21-23, 7-day seasons with driver churn, paired by seed against the nearest-driver rule (same people, same demand). Differences are means over 3 seeds; all CCD differences in envy, wait, lowest-10% income, Jain and Gini are beyond 2 standard errors. CCD with 60 s slack: envy -80% SF, -73% Pune; rider wait +0.23 min SF, +0.09 min Pune; riders served unchanged (-0.2 / -0.1 points); lowest-10% net per hour +7.8% SF, +12.9% Pune. The closer-driver-skipped count is exactly zero by construction. Quits: SF +0.2 +- 0.1 drivers (of 1300, not significant), Pune -0.8 +- 0.5. Longest-waiting-first removes envy but loses 8 (SF) to 22 (Pune) points of riders served and lowers Pune's lowest incomes by a third; Pune quits nearly double.");
  img(s, "50_frontier.png", 0.45, 1.65, 6.75, 5.2, "Frontier: rider wait vs envy and vs lowest-10% income, SF and Pune");
  table(s, [["Change vs nearest", "SF 30 s", "SF 60 s", "SF queue", "Pune 30 s", "Pune 60 s", "Pune queue"],
    ["Envy / driver-hour", "−51%", "−80%", "−100%", "−46%", "−73%", "−91%"],
    ["Rider wait (min)", "+0.06", "+0.23", "+2.57", "+0.02", "+0.09", "+3.57"],
    ["Riders served (pts)", "−0.1", "−0.2", "−7.7", "0.0", "−0.1", "−22.0"],
    ["Net/h, lowest 10%", "+4.6%", "+7.8%", "−0.4%", "+8.7%", "+12.9%", "−32%"],
    ["Jain (income)", "+.010", "+.015", "+.022", "+.009", "+.013", "−.075"],
    ["Gini (net pay)", "−.006", "−.009", "−.011", "−.006", "−.009", "+.042"],
    ["Closer driver skipped / h", "0", "0", "14.3", "0", "0", "11.0"],
    ["Quits over 7 days", "+0.4", "+0.2", "+0.9", "−0.8", "−0.8", "+23.7"]],
    { x: 7.3, y: 1.75, w: 5.45, colW: [1.55, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65], fontSize: 9.5, rowH: 0.34 });
  card(s, 7.3, 5.15, 5.45, 1.55, "Reading", "CCD keeps riders served and moves along a steep frontier: most of the envy goes for seconds of wait, and the lowest earners gain. The queue reaches zero envy only by giving up riders.", { bodySize: 11.5, dark: true });
  foot(s, "outputs/ccd/50_summary.csv, 50_frontier.png · seeds 21–23 × 7 days, paired by seed · nearest-driver base: envy 1.20 (SF) / 0.32 (Pune) per driver-hour");
}
{
  const s = content("CCD · over the season", "The gains hold every day, and the driver pool does not shrink",
    "Daily means over 3 held-out seeds. Envy under the nearest-driver rule rises during the week as the pool grows; CCD stays flat and low. The lowest-10% income line is above the baseline on every day in both cities. Riders served overlap with the baseline; the queue sits 7-22 points lower. Pune's pool ends larger under CCD 60 s than under the baseline.");
  img(s, "50_season.png", 0.6, 1.7, 12.1, 3.65, "Envy, lowest-10% income, riders served and driver pool by day, SF and Pune");
  placeholder(s, 0.6, 5.45, 12.1, 1.4, "Ablations: which part helps", "No value allocation, no credits, credits only, preference filter, slack 0/90/180 s (vs full CCD) — 42 seasons still running");
  foot(s, "outputs/ccd/50_season.png");
}

// ================================================================== SOLUTION B
section("Solution B: world model");
divider("03", "Solution B: a learned world model", "Learn how the city responds to decisions, then train the platform's and the drivers' decisions inside it. Three model generations, each forced by what the last could not do",
  "This section follows the project in order, with the reason for each design choice.");
{
  const s = content("World model · the objective", "Learn the distribution of the city's future given what is known now and the platform's actions",
    "A world model in the ML sense, following formulation 01: the state is every entity, and the model predicts the events that happen next, conditioned on the platform's actions. It is judged on three abilities: predict, respond to actions as the real world would, and support decisions that work in the real city.");
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.85, w: 12.1, h: 1.15, rectRadius: 0.08, fill: { color: NAVY }, line: { color: NAVY } });
  txt(s, "pΘ( future observations, events  |  everything known now,  platform actions )", { x: 0.8, y: 1.95, w: 11.7, h: 0.95, fontSize: 24, bold: true, color: WHITE, align: "center", valign: "middle" });
  [["1 · Predict", "what every driver and rider does next, and hours ahead"], ["2 · Respond", "to the platform's actions as the real city would"],
    ["3 · Decide", "train policies inside it that work in the real city"]].forEach(([h, b], i) => card(s, 0.6 + i * 4.1, 3.3, 3.9, 1.4, h, b));
  card(s, 0.6, 4.95, 12.1, 1.65, "Why a simulator first", "Real trip data (e.g. NYC taxis) has no persistent driver identities, no offers or rejections and no platform actions, and cannot replay the same morning with another decision. The simulator generates the training logs; the model never sees its code; and it is the referee for every what-if.", { bodySize: 13 });
  foot(s, "formulations/01_all_inputs_formulation.md");
}
// timeline
{
  const s = content("World model · how it evolved", "Seven steps, each one forced by what the last one could not do",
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
  card(s, 0.6, 5.0, 12.1, 1.55, "The thread", "Each failure set the next design: counts hid who responds to an order → model each person; a learned agent collapsed to 'never move' → imitate first, then RL; drivers learned 'take the first ride' → redesign the market until choosing pays → give drivers a realistic view.", { bodySize: 13 });
  foot(s, "outputs/wm2/STEPS.md, outputs/wm3/STEPS.md · scripts/01–49");
}
// WM1
{
  const s = content("World model 1 · zone counts", "Counting drivers and riders per zone: stable, but blind to actions",
    "Every 5 minutes, per zone: new requests, pickups, cancellations, idle and busy drivers, waiting riders. Best variant: a GRU that conserves the fleet and is trained on its own rollouts. Removing the platform's actions from the input barely changed the loss (.341 vs .344): it had learned the city's rhythm, not what decisions do.");
  img(s, "image-12-1.png", 0.6, 1.7, 7.3, 4.9, "Rollout error over one hour for world model 1 variants");
  table(s, [["Held-out test", "GRU", "Persistence"], ["Next 5 min, NLL", ".338", ".678"], ["1 h rollout, NLL", ".456", "1.006"], ["Actions removed", ".344", "—"]],
    { x: 8.2, y: 1.9, w: 4.5, colW: [2.1, 1.2, 1.2], fontSize: 13, rowH: 0.42 });
  card(s, 8.2, 4.0, 4.5, 2.5, "Design choice → next step", "Actions barely matter to a count model. Next: a much finer grid and a transformer with rich features, hoping action effects show up at higher resolution.", { bodySize: 13 });
  foot(s, "world/wm_models.py, scripts/06_wm_experiments.py · 15 cities, 405 simulated days");
}
// WM2 + wall
{
  const s = content("World model 2 · the wall", "A 64 × 64 grid transformer: sharp for 20 minutes, but orders barely register",
    "22 channels per grid cell, one spatio-temporal transformer for both cities. Next 5 min NLL .095 vs climatology .115 in SF. The test: the simulator replays the same morning with and without an order of 40 (SF) or 80 (Pune) drivers. The best model puts the effect in the right cells but about ten times too small. Reason: 30% of orders are declined and who follows is a hidden trait of each driver; a count per cell cannot know it.");
  img(s, "image-14-1.png", 0.6, 1.7, 7.0, 5.0, "Effect of a repositioning order in the simulator vs grid models");
  card(s, 7.9, 1.8, 4.8, 1.5, "It learned the city", "Next 5 min: .095 vs .115 (climatology) SF. Congestion readable from its state (R² .70–.77).", { bodySize: 13 });
  card(s, 7.9, 3.45, 4.8, 1.5, "But not the actions", "Pune: +4 drivers at the target vs +40 in reality. Planning with it never beat simple rules.", { bodySize: 13 });
  card(s, 7.9, 5.1, 4.8, 1.5, "Why → the pivot", "The effect depends on which individual responds. Model each person, not each square.", { dark: true, bodySize: 13 });
  foot(s, "world/wm2/, scripts/11–14 · outputs/wm2/step4d_cf2/13_cf_eval.png");
}
// WM3 state
{
  const s = content("World model 3 · the state", "The whole city rebuilt every 30 seconds: every driver, rider and road",
    "Each driver: exact position on a road, status, current leg, today's trips and income, offers and orders received. Each open request, each zone, the travel time of every road. Rebuilt from the logs in 2 to 5 seconds per day. Hidden traits show up in history: a driver's past acceptance share correlates with the hidden trait (r .51 SF, .44 Pune).");
  img(s, "image-17-1.png", 0.6, 1.7, 7.6, 5.0, "San Francisco at 08:00, every driver on its road");
  stat(s, 8.6, 1.9, 4, "99.99%", "drivers in the same zone as the simulator's own count");
  stat(s, 8.6, 3.35, 4, "69 / 113", "events to predict per 30 s step, SF / Pune");
  card(s, 8.6, 4.8, 4.1, 1.8, "Design choice", "Use only what the platform had received by that moment (delayed telemetry), so the model never sees the future.", { bodySize: 13 });
  foot(s, "world/wm3/state.py, scripts/16_wm3_world.py");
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
  const s = content("World model 3 · next 30 s, and four silent bugs", "It beats each person's historical rate, once four label leaks were fixed",
    "11 of 12 event heads beat historical rate tables in SF and 12 of 12 in Pune, and probabilities are calibrated. Each bug was found by a check against the simulator, not by the training loss. The first two are leaks from how data is logged; the last two only appear when comparing two imagined futures that differ by one action.");
  table(s, [["Test NLL (lower is better)", "SF model", "rates", "Pune model", "rates"], ["Answer to an offer", ".533", ".552", ".616", ".652"],
    ["Where it repositions", ".22", "3.29", ".83", "3.81"], ["Rider cancels", ".0332", ".0360", ".0365", ".0474"], ["New requests", ".105", ".109", ".231", ".239"]],
    { x: 0.6, y: 1.8, w: 6.0, colW: [2.2, 0.95, 0.95, 0.95, 0.95], fontSize: 12.5, rowH: 0.42 });
  const bugs = [["The price leaked the answer", "Surged quote stored only if accepted → every request now carries the pre-surge quote"],
    ["Drivers froze before cancels", "Cut-off legs looked like parked drivers → re-route the cut legs"],
    ["One dice for the whole city", "Two futures drew unrelated luck (±45 pickups) → a random number per entity (noise 3)"],
    ["Demand watched the drivers", "Moving drivers invented 10–17% more requests → demand encoder that sees no supply"]];
  bugs.forEach(([h, b], i) => card(s, 6.9 + (i % 2) * 2.95, 1.8 + Math.floor(i / 2) * 2.45, 2.8, 2.3, h, b, { headSize: 14, bodySize: 12 }));
  card(s, 0.6, 4.15, 6.0, 2.4, "Design choice", "Every fix was verified against the simulator. Common random numbers per entity are what make what-if comparisons meaningful at all: without them, one action's effect drowns in luck.", { bodySize: 13 });
  foot(s, "scripts/19_wm3_eval.py · features.q_base, state.DayLog._untruncate, rollout.keyed_uniform, model exo flag");
}
// imagination + actions
{
  const s = content("World model 3 · imagination and actions", "Left alone it imagines a realistic city; given an order it responds at the right size",
    "Left: imagined vs real city totals over one hour from three real starts; error after 60 minutes is 3 to 7 times below persistence. Right: the action test that model 2 failed, on 13 SF and 12 Pune fresh seasons: model-predicted vs true effect of orders moving 30 to 200 drivers. Idle drivers at the target r .93 / .97, drivers who follow r .96 / .99.");
  img(s, "image-21-1.png", 0.6, 1.7, 7.6, 2.45, "Imagined vs real city totals over one hour", "left");
  card(s, 8.5, 1.75, 4.2, 2.35, "Left alone, 1 hour", "Error after 60 min 3–7× below persistence. Per-driver income r .74 SF / .86 Pune; income Gini within .02 of the truth.", { bodySize: 13 });
  img(s, "image-22-1.png", 0.6, 4.3, 5.4, 2.6, "Model-predicted vs simulator effect of repositioning orders", "left");
  card(s, 6.3, 4.4, 6.4, 2.35, "Given an order (fresh seasons)", "Idle drivers at the target r .93 SF / .97 Pune; drivers who follow r .96 / .99.\nGrid model: right place, ~10× too small. Entity model: right place, right size.", { bodySize: 13 });
  foot(s, "scripts/20_wm3_rollout.py, 22_wm3_twins.py, 23_wm3_counterfactual.py");
}
// decisions divider
divider("04", "From predictor to decision maker", "Train decisions inside the world model, then carry them out in the simulator: repositioning, matching, and drivers as agents",
  "The world model becomes the place where decisions are trained by reinforcement learning (GRPO), and every trained decision is executed in the real simulator.");
{
  const s = content("Decisions · repositioning with RL", "Pure RL learned one thing: never move. Imitation first, then RL, fixed it",
    "A head on the model's tokens chooses, every 5 minutes, whether each idle driver stays or goes to a zone within 15 minutes. Reward: pickups plus drivers' fair-earnings welfare. The probe explained the collapse: one driver's move changes the imagined reward by about −0.03 over 20 minutes but with a noise of 3 to 7, because one changed match ripples through later matches. As with language models: imitate the platform's rule first, then fine-tune with GRPO kept close to it.");
  img(s, "image-24-1.png", 0.6, 1.7, 7.4, 4.3, "Imagined reward by method version and noise by horizon");
  stat(s, 8.4, 1.85, 2.0, "+0.5", "RL only (never moves), SF reward");
  stat(s, 10.6, 1.85, 2.1, "+23.8", "imitation + RL, 113 vs 196 moves");
  stat(s, 8.4, 3.35, 2.0, "+25.0", "platform's rule");
  stat(s, 10.6, 3.35, 2.1, "+10.2", "pretrained vs scratch network");
  card(s, 8.4, 4.85, 4.3, 1.75, "Design choice", "Delayed, noisy rewards need a demonstrated start. Pretraining on the world model helps the agent learn decisions (+10 reward).", { bodySize: 13 });
  foot(s, "world/wm3/agent.py, scripts/26–30 · executed in the simulator on 20 SF and 12 Pune unseen days");
}
{
  const s = content("Decisions · matching and drivers as agents", "The model can match riders to drivers; drivers trained on their own earnings take the first ride",
    "Matching: the agent imitated the platform's minimum-pickup matching and tied with it in the simulator; RL on top added nothing; drivers rejected fewer of its offers. Drivers as agents: the platform shows each idle driver its 4 best rides; one small shared policy is trained on each driver's own net earnings. It learned never to decline and to take the nearest ride, because unpaid pickup time costs a driver most.");
  img(s, "image-26-1.png", 0.6, 1.7, 6.0, 3.6, "Matching agents vs platform rule in the simulator");
  img(s, "image-27-1.png", 6.75, 1.7, 6.0, 3.6, "Menus and earning-maximising drivers in the simulator");
  card(s, 0.6, 5.5, 6.0, 1.1, null, "Matching: picks the rule's exact driver 86% (SF) / 90% (Pune); vs the rule −1.1 ± 3.9 (a tie); −10.7 rejected offers per 2 h.", { bodySize: 13 });
  card(s, 6.75, 5.5, 5.95, 1.1, null, "Drivers: P(take first ride) = .98 / 1.00. Selfish drivers cost Pune −10 ± 5 pickups. Choice did not matter, which set up the next stage.", { bodySize: 13 });
  foot(s, "scripts/31–34 · outputs/wm3/stage6, stage7");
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
    "One driver's choice is branched (decline, or each option) while everyone else takes the first ride, 45 imagined minutes. Top row: rides per menu. Middle: how often the first ride is the best branch. Bottom: gain of a simple rule (most pay per engaged minute) and of a fitted value model over taking the first ride. With demand ×3 in SF, the first ride is the best only 40% of the time and the rule gains +0.32 ± 0.10 fares per choice. Pune's rides are short and similar, so choosing gains little.");
  img(s, "44_market.png", 0.6, 1.7, 7.3, 5.1, "Rides per menu, first-ride-best share and gain over taking the first ride");
  card(s, 8.2, 1.8, 4.5, 2.2, "Richer drivers (drivers2.py)", "Private types: daily income target, shift length, pull home late in the shift, cost per km. Actions: wait, take one of 6 options, or drive to one of 3 busy nearby zones.", { bodySize: 13 });
  card(s, 8.2, 4.2, 4.5, 2.4, "Design choice", "Train only once the market offers a real choice: the gain a perfect chooser could get must exceed the noise of the training signal.", { bodySize: 13, dark: true });
  foot(s, "scripts/40_wm3_market_probe.py, 41_wm3_market_tune.py · outputs/wm3/stage7b/44_market.png");
}
{
  const s = content("Driver market · agents beat 'take the first ride'", "Trained only in imagination, driver agents beat the first-ride rule on unseen simulator days",
    "A 591k-weight transformer over driver, option and move tokens, trained with GRPO in the world model on the demand ×3 market. In the simulator, on 6 unseen days per city, the 25% of drivers on the agent earn SF +16% and Pune +11% more per online hour than the same drivers taking the first ride, and with every driver on it pickups rise (SF +12%, Pune +5%) at 0.3 to 0.45 min more rider wait. The world model overstated the SF gain (+0.88 vs +0.50) and understated the cost to other drivers.");
  img(s, "44_simulator.png", 0.6, 1.7, 7.3, 5.1, "Simulator test of the round-20 driver agent");
  stat(s, 8.3, 1.85, 2.1, "+16%", "agent drivers' net per hour, SF (6/6 days)");
  stat(s, 10.6, 1.85, 2.1, "+11%", "same, Pune (6/6 days)");
  stat(s, 8.3, 3.3, 2.1, "+12% / +5%", "pickups with every driver on it");
  stat(s, 10.6, 3.3, 2.1, "−0.11", "others' net per hour, SF: the agents compete");
  card(s, 8.3, 4.8, 4.4, 1.8, "What this shows", "With a market where choice matters, drivers compete for rides, and gains for some cost others: the competition CCD settles by rule.", { bodySize: 13 });
  foot(s, "scripts/42_wm3_driver2_grpo.py, 43_wm3_driver2_execute.py · outputs/wm3/stage7b/44_simulator.png");
}
{
  const s = content("Driver market · bigger policies", "50 to 100 times more weights did not help: 0.6M, 30M and 60M policies",
    "Gain of the 25% of drivers on the agent over taking the first ride, by training round, 12 held-out starts. Large policies collapsed twice at lr 3e-4: GRPO tries every action, so near-impossible actions entered the PPO sum with unbounded ratio; fixed with a log-ratio clamp and dual clipping, then a per-round KL limit and lr 1e-4 to 2e-4. Final: SF +0.887 / +0.644 / +0.902, Pune +0.067 / +0.057 / +0.036.");
  img(s, "46_gain.png", 0.6, 1.7, 8.2, 3.2, "Gain over taking the first ride by training round, three policy sizes");
  table(s, [["Round 30", "SF", "Pune"], ["0.6M", "+0.887 ± .095", "+0.067 ± .008"], ["30M", "+0.644 ± .055", "+0.057 ± .008"], ["60M", "+0.902 ± .071", "+0.036 ± .010"]],
    { x: 9.1, y: 1.85, w: 3.6, colW: [1.0, 1.3, 1.3], fontSize: 12.5, rowH: 0.42 });
  card(s, 0.6, 5.1, 6.0, 1.5, "Training fixes that size forced", "Bounded surrogate (log-ratio ±20, dual clip c = 3); per-round KL limit 0.03; out-of-memory retries.", { bodySize: 13 });
  card(s, 6.75, 5.1, 5.95, 1.5, "Why size did not help", "All three saw the same inputs (16 per ride, 9 per move, 19 about the driver). A bigger model had nothing new to learn from.", { bodySize: 13, dark: true });
  foot(s, "scripts/45, 46 · outputs/wm3/stage7b/46_gain.png, stage7b_sizes.html");
}
{
  const s = content("Driver market · why drivers still take the first rider", "Drivers wait rarely because waiting rarely pays, and the policy cannot see when it would",
    "Even in the tuned market, menus hold 1.5 to 3 rides, declining always cost 0.13 to 0.57 fares, and after training the first ride is still taken 57 to 91% of the time. A real driver decides to wait from things the policy never saw: a demand forecast, how many drivers compete nearby, time left in the shift, its own recent luck. Hence the next step: a larger policy with a richer, more realistic view.");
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
  txt(s, [{ text: "PLACEHOLDER   ", options: { bold: true, color: ORANGE, charSpacing: 1.5, fontSize: 11 } },
    { text: "Status: training on a shared A100 (GPU 1, ~7 GB of the 8–10 GB budget); results fill in when rounds 10 / 20 / 30 are evaluated", options: { bold: true, color: NAVY } }],
    { x: 0.8, y: 6.15, w: 11.7, h: 0.6, fontSize: 13, valign: "middle" });
  foot(s, "world/wm3/drivers2.py DriverPolicy3 · scripts/42 --feat 3 · outputs/wm3/stage7b/logs/run_v3.sh");
}
{
  const s = content("Realistic drivers · results", "Does a realistic view teach drivers when waiting pays?",
    "Placeholder slide for the 105M v3 results. Same protocol as the size comparison: 25% of drivers on the agent vs the same drivers taking the first ride, 12 held-out starts per city, then a simulator test on unseen days.");
  placeholder(s, 0.6, 1.8, 6.0, 2.5, "Gain over taking the first ride by round", "0.6M / 30M / 60M (v2 inputs) vs 105M (v3 inputs), SF and Pune, mean ± s.e.");
  placeholder(s, 6.7, 1.8, 6.0, 2.5, "Does it wait?", "First-ride share, waits, declines and moves; when does it choose to wait (forecast, competition, shift end)");
  placeholder(s, 0.6, 4.45, 6.0, 2.2, "Simulator test on unseen days", "Agent drivers' net per hour, others' net per hour, pickups and rider wait");
  placeholder(s, 6.7, 4.45, 6.0, 2.2, "What the extra inputs buy", "Ablation: v3 inputs on the 0.6M policy, to separate realism from size");
  foot(s, "outputs/wm3/stage7b/train_drv3_100m.csv, eval_drv3_100m.csv (when available)");
}

// ================================================================== EVALS
section("Evaluations");
divider("05", "Evaluations", "Is the learned model really a world model? And how do the two solutions compare on the same yardstick?",
  "Ten world-model criteria from the literature, each tested against the simulator on unseen days, followed by the joint evaluation of both solutions.");
{
  const s = content("Evaluation · eight hours alone and shocks", "On track for 8 hours but drifting; supply shocks right in size, price shocks a third",
    "960 steps on its own predictions from 06:30 on fresh seasons: beats persistence on 9/10 (SF) and 10/10 (Pune) quantities, drifts +6 to 12% after about 3 hours, and its futures spread too little (truth inside the draws 51% SF / 33% Pune; ideal 78%). Shocks never seen in training: 60% of idle drivers logging off is predicted at the right size; prices ×1.5 in the right direction but about a third of the size, because training prices were mostly 1.0 to 1.3×.");
  img(s, "image-29-1.png", 0.6, 1.7, 8.2, 2.6, "Eight imagined hours against the real day", "left");
  card(s, 9.0, 1.75, 3.7, 2.5, "Eight hours alone", "Error after 8 h, SF pickups: model .096, persistence .497, historical average .115. Futures spread too little.", { bodySize: 13 });
  img(s, "image-30-1.png", 0.6, 4.45, 7.0, 2.45, "Effect of shocks in the simulator vs the world model", "left");
  card(s, 7.9, 4.5, 4.8, 2.3, "Shocks never seen", "Supply −60%: pickups −102 real vs −80 model (SF). Price ×1.5: −84 vs −28, because training prices were mostly 1.0–1.3×.", { bodySize: 13 });
  foot(s, "scripts/35_wm3_long_rollout.py, 36_wm3_shock.py · outputs/wm3/stage8");
}
{
  const s = content("Evaluation · decisions", "If imagination says policy A beats B, the real city agrees",
    "26 of 27 clearly different policy pairs are ranked the same way in imagination and in the simulator (SF), r .90 between imagined and real policy means. Scorecard: met for state, next step, actions, decisions and knowledge transfer; partly for long rollouts, shocks, new cities and how much is learned; not met for uncertainty.");
  img(s, "image-31-1.png", 0.6, 1.7, 8.4, 5.0, "Imagined vs real effect of every policy", "left");
  stat(s, 9.3, 1.9, 3.4, "26 of 27", "clearly different policy pairs ranked as reality does (SF)");
  stat(s, 9.3, 3.35, 3.4, "r .90", "imagined vs real policy means, 11 policies");
  card(s, 9.3, 4.8, 3.4, 1.85, "Use", "Imagination overrates some policies (menus +33 vs +20 real): rank in imagination, then confirm in the city.", { bodySize: 13 });
  foot(s, "scripts/37_wm3_scorecard.py · outputs/wm3/stage8/37_ranking.png");
}
{
  const s = content("Evaluation · the scorecard", "Ten world-model criteria: five met, four partly, one not met",
    "Knowledge transfer means the agent built on the pretrained world model learned decisions far better than the same network from random weights (+10 to +11 reward in SF), and the network still predicted the world well after RL.");
  img(s, "image-32-1.png", 0.6, 1.7, 8.6, 5.1, "Scorecard of ten world-model criteria", "left");
  card(s, 9.5, 1.75, 3.2, 1.45, "Met", "State, next step, actions, decisions, knowledge transfer", { headColor: GREEN, bodySize: 13 });
  card(s, 9.5, 3.35, 3.2, 1.45, "Partly", "8 h rollouts, what-if shocks, new cities, how much is learned", { headColor: ORANGE, bodySize: 13 });
  card(s, 9.5, 4.95, 3.2, 1.7, "Verdict: close", "A hybrid world model: learned people and demand inside coded rules. Not met: uncertainty.", { dark: true, bodySize: 13 });
  foot(s, "outputs/wm3/stage8/37_scorecard.png, 37_scorecard.json");
}
{
  const s = content("Evaluation · both solutions, one yardstick", "The final comparison: deterministic rule vs learned agents vs today's rule",
    "Planned joint evaluation. Same simulator, same seasons, same metrics. CCD numbers come from the running season experiment; the driver-agent numbers from the 105M run and its simulator test.");
  table(s, [["Metric (season, held-out seeds)", "Nearest driver", "CCD (δ = 60 s)", "Driver agents (0.6M)", "Driver agents (105M v3)"],
    ["Riders served", "baseline", "−0.2 / −0.1 pts (SF / Pune)", "+12% pickups SF (demand ×3 market)", "pending"],
    ["Rider wait", "baseline", "+0.23 / +0.09 min", "+0.3 to 0.45 min", "pending"],
    ["Envy events per driver-hour", "1.20 / 0.32", "−80% / −73%", "to measure", "pending"],
    ["Net per hour, lowest 10%", "baseline", "+7.8% / +12.9%", "to measure", "pending"],
    ["Fairness of income (Jain, Gini)", "baseline", "Jain +.015 / +.013", "to measure", "pending"],
    ["Drivers quitting over the season", "baseline", "+0.2 / −0.8 (n.s.)", "to measure", "pending"]],
    { x: 0.6, y: 1.75, w: 12.1, colW: [3.1, 2.0, 2.3, 2.5, 2.2], fontSize: 12.5, rowH: 0.45 });
  placeholder(s, 0.6, 5.3, 12.1, 1.45, "Driver-agent columns filled in after the 105M run and its season test finish", "CCD column: 7-day seasons, seeds 21–23, SF / Pune, paired differences vs nearest driver");
  foot(s, "outputs/ccd/ccd_report.html · outputs/wm3/stage7b");
}

// ================================================================== CLOSING
section("Closing");
{
  const s = content("What is new", "What this semester contributes",
    "The simulator and the learning methods (transformers, GRPO) are existing tools. The claims are the CCD algorithm and its happiness measurement, and the entity-level hybrid world model with decisions trained in imagination and verified in the simulator, including the market redesign that made driver choice matter.");
  card(s, 0.6, 1.8, 6.0, 4.8, "A · Contest-Credit Dispatch (new algorithm)", null);
  bullets(s, ["Contests: interchangeable drivers defined from each rider's own pickup slack; a hard per-ride bound on rider cost, zero after 5 min",
    "Zero-sum contest credits: deficit round robin applied to ride contests, so repeated near-losses are paid back",
    "Value allocation: assortative matching of driver priority to ride value, fairness at almost no pickup cost",
    "Driver-centred measurement: envy, skipped-closer and waiting events, identical for all policies, in seasons with churn"],
    { x: 0.85, y: 2.4, w: 5.55, h: 4.1, fontSize: 13.5 });
  card(s, 6.75, 1.8, 5.95, 4.8, "B · Learned world model and agents", null);
  bullets(s, ["Entity-level hybrid world model of a ride city: learned people and demand, coded mechanics; responds to orders at the right size",
    "Decisions trained in imagination and verified in the simulator: repositioning, matching, driver agents",
    "A market design where driver choice matters, and agents that beat 'take the first ride' on unseen days",
    "Driver-policy scaling study (0.6M to 105M) and the training fixes it required"],
    { x: 7.0, y: 2.4, w: 5.5, h: 4.1, fontSize: 13.5 });
}
{
  const s = content("Next steps", "From here to the final evaluation",
    "Ordered by what the semester evaluation needs first: finish the CCD seasons and the 105M run, then compare both on one yardstick, then fix the world model's known gaps.");
  table(s, [["#", "Step", "Why"], ["1", "Finish the CCD ablations (main seasons done)", "Which part of CCD buys the gain"],
    ["2", "Finish the 105M v3 driver policy; simulator test", "Does realism teach drivers when to wait?"],
    ["3", "Joint evaluation: CCD vs driver agents vs nearest driver", "One yardstick for both solutions"],
    ["4", "CCD inside the world model: train drivers against CCD", "How drivers adapt when competition is settled fairly"],
    ["5", "Day-level hidden factor; demand that stops reading its own imagined requests", "World model: spread of futures and drift"],
    ["6", "Randomised-price training days; a city never seen", "World model: price shocks and generalisation"]],
    { x: 0.6, y: 1.8, w: 12.1, colW: [0.5, 6.4, 5.2], fontSize: 13, rowH: 0.55 });
  foot(s, "outputs/ccd/ALGORITHM.md · outputs/wm3/STEPS.md");
}
{
  const s = pres.addSlide({ masterName: "SECTION", sectionTitle: SEC });
  s.addImage({ path: path.join(IMG, "map.jpg"), x: 6.4, y: 0, w: 6.93, h: 7.5, sizing: { type: "cover", w: 6.93, h: 7.5 }, transparency: 55, altText: "Road networks" });
  txt(s, "Thank you", { x: 0.7, y: 2.3, w: 5.6, h: 1.0, fontSize: 40, bold: true, color: WHITE });
  txt(s, "A deterministic rule that settles driver competition with a bounded rider cost, and a learned world model in which platform and drivers learn to decide, both tested in a simulated city on real roads.",
    { x: 0.7, y: 3.45, w: 5.4, h: 1.6, fontSize: 16, color: "D6DCE8" });
  txt(s, "github.com/daksh1053/ride_world · Questions?", { x: 0.7, y: 6.4, w: 6, h: 0.4, fontSize: 14, color: PEACH, bold: true });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
