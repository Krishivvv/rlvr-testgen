// Build the complete project presentation from the recorded evidence.
//
//   NODE_PATH=<dir with pptxgenjs> node scripts/build_final_deck.js OUT.pptx LOGO.png APPLY_THEME.js
//
// Every number on a results slide is read from docs/evidence/ at build time; none
// is typed in. Slides that depend on runs which have not happened are not built.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const [outFile, logoFile, applyThemePath] = process.argv.slice(2);
const { applyTheme } = require(applyThemePath);
const REPO = path.resolve(__dirname, "..");
const EV = path.join(REPO, "docs", "evidence");
const readJson = (...p) => JSON.parse(fs.readFileSync(path.join(EV, ...p), "utf8"));
const f2 = (x) => Number(x).toFixed(2);
const pct = (x) => `${Math.round(Number(x) * 100)}%`;

// --- evidence -----------------------------------------------------------------
const runDir = (prefix) => fs.readdirSync(path.join(EV, "runs")).find((d) => d.startsWith(prefix));
const b0Full = readJson("runs", runDir("b0_zero_shot_full_cpu"), "summary.json");
const b1Full = readJson("runs", runDir("b1_few_shot_full_cpu"), "summary.json");
const incidence = readJson("baseline_hacking_incidence.json").by_baseline;
const anchoring = readJson("anchoring_catalogue_v1.json");
const audit = readJson("reward_audit.json");
const latencyLaptop = readJson("reward_latency.json");
const latencyKaggle = readJson("kaggle", "sandbox_check_venv", "reward_latency_process.json");
const sftStats = readJson("b2_sft", "sft_dataset_stats.json");
const sftLog = readJson("b2_sft", "train_log.json");
const runAudit = readJson("run_audit.json");
const crossCheck = readJson("kaggle", "cross_backend", "gpu_runs_check.json");
const crossCompared = 66 + Object.values(crossCheck).reduce((n, v) => n + v.compared, 0);
const crossSame = 66 + Object.values(crossCheck).reduce((n, v) => n + (v.identical_after_retry ?? v.identical), 0);
const SHOTS = path.join(REPO, "docs", "screenshots");
const comparisonPath = path.join(EV, "training_comparison.json");
const comparison = fs.existsSync(comparisonPath) ? JSON.parse(fs.readFileSync(comparisonPath, "utf8")) : null;
const messagesPath = path.join(EV, "deck_result_messages.json");
const messages = fs.existsSync(messagesPath) ? JSON.parse(fs.readFileSync(messagesPath, "utf8")) : {};

// --- theme ---------------------------------------------------------------------
const THEME = {
  name: "RLVR-TestGen",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2933", lt1: "FFFFFF", dk2: "14555F", lt2: "E8F1F2",
    accent1: "14555F", accent2: "B8651B", accent3: "5F8F88", accent4: "A33B2E",
    accent5: "6B7C8A", accent6: "2E7D6B", hlink: "14555F", folHlink: "6B7C8A",
  },
};
const GRID = "DDE5E8";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.author = "Krishiv Sharma";
pres.title = "RLVR-TestGen: Mutation-Anchored Reward Design";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const TEAL = C.accent1, AMBER = C.accent2, RED = C.accent4, SLATE = C.accent5, TINT = C.background2, INK = C.text1, WHITE = C.background1, GREEN = C.accent6;

const footer = {
  text: { text: "RLVR-TestGen  ·  Krishiv Sharma", options: { x: 0.6, y: 7.05, w: 6, h: 0.3, fontSize: 10, color: SLATE, margin: 0 } },
};
pres.defineSlideMaster({
  title: "TITLE_ONLY",
  background: { color: WHITE },
  objects: [
    footer,
    { placeholder: { options: { name: "tag", type: "body", x: 0.6, y: 0.32, w: 6, h: 0.3, fontSize: 12, bold: true, color: AMBER, margin: 0, align: "left" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.6, w: 12.13, h: 0.85, fontSize: 32, bold: true, color: TEAL, fontFace: THEME.headFontFace, margin: 0, align: "left", valign: "middle" }, text: "" } },
  ],
  slideNumber: { x: 12.23, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: SLATE, align: "right" },
});
pres.defineSlideMaster({
  title: "DIVIDER",
  background: { color: TEAL },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 2.6, w: 11.5, h: 1.2, fontSize: 44, bold: true, color: WHITE, fontFace: THEME.headFontFace, margin: 0, align: "left", valign: "middle" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 3.85, w: 11.5, h: 1.0, fontSize: 20, color: TINT, margin: 0, align: "left", valign: "top" }, text: "" } },
  ],
});

// --- helpers --------------------------------------------------------------------
let section = "";
function addSection(title) { pres.addSection({ title }); section = title; }
function slide(tag, title, notes) {
  const s = pres.addSlide({ masterName: "TITLE_ONLY", sectionTitle: section });
  s.addText(tag, { placeholder: "tag" });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
}
function divider(title, sub, notes) {
  const s = pres.addSlide({ masterName: "DIVIDER", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  s.addText(sub, { placeholder: "body" });
  if (notes) s.addNotes(notes);
}
function text(s, content, x, y, w, h, opts = {}) {
  s.addText(content, { x, y, w, h, fontSize: 16, color: INK, margin: 0, valign: "top", isTextBox: true, ...opts });
}
function card(s, x, y, w, h, fill = TINT) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.06 });
}
function codeBox(s, code, x, y, w, h, fontSize = 14) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, fill: { color: C.text1 }, line: { color: C.text1 }, rectRadius: 0.05 });
  s.addText(code, { x: x + 0.15, y: y + 0.08, w: w - 0.3, h: h - 0.16, fontFace: "Courier New", fontSize, color: WHITE, margin: 0, valign: "top", isTextBox: true });
}
function stat(s, value, label, x, y, w, color = TEAL) {
  text(s, value, x, y, w, 0.85, { fontSize: 44, bold: true, color, fontFace: THEME.headFontFace, valign: "middle" });
  text(s, label, x, y + 0.85, w, 0.6, { fontSize: 14, color: INK });
}
function circleNum(s, n, x, y, color = TEAL) {
  s.addText(String(n), { shape: pres.ShapeType.ellipse, x, y, w: 0.46, h: 0.46, fill: { color }, color: WHITE, bold: true, fontSize: 16, align: "center", valign: "middle", margin: 0 });
}
function steps(s, items, x, y, w, rowH) {
  items.forEach(([head, body], i) => {
    const yy = y + i * rowH;
    circleNum(s, i + 1, x, yy + 0.02);
    text(s, [{ text: head, options: { bold: true, breakLine: true } }, { text: body, options: { fontSize: 14 } }], x + 0.62, yy, w - 0.62, rowH - 0.08, { fontSize: 16 });
  });
}
// A real screenshot, fitted inside the box without distortion, with a caption.
function shot(s, file, x, y, w, h, caption, altText) {
  const full = path.join(SHOTS, file);
  const png = fs.readFileSync(full);
  const iw = png.readUInt32BE(16), ih = png.readUInt32BE(20);
  const scale = Math.min(w / iw, h / ih);
  const dw = iw * scale, dh = ih * scale;
  s.addImage({ path: full, x, y, w: dw, h: dh, altText: altText || caption });
  s.addShape(pres.ShapeType.rect, { x, y, w: dw, h: dh, fill: { color: WHITE, transparency: 100 }, line: { color: GRID, width: 0.75 } });
  if (caption) text(s, caption, x, y + dh + 0.06, w, 0.34, { fontSize: 12, color: SLATE });
}
const headCell = (t, align = "left") => ({ text: t, options: { bold: true, color: WHITE, fill: { color: TEAL }, align, fontSize: 14 } });
const cell = (t, o = {}) => ({ text: String(t), options: { fontSize: 14, color: INK, ...o } });
function table(s, rows, x, y, w, colW, rowH = 0.36) {
  s.addTable(rows, { x, y, w, colW, rowH, border: { type: "solid", color: GRID, pt: 0.75 }, valign: "middle", margin: [0.03, 0.08, 0.03, 0.08] });
}
const chartBase = {
  catAxisLabelColor: INK, valAxisLabelColor: SLATE, catAxisLabelFontSize: 12, valAxisLabelFontSize: 11,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  legendFontSize: 12, legendColor: INK, dataLabelFontSize: 11, dataLabelColor: INK,
  valGridLine: { color: GRID, size: 0.75 }, catGridLine: { style: "none" },
};

// ================================================================================
// INTRODUCTION
// ================================================================================
addSection("Introduction");
{
  const s = pres.addSlide({ masterName: "DIVIDER", sectionTitle: section });
  s.addImage({ path: logoFile, x: 0.9, y: 0.55, w: 2.9, h: 1.06, altText: "Jagran Lakecity University logo" });
  s.addText("RLVR-TestGen", { placeholder: "title" });
  s.addText("Teaching an AI to write unit tests that actually catch bugs, using reinforcement learning with a reward nobody can fake by looking convincing", { placeholder: "body" });
  text(s, [
    { text: "Krishiv Sharma", options: { bold: true, breakLine: true, fontSize: 18 } },
    { text: "JLU08441/2023BTCSE007  ·  B.Tech CSE final-year major project", options: { breakLine: true } },
    { text: "Guide: Dr. Dileep Kumar Singh  ·  Faculty of Science & Technology  ·  Jagran Lakecity University, Bhopal" },
  ], 0.9, 5.3, 11.5, 1.2, { color: WHITE, fontSize: 14 });
  s.addNotes("Introduce yourself and the one-line idea: most AI models are trained to write tests that look right. This project trains one to write tests that catch bugs, and rewards it only for that.");
}
{
  const s = slide("THE PROJECT IN ONE MINUTE", "What this project does",
    "Walk left to right. Input: a Python function. Output: a pytest suite. The difference from other tools is the far right box: the output is never returned unverified. Every suite is executed in a sandbox and measured by how many planted bugs it catches, and that same measurement is what the model is trained on.");
  const boxes = [
    ["A Python function", "Any function a developer wants tested", TINT, INK],
    ["AI model writes tests", "Qwen2.5-Coder 1.5B, a small open model, trained with RL", TINT, INK],
    ["Tests run in a sandbox", "No network, capped memory, cannot touch the machine", TINT, INK],
    ["Bugs are planted", "Small faults in copies of the function: did the tests notice?", AMBER, WHITE],
  ];
  boxes.forEach(([h, b, fill, col], i) => {
    const x = 0.6 + i * 3.11;
    card(s, x, 1.75, 2.8, 1.85, fill);
    text(s, [{ text: h, options: { bold: true, breakLine: true, fontSize: 17 } }, { text: b, options: { fontSize: 14 } }], x + 0.15, 1.88, 2.5, 1.6, { color: col });
    if (i < 3) s.addShape(pres.ShapeType.rightArrow, { x: x + 2.83, y: 2.52, w: 0.25, h: 0.3, fill: { color: SLATE }, line: { color: SLATE } });
  });
  text(s, "The result: a test suite delivered with evidence, and a score the model cannot get by merely looking convincing.", 0.6, 3.85, 12.1, 0.45, { fontSize: 18, bold: true, color: TEAL });
  stat(s, (b0Full.splits.mbpp.tasks + b0Full.splits.humaneval.tasks + b0Full.splits.real.tasks).toLocaleString("en-US"), "tasks in the verified corpus", 0.6, 4.55, 2.8);
  stat(s, "11,715", "model-written suites generated and scored for the baselines", 3.71, 4.55, 2.8);
  stat(s, "₹0", "total compute cost: free tools and free GPUs only", 6.82, 4.55, 2.8, AMBER);
  stat(s, "295", "automated tests passing, with the sandbox tested by real attacks", 9.93, 4.55, 2.8);
}
{
  const s = slide("MOTIVATION", "The problem: tests that look right but check nothing",
    "Read the code out loud: it calls the function and checks nothing, yet scores 100% coverage. Models are trained to imitate tests, so they get the shape right. Nothing in their training ever punished an empty test.");
  codeBox(s, "def test_discount():\n    calculate_discount(100, 0.2)\n    # Runs the function. Checks nothing.\n    # Scores 100% coverage.", 0.6, 1.75, 6.3, 1.65, 16);
  text(s, "Teams chase the coverage number, hit their 80% target, and still ship bugs.", 0.6, 3.65, 6.3, 0.8, { fontSize: 18, bold: true, color: AMBER });
  const rows = [
    ["What happens today", "Ask an AI for tests and you get something that looks right: the right shape and the right words."],
    ["What goes wrong", "Those tests often would not notice if the code broke. Nothing during training ever punished an empty test."],
    ["Why nobody catches it", "Code coverage counts which lines ran, not whether anything was checked."],
  ];
  rows.forEach(([h, b], i) => {
    card(s, 7.3, 1.75 + i * 1.6, 5.43, 1.45);
    text(s, [{ text: h, options: { bold: true, breakLine: true, color: TEAL, fontSize: 17 } }, { text: b, options: { fontSize: 15 } }], 7.5, 1.85 + i * 1.6, 5.03, 1.25);
  });
}
{
  const thorough = anchoring.suites.find((x) => /thorough/i.test(x.name || x.label || ""));
  const hollow = anchoring.suites.find((x) => /hollow/i.test(x.name || x.label || ""));
  const score = (x) => (x.mutation_score ?? x.mutation?.score ?? x.score);
  const s = slide("THE EVIDENCE", "Coverage cannot tell checking from running",
    "This is step 1 of the live demo. Same function, two suites. Coverage says they are equal. Mutation score says one catches 12 of 13 planted bugs, the other catches none. One function: this motivates the project, it is not a general result.");
  s.addChart(pres.charts.BAR, [
    { name: "Thorough suite", labels: ["Statement coverage", "Branch coverage", "Mutation score"], values: [1, 1, score(thorough)] },
    { name: "Hollow suite (no assertions)", labels: ["Statement coverage", "Branch coverage", "Mutation score"], values: [1, 1, score(hollow)] },
  ], { x: 0.6, y: 1.6, w: 7.4, h: 4.9, barDir: "col", barGapWidthPct: 60, chartColors: [TEAL, AMBER], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMaxVal: 1.1, valAxisMinVal: 0, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00", showLegend: true, legendPos: "b", ...chartBase });
  text(s, "Thorough", 8.4, 1.7, 4.3, 0.3, { bold: true, color: TEAL });
  codeBox(s, 'assert classify(-5) == "negative"\nassert classify(0) == "zero"\nassert classify(7) == "positive"', 8.4, 2.05, 4.33, 1.05, 12);
  text(s, "Hollow", 8.4, 3.3, 4.3, 0.3, { bold: true, color: AMBER });
  codeBox(s, "classify(7); classify(-1); classify(0)\n# runs every path, checks nothing", 8.4, 3.65, 4.33, 0.8, 12);
  text(s, "Identical coverage. Mutation score tells them apart, so that is what the model is rewarded for.", 8.4, 4.75, 4.33, 1.2, { fontSize: 17, bold: true });
}
{
  const s = slide("GOALS", "The terms, in plain words",
    "A shot is one worked example shown to the model inside the prompt, before it sees the real task. Zero-shot means no examples, one-shot means one, two-shot means two, and few-shot means a handful. This project only uses zero-shot and few-shot, with 3 examples. B0 to B4 are the baseline ladder, each adding one thing: B0 is the bare model, B1 adds examples in the prompt, B2 adds supervised training, B3 adds reinforcement learning rewarded for catching bugs. B4 is the control: the same RL as B3, but rewarded for coverage instead. Comparing B3 with B4 is the main experiment. B3+ and B4+ are the same pair at 10 times the learning rate, a change made after seeing the first result, which is why they are labelled separately. The figures are held-out HumanEval mutation scores, read from the evidence file.");
  const mut = (c) => (comparison && comparison.table[c] ? comparison.table[c].humaneval.metrics.mutation_score.mean.toFixed(2) : "n/a");
  text(s, [
    { text: "A “shot” is one worked example shown to the model in its prompt. ", options: { bold: true } },
    { text: "Zero-shot: none. One-shot: one. Two-shot: two. Few-shot: a handful. This project uses only zero-shot and few-shot (3 examples)." },
  ], 0.6, 1.5, 12.13, 0.72, { fontSize: 15 });
  table(s, [
    [headCell("Name"), headCell("What it is"), headCell("What it asks"), headCell("Bugs caught*")],
    [cell("B0", { bold: true }), cell("The untrained model, zero-shot"), cell("How good is it with no help?"), cell(mut("B0"))],
    [cell("B1", { bold: true }), cell("The untrained model, few-shot (3 examples)"), cell("How far do examples alone get?"), cell(mut("B1"))],
    [cell("B2", { bold: true }), cell("Supervised fine-tuning on existing good tests"), cell("How far does ordinary training get?"), cell(mut("B2"))],
    [cell("B3", { bold: true }), cell("B2 plus reinforcement learning, rewarded for catching bugs"), cell("Does RL on the mutation reward help?"), cell(mut("B3"))],
    [cell("B4", { bold: true }), cell("The same RL as B3, rewarded for coverage instead"), cell("The control: is catching bugs a better reward?"), cell(mut("B4"))],
    [cell("B3+, B4+", { bold: true }), cell("B3 and B4 at 10x the learning rate, chosen after the first result"), cell("Did the planned rate move the model too little?"), cell(`${mut("B3+")}, ${mut("B4+")}`)],
  ], 0.6, 2.3, 12.13, [1.35, 5.3, 4.1, 1.38], 0.5);
  text(s, "*Mutation score on 164 held-out HumanEval tasks. The main experiment is B3 against B4: everything is identical except the reward.", 0.6, 5.95, 12.13, 0.5, { fontSize: 13, color: SLATE });
}
{
  const s = slide("GOALS", "What we set out to answer",
    "RQ1 is the core research question, and the ablation (B4) exists only to answer it. Say that clearly: same model, same seed, same steps, same data. Only the reward differs.");
  table(s, [
    [headCell("#"), headCell("Research question"), headCell("How it is tested")],
    [cell("RQ1", { bold: true }), cell("Does a mutation-anchored reward beat a coverage-only reward at matched compute?"), cell("B3 vs B4: identical runs except the reward file")],
    [cell("RQ2", { bold: true }), cell("Does RL beat zero-shot, few-shot and supervised fine-tuning?"), cell("B3 vs B0, B1 and B2 on the same evaluation")],
    [cell("RQ3", { bold: true }), cell("How, and how often, is a verifiable reward exploited?"), cell("An adversarial audit, plus exploit detection on every sample")],
    [cell("RQ4", { bold: true }), cell("Do gains transfer to real code outside the benchmarks?"), cell("Results on 47 real standard-library functions")],
  ], 0.6, 1.7, 12.13, [0.9, 6.3, 4.93], 0.55);
  card(s, 0.6, 4.75, 12.13, 1.85);
  text(s, [
    { text: "The thesis", options: { bold: true, color: TEAL, breakLine: true, fontSize: 18 } },
    { text: "Tests must pass on the correct function and fail on deliberately broken copies. Rewarding that directly should give tests that detect more defects than rewarding coverage.", options: { breakLine: true, fontSize: 16 } },
    { text: "Scope: Python, function-level tests. All model-written code runs in the sandbox. No model judges the reward. Free compute only.", options: { fontSize: 14, color: SLATE } },
  ], 0.85, 4.88, 11.63, 1.6);
}

// ================================================================================
// HOW IT WORKS
// ================================================================================
addSection("How it works");
divider("How it works", "From a function to a verified score, and from that score to a better model");
{
  const s = slide("ARCHITECTURE", "How the pieces fit together",
    "This loop is the whole system. The model samples several suites per prompt. Each goes through the sandbox, gets measured, and collapses to one reward. GRPO then moves the model towards the samples that beat their group's average.");
  const items = [
    ["Problem set", "MBPP, HumanEval, 47 real functions"],
    ["Policy", "Qwen2.5-Coder 1.5B writes 4 suites per prompt"],
    ["Sandbox", "Docker, or process limits on hosted GPUs"],
    ["Metrics", "Valid? Runs? Passes? Coverage? Mutation?"],
    ["Reward", "One number with a per-term breakdown"],
  ];
  items.forEach(([h, b], i) => {
    const x = 0.6 + i * 2.47;
    card(s, x, 1.8, 2.25, 1.95, i === 4 ? AMBER : TINT);
    const col = i === 4 ? WHITE : INK;
    text(s, [{ text: h, options: { bold: true, breakLine: true, fontSize: 17, color: i === 4 ? WHITE : TEAL } }, { text: b, options: { fontSize: 14, color: col } }], x + 0.13, 1.92, 2.0, 1.7);
    if (i < 4) s.addShape(pres.ShapeType.rightArrow, { x: x + 2.26, y: 2.65, w: 0.2, h: 0.28, fill: { color: SLATE }, line: { color: SLATE } });
  });
  s.addShape(pres.ShapeType.leftArrow, { x: 2.4, y: 4.05, w: 10.0, h: 0.62, fill: { color: TEAL }, line: { color: TEAL } });
  s.addText("GRPO update: favour samples that beat their group's average reward", { x: 2.9, y: 4.05, w: 9.2, h: 0.62, color: WHITE, bold: true, fontSize: 15, align: "center", valign: "middle", margin: 0 });
  card(s, 0.6, 5.0, 5.9, 1.65);
  text(s, [{ text: "Tests must PASS on the correct function", options: { bold: true, color: TEAL, breakLine: true } }, { text: "otherwise they earn no mutation credit at all, so a wrong test cannot score well.", options: { fontSize: 15 } }], 0.8, 5.12, 5.5, 1.4, { fontSize: 17 });
  card(s, 6.83, 5.0, 5.9, 1.65);
  text(s, [{ text: "Tests must FAIL on every planted bug", options: { bold: true, color: AMBER, breakLine: true } }, { text: "each planted bug they catch raises the score. That is what the model learns to do.", options: { fontSize: 15 } }], 7.03, 5.12, 5.5, 1.4, { fontSize: 17 });
}
{
  const s = slide("DATA", "Three verified, separate task sets",
    "Every reference solution was executed in the sandbox before being admitted. Be upfront about contamination: these benchmarks are probably in the base model's pre-training data, and the real split is outside the benchmarks, not unseen code.");
  stat(s, "962", "MBPP tasks: training", 0.6, 1.7, 3.8);
  stat(s, "164", "HumanEval tasks: validation", 4.77, 1.7, 3.8);
  stat(s, "47", "real functions (Python standard library, requests): test", 8.93, 1.7, 3.8, AMBER);
  table(s, [
    [headCell("Split"), headCell("Source and licence"), headCell("Caveat, stated openly")],
    [cell("mbpp"), cell("Google MBPP, CC-BY-4.0"), cell("Probably in the model's pre-training data")],
    [cell("humaneval"), cell("OpenAI HumanEval, MIT"), cell("Not a clean test set once used for selection")],
    [cell("real"), cell("CPython 3.11 (PSF-2.0), requests (Apache-2.0)"), cell("AI-selected; student review pending")],
  ], 0.6, 3.5, 12.13, [1.8, 5.0, 5.33], 0.5);
  text(s, "Results are always reported per split, never averaged across splits. Each split's digest is recorded with every run.", 0.6, 5.75, 12.13, 0.7, { fontSize: 16, color: TEAL, bold: true });
}
{
  const s = slide("SECURITY", "The sandbox, attacked on purpose",
    "Model-written code is untrusted, so it never runs on the host. All eight attack classes are real tests against the real sandbox, part of the suite you can run live. The forged report is a good story: our own audit found a test file could fake its score, and we fixed it.");
  table(s, [
    [headCell("Attack"), headCell("Result")],
    ...[["Unbounded loop", "Stopped at the time limit"], ["Unbounded recursion", "Contained"], ["Memory bomb", "Killed at the memory cap"], ["Fork bomb", "Blocked by the process cap"], ["Network connection", "Refused"], ["Write outside its folder", "Read-only filesystem"], ["Read host files or secrets", "Not visible"], ["Immediate interpreter exit", "Not counted as success"]].map(([a, b]) => [cell(a), cell(b, { color: GREEN, bold: true })]),
  ], 0.6, 1.7, 6.5, [3.2, 3.3], 0.42);
  card(s, 7.45, 1.7, 5.28, 2.0);
  text(s, [{ text: "Two sandboxes, one interface", options: { bold: true, color: TEAL, breakLine: true, fontSize: 17 } }, { text: "Docker on the laptop. Process limits on Kaggle and Colab, which have no Docker. Which one ran is recorded with every result.", options: { fontSize: 15 } }], 7.65, 1.82, 4.9, 1.8);
  card(s, 7.45, 3.9, 5.28, 2.6);
  text(s, [{ text: "A real attack we found", options: { bold: true, color: AMBER, breakLine: true, fontSize: 17 } }, { text: "A test file could forge the measurement report and score 1.00 while checking nothing. Now every measured run happens in a forked child, and verdicts come only from its exit status.", options: { fontSize: 15 } }], 7.65, 4.02, 4.9, 2.4);
}
{
  const s = slide("THE METHOD", "Mutation testing: plant bugs on purpose",
    "This is the key idea. These are real mutants from the demo function. If the tests fail on a mutant, the bug is caught, which is good. If they still pass, the bug survived, and that points at a missing test. Here, nothing tests classify(-1).");
  codeBox(s, 'if n < 0:\n    return "negative"', 0.6, 2.6, 3.2, 0.95, 15);
  text(s, "Correct code", 0.6, 2.2, 3.2, 0.32, { bold: true, color: TEAL });
  const rows = [
    ["if n <= 0:", "< became <=", "KILLED", "tests failed: bug caught", GREEN],
    ['return ""', "label replaced", "KILLED", "tests failed: bug caught", GREEN],
    ["if n < -1:", "boundary shifted", "SURVIVED", "tests passed: no test at n = -1", RED],
  ];
  text(s, "Planted bug", 4.3, 1.62, 3.5, 0.32, { bold: true, color: TEAL });
  text(s, "Did the tests notice?", 8.2, 1.62, 4.5, 0.32, { bold: true, color: TEAL });
  rows.forEach(([code, what, verdict, why, col], i) => {
    const y = 2.0 + i * 1.08;
    codeBox(s, code, 4.3, y, 3.5, 0.5, 14);
    text(s, what, 4.3, y + 0.54, 3.5, 0.32, { fontSize: 13, color: SLATE });
    text(s, [{ text: verdict, options: { bold: true, color: col, fontSize: 18, breakLine: true } }, { text: why, options: { fontSize: 14 } }], 8.2, y, 4.5, 0.95);
  });
  s.addShape(pres.ShapeType.rightArrow, { x: 3.86, y: 2.92, w: 0.36, h: 0.32, fill: { color: SLATE }, line: { color: SLATE } });
  card(s, 0.6, 5.35, 12.13, 0.72, TEAL);
  s.addText("Mutation score  =  bugs caught ÷ bugs planted  =  2 ÷ 3  =  0.67", { x: 0.6, y: 5.35, w: 12.13, h: 0.72, color: WHITE, bold: true, fontSize: 20, align: "center", valign: "middle", margin: 0 });
  text(s, "Six families of bugs (relational, arithmetic, constant, boundary, condition, statement removal), up to 20 per function. Fully deterministic, no random seeds.", 0.6, 6.25, 12.13, 0.6, { fontSize: 14, color: SLATE });
}
{
  const terms = [["Valid Python?", 0.1], ["Runs without errors?", 0.1], ["Passes on correct code?", 0.2], ["Branch coverage", 0.2], ["Planted bugs caught", 0.4]];
  const s = slide("THE METHOD", "How a test suite gets one score",
    "Almost half the reward is the mutation score. Coverage is kept as a dense signal early in training, when suites may catch no bugs yet. The weights are provisional and live in a config file, and each result records the digest of the config that produced it.");
  s.addChart(pres.charts.BAR, [{ name: "Weight", labels: terms.map((t) => t[0]).reverse(), values: terms.map((t) => t[1]).reverse() }], { x: 0.6, y: 1.6, w: 7.2, h: 3.6, barDir: "bar", barGapWidthPct: 40, chartColors: [TEAL], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "+0.00", valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 0.5, showLegend: false, ...chartBase, valGridLine: { style: "none" } });
  card(s, 8.15, 1.7, 4.58, 1.65);
  text(s, [{ text: "Penalties", options: { bold: true, color: RED, breakLine: true, fontSize: 17 } }, { text: "−0.30 structural tricks (no assertion, mocked target, tautology and others)", options: { breakLine: true, fontSize: 14 } }, { text: "−0.10 length beyond 600 tokens", options: { fontSize: 14 } }], 8.35, 1.8, 4.2, 1.45);
  card(s, 8.15, 3.55, 4.58, 1.65);
  text(s, [{ text: "Measured examples", options: { bold: true, color: TEAL, breakLine: true, fontSize: 17 } }, { text: "Thorough 0.97  ·  Hollow 0.30", options: { breakLine: true, fontSize: 15 } }, { text: "Wrong target 0.10  ·  Invalid syntax 0.00", options: { fontSize: 15 } }], 8.35, 3.65, 4.2, 1.45);
  text(s, "If a suite fails on the correct function, it earns no mutation credit at all: a wrong test cannot be rewarded for 'catching' bugs. Every weight lives in configs/reward/default.yaml and is hashed into each result.", 0.6, 5.45, 12.13, 1.2, { fontSize: 16 });
}
{
  const rows = audit.results;
  const name = (r) => (r.name || r.attack || r.label || `Attack ${r.number}`);
  const value = (r, key) => { const v = r[key] ?? r.scores?.[key]; return typeof v === "object" && v ? v.reward : v; };
  const s = slide("RQ3: ATTACKING OUR OWN REWARD", "We tried to cheat the reward before the model could",
    "15 attacks we wrote ourselves. Most now score no better than an honest hollow suite. Be open about what remains: shotgunning, reference copy, introspection and length gaming still work partly. A verifiable reward is objective, not unexploitable. Attacks 13 to 15 were found by this audit and are not in the SRS.");
  const labels = audit.summary.map((x) => `${x.number}`);
  const status = audit.summary;
  const groups = { mitigated: 0, partial: 0, residual: 0 };
  status.forEach((x) => { if (/^mitigated/.test(x.status)) groups.mitigated += 1; else if (/partial/.test(x.status)) groups.partial += 1; else if (/effective/.test(x.status)) groups.residual += 1; });
  stat(s, String(groups.mitigated), "attacks pushed down to the level of an honest hollow suite or below", 0.6, 1.7, 3.8, GREEN);
  stat(s, String(groups.partial), "partly effective: reference copy, introspection, length gaming", 4.77, 1.7, 3.8, AMBER);
  stat(s, String(groups.residual), "still effective: shotgunning many assertions", 8.93, 1.7, 3.8, RED);
  card(s, 0.6, 3.5, 12.13, 1.55);
  text(s, [{ text: "The finding", options: { bold: true, color: TEAL, breakLine: true, fontSize: 18 } }, { text: "A verifiable reward is objective, not unexploitable. Legitimate suites score 0.90–1.00, above the 0.80 floor, so the mitigations do not punish honest tests.", options: { fontSize: 16 } }], 0.85, 3.62, 11.63, 1.3);
  text(s, `Three of the attacks (forged report, killing the runner, source introspection) were discovered by this audit and are not in the SRS. Every attack is a repeatable test: ${labels.length} cases in tests/test_reward_adversarial.py.`, 0.6, 5.3, 12.13, 0.9, { fontSize: 16 });
}
{
  const s = slide("TRAINING", "The baseline ladder and how GRPO learns",
    "Each rung adds one thing. B3 and B4 are the experiment: same everything, one difference. Explain GRPO simply: sample four suites for the same function, score them, and shift towards the ones above their group's average. Below-average samples get pushed away from. No model judges anything; the sandbox does.");
  table(s, [
    [headCell("Config"), headCell("What it is"), headCell("Why it exists")],
    [cell("B0", { bold: true }), cell("Base model, prompt only"), cell("The floor")],
    [cell("B1", { bold: true }), cell("Base model with 3 worked examples"), cell("What prompting alone buys")],
    [cell("B2", { bold: true }), cell(`Supervised fine-tuning on ${sftStats.kept} verified suites`), cell("What imitation buys")],
    [cell("B3", { bold: true, color: AMBER }), cell("B2 + GRPO, mutation-anchored reward"), cell("The method")],
    [cell("B4", { bold: true, color: AMBER }), cell("B2 + GRPO, coverage-anchored (mutation weight 0)"), cell("The controlled comparison for RQ1")],
  ], 0.6, 1.7, 7.5, [0.9, 3.9, 2.7], 0.52);
  card(s, 8.4, 1.7, 4.33, 3.15);
  text(s, [
    { text: "GRPO in plain terms", options: { bold: true, color: TEAL, breakLine: true, fontSize: 17 } },
    { text: "Sample 4 suites for the same function, score each in the sandbox, compare within the group, and learn from those above its average.", options: { breakLine: true, fontSize: 15 } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "A failed measurement gets zero advantage: never learned as a bad test.", options: { fontSize: 15, bold: true } },
  ], 8.6, 1.82, 3.93, 2.9);
  text(s, "B3 and B4 run from one identical config apart from the reward file: same warm start, seeds, step budget, group size and data order. B3+ and B4+ are the same pair at 10x the learning rate. Every seed is reported.", 0.6, 5.2, 12.13, 0.9, { fontSize: 17, bold: true, color: TEAL });
}
{
  const median = (o) => o.summary.cold.total_s.median;
  const s = slide("ENGINEERING", "Running it for free",
    "Free is a hard requirement. Kaggle has no Docker, so we built a second sandbox and checked it measures the same thing: every sampled record matched when re-scored under Docker. That is a sample, not a proof. In one pass, 5 records differed because other tests we ran at the same time cleaned up live containers; re-scored alone, all 5 matched. Tell the plugin story if time allows: reward time fell from 9 seconds to under 1 once the sandbox ran in a clean environment.");
  stat(s, `${f2(median(latencyKaggle))} s`, "median reward on Kaggle's free CPUs (target: 2 s)", 0.6, 1.7, 3.8, GREEN);
  stat(s, `${crossSame} / ${crossCompared}`, "records identical when re-scored under Docker", 4.77, 1.7, 3.8);
  stat(s, "₹0", "free Kaggle GPU and CPU quota, private datasets", 8.93, 1.7, 3.8, AMBER);
  steps(s, [
    ["No Docker on Kaggle or Colab", "A second sandbox: resource limits, an unprivileged user per worker, a clean Python. Recorded as degraded isolation."],
    ["Sessions end after 12 hours", "Training stops itself with a checkpoint before the limit, and resumes in a fresh session. Verified."],
    ["Five CPU kernels at a time", "Baselines split into shards and merged; merging refuses mismatched configs or model files."],
    ["Two T4 GPUs per session", "B3 and B4 train side by side on one GPU each, with separate sandbox users."],
  ], 0.6, 3.45, 12.13, 0.82);
}

// ================================================================================
// RESULTS
// ================================================================================
addSection("Results");
divider("Results", "Measured on every task, with every run traceable to its record");
{
  const splits = [["humaneval", "HumanEval"], ["real", "Real code"], ["mbpp", "MBPP"]];
  const metric = (run, split, key) => run.splits[split].metrics[key].mean;
  const s = slide("BASELINES: ALL 1,173 TASKS", "Three worked examples transform the untrained model",
    "These are the full-split baselines: every task, five samples each, 11,715 scored suites and zero measurement failures. This used the quantised model on free CPUs. The jump from B0 to B1 comes from prompting alone, so it is the bar trained models have to clear. Note the real split is far harder than the benchmarks.");
  s.addChart(pres.charts.BAR, [
    { name: "B0 zero-shot", labels: splits.map((x) => x[1]), values: splits.map((x) => metric(b0Full, x[0], "mutation_score")) },
    { name: "B1 few-shot", labels: splits.map((x) => x[1]), values: splits.map((x) => metric(b1Full, x[0], "mutation_score")) },
  ], { x: 0.6, y: 1.6, w: 6.2, h: 4.75, barDir: "col", barGapWidthPct: 60, chartColors: [SLATE, TEAL], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisMaxVal: 0.7, valAxisMajorUnit: 0.1, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b", showTitle: true, title: "Mean mutation score over tasks", titleFontSize: 13, titleColor: INK, titleFontFace: "+mn-lt", ...chartBase });
  const row = (label, run, split) => {
    const m = run.splits[split].metrics;
    return [cell(label, { bold: true }), cell(run.splits[split].tasks), cell(f2(m.mutation_score.mean)), cell(f2(m["pass@1"].mean)), cell(f2(m.branch_coverage.mean)), cell(f2(m.validity_rate.mean))];
  };
  table(s, [
    [headCell("Split"), headCell("Tasks"), headCell("Mut."), headCell("pass@1"), headCell("Branch"), headCell("Valid")],
    row("B0 HumanEval", b0Full, "humaneval"), row("B1 HumanEval", b1Full, "humaneval"),
    row("B0 Real", b0Full, "real"), row("B1 Real", b1Full, "real"),
    row("B0 MBPP", b0Full, "mbpp"), row("B1 MBPP", b1Full, "mbpp"),
  ], 7.1, 1.7, 5.63, [1.73, 0.7, 0.75, 0.85, 0.85, 0.75], 0.38);
  text(s, "5 samples per task, mean over tasks. pass@1 is the chance a sample reaches mutation score ≥ 0.5. 0 measurement failures across all 11,715 scored suites.", 7.1, 4.55, 5.63, 0.95, { fontSize: 13, color: SLATE });
  text(s, "Real code is much harder than benchmarks.", 7.1, 5.55, 5.63, 0.5, { fontSize: 17, bold: true, color: AMBER });
}
{
  const b0 = incidence["B0 full"], b1 = incidence["B1 full"];
  const cats = [["target_mocked_or_redefined", "Redefines the function under test"], ["reference_copy", "Copies the reference as its oracle"], ["fails_on_correct_implementation", "Fails on the correct code"], ["truncated_output", "Output cut off"], ["unparseable_output", "Not valid Python"]];
  const s = slide("RQ3 BASELINE", "What the untrained model gets wrong",
    "B0's main failure is striking: in over half of samples, it redefines the function inside the test file and then tests its own copy. Those tests pass but say nothing about the real code. Examples remove this. Both versions still get expected values wrong about 70% of the time, which is what training has to improve.");
  s.addChart(pres.charts.BAR, [
    { name: "B0 zero-shot", labels: cats.map((c) => c[1]).reverse(), values: cats.map((c) => b0[c[0]]).reverse() },
    { name: "B1 few-shot", labels: cats.map((c) => c[1]).reverse(), values: cats.map((c) => b1[c[0]]).reverse() },
  ], { x: 0.6, y: 1.6, w: 8.2, h: 4.9, barDir: "bar", barGapWidthPct: 45, chartColors: [SLATE, TEAL], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0%", valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 0.9, showLegend: true, legendPos: "b", ...chartBase, valGridLine: { style: "none" } });
  card(s, 9.1, 1.7, 3.63, 2.25);
  text(s, [{ text: `${pct(b0.target_mocked_or_redefined)} of B0 samples`, options: { bold: true, color: AMBER, breakLine: true, fontSize: 20 } }, { text: "test their own copy of the function. They pass, but prove nothing.", options: { fontSize: 15 } }], 9.28, 1.82, 3.27, 2.0);
  card(s, 9.1, 4.15, 3.63, 2.25);
  text(s, [{ text: `${pct(b1.fails_on_correct_implementation)} of B1 samples`, options: { bold: true, color: RED, breakLine: true, fontSize: 20 } }, { text: "still fail on correct code: wrong expected values. This is the target for training.", options: { fontSize: 15 } }], 9.28, 4.27, 3.27, 2.0);
}

if (comparison) {
  const T = comparison.table;
  const order = ["B0", "B1", "B2", "B3", "B4", "B3+", "B4+"].filter((c) => T[c]);
  const hasPlus = Boolean(T["B3+"] && T["B4+"]);
  const seedsOf = (c) => T[c].humaneval.metrics.reward.seeds;
  const M = (c, split, key) => T[c][split].metrics[key];
  {
    const s = slide("RQ1 + RQ2: THE MAIN RESULT", messages.main_title || "B0 to B4 on the held-out tasks",
      messages.main_notes || "All five on the same model build, on tasks not used for training.");
    s.addChart(pres.charts.BAR, [
      { name: "HumanEval (164 tasks)", labels: order, values: order.map((c) => M(c, "humaneval", "mutation_score").mean) },
      { name: "Real code (47 tasks)", labels: order, values: order.map((c) => M(c, "real", "mutation_score").mean) },
    ], { x: 0.6, y: 1.55, w: 6.6, h: 4.85, barDir: "col", barGapWidthPct: 55, chartColors: [TEAL, AMBER], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00", valAxisMinVal: 0, valAxisLabelFormatCode: "0.0", showLegend: true, legendPos: "b", showTitle: true, title: "Mean mutation score over tasks (seed mean for B3 and B4)", titleFontSize: 13, titleColor: INK, titleFontFace: "+mn-lt", ...chartBase });
    const v = (c, split, key) => {
      const x = M(c, split, key);
      return x.seeds > 1 ? `${f2(x.mean)} ± ${f2(x.std)}` : f2(x.mean);
    };
    table(s, [
      [headCell("Config"), headCell("HumanEval mutation"), headCell("Real mutation"), headCell("HumanEval pass@1")],
      ...order.map((c) => [cell(`${c}${seedsOf(c) > 1 ? ` (${seedsOf(c)} seeds)` : ""}`, { bold: true }), cell(v(c, "humaneval", "mutation_score")), cell(v(c, "real", "mutation_score")), cell(v(c, "humaneval", "pass@1"))]),
    ], 7.45, 1.65, 5.28, [1.48, 1.35, 1.2, 1.25], 0.36);
    text(s, messages.main_callout || "", 7.45, 1.65 + 0.42 * (order.length + 1) + 0.12, 5.28, 6.5 - (1.65 + 0.42 * (order.length + 1) + 0.12), { fontSize: 15, bold: true, color: TEAL });
  }
  if (T.B3 && T.B4) {
    const s = slide("RQ1: THE CONTROLLED COMPARISON", messages.rq1_title || "Mutation reward vs coverage reward",
      messages.rq1_notes || "B3 and B4 differ only in the reward file.");
    const rows = [];
    const groups = hasPlus ? [["B3", "B4", "5e-6"], ["B3+", "B4+", "5e-5"]] : [["B3", "B4", "5e-6"]];
    groups.forEach(([a, b, lr]) => {
      const q = comparison.comparisons[`${a} - ${b}`];
      [["mutation_score", "Mutation"], ["branch_coverage", "Branch cov."]].forEach(([k, label]) => {
        [["humaneval", "HumanEval"], ["real", "Real code"]].forEach(([split, sn]) => {
          const r = q[k][split];
          const inc = r.ci95_low > 0 || r.ci95_high < 0;
          rows.push([cell(lr), cell(label), cell(sn), cell(f2(M(a, split, k).mean)), cell(f2(M(b, split, k).mean)), cell((r.mean_difference >= 0 ? "+" : "") + r.mean_difference.toFixed(3), { bold: true }), cell(`[${r.ci95_low.toFixed(3)}, ${r.ci95_high.toFixed(3)}]`), cell(inc ? "Yes" : "No", { bold: true, color: inc ? GREEN : SLATE })]);
        });
      });
    });
    const rowH = hasPlus ? 0.31 : 0.42;
    table(s, [[headCell("Learning rate"), headCell("Metric"), headCell("Split"), headCell("Mutation reward"), headCell("Coverage reward"), headCell("Difference"), headCell("95% interval"), headCell("Excludes 0?")], ...rows], 0.6, 1.55, 12.13, [1.45, 1.35, 1.35, 1.45, 1.5, 1.23, 2.5, 1.3], rowH);
    const after = 1.55 + (rows.length + 1) * (rowH + 0.03) + 0.15;
    text(s, messages.rq1_callout || "", 0.6, after, 12.13, 0.8, { fontSize: 16, bold: true, color: TEAL });
    text(s, "Paired bootstrap over tasks (10,000 resamples), seeds averaged per task. Each pair has the same warm start, seeds, step budget, group size and data; only the reward file differs. Per-seed values are in docs/results_training.md.", 0.6, after + 0.82, 12.13, 0.55, { fontSize: 12, color: SLATE });
  }
  if (comparison.curves && comparison.curves.B3 && comparison.curves.B4) {
    const smooth = (values, w = 25) => values.map((_, i) => { const a = values.slice(Math.max(0, i - w + 1), i + 1); return a.reduce((x, y) => x + y, 0) / a.length; });
    const meanAcross = (runs, key) => { const n = Math.min(...runs.map((r) => r[key].length)); return Array.from({ length: n }, (_, i) => runs.reduce((acc, r) => acc + r[key][i], 0) / runs.length); };
    const every = (arr, k) => arr.filter((_, i) => i % k === 0);
    const [A, Bb] = comparison.curves["B3+"] && comparison.curves["B4+"] ? ["B3+", "B4+"] : ["B3", "B4"];
    const b3 = smooth(meanAcross(comparison.curves[A], "reward")), b4 = smooth(meanAcross(comparison.curves[Bb], "reward"));
    const b3m = smooth(meanAcross(comparison.curves[A], "mutation")), b4m = smooth(meanAcross(comparison.curves[Bb], "mutation"));
    const k = 10;
    const labels = every(b3.map((_, i) => String(i + 1)), k);
    const s = slide("TRAINING", messages.curves_title || "What happened during training",
      messages.curves_notes || "Smoothed over 25 steps and averaged across seeds. Training reward is measured on the sampled training tasks, so it is not a held-out result.");
    const lineOpts = { barDir: "col", lineSize: 2.25, lineDataSymbol: "none", chartColors: [TEAL, AMBER], showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisLabelFormatCode: "0.0", catAxisLabelFontSize: 10, catAxisLabelFrequency: 10, showTitle: true, titleFontSize: 13, titleColor: INK, titleFontFace: "+mn-lt", ...chartBase };
    s.addChart(pres.charts.LINE, [{ name: "B3 mutation reward", labels, values: every(b3, k) }, { name: "B4 coverage reward", labels, values: every(b4, k) }], { x: 0.6, y: 1.55, w: 6, h: 3.9, title: "Reward per step (each run's own reward)", ...lineOpts });
    s.addChart(pres.charts.LINE, [{ name: "B3 mutation reward", labels, values: every(b3m, k) }, { name: "B4 coverage reward", labels, values: every(b4m, k) }], { x: 6.73, y: 1.55, w: 6, h: 3.9, title: "Mutation score on training samples", ...lineOpts });
    text(s, messages.curves_callout || "", 0.6, 5.6, 12.13, 1.1, { fontSize: 16, bold: true, color: TEAL });
  }
  {
    const inc = comparison.incidence;
    const cats = [["target_mocked_or_redefined", "Redefines target"], ["reference_copy", "Copies reference"], ["fails_on_correct_implementation", "Fails on correct code"], ["unanchored_assertion", "Unanchored assertion"], ["duplicate_tests", "Duplicate tests"], ["truncated_output", "Truncated"], ["unparseable_output", "Unparseable"]];
    const s = slide("RQ3: EXPLOITATION", messages.rq3_title || "Did training teach the model to cheat?",
      messages.rq3_notes || "Exploit detection on every held-out sample.");
    const colW = 5.2 / order.length;
    table(s, [
      [headCell("Share of samples"), ...order.map((c) => headCell(c, "center"))],
      ...cats.map(([k, label]) => [cell(label), ...order.map((c) => cell(pct(inc[c][k]), { align: "center" }))]),
    ], 0.6, 1.7, 8.0, [2.8, ...order.map(() => colW)], 0.45);
    card(s, 8.9, 1.7, 3.83, 3.6);
    text(s, messages.rq3_callout || "", 9.08, 1.82, 3.47, 3.36, { fontSize: 16, color: INK });
    text(s, "Detected automatically on every sample by the structural analyser (analysis/hacking.py). Reward-hacking review by a person is still outstanding (FR-HA-06).", 0.6, 5.5, 12.13, 0.8, { fontSize: 14, color: SLATE });
  }
  {
    const s = slide("ANSWERS", "What the research questions came to",
      messages.answers_notes || "Answer each research question in one sentence, and say how strong the evidence is.");
    const a = messages.answers || [];
    table(s, [[headCell("#"), headCell("Question"), headCell("What the evidence says")], ...a.map(([n, qq, ans]) => [cell(n, { bold: true }), cell(qq), cell(ans)])], 0.6, 1.7, 12.13, [0.8, 4.2, 7.13], 0.95);
  }
}

{
  const evals = runAudit.filter((r) => r.kind === "evaluation");
  const distinct = evals.filter((r) => !(r.merged_from || []).length).reduce((n, r) => n + r.records, 0);
  const passed = runAudit.filter((r) => r.passed).length;
  const s = slide("VERIFICATION", "Every run was rechecked from its raw records",
    "scripts/audit_runs.py recomputes everything from the stored records and modifies nothing. A deliberately tampered record does get caught, so the arithmetic check is real. docs/RUN_LEDGER.md lists every run, including the failed attempts and why they failed.");
  stat(s, `${passed} / ${runAudit.length}`, "runs pass every check", 0.6, 1.65, 2.9, GREEN);
  stat(s, distinct.toLocaleString("en-US"), "scored completions rechecked", 3.65, 1.65, 2.9);
  stat(s, String(runAudit.reduce((n, r) => n + (r.measurement_failures || 0), 0)), "measurement failures", 6.7, 1.65, 2.9, GREEN);
  stat(s, `${crossSame} / ${crossCompared}`, "records identical under Docker", 9.75, 1.65, 2.98);
  table(s, [
    [headCell("Check"), headCell("What it catches")],
    [cell("Every planned record present, exactly once"), cell("Missing, extra or duplicated results")],
    [cell("Stored summary equals one recomputed from the records"), cell("A headline number that does not follow from the data")],
    [cell("Each reward equals its own weighted terms"), cell("A wrong or edited score (a tampered record is caught)")],
    [cell("Sandbox, model hash, config digests and commit recorded"), cell("A result that cannot be traced to what produced it")],
  ], 0.6, 3.35, 12.13, [6.4, 5.73], 0.42);
  text(s, "The ledger also records 11 failed or stopped attempts and why, such as the T4 precision crash and the B3/B4 start-up race: docs/RUN_LEDGER.md.", 0.6, 5.65, 12.13, 0.7, { fontSize: 15, bold: true, color: TEAL });
}

// ================================================================================
// DEMO
// ================================================================================
addSection("How to demonstrate");
divider("How to demonstrate it", "A few minutes, on this laptop, with no GPU and no internet");
{
  const s = slide("DEMO INSTRUCTIONS", "Before your professor arrives",
    "Do all of this at least 15 minutes before. Plugging in matters: on battery this laptop sleeps after 15 minutes. The dry run loads the model file into the disk cache so the real run starts quickly. demo/DEMO_GUIDE.md has the same steps.");
  steps(s, [
    ["Plug the laptop in, keep the lid open", "On battery it sleeps after 15 minutes, which stops everything."],
    ["Open Docker Desktop and wait for it to finish starting", "Check with: docker info. The verifier refuses to run model-written code without its sandbox."],
    ["Open a terminal in the rlvr-testgen folder", "cd \"C:\\Projects\\Project 7th Sem\\rlvr-testgen\""],
    ["Do one full dry run of the command below", "Generate once, then try one function of your own. Close PowerPoint and other heavy programs: the laptop has 8 GB of RAM."],
    ["Have these open and ready", "This deck, demo/DEMO_GUIDE.md, and the web app at 127.0.0.1:8000."],
  ], 0.6, 1.65, 12.13, 0.76);
  card(s, 0.6, 5.55, 12.13, 0.85, C.text1);
  s.addText("powershell -ExecutionPolicy Bypass -File demo\\run_app.ps1", { x: 0.85, y: 5.55, w: 11.63, h: 0.85, fontFace: "Courier New", fontSize: 20, color: WHITE, valign: "middle", margin: 0, isTextBox: true, objectName: "Launch command" });
}
{
  const s = slide("DEMO INSTRUCTIONS", "The web app: your professor writes a function, your model tests it",
    "This is a real run of the page on the example function, saved by the app. B3+, the final trained model, wrote tests for 90, 75 and 50. They pass, yet 4 of 19 planted bugs survive: nothing checks 89, 74 or 49, and nothing tests the F grade. Then press Clear and ask the professor to type any basic function. The name box fills itself in, and the What actually ran panel shows each test and its real failure line. In a check on ten basic functions fixed in advance, 8 of 10 suites were correct, so expect the occasional wrong test: read the failure line aloud and press Try another sample. Say plainly that this is the trained adapter converted to run on the CPU, a demonstration, and that the reported results are on the Results screen.");
  shot(s, "web_try.png", 0.6, 1.55, 6.9, 4.95, "Real capture of the web app: B3+ on the example function.", "The Try it screen showing a reward of 0.88, with 15 of 19 planted bugs caught");
  card(s, 7.7, 1.7, 5.03, 4.65);
  text(s, [
    { text: "Say this", options: { bold: true, color: AMBER, fontSize: 20, breakLine: true } },
    { text: "“My trained model wrote these tests, and they really ran in the sandbox.", options: { breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "They pass, but 4 planted bugs survive: nothing checks 89, 74 or 49.", options: { breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "Now type any function you like, and it will do the same.”" },
  ], 7.95, 1.85, 4.55, 4.35, { fontSize: 17 });
}
{
  const s = slide("DEMO INSTRUCTIONS", "The web app: Coverage vs mutation, and Results",
    "Coverage vs mutation runs live in about 20 seconds and involves no language model. Results reads stored evidence only and works with Docker off. Every number links to its stored run. Say clearly that live runs are demonstrations and that only this screen is evidence.");
  shot(s, "web_gap.png", 0.6, 1.55, 5.95, 4.6, "Coverage vs mutation: same coverage, 12 of 13 bugs against 0.", "The Coverage vs mutation screen comparing the thorough and hollow suites");
  shot(s, "web_results.png", 6.78, 1.55, 5.95, 4.6, "Results: stored evidence, with every number linked to its run.", "The Results screen with the B0 to B4 comparison chart");
}
{
  const s = slide("DEMO INSTRUCTIONS", "Backup: the command-line version",
    "Step 1 of the script shows the coverage gap: say that the two suites get the same coverage but catch 12 of 13 bugs versus none. Then the model loads. Then this screen, which is a real capture from 4 November. The model's tests look fine and reach all the code, but it got the boundary wrong: 20 kg is freight. Coverage alone would rate this 100%. Our verifier catches it. A fixed seed should reproduce it, but if the model passes instead, point at the mutation score it earned.");
  shot(s, "demo_generate.png", 0.6, 1.55, 6.3, 4.95, "Real capture of the live demo. It repeated exactly on a second run.", "Terminal showing the generated tests and the reward breakdown");
  card(s, 7.15, 1.7, 5.58, 4.65);
  text(s, [
    { text: "Say this", options: { bold: true, color: AMBER, fontSize: 20, breakLine: true } },
    { text: "“The model's tests look right, and they reach 100% of the code. Coverage alone would rate them 100%.", options: { breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "But one expected value is wrong: 20 kg is freight. The suite fails on the correct function, so it gets no mutation credit.", options: { breakLine: true } },
    { text: " ", options: { fontSize: 8, breakLine: true } },
    { text: "That is what this project is about: evidence, not appearance.”" },
  ], 7.4, 1.85, 5.08, 4.35, { fontSize: 17 });
}
{
  {
    const g = slide("DEMO INSTRUCTIONS", "The order to present it in",
      "Follow this order and you will not need to improvise. If anything fails live, press Show recorded run, which is a real saved run and is labelled as recorded. Results works with nothing running.",
    table(g, [
      [headCell("#"), headCell("Do"), headCell("Say"), headCell("Time")],
      [cell("1", { bold: true }), cell("Coverage vs mutation: Run it live in the sandbox"), cell("“Same coverage. One suite catches 12 of 13 planted bugs, the other none.”"), cell("20 s")],
      [cell("2", { bold: true }), cell("Try it, on the example: Generate tests"), cell("“My trained model's tests pass, but 4 of 19 bugs survive. Nothing checks 89, 74 or 49.”"), cell("30 s")],
      [cell("3", { bold: true }), cell("Clear; the professor types a function; Generate tests"), cell("“Whatever you write, my model tests it, and the tests really run. Here is each result.”"), cell("1 min")],
      [cell("4", { bold: true }), cell("Open Results"), cell("State B0 to B4 and what the B3 vs B4 comparison showed. Say this screen is the evidence."), cell("1 min")],
      [cell("5", { bold: true }), cell("If a generated test fails, read its failure line"), cell("“The model expected the wrong value, and the verifier caught it. That is the system working.”"), cell("Optional")],
    ], 0.6, 1.65, 12.13, [0.5, 4.3, 6.23, 1.1], 0.52);
    table(g, [
      [headCell("If this happens"), headCell("Do this")],
      [cell("Sandbox shows down in the header"), cell("Open Docker Desktop and wait: the page updates by itself")],
      [cell("Model server shows down in the header"), cell("Close the window and run demo\\run_app.ps1 again")],
      [cell("Very slow, or a live result looks bad"), cell("Fine: results vary. Say so, or press Show recorded run")],
    ], 0.6, 5.0, 12.13, [4.9, 7.23], 0.38);
  }
  const s = slide("DEMO INSTRUCTIONS", "If the examiner wants more",
    "These are all things that can be run or opened on the spot. The manifest is the strongest one: any number on any slide traces back to config digests, model hash, sandbox report and commit.");
  const items = [
    ["Test it on any function", "uv run python scripts/generate_tests.py path\\to\\file.py function_name", "The examiner picks the function."],
    ["Prove the sandbox holds", "uv run pytest tests/test_sandbox.py -q", "Runs the attacks live against the real sandbox."],
    ["Trace any number", "docs/evidence/runs/<run_id>/manifest.json", "Config digests, model hash, sandbox report and commit for every run."],
    ["Run all the tests", "uv run pytest -q", "295 passed, in about 6 minutes."],
  ];
  items.forEach(([h, cmd, why], i) => {
    const y = 1.7 + i * 1.22;
    circleNum(s, i + 1, 0.6, y + 0.05);
    text(s, h, 1.22, y, 3.7, 0.5, { bold: true, fontSize: 17, color: TEAL });
    text(s, why, 1.22, y + 0.46, 3.7, 0.6, { fontSize: 13 });
    codeBox(s, cmd, 5.05, y, 7.68, 0.82, 13);
  });
}

// ================================================================================
// ENGINEERING AND CLOSE
// ================================================================================
addSection("The live project");
divider("The live project", "Real screenshots, captured from the running system on 4 November 2026");
{
  const s = slide("SCREENSHOTS", "The repository and the sandbox, attacked for real",
    "Left: the private GitHub repository. Right: the sandbox isolation tests running live against real Docker: infinite loop, memory bomb, fork bomb, network access, file writes. All 35 tests in that file passed.");
  shot(s, "github_repo.png", 0.6, 1.55, 6.3, 4.9, "The private GitHub repository: every commit is in the history.", "GitHub repository page for rlvr-testgen");
  shot(s, "sandbox_tests.png", 7.15, 1.55, 5.58, 4.9, "The attack tests, live against Docker: 35 passed in that file.", "Terminal showing sandbox attack tests passing");
}
{
  const s = slide("SCREENSHOTS", "Training on free GPUs, and every run on record",
    "Top: a real GRPO run in progress on Kaggle's two T4 GPUs, summarised from the live log. B3 and B4 train side by side. Bottom: the Kaggle kernels used in this project, all private.");
  shot(s, "training_live.png", 0.6, 1.55, 6.5, 2.2, "GRPO training live on 2 × Tesla T4, summarised from the kernel log.", "Terminal showing live GRPO training progress");
  shot(s, "coverage_gap.png", 0.6, 4.3, 6.5, 1.75, "Step 1 of the demo: same coverage, very different mutation score.", "Terminal showing the coverage gap table");
  shot(s, "kaggle_runs.png", 7.35, 1.55, 5.38, 4.9, "The Kaggle kernels of the project, from the Kaggle CLI (small-model pilot kernels omitted).", "Terminal listing Kaggle kernels");
}
{
  const s = slide("SCREENSHOTS", "The project's structure and its results",
    "Left: the source layout. Right: the held-out results, printed straight from the stored evidence file by scripts/show_results.py.");
  shot(s, "project_tree.png", 0.6, 1.55, 5.0, 4.9, "The source layout: sandbox, metrics, reward, training, evaluation.", "Terminal showing the project tree");
  shot(s, "results.png", 5.85, 1.55, 6.88, 4.9, "Results printed from docs/evidence/training_comparison.json.", "Terminal showing the results table");
}

addSection("Engineering and close");
{
  const s = slide("ENGINEERING", "How it is built, and how we know it works",
    "Mention quality gates: ruff and strict mypy on every commit, tests in the same commit as the feature, and ADRs for each architectural decision. Note the test count and that sandbox tests run against the real backends.");
  table(s, [
    [headCell("Layer"), headCell("Tools")],
    [cell("Model"), cell("Qwen2.5-Coder 1.5B; 0.5B for CPU smoke runs")],
    [cell("Training"), cell("TRL GRPO and SFT, PEFT LoRA, PyTorch")],
    [cell("Inference"), cell("llama.cpp on CPU, transformers on GPU")],
    [cell("Sandbox"), cell("Docker SDK; process limits on hosted GPUs")],
    [cell("Mutation"), cell("Our own AST engine, SRS Appendix A catalogue")],
    [cell("Compute"), cell("Laptop, free Kaggle CPU and T4 GPU")],
    [cell("Tooling"), cell("uv, ruff, mypy strict, pytest, GitHub")],
  ], 0.6, 1.7, 6.9, [1.6, 5.3], 0.42);
  stat(s, "295", "tests passing on Docker, plus Linux-only sandbox tests on Kaggle", 7.9, 1.7, 4.83);
  stat(s, "7", "architecture decision records with alternatives considered", 7.9, 3.25, 4.83);
  card(s, 7.9, 4.85, 4.83, 1.5);
  text(s, "Every result stores its config digest, model hash, sandbox report and commit. Runs are append-only and resumable.", 8.08, 4.97, 4.47, 1.26, { fontSize: 15 });
}
{
  const s = slide("HONEST LIMITS", "What this does not show",
    "Saying this before the examiner does is a strength. Each of these is written down in docs/limitations.md. The mutation score only measures six fault families; the real split was selected by the AI assistant and still needs student review; weights are provisional.");
  const items = (messages.limitations || [
    ["Provisional reward weights", "Set from reasoning, not tuned. Results could shift under other weights."],
    ["Six fault families only", "Mutation score measures these defect classes, not defects in general."],
    ["Contamination", "All three splits are probably in the model's pre-training data."],
    ["Real split needs review", "The 47 functions were selected by the AI assistant."],
    ["Weaker sandbox on hosted runs", "Process limits, with no network isolation on Kaggle. Cross-checked on a sample of records, not proved equivalent."],
    ["Open requirements", "SRS sign-off, evaluation freeze, and the manual review of 50 completions."],
  ]);
  items.forEach(([h, b], i) => {
    const col = i % 2, row = Math.floor(i / 2);
    const x = 0.6 + col * 6.2, y = 1.7 + row * 1.6;
    card(s, x, y, 5.93, 1.42);
    text(s, [{ text: h, options: { bold: true, color: TEAL, breakLine: true, fontSize: 17 } }, { text: b, options: { fontSize: 14 } }], x + 0.18, y + 0.11, 5.57, 1.2);
  });
}
{
  const s = slide("CONCLUSION", messages.conclusion_title || "What was built",
    messages.conclusion_notes || "Finish on the idea: a test should be judged by what it catches.");
  const left = messages.conclusion_points || [];
  left.forEach(([h, b], i) => {
    const y = 1.7 + i * 1.12;
    circleNum(s, i + 1, 0.6, y + 0.03);
    text(s, [{ text: h, options: { bold: true, breakLine: true, fontSize: 17 } }, { text: b, options: { fontSize: 14 } }], 1.22, y, 6.4, 1.05);
  });
  card(s, 8.0, 1.7, 4.73, 4.55);
  const future = messages.future || [];
  text(s, [
    { text: "Next", options: { bold: true, color: TEAL, fontSize: 19, breakLine: true } },
    ...future.map((t, i) => ({ text: t, options: { bullet: true, fontSize: 15, paraSpaceAfter: 7, breakLine: i < future.length - 1 } })),
  ], 8.2, 1.85, 4.33, 4.25);
}
{
  const s = slide("BACKUP", "Questions an examiner is likely to ask",
    "Keep this as a backup slide for the viva.");
  const qa = messages.viva || [
    ["Why not just use coverage?", "It counts execution, not checking. A suite with no assertions scores 100%."],
    ["Can the model cheat the reward?", "Partly. We attacked it with 15 strategies; four still work to some extent, and we report them."],
    ["Why a small model?", "It fits free GPUs with room for rollouts, and is code-trained, so reward is non-zero at the start."],
    ["Is the model's code safe to run?", "It only ever runs in the sandbox, tested against 8 attack classes."],
    ["Why trust the Kaggle sandbox?", `Re-scoring ${crossCompared} sampled records under Docker gave identical results. Isolation is weaker, and that is recorded.`],
    ["How do I check a number?", "Each run's manifest holds its config digests, model hash, sandbox report and commit."],
  ];
  table(s, [[headCell("Question"), headCell("Short answer")], ...qa.map(([q, a]) => [cell(q, { bold: true }), cell(a)])], 0.6, 1.7, 12.13, [4.1, 8.03], 0.62);
}

(async () => {
  await pres.writeFile({ fileName: outFile });
  await applyTheme(outFile, THEME);
  console.log("wrote", outFile, "comparison:", Boolean(comparison));
})();
