// Supervisor-meeting deck: framing, ablation plan, key metric per experiment, rollout videos.
//   NODE_PATH=<dir with pptxgenjs, react-icons, react, react-dom, sharp> node build_deck.js <out.pptx> <apply_theme.js>
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const { FaEye, FaBrain, FaBullhorn } = require("react-icons/fa");

const OUT = process.argv[2];
const { applyTheme } = require(process.argv[3]);
const MEDIA = path.join(__dirname, "media");

// Ink slate for title/closing slides, white content slides; the series colours are the report's (MLP blue,
// LSTM orange, GRU green, FS16 pink, LSTM-BPTT256 brown), so the deck reads like the PDF figures
const THEME = {
  name: "Perceive Remember Told",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "16212C", lt1: "FFFFFF", dk2: "1F3B4D", lt2: "EEF2F4",
    accent1: "2A78D6", accent2: "EB6834", accent3: "1BAF7A", accent4: "E87BA4", accent5: "9E3A12", accent6: "EDA100",
    hlink: "2A78D6", folHlink: "6250D6",
  },
};
const HEX = THEME.colors;
const MUTED = "52514E", GRID = "E6E6E3";
const SERIES = { MLP: HEX.accent1, FS16: HEX.accent4, "LSTM-BPTT16": HEX.accent2, "LSTM-BPTT256": HEX.accent5, GRU: HEX.accent3 };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";       // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Perceive, Remember, or Be Told";
pres.author = "Emerson Azevedo Aguiar";
const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "DARK", background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.2, w: 5.4, h: 1.6, fontSize: 38, bold: true,
                                color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.0, w: 5.4, h: 1.6, fontSize: 15,
                                color: "C9D6DF", valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "DARK_TOP", background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.4, w: 8.8, h: 0.8, fontSize: 30, bold: true,
                                color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 8.1, h: 0.75, fontSize: 24, bold: true,
                                color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Perceive, Remember, or Be Told · supervisor meeting, Nov 2026",
              options: { x: 0.5, y: 5.25, w: 6, h: 0.25, fontSize: 9, color: MUTED, margin: 0 } } },
  ],
  slideNumber: { x: 9.0, y: 5.25, w: 0.5, h: 0.25, fontSize: 9, color: MUTED, align: "right" },
});

// ---------- helpers ----------
async function icon(Component, colour = "FFFFFF") {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Component, { color: "#" + colour, size: 256 }));
  const png = await sharp(Buffer.from(svg)).resize(256, 256).png().toBuffer();
  return "image/png;base64," + png.toString("base64");
}
function dataUri(file) {
  return "data:image/png;base64," + fs.readFileSync(path.join(MEDIA, file)).toString("base64");
}
function imageSize(file) {
  const b = fs.readFileSync(path.join(MEDIA, file));
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };          // PNG IHDR
}
// Experiment tag in the top right of every content slide (the deck's motif: rounded pills)
function tag(slide, text) {
  slide.addText(text, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.15, x: 8.75, y: 0.42, w: 0.85, h: 0.42,
                        fill: { color: C.background2 }, color: C.text2, fontSize: 12, bold: true, align: "center",
                        valign: "middle", margin: 0, objectName: "Experiment tag" });
}
// A video with its poster frame, sized to the clip's aspect ratio inside the box, and a caption under it
function video(slide, name, x, y, w, maxH, caption) {
  const poster = `${name}_poster.png`;
  const { w: pw, h: ph } = imageSize(poster);
  let vw = w, vh = w * ph / pw;
  if (vh > maxH) { vh = maxH; vw = maxH * pw / ph; }
  const vx = x + (w - vw) / 2;
  slide.addShape(pres.shapes.RECTANGLE, { x: vx - 0.03, y: y - 0.03, w: vw + 0.06, h: vh + 0.06,
                                          fill: { color: C.background1 }, line: { color: "C3C2B7", width: 0.75 },
                                          objectName: `Frame ${name}` });
  slide.addMedia({ type: "video", path: path.join(MEDIA, `${name}.mp4`), cover: dataUri(poster),
                   x: vx, y, w: vw, h: vh, objectName: `Video ${name}` });
  if (caption) {
    slide.addText(caption, { x, y: y + vh + 0.1, w, h: 0.55, fontSize: 11, color: MUTED, valign: "top", margin: 0,
                             isTextBox: true, objectName: `Caption ${name}` });
  }
  return vh;
}
function bullets(items, opts = {}) {
  return items.map((t, i) => ({
    text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 6, ...opts },
  }));
}
// Rounded grey takeaway box (the same look as the results slides' takeaway, defined here for the framing slides)
function box(slide, text, x, y, w, h) {
  slide.addText(text, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.1, x, y, w, h, fill: { color: pres.SchemeColor.background2 },
                        fontSize: 12, color: pres.SchemeColor.text1, margin: 8, valign: "middle", objectName: "Takeaway" });
}
function rich(parts) {
  // [[text, bold], ...] -> runs
  return parts.map(([text, bold]) => ({ text, options: { bold: !!bold } }));
}
const CHART_TEXT = { catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontSize: 11,
                     valAxisLabelFontSize: 11, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
                     legendFontFace: "+mn-lt", legendFontSize: 11, legendColor: MUTED,
                     valGridLine: { color: GRID, size: 0.75 }, catGridLine: { style: "none" },
                     catAxisLineColor: "C3C2B7", valAxisLineShow: false,
                     titleFontFace: "+mn-lt", titleColor: MUTED, titleFontSize: 12 };
const AXIS_TITLE = { catAxisTitleColor: MUTED, valAxisTitleColor: MUTED, catAxisTitleFontSize: 11,
                     valAxisTitleFontSize: 11, catAxisTitleFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt" };

(async () => {
  const eye = await icon(FaEye), brain = await icon(FaBrain), horn = await icon(FaBullhorn);

  // ================= 1. Title =================
  pres.addSection({ title: "Framing" });
  let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Framing" });
  s.addText("Perceive, Remember, or Be Told", { placeholder: "title" });
  s.addText([
    { text: "When do RL wayfinding agents need memory, and what can stand in for it?", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "Semester project, ETH IVIA Lab · Emerson Azevedo Aguiar", options: { breakLine: true, fontSize: 13 } },
    { text: "Supervisor meeting, November 2026", options: { fontSize: 13 } },
  ], { placeholder: "body" });
  {
    const { w: pw, h: ph } = imageSize("room_twin_rooms_L64.png");
    const w = 3.3, h = w * ph / pw;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 6.25, y: 1.55, w: w + 0.3, h: h + 0.3, rectRadius: 0.12,
                                                fill: { color: C.background1 }, line: { type: "none" }, objectName: "Room card" });
    s.addImage({ path: path.join(MEDIA, "room_twin_rooms_L64.png"), x: 6.4, y: 1.7, w, h,
                 altText: "Twin-room memory task: cue alcove, corridor, two identical rooms" });
    s.addText("The twin-room memory task", { x: 6.25, y: 1.65 + h + 0.35, w: w + 0.3, h: 0.3, fontSize: 11,
                                             color: "C9D6DF", margin: 0, isTextBox: true });
  }
  s.addNotes("The project started as a comparison of design choices for RL navigation. This deck covers how it was " +
             "reframed (again on Nov 29, after a check of recent memory papers), the ablation plan that followed, and the " +
             "results, with the one key metric per experiment and rollout videos from the saved checkpoints.");

  // ================= 2. Three routes =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Framing" });
  s.addText("Three routes to what the agent needs", { placeholder: "title" });
  // The third line of each card: what the route is for a building's occupant (the eCAADe reading, Nov 29)
  const routes = [
    [eye, HEX.accent1, "Perceive", "Ray casts: walls, distance, colour. A leak like a colour place code is a route too.", "Landmarks"],
    [brain, HEX.accent2, "Remember", "Recurrent state (LSTM, GRU) or a frame stack. The horizon is set by the training window.", "A mental map"],
    [horn, HEX.accent3, "Be told", "Goal, position or cue put straight into the input, every step or every N steps.", "Signage"],
  ];
  routes.forEach(([img, col, head, body, building], i) => {
    const x = 0.5 + i * 3.05;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.2, w: 2.8, h: 2.65, rectRadius: 0.12,
                                                fill: { color: C.background2 }, line: { type: "none" }, objectName: `${head} card` });
    s.addShape(pres.shapes.OVAL, { x: x + 0.3, y: 1.4, w: 0.7, h: 0.7, fill: { color: col }, line: { type: "none" },
                                   objectName: `${head} icon circle` });
    s.addImage({ data: img, x: x + 0.47, y: 1.57, w: 0.36, h: 0.36, altText: `${head} icon` });
    s.addText(head, { x: x + 0.3, y: 2.2, w: 2.3, h: 0.4, fontSize: 18, bold: true, color: C.text2, margin: 0,
                      fontFace: "Cambria", isTextBox: true });
    s.addText(body, { x: x + 0.3, y: 2.6, w: 2.3, h: 0.8, fontSize: 13, color: C.text1, margin: 0, valign: "top",
                      isTextBox: true });
    s.addText([{ text: "In a building: ", options: { color: MUTED } }, { text: building, options: { bold: true, color: col } }],
              { x: x + 0.3, y: 3.42, w: 2.3, h: 0.3, fontSize: 12, margin: 0, isTextBox: true, objectName: `${head} building` });
  });
  s.addText(rich([["The design choices in the title mostly decide which route the agent uses. ", true],
                  ["So the question is not which agent wins, but when memory is needed at all and what can stand in for " +
                   "it: perception, being told, or the agent's own body.", false]]),
            { x: 0.5, y: 4.05, w: 8.9, h: 0.9, fontSize: 15, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  s.addNotes("The original results had a memoryless MLP beating the LSTM. Instead of hiding that, the plan turns it " +
             "into a conditional claim. Since Nov 29 the claim is narrower: memory, being told and the body substitute " +
             "for each other (E3T), and standard floorplans don't test memory (E1, E3). For architects the three routes " +
             "are landmarks, a mental map and signage.");

  // ================= 2b. What's known, what's open (Nov 29) =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Framing" });
  s.addText("Memory models are ranked already. What's left open", { placeholder: "title" });
  tag(s, "Lit.");
  {
    const panel = (x, w, head, colour, items) => {
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.15, w, h: 3.0, rectRadius: 0.1, fill: { color: C.background2 },
                                                  line: { type: "none" }, objectName: `${head} panel` });
      s.addText([{ text: head, options: { bold: true, color: colour, fontSize: 14, breakLine: true, paraSpaceAfter: 6 } },
                 ...items.map(([lead, rest], i) => [
                   { text: lead, options: { bold: true, bullet: true, paraSpaceAfter: 0 } },
                   { text: " " + rest, options: { breakLine: i < items.length - 1, paraSpaceAfter: 6 } }]).flat()],
                { x: x + 0.15, y: 1.27, w: w - 0.3, h: 2.8, fontSize: 11, color: C.text1, valign: "top", margin: 0,
                  isTextBox: true, objectName: `${head} text` });
    };
    panel(0.5, 4.3, "Already covered", "C4501F", [
      ["Memory benchmarks", "(POPGym, Memory Gym, MIKASA) rank LSTM, GRU, transformers and SSMs on tasks built to need memory."],
      ["RLBenchNet 2025", "PPO with MLP to Mamba-2: start with an MLP; only transformers and Mamba-2 solve MiniGrid Memory."],
      ["SRU 2025 (ETH RSL)", "robot mapless navigation: LSTM and GRU remember when, not where. The goal is always given."],
      ["Malegaonkar et al. 2026", "5 memory models in grid POMDPs: the reward's structure decides whether exploration helps memory."],
    ]);
    panel(5.1, 4.4, "Open, and where we sit", "1A8A5F", [
      ["Being told vs remembering.", "All of them fix what the agent is given. We cross memory demand (L) with how often the cue is told."],
      ["Does navigation need memory?", "No floorplan audit; Malegaonkar et al. only note that MiniGrid's 7 × 7 view makes the cue trivial."],
      ["Learned wayfinding proxies.", "Arabsheibani et al. (IJGIS 2026) rate route instructions with a memoryless PPO agent on a decision-point graph, and call the missing memory a limitation."],
    ]);
  }
  box(s, [{ text: "So the paper does not rank memory models: ", options: { bold: true } },
               { text: "E2's ranking is a replication. The new part is when memory is needed and what stands in for it." }],
           0.5, 4.3, 9.0, 0.62);
  s.addNotes("Checked Nov 29 (abstracts and full text read; web search, not a systematic review). RLBenchNet: Smirnov & " +
             "Gu, arXiv 2505.15040. SRU: Yang, Frivik, Hoeller, Wang, Cadena, Hutter, arXiv 2506.05997. Malegaonkar, Patil, " +
             "Christensen, arXiv 2608.05111. Closest to the telling interval: MEMBOT (arXiv 2509.11225), memory policies " +
             "under random observation dropout in robot manipulation. Arabsheibani, Winter & Tomko, IJGIS 40(6), 2026: " +
             "TextWorld, 742 synthetic floorplans plus malls, MLP 2 x 64, limitation (iv) 'adding recurrence should raise " +
             "success under uncertainty'. CumInCAD not searched yet, so no 'first' claim.");

  // ================= 2c. The paper's claims (Nov 29) =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Framing" });
  s.addText("Three claims, and the evidence for each", { placeholder: "title" });
  {
    const head = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
    const rows = [
      ["1  Standard floorplans don't test memory",
       "In E1's 4 rooms the LSTM never significantly beats the MLP, with or without the colour place code; nor in E3 when told the goal or position",
       "E1, E3", "Fig. 2"],
      ["2  Memory, being told and the body substitute",
       "L = 64: MLP at chance once the cue repeats every 16 steps or less often; FS16 solves while the last telling fits its 16 frames; LSTM solves every interval. Between tellings the heading carries the cue",
       "E3T (E2 as replication)", "Fig. 4 (Fig. 3)"],
      ["3  A memoryless wayfinding proxy is fine in ordinary floorplans, wrong in look-alike ones",
       "Claims 1 + 2: only memory agents choose right in the twin rooms. Movement differs too: twin-room revisits ~0 for memory agents vs 0.02–0.08 for the MLP",
       "E1–E3T", "eCAADe"],
    ];
    s.addTable([[head("Claim"), head("Evidence"), head("From"), head("Where")],
                ...rows.map(([a, b, c, d]) => [{ text: a, options: { bold: true } }, b, c,
                                               { text: d, options: { bold: true, color: C.text2 } }])],
               { x: 0.5, y: 1.1, w: 9.0, colW: [2.6, 4.4, 1.05, 0.95], fontSize: 10.5, color: C.text1, valign: "middle",
                 border: { type: "solid", pt: 0.75, color: GRID }, rowH: [0.32, 0.72, 0.9, 0.8],
                 margin: [3, 6, 3, 6], objectName: "Claims table" });
  }
  box(s, [{ text: "Appendix: ", options: { bold: true } },
               { text: "the E4 staged ablation, loop closure (train the LSTM only; into the encoder it collapses 4 of 5 " +
                       "seeds), E5–E8. Before claiming 2: rerun E3T at L = 64 on the final seeds 1000–1009." }],
           0.5, 4.05, 9.0, 0.8);
  s.addNotes("Claim 1 was first framed as 'the MLP wins because colour is a place code'; E1 rejected that: the lead " +
             "comes from fixed goals and faster learning, and the gap never flips. Claim 2 numbers: E3T L = 64 " +
             "(timestamp 20261117110027), seeds 100-104; MLP partly solves C4r (2/5), FS16 fails at C64r (1/5) and I0 " +
             "(0/5). Claim 3 has no human data: it says which agent choices change the verdict, not that agents predict " +
             "people. Revisit numbers are from the Nov 23 rescoring.");

  // ================= 3. Standard floorplans =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Framing" });
  s.addText("Standard floorplans don't test memory", { placeholder: "title" });
  tag(s, "E1");
  s.addChart(pres.charts.BAR, [
    { name: "MLP (memoryless)", labels: ["C_maze, colour on", "C_maze, colour off", "medium_maze, colour on", "medium_maze, colour off"],
      values: [0.79, 0.96, 0.67, 0.56] },
    { name: "LSTM", labels: ["C_maze, colour on", "C_maze, colour off", "medium_maze, colour on", "medium_maze, colour off"],
      values: [0.57, 0.87, 0.12, 0.23] },
  ], { x: 0.4, y: 1.15, w: 5.4, h: 3.9, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.accent1, HEX.accent2],
       showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: MUTED, dataLabelFormatCode: "0.00",
       dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
       showLegend: true, legendPos: "t", showTitle: true, title: "Success AUC (IQM, 5 seeds); colour off = also random goals", ...CHART_TEXT,
       objectName: "E1 AUC chart" });
  s.addText(bullets([
    "The memoryless MLP matches or beats the LSTM in every room we had, with or without the colour place code.",
    "Same with a narrower view (E1b) and with goal or position information (E3).",
    "No LSTM − MLP difference survives Holm correction.",
  ]), { x: 6.1, y: 1.3, w: 3.5, h: 2.6, fontSize: 14, color: C.text1, valign: "top", margin: 0, isTextBox: true });
  s.addText("Memory needs a task built for it → the twin rooms", {
    shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.1, x: 6.1, y: 4.05, w: 3.5, h: 0.8, fill: { color: C.background2 },
    fontSize: 14, bold: true, color: C.text2, margin: 8, valign: "middle", objectName: "E1 takeaway" });
  s.addNotes("E1 tested whether the MLP wins because the global Perlin wall colour works as a place code. Colour off " +
             "never hurts the MLP; the gap shrinks (medium_maze -0.54 to -0.27 AUC) mostly because random goals make the " +
             "MLP worse, but it never flips. Colour off and random goal shown here; colour stays off from here on.");

  // ================= 4. Ablation plan =================
  pres.addSection({ title: "Ablation plan" });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Ablation plan" });
  s.addText("Controlled tests, then a staged ablation", { placeholder: "title" });
  const steps = [
    ["E0", "Pilot + fixes", "Valid pipeline, run cost, which rooms separate agents", "32"],
    ["E1", "Leak audit", "Is the colour a place code? FOV (E1b)", "160"],
    ["E2", "Twin rooms", "At what cue distance does each memory fail?", "215"],
    ["E3", "Be told", "Does goal, position or cue input replace memory?", "360"],
    ["E4", "Staged ablation", "Observation, action, reward, capacity, aux", "492"],
  ];
  steps.forEach(([id, head, q, runs], i) => {
    const x = 0.5 + i * 1.82;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.25, w: 1.65, h: 2.3, rectRadius: 0.1,
                                                fill: { color: i === 2 || i === 3 ? "DCE8F7" : C.background2 },
                                                line: { type: "none" }, objectName: `${id} step card` });
    s.addText(id, { x: x + 0.15, y: 1.38, w: 1.35, h: 0.45, fontSize: 22, bold: true, color: C.text2, margin: 0,
                    fontFace: "Cambria", isTextBox: true });
    s.addText(head, { x: x + 0.15, y: 1.83, w: 1.4, h: 0.32, fontSize: 13, bold: true, color: C.text1, margin: 0, isTextBox: true });
    s.addText(q, { x: x + 0.15, y: 2.17, w: 1.4, h: 0.85, fontSize: 11, color: C.text1, margin: 0, valign: "top", isTextBox: true });
    s.addText(`${runs} runs`, { x: x + 0.15, y: 3.12, w: 1.4, h: 0.3, fontSize: 11, bold: true, color: MUTED, margin: 0, isTextBox: true });
    if (i < steps.length - 1) {
      s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 1.665, y: 2.3, w: 0.14, h: 0.2,
                                            fill: { color: "C3C2B7" }, line: { type: "none" }, objectName: "Arrow" });
    }
  });
  const chips = [
    ["Metric", "Success AUC over training, padded to the full budget; plus success, SPL, nDTW"],
    ["Seeds", "0–2 screening only · 100–104 confirmation · 1000–1009 final claims"],
    ["Statistics", "IQM + bootstrap CIs; Welch + Holm at α = 0.01; H1–H8 written before the runs"],
  ];
  chips.forEach(([k, v], i) => {
    const x = 0.5 + i * 3.05;
    s.addText([{ text: k + "  ", options: { bold: true, color: C.text2 } }, { text: v, options: { color: C.text1 } }],
              { x, y: 3.85, w: 2.85, h: 1.05, fontSize: 12, valign: "top", margin: 0, isTextBox: true });
  });
  s.addNotes("About 1260 training runs in all, on ETH Euler. Shaded: the memory core of the paper (E2 and E3T, the told-" +
             "versus-remembered test in the twin rooms). E4 varies one theme at a time around a base config and promotes " +
             "survivors through three stages with fresh seeds.");

  // ================= Results, one block per stage of slide 4 =================
  pres.addSection({ title: "Results" });
  // "Kept" and "Dropped" lists on the right of a results slide: what the stage decided, and why
  const verdict = (slide, x, y, w, h, kept, dropped) => {
    const runs = [];
    const block = (head, colour, items, last) => {
      runs.push({ text: head, options: { bold: true, color: colour, fontSize: 13, breakLine: true, paraSpaceAfter: 3 } });
      items.forEach(([lead, why], i) => {
        runs.push({ text: lead, options: { bold: true, bullet: true, paraSpaceAfter: 0 } });
        runs.push({ text: " " + why, options: { breakLine: !(last && i === items.length - 1), paraSpaceAfter: 5 } });
      });
    };
    if (kept.length) block("Kept", "1A8A5F", kept, !dropped.length);
    if (dropped.length) block("Dropped", "C4501F", dropped, true);
    slide.addText(runs, { x, y, w, h, fontSize: 11, color: C.text1, valign: "top", margin: 0, isTextBox: true,
                          objectName: "Kept and dropped" });
  };
  const figure = (slide, file, x, y, w, alt) => {
    const { w: pw, h: ph } = imageSize(file);
    const h = w * ph / pw;
    slide.addImage({ path: path.join(MEDIA, file), x, y, w, h, altText: alt });
    return h;
  };
  const takeaway = (slide, text, x, y, w, h) =>
    slide.addText(text, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.1, x, y, w, h, fill: { color: C.background2 },
                          fontSize: 12, color: C.text1, margin: 8, valign: "middle", objectName: "Takeaway" });

  // ================= 5. E0 =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Pilot: the easy rooms saturate, so E4 moves to mazes", { placeholder: "title" });
  tag(s, "E0");
  const probeRooms = ["two_room", "four_room", "cross_room", "C_maze", "medium_maze", "hard_maze"];
  s.addChart(pres.charts.BAR, [
    { name: "MLP", labels: probeRooms, values: [0.97, 0.99, 1.00, 0.93, 0.57, 0.18] },
    { name: "LSTM", labels: probeRooms, values: [0.99, 1.00, 1.00, 0.96, 0.81, 0.00] },
  ], { x: 0.4, y: 1.15, w: 5.6, h: 3.95, barDir: "col", barGapWidthPct: 55, chartColors: [HEX.accent1, HEX.accent2],
       showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelColor: MUTED, dataLabelFormatCode: "0.00",
       dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
       showLegend: true, legendPos: "t", showTitle: true, title: "Room probe: success AUC, 1 screening seed", ...CHART_TEXT,
       catAxisLabelFontSize: 10, objectName: "E0 room probe" });
  verdict(s, 6.3, 1.2, 3.3, 3.9, [
    ["Learning rates:", "MLP 1e-4, LSTM 3e-4 (3-value pilot)."],
    ["4096-step episodes", "in the mazes."],
    ["Run cost:", "set by iterations, ≈ 2–3 h per full run."],
  ], [
    ["Easy rooms from E4:", "the goal is in view half the time, every config ≥ 0.92."],
    ["8192-step episodes:", "worse in C_maze and hard_maze."],
    ["Unequal BPTT updates:", "every window now gets 128 updates per iteration."],
  ]);
  s.addNotes("32 runs on screening seeds, never reported as results. Goal in view at the start: 51-53% in the small " +
             "rooms, 7-16% in the mazes. The LSTM learning-rate pilot (37 runs) kept 3e-4 at every BPTT window.");

  // ================= 6. E1 + E1b curves =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Leak audit: colour is not the MLP's place code", { placeholder: "title" });
  tag(s, "E1");
  const e1h = figure(s, "wb_e1.png", 0.4, 1.2, 5.9, "E1 eval success curves, MLP vs LSTM, colour on/fixed goal vs off/random goal");
  s.addText("Eval success over training, mean of 5 seeds (100–104); the two small rooms sit at 0.98–0.99 throughout.",
            { x: 0.4, y: 1.25 + e1h, w: 5.9, h: 0.4, fontSize: 10, color: MUTED, margin: 0, isTextBox: true });
  takeaway(s, [{ text: "The MLP leads with colour on or off, ", options: { bold: true } },
               { text: "fixed or random goal. The gap shrinks but never flips; nothing survives Holm." }],
           0.4, 4.15, 5.9, 0.8);
  verdict(s, 6.6, 1.2, 3.0, 3.9, [
    ["Colour off", "for every later run."],
  ], [
    ["Colour as the explanation:", "turning it off never hurts the MLP."],
    ["Aliasing score (E1a):", "≈ 0 in every room, explains nothing."],
    ["FOV as a memory dial (E1b):", "a narrow view hurts the LSTM more (90°: 0.47 vs 0.81 AUC)."],
    ["Small rooms:", "saturated."],
  ]);
  s.addNotes("120 runs (E1) + 40 runs (E1b). C_maze: same final success, the LSTM is slower. medium_maze: 13 of 15 LSTM " +
             "seeds end at or below 0.62 success within the budget. H1 partly (gap shrinks through random goals, never " +
             "flips), H7 not supported.");

  // ================= 7. E1 videos =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("medium_maze: the MLP solves, the LSTM often stalls", { placeholder: "title" });
  tag(s, "E1");
  video(s, "E1_medium_maze_90_103", 0.5, 1.3, 4.35, 2.6, "MLP, colour off, random goal, median seed 103 (AUC 0.58): 3 of 3 episodes reach the goal");
  video(s, "E1_medium_maze_75_103", 5.15, 1.3, 4.35, 2.6, "LSTM, same condition, median seed 103 (AUC 0.22): 2 of 3, one timeout");
  takeaway(s, [{ text: "Standard floorplans are reactive: ", options: { bold: true } },
               { text: "what the agent sees is enough to find the goal, so memory only adds a harder optimisation. " +
                       "Memory needs a task built for it → the twin rooms." }], 0.5, 4.2, 9.0, 0.8);
  s.addNotes("Three random start/goal episodes, the same for both agents. The green dot is the goal.");

  // ================= 8. E2 =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Twin rooms: the window sets the memory horizon", { placeholder: "title" });
  tag(s, "E2");
  const Ls = ["8", "32", "64", "128", "256"];
  const solved = { MLP: [3, 0, 0, 0, 0], FS16: [5, 2, 0, 0, 0], "LSTM-BPTT16": [5, 5, 3, 0, 0],
                   "LSTM-BPTT256": [5, 5, 5, 4, 0], GRU: [5, 5, 4, 4, 0] };
  s.addChart(pres.charts.LINE, Object.entries(solved).map(([name, values]) => ({ name: name === "GRU" ? "GRU (BPTT64)" : name, labels: Ls, values })),
             { x: 0.4, y: 1.15, w: 5.4, h: 3.95, chartColors: Object.keys(solved).map((k) => SERIES[k]),
               lineSize: 2.5, lineDataSymbol: "circle", lineDataSymbolSize: 7, valAxisMinVal: 0, valAxisMaxVal: 5,
               valAxisMajorUnit: 1, showLegend: true, legendPos: "b", showValAxisTitle: true, valAxisTitle: "Seeds solved (of 5)",
               showCatAxisTitle: true, catAxisTitle: "Corridor length L (steps)", ...CHART_TEXT, ...AXIS_TITLE,
               objectName: "E2 seeds solved vs L" });
  figure(s, "room_twin_rooms_L64.png", 6.1, 1.2, 3.4, "Twin rooms: cue alcove, bent shaft, corridor of length L, two identical rooms");
  s.addText(bullets([
    "Cue at the start, two identical rooms after L steps; memoryless = 0.5.",
    "No memory: chance from L = 32. Window 16 holds to 32, window 256 to 128; nothing solves 256.",
    "K = 4 rooms (exploratory): two bits learned at L = 32 only (7/15 seeds).",
  ]), { x: 6.1, y: 3.4, w: 3.5, h: 1.75, fontSize: 11, color: C.text1, valign: "top", margin: 0, isTextBox: true });
  s.addNotes("175 runs + 10 (layer check: more LSTM layers don't help) + 30 (K = 4). Solved = success at least 0.9 " +
             "over 1000 deterministic episodes. Design fixes before the sweep: a bent shaft so the cue can't be seen " +
             "from the corridor, and potential-based shaping to the junction so every seed reaches the choice (0.90-1.00).");

  // ================= 9. E2 diagnostics videos =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("The cue is kept in the recurrent state, not the body", { placeholder: "title" });
  tag(s, "E2");
  video(s, "E2_diag_none", 0.5, 1.25, 2.9, 2.6, "As trained: right room");
  video(s, "E2_diag_swap", 3.55, 1.25, 2.9, 2.6, "Other cue's recurrent state swapped in mid-corridor: goes to the wrong room");
  video(s, "E2_diag_mirror", 6.6, 1.25, 2.9, 2.6, "Pose mirrored mid-corridor (position, heading, last turn): still the right room");
  takeaway(s, [{ text: "All 64 solved recurrent seeds: ", options: { bold: true } },
               { text: "the swapped recurrent state sends them to the wrong room (success 0.00–0.07); the other cue's " +
                       "pose (0.93–1.00) or a mirrored pose (0.72–1.00) doesn't." }], 0.5, 4.2, 9.0, 0.8);
  s.addNotes("LSTM-BPTT256 at L = 64, seed 104, the same episode three times; the orange ring marks the intervention " +
             "at the corridor's midpoint. The exception is FS16 at L = 32, which keeps the cue in its lateral offset " +
             "(the body as memory) and loses it from L = 64.");

  // ================= 10. E3 =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Told the goal or position: no memory gap to close", { placeholder: "title" });
  tag(s, "E3");
  const e3c = ["Nothing", "Oracle goal", "Last goal, frozen", "xy", "Grid code", "Noisy grid"];
  s.addChart(pres.charts.BAR, [
    { name: "MLP", labels: e3c, values: [0.93, 0.94, 0.95, 0.92, 0.88, 0.89] },
    { name: "LSTM", labels: e3c, values: [0.94, 0.52, 0.83, 0.91, 0.86, 0.73] },
  ], { x: 0.4, y: 1.15, w: 5.6, h: 3.95, barDir: "col", barGapWidthPct: 55, chartColors: [HEX.accent1, HEX.accent2],
       showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelColor: MUTED, dataLabelFormatCode: "0.00",
       dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
       showLegend: true, legendPos: "t", showTitle: true, title: "C_maze: success AUC (IQM, 5 seeds) by what the agent is told",
       ...CHART_TEXT, catAxisLabelFontSize: 10, objectName: "E3 C_maze AUC" });
  verdict(s, 6.3, 1.2, 3.3, 3.9, [
    ["Grid code ≈ Fourier features", "(H5, a clean null result)."],
  ], [
    ["E3 as the memory test:", "with nothing told both already reach 0.93–0.99 (H3 untestable)."],
    ["Frozen goal / noisy grid", "as memory triggers: the LSTM trails there (H4 not supported)."],
    ["four_room:", "saturates in every condition."],
    ["→", "the told-vs-remembered test moves to the twin rooms (E3T)."],
  ]);
  s.addNotes("180 runs: 9 conditions x MLP/LSTM x four_room/C_maze x 5 seeds. The oracle goal hurts the LSTM (seeds " +
             "102 and 103 fail) while the MLP with it takes the shortest paths (SPL 0.61-0.76); cause unknown, the slot " +
             "is normalised.");

  // ================= 11. E3 videos =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("C_maze, told the goal: the MLP heads straight there", { placeholder: "title" });
  tag(s, "E3");
  video(s, "E3_C_maze_65_100", 0.5, 1.25, 4.35, 2.7, "MLP + oracle goal, median seed 100 (AUC 0.94): 3 of 3");
  video(s, "E3_C_maze_20_100", 5.15, 1.25, 4.35, 2.7, "LSTM + oracle goal, median seed 100 (AUC 0.52): 2 of 3, one timeout");
  takeaway(s, [{ text: "Telling helps where the agent can use it at once. ", options: { bold: true } },
               { text: "In these mazes nothing has to be remembered, so there is no memory for the telling to replace." }],
           0.5, 4.3, 9.0, 0.7);
  s.addNotes("Same three start/goal episodes for both agents.");

  // ================= 12. E3T =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("Telling replaces memory only inside the window", { placeholder: "title" });
  tag(s, "E3T");
  const intervals = ["Every 4", "Every 16", "Every 64", "Never"];
  s.addChart(pres.charts.BAR, [
    { name: "MLP", labels: intervals, values: [2, 0, 0, 0] },
    { name: "FS16", labels: intervals, values: [5, 5, 1, 0] },
    { name: "LSTM-BPTT256", labels: intervals, values: [5, 5, 5, 5] },
  ], { x: 0.4, y: 1.15, w: 5.2, h: 3.95, barDir: "col", barGapWidthPct: 55, chartColors: [SERIES.MLP, SERIES.FS16, SERIES["LSTM-BPTT256"]],
       showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: MUTED, dataLabelFontFace: "+mn-lt",
       valAxisMinVal: 0, valAxisMaxVal: 5, valAxisMajorUnit: 1, showLegend: true, legendPos: "b",
       showValAxisTitle: true, valAxisTitle: "Seeds solved (of 5)", showCatAxisTitle: true,
       catAxisTitle: "Cue told every N steps (L = 64, random phase)", ...CHART_TEXT, ...AXIS_TITLE, objectName: "E3T seeds solved" });
  video(s, "E3T_L64_twin_rooms_L64_10_101", 5.9, 1.2, 3.6, 2.1);
  s.addText(bullets([
    "FS16 solves while the last telling fits its 16 frames (\"TOLD\" in the banner).",
    "The LSTM solves all 20 seeds, told or not: it remembers. H8 holds.",
    "Dropped: L = 32 and a fixed telling phase, where the body and a late telling blurred the test.",
  ]), { x: 5.9, y: 3.45, w: 3.6, h: 1.7, fontSize: 11, color: C.text1, valign: "top", margin: 0, isTextBox: true });
  s.addNotes("180 runs in three rounds: L = 32 (105), random phase at L = 32 (15), L = 64 (60). Welch + Holm at alpha " +
             "0.01: the LSTM beats the MLP at every-16, every-64 and never. Zeroing the cue input from the bend drops " +
             "FS16 to 0.21-0.49 and leaves the LSTM at 0.98-1.00.");

  // ================= 13. E4 Stage 1 =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("E4 Stage 1, screen: one theme at a time, cheap seeds", { placeholder: "title" });
  tag(s, "E4");
  const s1 = [["baseline", 0.73, "base"], ["CNN encoder", 0.87, "kept"], ["CNN, FOV 270°", 0.85, "kept"],
              ["MLP, FOV 90°", 0.62, "wild"], ["discrete 3", 0.56, "wild"], ["discrete 5", 0.65, "drop"],
              ["collision penalty", 0.86, "kept"], ["γ 0.99", 0.72, "wild"], ["width 256", 0.81, "kept"],
              ["1 layer per module", 0.87, "kept"], ["width 16", 0.47, "wild"], ["3 layers per module", 0.68, "drop"]];
  const s1Series = [["Baseline", "base"], ["Kept", "kept"], ["Wildcard", "wild"], ["Dropped", "drop"]].map(([name, k]) => ({
    name, labels: s1.map((r) => r[0]), values: s1.map((r) => (r[2] === k ? r[1] : 0)) }));
  s.addChart(pres.charts.BAR, s1Series, {
    x: 0.4, y: 1.1, w: 5.9, h: 4.05, barDir: "bar", barGrouping: "stacked", barGapWidthPct: 35,
    chartColors: ["52514E", HEX.accent3, HEX.accent6, "C3C2B7"], showValue: false,
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00", catAxisOrientation: "maxMin",
    showLegend: true, legendPos: "b", showTitle: true, title: "Success AUC (IQM), C_maze + medium_maze, seeds 0–2",
    ...CHART_TEXT, catAxisLabelFontSize: 10, objectName: "E4 Stage 1 levels" });
  verdict(s, 6.6, 1.2, 3.0, 3.9, [
    ["New base:", "CNN encoder + collision penalty (both ≈ 0.86 vs 0.73)."],
    ["Wildcards:", "one random weak level per theme, to catch screening errors."],
  ], [
    ["discrete 5, 3 layers:", "below their leaders."],
    ["Aux on the masked LSTM:", "all 0.07–0.18; ranked against matched references from Stage 2."],
  ]);
  s.addNotes("126 runs on screening seeds 0-2. Rule: keep the theme leader and every config whose CI overlaps it (at " +
             "most a third), plus one random wildcard per theme; the baseline always stays. Discrete 3 got in as a " +
             "wildcard at 0.56 and became the Stage 2 leader.");

  // ================= 14. E4 Stage 2 =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("E4 Stage 2: discrete actions win, memory drops", { placeholder: "title" });
  tag(s, "E4");
  const e4h = figure(s, "wb_e4.png", 0.4, 1.15, 5.9, "E4 Stage 2 eval success curves of the theme winners, medium_maze and hard_maze");
  video(s, "E4_aux_collapse_102", 0.4, 1.3 + e4h, 2.3, 5.05 - (1.3 + e4h));
  s.addText([{ text: "CNN + LSTM + loop closure: ", options: { bold: true } },
             { text: "the agent stops moving and times out on all three episodes (median seed 102, AUC 0.00; 9 of 10 runs stop). Standing still costs no collision penalty, and the aux loss swamps the features." }],
            { x: 2.85, y: 1.3 + e4h, w: 3.45, h: 5.05 - (1.3 + e4h), fontSize: 10, color: MUTED, valign: "top", margin: 0,
              isTextBox: true, objectName: "Collapse caption" });
  verdict(s, 6.6, 1.2, 3.0, 3.9, [
    ["discrete 3:", "0.94 vs base 0.84, the only new leader."],
    ["Ranking stable:", "Kendall τ = 1.0 vs Stage 1."],
  ], [
    ["Memory:", "CNN + LSTM 0.62 vs 0.84."],
    ["Aux losses:", "no gain vs matched references."],
    ["Longer BPTT windows:", "no better at equal updates."],
    ["Width 256, MLP encoder:", "slower, below the base."],
  ]);
  s.addNotes("266 runs on seeds 100-104, medium_maze and hard_maze (240 + 20 BPTT confirmation + 6 collapse test). " +
             "The loop-closure collapse needs both the collision penalty and an aux loss 7-9x the task gradient: " +
             "without the penalty or at coefficient 0.1 it disappears. Reported as that interaction, not as 'loop " +
             "closure hurts'.");

  // ================= 15. E4 Stage 3 =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("E4 Stage 3, final: three choices survive and combine", { placeholder: "title" });
  tag(s, "E4");
  const funnel = [["Stage 1 · screen", "126 runs · seeds 0–2", 2.9], ["Stage 2 · confirm", "266 runs · seeds 100–104", 2.45],
                  ["Stage 3 · final", "100 runs · seeds 1000–1009", 2.0]];
  funnel.forEach(([head, sub, w], i) => {
    const y = 1.3 + i * 0.95;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.5 + (2.9 - w) / 2, y, w, h: 0.8, rectRadius: 0.1,
                                                fill: { color: i === 2 ? C.text2 : C.background2 }, line: { type: "none" },
                                                objectName: `${head} bar` });
    s.addText([{ text: head, options: { bold: true, breakLine: true } }, { text: sub, options: { fontSize: 11 } }],
              { x: 0.5 + (2.9 - w) / 2, y, w, h: 0.8, fontSize: 13, align: "center", valign: "middle", margin: 0,
                color: i === 2 ? C.background1 : C.text1, isTextBox: true });
  });
  s.addText("Best = CNN encoder + 3 discrete actions + collision penalty",
            { x: 0.5, y: 4.2, w: 2.9, h: 0.75, fontSize: 12, bold: true, color: C.text2, margin: 0, valign: "top", isTextBox: true });
  const cfgs = ["best", "−action", "−encoder", "−reward", "baseline"];
  s.addChart(pres.charts.BAR, [
    { name: "medium_maze", labels: cfgs, values: [0.96, 0.88, 0.83, 0.89, 0.60] },
    { name: "hard_maze", labels: cfgs, values: [0.90, 0.71, 0.80, 0.76, 0.38] },
  ], { x: 3.65, y: 1.15, w: 5.95, h: 3.95, barDir: "col", barGapWidthPct: 55, chartColors: [HEX.accent1, HEX.dk2],
       showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: MUTED, dataLabelFormatCode: "0.00",
       dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
       showLegend: true, legendPos: "t", showTitle: true, title: "Stage 3: success AUC (IQM, 10 seeds), leave one theme out",
       ...CHART_TEXT, objectName: "E4 Stage 3 AUC" });
  s.addNotes("Best has the highest mean AUC in every comparison and the tightest seeds; it beats the baseline in both " +
             "rooms (+0.36 and +0.54 AUC) and wins 4 of 8 pre-registered tests at alpha 0.01 with Holm (baseline in both " +
             "rooms, -action in hard_maze, -encoder in medium_maze). The non-significant ones come from single failing " +
             "seeds in the leave-one-out configs. Auxiliary losses gave no gain against matched references.");

  // ================= 16. E4 videos =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
  s.addText("hard_maze, median seeds: the best of each family", { placeholder: "title" });
  tag(s, "E4");
  // 3 x 2 grid: MLP backbones (Stage 3, seeds 1000-1009) on top, LSTM backbones (Stage 2, seeds 100-104) below
  const cols = [0.5, 3.55, 6.6], rows = [1.12, 3.2], cw = 2.9, vh = 1.5;
  const cell = (r, c, name, head, rest) => {
    video(s, name, cols[c], rows[r], cw, vh);
    s.addText([{ text: head, options: { bold: true, color: C.text2, breakLine: true } }, { text: rest }],
              { x: cols[c], y: rows[r] + vh + 0.07, w: cw, h: 0.45, fontSize: 10, color: MUTED, valign: "top",
                margin: 0, isTextBox: true, objectName: `Caption ${name}` });
  };
  cell(0, 0, "Stage_3_hard_maze_30_1002", "CNN + MLP · best overall", "discrete 3, collision penalty · AUC 0.90 · 3 of 3");
  cell(0, 1, "Stage_3_hard_maze_50_1009", "MLP + MLP · best with MLP encoder", "discrete 3, collision penalty · AUC 0.79 · 3 of 3");
  cell(0, 2, "Stage_3_hard_maze_40_1008", "MLP + MLP · baseline", "continuous, no penalty · AUC 0.30 · 2 of 3");
  cell(1, 0, "Stage_2_hard_maze_CNN_LSTM_104", "CNN + LSTM · best LSTM", "BPTT 16, continuous, penalty · AUC 0.62 · 3 of 3");
  cell(1, 1, "Stage_2_hard_maze_MLP_LSTM_101", "MLP + LSTM · best with MLP encoder", "BPTT 64, mb 16, continuous · AUC 0.11 · 1 of 3");
  s.addText([
    { text: "Memory never made Stage 3", options: { bold: true, color: C.text2, breakLine: true, fontSize: 12 } },
    { text: "CNN + LSTM lost the Stage 2 memory comparison to CNN + MLP (IQM 0.62 vs 0.84). The bottom row is " +
            "Stage 2: continuous actions, seeds 100–104, so compare within a row." },
  ], { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.1, x: cols[2], y: rows[1], w: cw, h: vh + 0.5,
       fill: { color: C.background2 }, line: { type: "none" }, fontSize: 10.5, color: C.text1, valign: "middle",
       margin: 0.12, objectName: "LSTM takeaway" });
  s.addNotes("Median seed by AUC of each config, three random start/goal episodes each, the same three for every " +
             "config (fixed seeds). Top row: Stage 3 configs, 10 seeds (1000-1009). Bottom row: the best LSTM configs, " +
             "which stopped at Stage 2 (5 seeds, 100-104, lr 3e-4, continuous actions; the action and reward winners " +
             "were never combined with an LSTM). The MLP-encoder LSTM is the best of the BPTT sweep (window 64, " +
             "16-env minibatches) and still near zero in hard_maze. Long episodes are subsampled to at most 600 frames.");

  // ================= 17. The supervisor's points -> experiments =================
  // Nov 23: E5's pilot, E6 and E7 have finished, so slides 17-21 plus their results form their own section
  const NEW = "New results";
  pres.addSection({ title: NEW });
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: NEW });
  s.addText("Your four points, and what now answers each", { placeholder: "title" });
  tag(s, "New");
  {
    const head = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 } } });
    const rows = [
      ["1  Debug loop closure", "Routing test: the loss trains the whole agent / the LSTM only / the head only, gradient norms logged", "30", "E4"],
      ["2  Transfer environment test", "Train on 16 procedural mazes or on 1, score zero-shot on 8 held-out mazes and 4 hand-made rooms", "50 + 180 ckpts", "E6"],
      ["3  Transfer with / without goal encoding", "Told nothing / the goal vector / grid codes of agent and goal, in every E6 arm", "(in E6)", "E6"],
      ["4  Fourier transform on the observation", "Ray distances as multi-scale sinusoids or random Fourier features, a linear lift as control", "12 pilot", "E5"],
      ["+  Distance in the input, depth aux", "E4's version was blind without distances; redone on agents that still see a wall texture", "30", "E7"],
      ["+  Memory across goals", "Several goals per episode in one fixed hard maze, so what the agent saw before a goal helps after it", "40", "E8"],
    ];
    s.addTable([[head("You asked"), head("What answers it"), head("Runs"), head("")],
                ...rows.map(([a, b, n, e]) => [{ text: a, options: { bold: true } }, b, n,
                                               { text: e, options: { bold: true, color: C.text2, align: "center" } }])],
               { x: 0.5, y: 1.1, w: 9.0, colW: [2.75, 4.7, 1.0, 0.55], fontSize: 11, color: C.text1, valign: "middle",
                 border: { type: "solid", pt: 0.75, color: GRID }, rowH: [0.34, 0.48, 0.48, 0.48, 0.48, 0.48, 0.48],
                 margin: [3, 6, 3, 6], objectName: "Points to experiments" });
  }
  takeaway(s, [{ text: "Status (Nov 24): ", options: { bold: true } },
               { text: "E5's pilot, both E6 tiers, the harder held-out mazes, the lr check and E7 have finished; their " +
                       "results follow. E8 reruns its pilot in one fixed maze. Point 1 is in the plan's E4 section." }], 0.5, 4.5, 9.0, 0.62);
  s.addNotes("Point 1 runs in a separate session (scripts/e4_lc_routing.sh, medium_maze CNN + LSTM, 6 arms x 5 seeds). " +
             "Implementation: env.room_set (several layouts per run), env.transfer.rooms (zero-shot scoring after training), " +
             "scripts/transfer_eval.py (old checkpoints), observation.distance_encoding (E5). Tests: " +
             "tests/test_transfer_and_encodings.py. Plan doc sections E5, E6, E7; hypotheses H11 and H12.");

  // ================= 18. E6 design =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: NEW });
  s.addText("Does the agent learn to navigate, or its room?", { placeholder: "title" });
  tag(s, "E6");
  const mazeH = figure(s, "procgen_mazes.png", 0.4, 1.2, 5.3, "Four of the 16 training mazes and four of the 8 held-out mazes");
  s.addText("Braided 6 × 4-cell mazes (600 × 400 units). Held-out layouts come from other seeds; duplicates are skipped.",
            { x: 0.4, y: 1.25 + mazeH, w: 5.3, h: 0.4, fontSize: 10, color: MUTED, margin: 0, isTextBox: true });
  takeaway(s, [{ text: "H11: ", options: { bold: true } }, { text: "many layouts transfer, one doesn't. " },
               { text: "H12: ", options: { bold: true } },
               { text: "being told the goal narrows the gap; or the goal vector, which points through walls, misleads in a new layout." }],
           0.4, 4.05, 5.3, 0.95);
  s.addText([
    { text: "Trained on", options: { bold: true, color: C.text2, breakLine: true } },
    ...bullets(["16 mazes, a new one every episode, or 1 maze (the control)"], { breakLine: true }),
    { text: "Told", options: { bold: true, color: C.text2, breakLine: true } },
    ...bullets(["nothing (the goal is found by sight)", "the goal vector: distance + bearing, through walls",
                "grid codes of agent and goal (Banino-style)"], {}).map((r, i, a) => ({ ...r, options: { ...r.options, breakLine: true } })),
    { text: "Scored zero-shot on", options: { bold: true, color: C.text2, breakLine: true } },
    ...bullets(["8 held-out mazes + four_room, C_maze, medium_maze, hard_maze",
                "with the training sensor: a fixed 1000-unit ray range, so a distance means the same in every room"]),
  ], { x: 6.0, y: 1.15, w: 3.6, h: 3.95, fontSize: 11, color: C.text1, valign: "top", margin: 0, isTextBox: true,
       paraSpaceAfter: 3, objectName: "E6 design" });
  s.addNotes("Tier 2: {16 mazes x (nothing, goal vector, grid codes) + 1 maze x (nothing, goal vector)} x {MLP, LSTM} x " +
             "seeds 100-104 = 50 runs, E3's settings (random goals, colour off, same input size in every condition). " +
             "Tier 1: E3's 180 checkpoints (four_room, C_maze, 9 information conditions) scored on the same targets, " +
             "no new training. Before, distances were a fraction of each room's diagonal, so moving an agent to a bigger " +
             "room rescaled everything it saw. H11: many layouts transfer, one doesn't. H12: being told the goal narrows " +
             "the gap, or (against) the goal vector points through walls and misleads in a new layout.");

  // ================= 19. E6 results =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: NEW });
  s.addText("Transfer: the room matters more than being told", { placeholder: "title" });
  tag(s, "E6");
  {
    const barOpts = (x, w, title, name, colours) => ({
      x, y: 1.15, w, h: 2.85, barDir: "col", barGapWidthPct: 55, chartColors: colours,
      showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 8, dataLabelColor: MUTED, dataLabelFormatCode: "0",
      dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25,
      showLegend: true, legendPos: "t", showTitle: true, title, ...CHART_TEXT, catAxisLabelFontSize: 9,
      valAxisTitle: "Success rate [%]", showValAxisTitle: true, ...AXIS_TITLE, objectName: name });
    const tier2 = ["16 mazes · MLP", "16 mazes · LSTM", "1 maze · MLP", "1 maze · LSTM"];
    s.addChart(pres.charts.BAR, [
      { name: "Told nothing", labels: tier2, values: [69.4, 79.2, 56.0, 78.0] },
      { name: "Goal vector", labels: tier2, values: [61.0, 58.6, 60.0, 45.4] },
    ], barOpts(0.4, 4.4, "Trained on procedural mazes → medium_maze", "E6 tier 2 medium_maze", [HEX.accent1, HEX.accent2]));
    const tier1 = ["C_maze · MLP", "C_maze · LSTM", "four_room · MLP", "four_room · LSTM"];
    s.addChart(pres.charts.BAR, [
      { name: "Told nothing", labels: tier1, values: [95.9, 96.9, 68.7, 77.4] },
      { name: "Goal vector", labels: tier1, values: [91.3, 69.8, 49.9, 53.6] },
      { name: "Noisy grid code", labels: tier1, values: [97.8, 88.2, 80.1, 97.1] },
    ], barOpts(5.0, 4.6, "Trained in one hand-made room → 8 held-out mazes", "E6 tier 1 held-out",
               [HEX.accent1, HEX.accent2, HEX.accent3]));
  }
  takeaway(s, [{ text: "One maze is enough for mazes of the same kind ", options: { bold: true } },
               { text: "(97–99% held-out, told nothing), so H11 fails as stated. A room with dead ends (C_maze) teaches " +
                       "search, an open one (four_room) doesn't. The goal vector takes the shortest paths when it succeeds " +
                       "(SPL 0.47–0.57) but succeeds less: lowest in 6 of 8 large-maze comparisons, worst in 3 of 4 tier-1 rows." }],
           0.4, 4.1, 9.2, 0.78);
  s.addText("Mean of 5 seeds (100–104), 100 episodes per room, 4096-step limit, training sensor. Seed SE 3–15 points in medium_maze.",
            { x: 0.4, y: 4.92, w: 9.2, h: 0.28, fontSize: 9, color: MUTED, margin: 0, isTextBox: true });
  s.addNotes("Tier 2: 50 runs, trained on 16 procedural mazes or on train_00 alone; the grid-code arm (16 mazes only) is " +
             "within 8 points of told nothing. Tier 1: E3's 180 checkpoints scored on 13 targets. The held-out mazes come " +
             "from the same generator at the same size, so they sit near ceiling (in-distribution). Layout diversity helps " +
             "only the MLP and only in the large hand-made mazes (medium_maze 69 vs 56%). The noisy grid code is the " +
             "unexplained outlier, best in 3 of 4 tier-1 rows; it needs its own check before the paper.");

  // ================= 19a. MLP vs LSTM transfer =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: NEW });
  s.addText("Transfer: LSTM beats MLP unless told the goal", { placeholder: "title" });
  tag(s, "E6");
  {
    const trained = ["16 mazes", "1 maze", "C_maze", "four_room"];
    const opts = (x, title, name) => ({
      x, y: 1.15, w: 4.5, h: 2.75, barDir: "col", barGapWidthPct: 55, chartColors: [SERIES.MLP, SERIES["LSTM-BPTT16"]],
      showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelColor: MUTED, dataLabelFormatCode: "0",
      dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25,
      showLegend: true, legendPos: "t", showTitle: true, title, ...CHART_TEXT, catAxisLabelFontSize: 10,
      valAxisTitle: "medium_maze success [%]", showValAxisTitle: true, showCatAxisTitle: true, catAxisTitle: "Trained on",
      ...AXIS_TITLE, objectName: name });
    s.addChart(pres.charts.BAR, [
      { name: "MLP", labels: trained, values: [69.4, 56.0, 64.6, 40.4] },
      { name: "LSTM", labels: trained, values: [79.2, 78.0, 66.6, 47.6] },
    ], opts(0.4, "Told nothing → medium_maze", "MLP vs LSTM told nothing"));
    s.addChart(pres.charts.BAR, [
      { name: "MLP", labels: trained, values: [61.0, 60.0, 59.0, 28.0] },
      { name: "LSTM", labels: trained, values: [58.6, 45.4, 43.4, 28.2] },
    ], opts(5.1, "Told the goal vector → medium_maze", "MLP vs LSTM goal vector"));
  }
  s.addTable([
    [{ text: "LSTM − MLP, success points", options: { bold: true, color: C.background1, fill: { color: C.text2 } } },
     ...["Held-out mazes", "medium_maze", "hard_maze"].map((t) => ({ text: t, options: { bold: true, color: C.background1,
                                                                                         fill: { color: C.text2 }, align: "center" } }))],
    [{ text: "Told nothing", options: { bold: true } }, "−0 · +2 · +1 · +9", "+10 · +22 · +2 · +7", "−6 · +14 · −9 · +7"],
    [{ text: "Told the goal vector", options: { bold: true } }, "−1 · −12 · −22 · +4", "−2 · −15 · −16 · 0", "−12 · −14 · −30 · +2"],
  ], { x: 0.4, y: 4.0, w: 5.6, colW: [1.7, 1.3, 1.3, 1.3], fontSize: 10, color: C.text1, valign: "middle", align: "center",
       border: { type: "solid", pt: 0.75, color: GRID }, rowH: [0.28, 0.28, 0.28], margin: [2, 4, 2, 4],
       objectName: "LSTM minus MLP" });
  s.addText("Each cell: trained on 16 mazes · 1 maze · C_maze · four_room. 5 seeds; SE 3–15 in the large mazes.",
            { x: 0.4, y: 4.9, w: 5.6, h: 0.3, fontSize: 8, color: MUTED, margin: 0, isTextBox: true });
  takeaway(s, [{ text: "In its own room the MLP matches the LSTM. In a larger new maze ", options: { bold: true } },
               { text: "the LSTM told nothing gets there more often. Told the goal, the order flips (stalled seeds, two slides on)." }],
           6.2, 4.0, 3.4, 1.15);
  s.addNotes("Tier 2 (16 mazes, 1 maze) and tier 1 (E3's C_maze and four_room checkpoints), 100 episodes per room, " +
             "4096 steps, training sensor. Told nothing: the LSTM is ahead in medium_maze in all 4 settings (+2 to +22), " +
             "level on the near-ceiling held-out mazes, mixed in hard_maze (2 of 4, SE up to 15). Told the goal vector: " +
             "the MLP is ahead in 9 of 12; the 3 others are four_room, within 4 points. In-room AUC for comparison: E6 " +
             "16 mazes MLP 0.939 vs LSTM 0.917, 1 maze 0.949 vs 0.959. On the harder loop-free tier (two slides on) the " +
             "LSTM told nothing is 4-9 points ahead from the procedural mazes and four_room and 6 behind from C_maze, " +
             "all inside the seed spread; told the goal vector it is level with 16 mazes and 17-38 behind otherwise.");

  // ================= 19b. Why the goal vector hurts =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: NEW });
  s.addText("The goal vector teaches homing instead of search", { placeholder: "title" });
  tag(s, "E6");
  {
    const pairs = ["16 mazes MLP", "16 mazes LSTM", "1 maze MLP", "1 maze LSTM", "C_maze MLP", "C_maze LSTM",
                   "four_room MLP", "four_room LSTM"];
    s.addChart(pres.charts.BAR, [
      { name: "Told nothing", labels: pairs, values: [30.2, 32.0, 23.9, 45.5, 29.2, 32.8, 12.1, 14.0] },
      { name: "Goal vector", labels: pairs, values: [17.9, 18.3, 14.8, 14.8, 12.9, 11.1, 4.5, 6.0] },
    ], { x: 0.4, y: 1.15, w: 4.7, h: 3.0, barDir: "bar", barGapWidthPct: 45, chartColors: [HEX.accent1, HEX.accent2],
         showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 8, dataLabelColor: MUTED, dataLabelFormatCode: "0",
         dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 50, valAxisMajorUnit: 10, catAxisOrientation: "maxMin",
         showLegend: true, legendPos: "t", showTitle: true, title: "medium_maze: % of the maze a failed episode visits",
         ...CHART_TEXT, catAxisLabelFontSize: 9, objectName: "Goal vector coverage" });
  }
  video(s, "E6_fourroom_mlp_told", 5.35, 1.2, 2.05, 1.45, null);
  video(s, "E6_fourroom_mlp_zeroed", 7.55, 1.2, 2.05, 1.45, null);
  s.addText([{ text: "Trained in four_room, MLP, seed 102, unseen maze. ", options: { bold: true } },
             { text: "Left: told the goal, 2 of 3 (one timeout). Right: the same agent with the goal slot zeroed, the input of an agent told nothing: 3 of 3." }],
            { x: 5.35, y: 2.8, w: 4.25, h: 0.55, fontSize: 10, color: MUTED, valign: "top", margin: 0, isTextBox: true,
              objectName: "Zeroed caption" });
  s.addText(bullets([
    "LSTMs and E3's agents end pressed against the wall between them and the goal, facing it: stuck 0.28–0.86 vs ≤ 0.37 told nothing.",
    "From four_room the vector misleads: zeroing it raises held-out success 51 → 82% (MLP, every seed), 54.5 → 66.5% (LSTM).",
  ]), { x: 5.35, y: 3.4, w: 4.25, h: 1.6, fontSize: 11, color: C.text1, valign: "top", margin: 0, isTextBox: true });
  takeaway(s, [{ text: "A shortcut, not a map: ", options: { bold: true } },
               { text: "turn toward the goal and walk works where the line is open, and the agent stops searching where it isn't." }],
           0.4, 4.3, 4.7, 0.75);
  s.addNotes("scripts/goal_vector_diagnostics.py, no new training: every goal-told checkpoint of E6 tier 2 and E3 in its " +
             "training room, medium_maze, hard_maze and 4 held-out mazes, 100 episodes each, told and with the goal slot " +
             "zeroed. Stuck = moved less than 50 units in the last 512 steps; facing = mean cosine of the goal bearing. " +
             "Coverage is lower for the goal vector in all 8 pairs. The exception to the pressed-against-the-wall pattern is " +
             "E6's MLP told the goal (stuck 0.07 / 0.23): it fails by searching less, not by pushing.");

  // ================= 19c. Stalled seeds =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: NEW });
  s.addText("LSTM seeds stall at lr 3e-4; at 1e-4 the cost stays", { placeholder: "title" });
  tag(s, "E6");
  {
    const seeds = ["100", "101", "102", "103", "104"];
    s.addChart(pres.charts.BAR, [
      { name: "Told nothing", labels: seeds, values: [0.95, 0.98, 0.96, 0.92, 0.98] },
      { name: "Goal vector", labels: seeds, values: [0.94, 0.47, 0.96, 0.29, 0.67] },
      { name: "Goal vector, lr 1e-4", labels: seeds, values: [0.60, 0.82, 0.73, 0.85, 0.86] },
    ], { x: 0.4, y: 1.15, w: 4.7, h: 2.9, barDir: "col", barGapWidthPct: 45, chartColors: [HEX.accent1, HEX.accent2, HEX.accent5],
         showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 7, dataLabelColor: MUTED, dataLabelFormatCode: "0.00",
         dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
         showLegend: true, legendPos: "t", showTitle: true, title: "One-maze LSTM: success AUC per seed",
         showCatAxisTitle: true, catAxisTitle: "Training seed", ...CHART_TEXT, ...AXIS_TITLE, objectName: "Stalled seeds" });
  }
  s.addText("lr 3e-4 unless marked (the MLP's is 1e-4). Held-out success of the goal-vector seeds: 99 · 87 · 100 · 50 · 79% " +
            "at 3e-4, 90–94% for every seed at 1e-4.",
            { x: 0.4, y: 4.1, w: 4.7, h: 0.5, fontSize: 10, color: MUTED, margin: 0, valign: "top", isTextBox: true });
  video(s, "E6_lstm_stalled_home", 5.35, 1.2, 4.25, 1.55,
        "Seed 103 (AUC 0.29) in its own training maze, told the goal: 2 of 3 here, one timeout (48% over 100 episodes)");
  s.addText([
    { text: "Same in E3: ", options: { bold: true, bullet: true } },
    { text: "C_maze LSTM + goal vector, AUC 0.08–0.82; its two weakest seeds transfer worst.", options: { breakLine: true, paraSpaceAfter: 5 } },
    { text: "At lr 1e-4 no seed stalls, ", options: { bold: true, bullet: true } },
    { text: "but none learns as well as the healthy 3e-4 seeds.", options: { breakLine: true, paraSpaceAfter: 5 } },
    { text: "The cost stays: ", options: { bold: true, bullet: true, color: C.text2 } },
    { text: "1e-4 vs told nothing, held-out 91 vs 99%, medium_maze 51 vs 78%, loop-free mazes 42 vs 70%." },
  ], { x: 5.35, y: 3.35, w: 4.25, h: 1.8, fontSize: 11, color: C.text1, valign: "top", margin: 0, isTextBox: true,
       objectName: "Stalled seeds notes" });
  s.addNotes("At 3e-4 the 82% held-out mean of the one-maze LSTM told the goal vector mixes two healthy seeds (AUC " +
             "0.94 / 0.96) and three stalled ones (0.47 / 0.29 / 0.67). Every told-nothing seed reaches 0.92-0.98. " +
             "The lr check (scripts/e6_goal_lr.sh, Nov 23, timestamp 20261123_175830): at 1e-4 AUC 0.60-0.86 (mean 0.77), " +
             "held-out 90-94% on every seed. So the lr explains the stalls, not the cost: the claim stays 'the goal vector " +
             "costs transfer', with the stalls as a second, lr-dependent effect. Not matched yet: the told-nothing LSTM ran " +
             "at 3e-4 only (a 5-run check at 1e-4 would close it). E8's goal-vector LSTMs run at 1e-4.");

  // ================= 19d. Harder held-out mazes =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: NEW });
  s.addText("Harder held-out mazes: no loops, narrow corridors", { placeholder: "title" });
  tag(s, "E6");
  {
    const h1 = figure(s, "room_test_00.png", 0.4, 1.25, 2.1, "A held-out 6 x 4 braided maze");
    s.addText("Held-out, 6 × 4, braided", { x: 0.4, y: 1.3 + h1, w: 2.1, h: 0.25, fontSize: 10, color: MUTED, margin: 0, isTextBox: true });
    const h2 = figure(s, "room_perfect15x6_00.png", 0.4, 1.95 + h1, 2.1, "A loop-free 15 x 6 maze with 80-unit corridors");
    s.addText("New tier, 15 × 6, loop-free, 80-unit corridors", { x: 0.4, y: 2.0 + h1 + h2, w: 2.1, h: 0.4, fontSize: 10,
                                                                  color: MUTED, margin: 0, valign: "top", isTextBox: true });
  }
  {
    const ckpts = ["16 mazes MLP", "16 mazes LSTM", "16 mazes LSTM + goal", "1 maze LSTM", "1 maze LSTM + goal"];
    s.addChart(pres.charts.BAR, [
      { name: "Braided 12 × 5", labels: ckpts, values: [94.5, 79, 96.5, 100, 95.5] },
      { name: "Loop-free 12 × 5", labels: ckpts, values: [97.5, 84.5, 69.5, 98, 67] },
      { name: "Loop-free 15 × 6, narrow", labels: ckpts, values: [89, 64, 41.5, 30, 48.5] },
    ], { x: 2.8, y: 1.15, w: 6.8, h: 3.0, barDir: "col", barGapWidthPct: 50, chartColors: ["9AA5AD", HEX.accent6, HEX.dk2],
         showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 8, dataLabelColor: MUTED, dataLabelFormatCode: "0",
         dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25,
         showLegend: true, legendPos: "t", showTitle: true, title: "Calibration: success rate [%], seed 100, 2 mazes per shape",
         ...CHART_TEXT, catAxisLabelFontSize: 9, objectName: "Maze calibration" });
  }
  takeaway(s, [{ text: "Only the loop-free narrow mazes spread the conditions (30–89%). ", options: { bold: true } },
               { text: "Removing loops costs the goal-told agents ~27 points and the others almost nothing: dead ends are " +
                       "where homing fails. 8 such mazes (fresh seeds) scored all 230 E6 and E3 checkpoints: next slide." }],
           2.8, 4.25, 6.8, 0.8);
  s.addNotes("The held-out 6 x 4 mazes sit near ceiling, so they can't measure H11. Calibrated on five E6 checkpoints " +
             "(seed 100) and two mazes per shape before choosing; the scored tier uses other layouts (seeds 1000-1007). " +
             "A 1024-step budget lowers everyone by up to about 20 points without changing the order, so it stays 4096. " +
             "Jobs 22022393-22022429, Nov 23.");

  // ================= 19e. Loop-free tier results =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: NEW });
  s.addText("Loop-free mazes: the goal vector costs 20–28 points", { placeholder: "title" });
  tag(s, "E6");
  {
    const trained = ["16 mazes MLP", "16 mazes LSTM", "1 maze MLP", "1 maze LSTM", "C_maze MLP", "C_maze LSTM",
                     "four_room MLP", "four_room LSTM"];
    s.addChart(pres.charts.BAR, [
      { name: "Told nothing", labels: trained, values: [71.9, 75.5, 60.9, 69.5, 49.0, 43.1, 32.0, 36.2] },
      { name: "Goal vector", labels: trained, values: [52.2, 52.5, 57.7, 41.1, 58.8, 20.7, 11.8, 15.0] },
    ], { x: 0.4, y: 1.15, w: 6.0, h: 3.0, barDir: "col", barGapWidthPct: 50, chartColors: [HEX.accent1, HEX.accent2],
         showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 8, dataLabelColor: MUTED, dataLabelFormatCode: "0",
         dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25,
         showLegend: true, legendPos: "t", showTitle: true, title: "8 held-out loop-free 15 × 6 mazes: success rate [%]",
         valAxisTitle: "Success rate [%]", showValAxisTitle: true, ...CHART_TEXT, ...AXIS_TITLE, catAxisLabelFontSize: 8,
         objectName: "Loop-free tier" });
  }
  s.addText("Mean over the 8 mazes per seed, then over seeds 100–104 (s.e. 0.4–10 points), 100 episodes per maze, 4096 steps.",
            { x: 0.4, y: 4.2, w: 6.0, h: 0.3, fontSize: 9, color: MUTED, margin: 0, isTextBox: true });
  s.addText(bullets([
    "H11: mazes matter more than how many. 16 mazes beat 1 by only 6–11 points (inside the spread); every maze-trained agent beats every C_maze or four_room one by 12–44.",
    "H12 rejected here: the vector costs 20–23 points with 16 mazes, 28 for the 1-maze LSTM, and drops four_room agents to 12–15%.",
    "Exceptions: the 1-maze MLP (−3) and the C_maze MLP (+10).",
  ]), { x: 6.65, y: 1.15, w: 2.95, h: 3.4, fontSize: 11, color: C.text1, valign: "top", margin: 0, isTextBox: true,
        objectName: "Loop-free reading" });
  takeaway(s, [{ text: "Where homing can't work, being told the goal hurts, ", options: { bold: true } },
               { text: "for both backbones and every training room but one." }], 0.4, 4.55, 9.2, 0.55);
  s.addNotes("E6 tier 2 and E3 checkpoints scored zero-shot on perfect15x6_00..07 (generator seeds 1000-1007), training " +
             "sensor. The grid code of the position sits between told nothing and the goal vector (16 mazes MLP 61.0, LSTM " +
             "72.4). Outlier: the four_room LSTM told a noisy position reaches 64.1 +- 1.6, the best four_room-trained " +
             "agent; it needs a look before it is read as anything. The one-maze LSTM told the goal vector at lr 1e-4 " +
             "scores 42.0 +- 3.9, the same as at 3e-4. This tier is E8's single-goal reference.");

  // ================= 20. E5 Fourier encodings =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: NEW });
  s.addText("Fourier encoding of what the agent sees", { placeholder: "title" });
  tag(s, "E5");
  {
    const d = Array.from({ length: 201 }, (_, i) => i / 200);
    const waves = [2.0, 0.59, 0.17];                             // 3 of the 8 log-spaced wavelengths (2 ... 0.05)
    s.addChart(pres.charts.LINE, waves.map((lam) => ({
      name: `λ = ${lam}`, labels: d.map((x) => x.toFixed(2)), values: d.map((x) => Math.sin(2 * Math.PI * x / lam)),
    })), { x: 0.4, y: 1.15, w: 4.6, h: 2.45, chartColors: [HEX.dk2, HEX.accent1, HEX.accent2],
           lineSize: 1.5, lineDataSymbol: "none", valAxisMinVal: -1, valAxisMaxVal: 1, valAxisMajorUnit: 1,
           catAxisLabelFrequency: 50, catAxisMajorTickMark: "none", showLegend: true, legendPos: "r", showTitle: true,
           title: "Distance d → sin(2πd / λ), 3 of 8 bands", ...CHART_TEXT, catAxisLabelFontSize: 10,
           catAxisTitle: "normalised distance d", showCatAxisTitle: true, ...AXIS_TITLE, objectName: "E5 bands" });
  }
  s.addText([{ text: "Pilot, 12 runs: ", options: { bold: true } },
             { text: "raw · linear lift (more channels, no Fourier basis) · sinusoids K = 4, 8 · random Fourier σ = 2, 8; " +
                     "medium_maze, MLP, screening seeds. Each run is also scored on the held-out mazes. Then hard_maze " +
                     "(40) and twin rooms L = 64 (39)." }],
            { x: 0.4, y: 3.7, w: 4.6, h: 1.3, fontSize: 11, color: C.text1, valign: "top", margin: 0, isTextBox: true });
  s.addText("Why it's a good direction", { x: 5.3, y: 1.15, w: 4.3, h: 0.35, fontSize: 15, bold: true, color: C.text2,
                                           fontFace: "Cambria", margin: 0, isTextBox: true });
  [["Open gap", "Grid and Fourier codes so far encode the agent's own position (Banino 2018, the SSP papers), never " +
                "what it sees."],
   ["Completes the perceive branch", "E1 changed what the agent sees; E5 changes how."],
   ["Tests the headline", "If the memory horizon stays at the BPTT window for every encoding, the main claim gets " +
                          "stronger. Even a null is a result."],
   ["Pairs with transfer", "Input encodings showed their effects on unseen layouts, which E6's mazes now measure."]]
    .forEach(([head, body], i) => {
      const y = 1.6 + i * 0.86;
      s.addShape(pres.shapes.OVAL, { x: 5.3, y, w: 0.36, h: 0.36, fill: { color: C.text2 }, line: { type: "none" },
                                     objectName: `Reason ${i + 1}` });
      s.addText(String(i + 1), { x: 5.3, y, w: 0.36, h: 0.36, fontSize: 12, bold: true, color: C.background1,
                                 align: "center", valign: "middle", margin: 0, isTextBox: true });
      s.addText([{ text: head, options: { bold: true, breakLine: true } }, { text: body }],
                { x: 5.8, y: y - 0.04, w: 3.8, h: 0.82, fontSize: 11, color: C.text1, valign: "top", margin: 0,
                  isTextBox: true });
    });
  s.addNotes("8 wavelengths log-spaced from 2 (the slowest band turns half a circle over the ray range, so no two " +
             "distances share a code) to 0.05 (about a door width). The raw 7 channels stay; the code adds 16. " +
             "Literature check (reports/Observation encodings for RL navigation.md): Banino et al. 2018 grid-code the " +
             "agent's own location; Komer 2020, Bartlett 2022/2023 and EDEN 2025 encode the agent's state. Fourier " +
             "input features help mostly through the critic in off-policy SAC (Yang 2022, Li & Pathak 2021); our PPO " +
             "actor and critic share a trunk, so the expected speed-up is small. Not built yet: the hit-point grid code " +
             "(information-adding control).");

  // ================= 20b. E5 pilot results =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: NEW });
  s.addText("E5 pilot: 4 sinusoid bands lead, and not by width", { placeholder: "title" });
  tag(s, "E5");
  {
    const enc = ["raw", "linear lift 8", "sin 4", "sin 8", "RFF σ 2", "RFF σ 8"];
    s.addChart(pres.charts.BAR, [
      { name: "Success AUC, medium_maze", labels: enc, values: [0.759, 0.519, 0.873, 0.769, 0.778, 0.742] },
    ], { x: 0.4, y: 1.15, w: 4.5, h: 2.9, barDir: "col", barGapWidthPct: 50, chartColors: [HEX.dk2],
         showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelColor: MUTED, dataLabelFormatCode: "0.00",
         dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
         showLegend: false, showTitle: true, title: "Success AUC in medium_maze (training room)", ...CHART_TEXT,
         catAxisLabelFontSize: 9, objectName: "E5 AUC" });
    s.addChart(pres.charts.BAR, [
      { name: "Held-out mazes", labels: enc, values: [94.6, 91.6, 94.8, 94.2, 94.4, 88.4] },
      { name: "hard_maze", labels: enc, values: [56.5, 32.0, 76.5, 84.0, 66.5, 43.0] },
    ], { x: 5.1, y: 1.15, w: 4.5, h: 2.9, barDir: "col", barGapWidthPct: 50, chartColors: ["9AA5AD", HEX.accent2],
         showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 8, dataLabelColor: MUTED, dataLabelFormatCode: "0",
         dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25,
         showLegend: true, legendPos: "t", showTitle: true, title: "Zero-shot success rate [%]", ...CHART_TEXT,
         catAxisLabelFontSize: 9, objectName: "E5 transfer" });
  }
  takeaway(s, [{ text: "sin 4 goes to Stage 1. ", options: { bold: true } },
               { text: "The linear lift adds as many channels and is the worst, so the gain is the Fourier basis, not width. " +
                       "Sinusoids reach hard_maze more often but by longer paths (SPL 0.39–0.40 vs 0.48 raw in medium_maze)." }],
           0.4, 4.15, 9.2, 0.72);
  s.addText("MLP encoder + MLP backbone, screening seeds 0–1 only: a direction, not a result. Held-out mazes don't separate the encodings.",
            { x: 0.4, y: 4.92, w: 9.2, h: 0.28, fontSize: 9, color: MUTED, margin: 0, isTextBox: true });
  s.addNotes("12 runs, mean of 2 seeds (AUC ± about 0.02-0.07). Stage 1: sin 4 against raw, plus the hit-point grid code " +
             "(not built yet), seeds 100-104, scored on medium_maze, C_maze and the harder held-out tier.");

  // ================= 21. E7 distance + depth aux =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: NEW });
  s.addText("Distance and depth aux, now on agents that can see", { placeholder: "title" });
  tag(s, "E7");
  {
    const cats = ["LSTM · S1 · D", "LSTM · S1 · D+LC", "LSTM · S2 · D+LC", "MLP · S2 · D"];
    s.addChart(pres.charts.BAR, [
      { name: "Distances hidden, no aux", labels: cats, values: [0.12, 0.12, 0.06, 0.12] },
      { name: "+ aux", labels: cats, values: [0.11, 0.18, 0.08, 0.12] },
    ], { x: 0.4, y: 1.15, w: 4.8, h: 3.0, barDir: "col", barGapWidthPct: 60, chartColors: ["9AA5AD", HEX.accent2],
         showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelColor: MUTED, dataLabelFormatCode: "0.00",
         dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
         showLegend: true, legendPos: "t", showTitle: true, title: "E4 success AUC, distances hidden, colour off",
         ...CHART_TEXT, catAxisLabelFontSize: 9, objectName: "E7 E4 aux" });
  }
  s.addText([{ text: "D depth aux, LC loop closure, S1/S2 E4 stage. The unmasked LSTM scored 0.81–0.96 (E0). ",
               options: { fontSize: 9, breakLine: true } },
             { text: "Depth aux needs the distances hidden, or it predicts its own input. With colour off that leaves " +
                     "the agent blind: every ray only says \"wall\". So E4 compared blind with sighted." }],
            { x: 0.4, y: 4.2, w: 4.8, h: 0.95, fontSize: 11, color: MUTED, valign: "top", margin: 0, isTextBox: true });
  s.addText([
    { text: "E7: walls carry a repeating texture", options: { bold: true, color: C.text2, breakLine: true } },
    { text: "Without distances the agent still sees it, and its scale across the rays changes with distance: the " +
            "RGB-without-depth setting of Mirowski et al. 2017.", options: { breakLine: true, paraSpaceAfter: 8 } },
    { text: "Three arms × MLP, LSTM", options: { bold: true, color: C.text2, breakLine: true } },
    ...bullets(["Sighted: distances in", "Masked: distances hidden",
                "Masked + depth aux: predicts what it can't read"]).map((r) => ({ ...r, options: { ...r.options, breakLine: true } })),
    { text: "Reads as", options: { bold: true, color: C.text2, breakLine: true } },
    ...bullets(["sighted − masked = what the distance channel adds", "depth − masked = Mirowski's depth aux, in 2D"]),
  ], { x: 5.5, y: 1.15, w: 4.1, h: 3.95, fontSize: 11, color: C.text1, valign: "top", margin: 0, isTextBox: true,
       paraSpaceAfter: 3, objectName: "E7 design" });
  s.addNotes("E4 numbers: Stage 1 (C_maze + medium_maze, seeds 0-2) and Stage 2 (medium + hard_maze, seeds 100-104), " +
             "each aux level against the same config with the aux off and the same masking. LC = loop closure. " +
             "E7: medium_maze, E4 Stage 2's aux-theme settings, room-local Perlin colour (period 200, so no global " +
             "place code), seeds 100-104, 30 runs (scripts/e7_distance_depth.sh). Not covered: a depth target outside " +
             "the field of view for an agent that keeps its distances.");

  // ================= 21b. E7 first look =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: NEW });
  s.addText("E7 first look: distances matter, depth aux barely", { placeholder: "title" });
  tag(s, "E7");
  {
    const arms = ["Sighted", "Distances hidden", "Hidden + depth aux"];
    s.addChart(pres.charts.BAR, [
      { name: "MLP", labels: arms, values: [0.456, 0.154, 0.187] },
      { name: "LSTM", labels: arms, values: [0.149, 0.112, 0.094] },
    ], { x: 0.4, y: 1.15, w: 5.4, h: 3.95, barDir: "col", barGapWidthPct: 55, chartColors: [HEX.accent1, HEX.accent2],
         showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: MUTED, dataLabelFormatCode: "0.00",
         dataLabelFontFace: "+mn-lt", valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00",
         showLegend: true, legendPos: "t", showTitle: true, title: "medium_maze, wall texture on: success AUC (IQM, 5 seeds)",
         ...CHART_TEXT, objectName: "E7 AUC" });
  }
  s.addText(bullets([
    "MLP: the distance channel is worth +0.30 AUC even when the texture is visible.",
    "Depth aux on the hidden distances: +0.03 for the MLP, inside the seed spread (0.10–0.19).",
    "The LSTM (MLP encoder, continuous actions) is near the floor in every arm, as in E1 and E4, so E7 says nothing about it.",
  ]), { x: 6.1, y: 1.3, w: 3.5, h: 2.6, fontSize: 12, color: C.text1, valign: "top", margin: 0, isTextBox: true });
  takeaway(s, [{ text: "No sign yet of Mirowski's depth gain in 2D: ", options: { bold: true } },
               { text: "first look, not yet in the plan." }], 6.1, 4.1, 3.5, 0.85);
  s.addNotes("30 runs, seeds 100-104, finished Nov 22 (timestamp 20261122091203). Per-seed AUC: MLP sighted 0.31-0.69, " +
             "hidden 0.12-0.16, hidden + depth 0.10-0.19; LSTM sighted 0.01-0.47, hidden 0.03-0.16, hidden + depth 0.06-0.12. " +
             "Not analysed beyond these means yet.");

  // ================= 21c. E8 multi-goal episodes =================
  s = pres.addSlide({ masterName: "CONTENT", sectionTitle: NEW });
  s.addText("E8: several goals per episode, in one hard maze", { placeholder: "title" });
  tag(s, "E8");
  {
    const head = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text2 }, align: "center" } });
    const rows = [
      ["A respawn, told nothing", "MLP", "25.4", "1.50", "1.51"],
      ["A respawn, told position", "MLP", "19.0", "1.57", "1.65"],
      ["B new goal, goal vector", "MLP", "22.2", "1.66", "1.73"],
      ["B new goal, goal vector", "LSTM", "34.6 (34.1)", "1.63", "1.56"],
    ];
    s.addText("Easy-tier pilot (E6's 6 × 4 mazes, 2048 steps, seed 100)", { x: 0.4, y: 1.15, w: 5.3, h: 0.3, fontSize: 12,
                                                                            bold: true, color: C.text2, margin: 0, isTextBox: true });
    s.addTable([[head("Arm, told"), head("Backbone"), head("Goals / ep. (wiped)"), head("Latency goal 1"), head("Later")],
                ...rows.map(([a, b, g, l1, l2]) => [{ text: a, options: { bold: true } }, b, g, l1, l2])],
               { x: 0.4, y: 1.5, w: 5.3, colW: [1.85, 0.8, 1.05, 0.85, 0.75], fontSize: 10, color: C.text1, valign: "middle",
                 align: "center", border: { type: "solid", pt: 0.75, color: GRID }, rowH: [0.4, 0.32, 0.32, 0.32, 0.32],
                 margin: [2, 4, 2, 4], objectName: "E8 easy pilot" });
    s.addText("Latency: steps × speed / shortest path. Wiped: the LSTM's memory zeroed at each find.",
              { x: 0.4, y: 3.25, w: 5.3, h: 0.3, fontSize: 9, color: MUTED, margin: 0, isTextBox: true });
  }
  s.addText([
    { text: "Arms", options: { bold: true, color: C.text2, breakLine: true } },
    ...bullets(["A: the goal stays, the agent respawns: memory can hold where the goal is",
                "B (control): the agent stays, a new goal appears, told the goal vector; the map fits in the weights"]).map((r) => ({ ...r, options: { ...r.options, breakLine: true } })),
    { text: "Now (Nov 24)", options: { bold: true, color: C.text2, breakLine: true } },
    ...bullets(["16 hard mazes, a new one every episode: every run collapsed to ~0 goals, circling in place",
                "Now one fixed loop-free 15 × 6 maze, paths ~3× longer, 4096 steps",
                "Pilot running (6 runs); the sweep is 40 runs, ~280–420 slot-hours",
                "Goal-vector LSTM at lr 1e-4 (the lr check)"]),
  ], { x: 6.0, y: 1.15, w: 3.6, h: 3.4, fontSize: 11, color: C.text1, valign: "top", margin: 0, isTextBox: true,
       paraSpaceAfter: 3, objectName: "E8 design" });
  takeaway(s, [{ text: "On the easy mazes memory has nothing to save: ", options: { bold: true } },
               { text: "the memoryless MLP finds its first goal as fast as the later ones, and wiping the LSTM costs half a " +
                       "goal in 35. Hard mazes redrawn every episode taught nothing, so E8 now keeps one fixed." }], 0.4, 3.7, 5.3, 1.0);
  s.addNotes("Every task before E8 ends the episode at the goal, which caps what memory can be worth at one search. E8 " +
             "follows Mirowski et al. 2017 / Banino et al. 2018: fixed-length episodes with several goals, normalised " +
             "latency per goal index, the latency ratio R = l1 / mean(l2...), and the same checkpoint with its memory wiped " +
             "at each find (paired test). Since Nov 24 every run trains in one fixed maze, rooms/procgen/hard15x6_00 (the " +
             "user's call). Arms A {nothing, position} x {MLP, FS16, LSTM-BPTT256} and B goal vector x {MLP, LSTM-BPTT64 at " +
             "1e-4}, seeds 100-104, 40 runs. The 16-layout hard pilot (timestamp 20261124_085559) collapsed: training return " +
             "-0.244 (time penalty only), the MLP circles at full speed with the turn pinned at +-1, stuck in 97% of 64-step " +
             "windows, while the easy-tier MLP reaches 2.4 goals per episode zero-shot there. Single-maze pilot: launcher " +
             "22224181, timestamp 20261124_140957, MLPs ~4 h, the BPTT256 LSTMs ~12 h. If it collapses again, a single-goal " +
             "MLP control in the same maze comes before any reward change. The old 16-layout arm B and H14 are dropped. " +
             "Spec: reports/E8 multi-goal episodes spec.md.");

  // ================= 22. Takeaways + decisions =================
  pres.addSection({ title: "Next" });
  s = pres.addSlide({ masterName: "DARK_TOP", sectionTitle: "Next" });
  s.addText("Where this leaves the paper", { placeholder: "title" });
  const col = (x, head, items, size = 14) => {
    s.addText(head, { x, y: 1.45, w: 4.2, h: 0.4, fontSize: 18, bold: true, color: C.background1, fontFace: "Cambria",
                      margin: 0, isTextBox: true });
    s.addText(bullets(items), { x, y: 1.95, w: 4.2, h: 3.0, fontSize: size, color: "DCE5EB", valign: "top", margin: 0, isTextBox: true });
  };
  col(0.6, "What we found", [
    "Standard floorplans don't need memory; the twin rooms do, and the training window sets the horizon.",
    "Being told replaces memory only as far as the gap between tellings fits the agent's memory.",
    "The body is a memory too: memoryless agents carry the cue in their position.",
    "E4: CNN + discrete actions + collision penalty wins, 4 of 8 tests significant.",
    "Transfer: one maze already carries over to similar mazes; the goal vector teaches homing, and costs 20–28 points in loop-free mazes.",
  ]);
  col(5.2, "To decide today", [
    "Framing (Nov 29): E3T as the headline, E1/E3 as the floorplan result, E2 as replication, the wayfinding-proxy angle; E4 and loop closure in the appendix.",
    "Rerun E3T at L = 64 on seeds 1000–1009 (12 conditions × 10 seeds) before claiming it?",
    "E4 claim: the 4 significant tests, the rest as \"more reliable across seeds\".",
    "K = 4 in the appendix as exploratory?",
    "E8's full sweep (40 runs, ~280–420 slot-hours) in December, after the one-maze pilot?",
    "E5 Stage 1 (sin 4) before the figure freeze, or the semester report?",
    "Venue: ICLR 2027 workshops (list Nov 29) and/or eCAADe (abstract mid-January).",
  ], 12);
  s.addNotes("Next: extra seeds only where the pre-registered rules ask for them, final rliable statistics and frozen " +
             "figures Dec 10-16, writing from Dec 17. All curves and videos: W&B group report_nov19.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
