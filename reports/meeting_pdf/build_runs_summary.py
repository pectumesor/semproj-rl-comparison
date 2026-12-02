"""Concise summary of every run so far and what it showed (Dec 1 2026). Sources: the plan doc, the E8 failure report,
the E9 spec and the Euler logs. Build: python build_runs_summary.py <out.pdf>"""
import os, sys
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle, KeepTogether)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily

OUT = sys.argv[1]
FONTS = "/opt/anaconda3/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf"
pdfmetrics.registerFont(TTFont("Sans", f"{FONTS}/DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("Sans-Bold", f"{FONTS}/DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("Sans-Italic", f"{FONTS}/DejaVuSans-Oblique.ttf"))
pdfmetrics.registerFont(TTFont("Sans-BoldItalic", f"{FONTS}/DejaVuSans-BoldOblique.ttf"))
registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans-Italic", boldItalic="Sans-BoldItalic")

# Same palette and type scale as build_pdf.py, so the two reports read as one set
INK, INK2, RULE, TINT = colors.HexColor("#0b0b0b"), colors.HexColor("#52514e"), colors.HexColor("#c3c2b7"), colors.HexColor("#f4f3ef")
ACCENT = colors.HexColor("#2a78d6")
GOOD, PART, BAD, OPEN = colors.HexColor("#1baf7a"), colors.HexColor("#eda100"), colors.HexColor("#d6336c"), colors.HexColor("#8a8984")

S = {
    "title": ParagraphStyle("title", fontName="Sans-Bold", fontSize=17, leading=21, textColor=INK, spaceAfter=3),
    "subtitle": ParagraphStyle("subtitle", fontName="Sans", fontSize=9.5, leading=13, textColor=INK2, spaceAfter=6),
    "h1": ParagraphStyle("h1", fontName="Sans-Bold", fontSize=12, leading=15, textColor=INK, spaceBefore=9, spaceAfter=4),
    "h2": ParagraphStyle("h2", fontName="Sans-Bold", fontSize=9.6, leading=12.5, textColor=INK, spaceBefore=7, spaceAfter=2),
    "body": ParagraphStyle("body", fontName="Sans", fontSize=8.4, leading=11.6, textColor=INK, spaceAfter=3),
    "bullet": ParagraphStyle("bullet", fontName="Sans", fontSize=8.4, leading=11.4, textColor=INK, leftIndent=11,
                             bulletIndent=2, spaceAfter=1.8),
    "cell": ParagraphStyle("cell", fontName="Sans", fontSize=7.4, leading=9.4, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="Sans-Bold", fontSize=7.4, leading=9.4, textColor=INK),
    "caption": ParagraphStyle("caption", fontName="Sans", fontSize=7.3, leading=9.6, textColor=INK2, spaceBefore=2, spaceAfter=6),
}
W = A4[0] - 32 * mm
STATUS = {"done": GOOD, "partial": PART, "failed": BAD, "pilot": OPEN}


def P(text, style="body"):
    return Paragraph(text.replace("W&B", "W&amp;B"), S[style])


def bullets(items):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


def table(rows, widths, status_col=None):
    """First row is the header; status_col colours that column's cell by STATUS."""
    # A Paragraph keeps its own text colour, so the status colour goes into the markup, not the TableStyle
    def cell(c, i, j):
        key = c.split()[0].lower() if c else ""
        if i > 0 and j == status_col and key in STATUS:
            c = f'<font color="{STATUS[key].hexval().replace("0x", "#")}"><b>{c}</b></font>'
        return Paragraph(c, S["cellb" if i == 0 else "cell"])
    data = [[cell(c, i, j) for j, c in enumerate(row)] for i, row in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.2),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2), ("LEFTPADDING", (0, 0), (-1, -1), 3.2),
             ("RIGHTPADDING", (0, 0), (-1, -1), 3.2), ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK2),
             ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE)]
    for i in range(2, len(rows), 2):
        style.append(("BACKGROUND", (0, i), (-1, i), TINT))
    t.setStyle(TableStyle(style))
    return t


def section(title, intro, rows=None, widths=None, notes=(), caption=None):
    """One experiment: heading, one-line question, optional table, bullets."""
    head = [P(title, "h2"), P(intro)]
    body = []
    if rows:
        body.append(table(rows, widths))
        if caption:
            body.append(P(caption, "caption"))
    body += bullets(notes)
    return [KeepTogether(head + body[:1])] + body[1:]


story = [
    P("Runs and results so far", "title"),
    P("<b>Perceive, Remember, or Be Told</b> · status on Dec 1, 2026. About 1,500 training runs on Euler since Nov 1 (seeds 100–104 unless noted), plus "
      "re-scoring of saved checkpoints. AUC = budget-padded success AUC; CR = completion rate; IQM with 95% bootstrap "
      "CI where given. Full detail: <i>reports/Final paper and experiment plan.md</i>.", "subtitle"),
]

# ---------------------------------------------------------------- overview
story += [P("Overview", "h1"), table([
    ["Exp.", "Question", "Runs", "Status", "Headline"],
    ["E0", "Pilot: cost per run, learning rates, which rooms don't saturate", "~30", "done",
     "MLP lr 1e-4, LSTM 3e-4. Small rooms saturate (AUC ≥ 0.92); only C_maze, medium_maze, hard_maze separate configs."],
    ["E1 / E1b", "Is the MLP's win a colour place code? Does a narrower view create a memory gain?", "120 + 40", "done",
     "No: colour off doesn't hurt the MLP, and it stays ahead of the LSTM. Narrowing the FOV hurts the LSTM more."],
    ["E2", "Twin rooms with a cue: when is memory needed and used?", "250", "done",
     "Memoryless agents at chance from L = 32. The BPTT window sets the horizon; the cue sits in the recurrent state."],
    ["E3", "Does being told goal or position replace memory (four_room, C_maze)?", "180", "done",
     "Untestable there: no memory gap (AUC 0.93–0.99 told nothing)."],
    ["E3T", "Twin rooms: how often must the cue be told so memory isn't needed?", "180", "done",
     "H8 holds at L = 64: MLP needs the cue every ~4 steps, FS16 within its 16 frames, LSTM never."],
    ["E4", "Staged ablation of encoder, action, reward, aux, capacity", "~560", "done",
     "CNN + discrete 3 + collision penalty beats the baseline by +0.36 / +0.54 AUC. No aux loss helps."],
    ["E5", "Fourier / sinusoid encodings of the ray distances", "12", "partial",
     "Stage 0 only (2 screening seeds): sinusoid 4 best (+0.11 AUC over raw). Stages 1–2 not run."],
    ["E6", "Transfer to unseen layouts, told the goal or not", "55 + 180 ckpts", "done",
     "One maze already transfers to similar mazes. The goal vector costs 20–28 points in loop-free mazes."],
    ["E7", "Distance in the input and depth aux, on agents that still see a texture", "30", "done",
     "Distances worth +0.30 AUC to the MLP; depth aux +0.03 (noise). LSTM near the floor in every arm."],
    ["E8", "Several goals per episode: does memory speed up later goals?", "~65", "failed",
     "Not yet testable: in hard mazes the LSTM never learns; in medium_maze 1 of 5 seeds learns. Clamp collapse."],
    ["E9", "Several objects fetched in turn (Memory Maze style)", "6", "failed",
     "Pilot: no run learned (0–0.22 objects per episode)."],
], [0.07, 0.30, 0.09, 0.07, 0.47], status_col=3), P(
    "Status: green = finished and analysed; amber = partly run; red = run, but the question is not answered yet.",
    "caption")]

story += [P("What we know so far", "h1")] + bullets([
    "<b>Standard floorplans don't need memory.</b> In every room-navigation task with one goal per episode, the "
    "memoryless MLP matches or beats the LSTM (E1, E3, E4, E6). The LSTM's deficit is mostly learning speed and "
    "seed failures in hard mazes, not missing information.",
    "<b>Where memory is required, the training window sets the horizon</b> (E2): BPTT256 holds a one-bit cue to "
    "L = 128, BPTT16 to L = 32–64, and nothing holds it at L = 256. Every solved recurrent seed keeps the cue in its "
    "recurrent state (swap test 64/64).",
    "<b>Being told replaces memory only as far as the gap between tellings fits the agent's memory</b> (E3T). "
    "Memoryless agents also bridge short gaps with the body (lateral offset in the corridor).",
    "<b>Telling the goal vector teaches homing.</b> It shortens paths when it works but costs transfer: agents stop "
    "searching and end pressed against a wall facing the goal (E6, up to −28 points in loop-free mazes).",
    "<b>The best E4 agent</b> is a CNN encoder with 3 discrete actions and a collision penalty, mostly because it "
    "trains reliably across seeds.",
    "<b>Open problem:</b> the multi-goal memory tests (E8, E9) fail because the LSTM's policy mean drifts past the "
    "action clamp (speed ≤ 0, turn ±1) early in training, after which PPO gets no signal. That is a training "
    "failure, not a memory result.",
])

# ---------------------------------------------------------------- per experiment
story += [P("Results by experiment", "h1")]

story += section("E0: pilot and room probe (Nov 1–2, seed 0, screening only)",
    "Cost is set by iterations: 256 envs × 256 steps per iteration take 5–10 s, so a full 1000-iteration run is "
    "about 2.1 h (MLP) or 2.8 h (LSTM).", [
    ["Room", "MLP AUC", "LSTM AUC", "Goal in view at start"],
    ["two_room / T_maze / I_maze / four_room / cross_room", "0.96–1.00", "0.99–1.00", "51–53%"],
    ["C_maze", "0.93", "0.96", "16%"],
    ["medium_maze", "0.57", "0.81", "12%"],
    ["hard_maze", "0.18", "0.00", "7%"],
], [0.46, 0.16, 0.16, 0.22], notes=[
    "Learning rates: MLP 1e-4, LSTM 3e-4. 8192-step episodes made things worse, so hard rooms keep 4096.",
])

story += section("E1: colour place code audit (120 runs) and E1b: field of view (40 runs)",
    "Colour {global, off} × goal {fixed, random} × MLP / LSTM × 4 rooms; FOV {90, 180, 270, 360°} in C_maze.", [
    ["Room, condition", "MLP AUC", "LSTM AUC"],
    ["two_room, four_room (all conditions)", "0.98–0.99", "0.98–0.99"],
    ["C_maze: global colour, fixed goal → off, random goal", "0.79 → 0.96", "0.57 → 0.87"],
    ["medium_maze: global colour, fixed goal → off, random goal", "0.67 → 0.56", "0.12 → 0.23"],
    ["C_maze FOV 90 / 180 / 270 / 360° (E1b)", "0.81 / 0.96 / 0.92 / 0.83", "0.47 / 0.87 / 0.94 / 0.46"],
], [0.56, 0.22, 0.22], notes=[
    "The place code doesn't explain the MLP's win: colour off never hurts it. No LSTM − MLP difference survives Holm "
    "at α = 0.01. Colour stays off for every later experiment.",
])

story += section("E2: twin rooms with a cue (175 sweep + 35 unshaped pilot + 30 K = 4 + 10 layer check)",
    "Cue at the start, corridor of length L, two identical rooms; the cue says which room holds the goal. "
    "Memoryless agents should sit at 0.5. Cells: seeds solved (success ≥ 0.9) of 5.", [
    ["Backbone", "L = 8", "L = 32", "L = 64", "L = 128", "L = 256"],
    ["MLP", "3/5 (body)", "0/5", "0/5", "0/5", "0/5"],
    ["FS4 / FS16", "5/5 / 5/5", "0/5 / 2/5 (body)", "0/5", "0/5", "0/5"],
    ["LSTM-BPTT16", "5/5", "5/5", "3/5", "0/5", "0/5"],
    ["LSTM-BPTT64", "5/5", "5/5", "3/5", "1/5", "0/5"],
    ["LSTM-BPTT256", "5/5", "5/5", "5/5", "4/5", "0/5"],
    ["GRU-BPTT64", "5/5", "5/5", "4/5", "4/5", "0/5"],
], [0.22, 0.13, 0.19, 0.13, 0.15, 0.18], notes=[
    "Junction shaping (potential-based) was needed: unshaped, most seeds never left the start alcove.",
    "Every solved recurrent seed fails when given the other cue's recurrent state, so the choice follows memory. "
    "FS16 at L = 32 and the MLP at L = 8 carry the cue in their lateral position instead (pose probe 0.87–1.00).",
    "K = 4 rooms (two bits): 7 of 30 seeds solve at L = 32, none at L = 128. 1 vs 2 vs 3 LSTM layers: no difference.",
])

story += section("E3: information sources in four_room and C_maze (180 runs)",
    "9 conditions (nothing, oracle goal, last-seen goal updated / frozen, xy, RFF, grid code, noisy grid, agent + "
    "goal grid) × MLP / LSTM.", notes=[
    "Told nothing, both backbones already reach 0.93–0.99 AUC, so there is no memory gap to close (H3 untestable).",
    "The oracle goal destabilises the LSTM in C_maze (0.52 vs 0.94). Grid code is no better than Fourier features.",
])

story += section("E3T: told or remembered, in the twin rooms (105 at L = 32, 15 random-phase, 60 at L = 64)",
    "The cue is told every N steps (C1, C4, C16, C64) or never (I0). At L = 64, random telling phase. "
    "Cells: seeds solved of 5.", [
    ["L = 64", "C4r", "C16r", "C64r", "I0 (never told)"],
    ["MLP", "2/5", "0/5", "0/5", "0/5"],
    ["FS16", "5/5", "5/5", "1/5", "0/5"],
    ["LSTM-BPTT256", "5/5", "5/5", "5/5", "5/5"],
], [0.28, 0.18, 0.18, 0.18, 0.18], notes=[
    "H8 holds: the MLP needs tellings inside the corridor, FS16 solves exactly while the last telling fits its 16 "
    "frames, and the LSTM holds the cue in its state (swap flips the choice on 20/20 seeds). LSTM vs MLP is "
    "significant at C16r, C64r and I0 (Welch + Holm, α = 0.01).",
    "At L = 32 a fixed telling phase let agents wait for the step-64 telling; the random phase removed that.",
])

story += section("E4: staged ablation (Stage 1 126, Stage 2 240, Stage 3 100, plus BPTT, collapse and routing checks)",
    "Stage 1 screens on C_maze and medium_maze (seeds 0–2), Stage 2 confirms on medium_maze and hard_maze, Stage 3 "
    "tests the best combination on seeds 1000–1009.", [
    ["Stage 3 config", "medium_maze AUC", "hard_maze AUC", "Best vs it (Holm p)"],
    ["best: CNN, discrete 3, collision penalty", "0.96 [0.93, 0.98]", "0.90 [0.87, 0.93]", ""],
    ["− action (continuous)", "0.88", "0.71", "hard_maze 0.0085 *"],
    ["− encoder (MLP)", "0.83", "0.80", "medium_maze 0.0007 *"],
    ["− reward (no penalty)", "0.89", "0.76", "n.s."],
    ["Stage 1 baseline", "0.60", "0.38", "both below 0.001 *"],
], [0.38, 0.19, 0.19, 0.24], notes=[
    "Aux losses: no depth or loop closure level beats its matched reference. With full gradient routing, loop "
    "closure at coefficient 1.0 makes the CNN + LSTM stop moving (4 of 5 seeds); routing it into the LSTM only "
    "removes the collapse but still gives no gain.",
    "BPTT windows: once every window gets the same number of updates, no window is clearly better on medium_maze or "
    "hard_maze. One hidden layer per module beat two in screening, but not on the CNN in Stage 2.",
])

story += section("E5: observation encodings, Stage 0 (12 runs, seeds 0–1, medium_maze, screening only)",
    "Ray distances re-encoded as sinusoid bands, random Fourier features, or a learned linear lift (control).", [
    ["Encoding", "AUC", "CR medium_maze", "CR hard_maze (zero-shot)"],
    ["raw", "0.76", "96%", "57%"],
    ["linear lift 8", "0.52", "76%", "32%"],
    ["sinusoid 4", "0.87", "100%", "77%"],
    ["sinusoid 8 / RFF 8 σ 2 / RFF 8 σ 8", "0.77 / 0.78 / 0.74", "97–100%", "84 / 67 / 43%"],
], [0.40, 0.18, 0.20, 0.22], notes=[
    "Sinusoid 4 is the only encoding above raw, and the gain isn't extra channels (the linear lift is worst). "
    "Two seeds only; Stages 1–2 (hard_maze, twin rooms) were not launched.",
])

story += section("E6: transfer to unseen layouts (50 runs, 5-run lr check, 180 E3 checkpoints scored on 13 + 8 rooms)",
    "Trained on 16 procedural mazes or on one, told nothing / the goal vector / grid codes; scored zero-shot. "
    "Loop-free tier = 8 unseen 15 × 6 mazes without loops (CR %, mean ± s.e.).", [
    ["Trained in", "Backbone", "Held-out 6 × 4 mazes, told nothing", "Loop-free tier, told nothing", "Loop-free tier, goal vector"],
    ["16 mazes", "MLP / LSTM", "98.4 / 98.3", "71.9 ± 8.9 / 75.5 ± 5.5", "52.2 ± 4.1 / 52.5 ± 5.2"],
    ["1 maze", "MLP / LSTM", "96.6 / 99.0", "60.9 ± 3.9 / 69.5 ± 9.1", "57.7 ± 3.4 / 41.1 ± 10.0"],
    ["C_maze (E3)", "MLP / LSTM", "95.9 / 96.9", "49.0 ± 5.7 / 43.1 ± 7.7", "58.8 ± 4.1 / 20.7 ± 2.1"],
    ["four_room (E3)", "MLP / LSTM", "68.7 / 77.4", "32.0 ± 8.7 / 36.2 ± 8.2", "11.8 ± 0.4 / 15.0 ± 0.7"],
], [0.14, 0.13, 0.25, 0.24, 0.24], notes=[
    "Training on mazes matters more than how many: 16 mazes beat one by 6–11 points, inside the seed spread.",
    "The goal vector costs 20–28 points on the loop-free tier. Rollouts show homing: goal-told agents cover 5–18% of "
    "medium_maze before failing (12–46% told nothing) and end against a wall facing the goal.",
    "lr check: at 1e-4 the one-maze goal-vector LSTM no longer stalls (AUC 0.60–0.86), but its transfer cost stays.",
])

story += section("E7: distance in the input and depth aux, with a wall texture (30 runs, medium_maze)",
    "Success AUC IQM.", [
    ["Backbone", "Sighted", "Distances hidden", "Hidden + depth aux"],
    ["MLP", "0.46", "0.15", "0.19"],
    ["LSTM", "0.15", "0.11", "0.09"],
], [0.31, 0.23, 0.23, 0.23], notes=[
    "The distance channel is worth +0.30 AUC to the MLP even with the texture visible. Depth aux adds +0.03, inside "
    "the seed spread: no sign of Mirowski's depth gain in 2D. The LSTM is near the floor in every arm.",
])

story += section("E8: several goals per episode (about 65 runs over 8 pilots and probes, mostly seed 100)",
    "The episode runs a fixed 4096 steps; after each goal the agent respawns (arm A) or a new goal appears (arm B). "
    "Memory should make later goals faster. Eval goals per episode:", [
    ["Pilot / probe", "Setting", "MLP", "LSTM"],
    ["Easy mazes (Nov 23)", "16 braided 6 × 4 mazes", "19–25, first goal as fast as later ones", "35 (wiping memory: 34)"],
    ["16 hard mazes (Nov 24)", "redrawn every episode", "0.00–0.10", "0.00–0.08"],
    ["One hard maze (Nov 24)", "hard15x6_00, arm A", "10.3 / 9.2", "0.01 / 0.16"],
    ["Head, lr, entropy, LayerNorm probes", "hard15x6_00", "0.1–12 (seed-dependent)", "0.00–0.92; LayerNorm 1 of 3 seeds 1.66"],
    ["medium_maze (Nov 29)", "arm A, told nothing / position", "7.6 / 7.6", "peak 10.8 then collapsed / 11.1"],
    ["Loop closure 0.1 (Nov 30)", "medium_maze, seeds 100–104", "", "12.4 / 0.08 / 0.23 / 1.22 / 0.04"],
    ["No aux reference (Nov 30)", "medium_maze, seeds 100–104", "", "0.14 / 0.76 / 0.03 / 0.02 / 7.17"],
], [0.26, 0.24, 0.22, 0.28], notes=[
    "Easy mazes: memory has nothing to save. Hard mazes: no LSTM learns. Arm B (goal vector, new goal) never "
    "learned for the LSTM and plateaued at about 0.8 for the MLP.",
    "<b>Mechanism (checkpoint diagnostics):</b> the policy's unbounded Gaussian mean drifts past the env clamp, to "
    "speed ≤ 0 or turn ±1. Every action then has the same effect, so PPO gets no gradient back. It shows in "
    "every failed LSTM checked: the hard-maze runs, the medium_maze pilot after its peak, and loop-closure seeds "
    "101–104. Tanh, bound-loss and Beta heads, a lower lr, no entropy bonus, "
    "LayerNorm and a skip connection don't fix it. Beta avoids the clamp but learns only half-speed, constant policies.",
    "So loop closure 0.1 shows no effect (1 of 5 seeds learns, as without aux), and the LSTM never learned hard_maze "
    "in E0/E4 either. Memory can't be measured until the reactive policy trains reliably.",
])

story += section("E9: several objects fetched in turn (6-run pilot, Nov 30, medium_maze, seed 100)",
    "Four coloured objects per episode; the agent is told which colour to fetch next and stays in place after each "
    "pickup, so objects passed earlier can be fetched from memory (Memory Maze design).", notes=[
    "No run learned: 0.00–0.22 objects per 4096-step episode at the end of training. One run was OOM-killed in "
    "final scoring. Same clamp-collapse suspicion as E8; not yet diagnosed.",
])

story += [P("Open decisions", "h1")] + bullets([
    "How to make the reactive policy train reliably before any more memory runs: a bounded policy head that still "
    "commits to full speed, a different action space (E4's discrete 3 trains reliably), or a reward change "
    "(the user's call).",
    "Whether E8 / E9 go into the workshop paper, or the paper rests on E2 + E3T (memory) with E1 / E3 / E6 as the "
    "negative and transfer results and E4 as the method.",
    "E5 Stages 1–2 before the mid-December figure freeze, or in the semester report.",
])


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Sans", 7)
    canvas.setFillColor(INK2)
    canvas.drawString(16 * mm, 10 * mm, "Perceive, Remember, or Be Told · runs summary · Dec 1, 2026")
    canvas.drawRightString(A4[0] - 16 * mm, 10 * mm, str(doc.page))
    canvas.restoreState()


doc = BaseDocTemplate(OUT, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm, bottomMargin=16 * mm,
                      title="Perceive, Remember, or Be Told: runs summary", author="Emerson Azevedo Aguiar")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, W, A4[1] - 30 * mm,
                                                         leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)],
                                   onPage=footer)])
doc.build(story)
print("wrote", OUT)
