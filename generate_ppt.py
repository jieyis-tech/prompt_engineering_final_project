"""
Generate presentation.pptx  ──  17-630 Final Project
12 slides, ~10 minutes.
Structure:
  1  Title
  2  Problem Statement (1): Chain-of-Thought Prompting
  3  Problem Statement (2): Self-Consistency
  4  Project Goal & System Architecture
  5  Approach: Output Format Control
  6  Approach: Answer Extraction Pipeline
  7  Modifications Relative to the Paper
  8  Results – Arithmetic Reasoning (Table 1)
  9  Results – Commonsense Reasoning (Table 2)
  10 Overall Summary & Paper Comparison
  11 Positive & Negative Evidence
  12 Conclusions & Next Steps
"""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

# ── colour palette ──────────────────────────────────────────────────────────
NAVY   = RGBColor(0x1F, 0x39, 0x64)
BLUE   = RGBColor(0x2E, 0x75, 0xB6)
LTBLUE = RGBColor(0xBD, 0xD7, 0xEE)
DKBLUE = RGBColor(0x17, 0x26, 0x4A)
GREEN  = RGBColor(0x37, 0x86, 0x48)
LTGRN  = RGBColor(0xC6, 0xEF, 0xCE)
RED    = RGBColor(0xC0, 0x39, 0x2B)
LTRED  = RGBColor(0xFA, 0xBE, 0xB4)
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
BLACK  = RGBColor(0x00, 0x00, 0x00)
GRAY   = RGBColor(0xF2, 0xF2, 0xF2)
DKGRAY = RGBColor(0xD9, 0xD9, 0xD9)
ORANGE = RGBColor(0xE6, 0x7E, 0x22)

W = Inches(13.33)
H = Inches(7.5)

prs = Presentation()
prs.slide_width  = W
prs.slide_height = H
BLANK = prs.slide_layouts[6]


# ── low-level helpers ────────────────────────────────────────────────────────
def add_rect(slide, x, y, w, h, fill=None, line=None, line_w=None):
    shape = slide.shapes.add_shape(1, x, y, w, h)
    if fill:
        shape.fill.solid(); shape.fill.fore_color.rgb = fill
    else:
        shape.fill.background()
    if line:
        shape.line.color.rgb = line
        if line_w:
            shape.line.width = line_w
    else:
        shape.line.fill.background()
    return shape


def add_tb(slide, text, x, y, w, h,
           size=18, bold=False, italic=False,
           color=BLACK, align=PP_ALIGN.LEFT, wrap=True):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size  = Pt(size)
    run.font.bold  = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return tb


def add_multiline_tb(slide, lines, x, y, w, h,
                     size=12, leading=None, color=BLACK):
    """lines: list of (text, bold, italic, color_override_or_None)"""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    for text, bold, italic, col in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = text
        r.font.size   = Pt(size)
        r.font.bold   = bold
        r.font.italic = italic
        r.font.color.rgb = col if col else color
    return tb


# ── composite helpers ────────────────────────────────────────────────────────
def header_bar(slide, title, subtitle=""):
    add_rect(slide, 0, 0, W, Inches(1.1), fill=NAVY)
    add_tb(slide, title,
           Inches(0.35), Inches(0.06), Inches(12.6), Inches(0.65),
           size=28, bold=True, color=WHITE, align=PP_ALIGN.LEFT)
    if subtitle:
        add_tb(slide, subtitle,
               Inches(0.35), Inches(0.68), Inches(12.6), Inches(0.36),
               size=13, color=LTBLUE, align=PP_ALIGN.LEFT)


def slide_note(slide, text, y=Inches(6.95)):
    """Small italic footnote at bottom of slide."""
    add_tb(slide, text, Inches(0.3), y, Inches(12.7), Inches(0.4),
           size=10, italic=True, color=RGBColor(0x60, 0x60, 0x60))


def label_box(slide, text, x, y, w=Inches(2.0), h=Inches(0.55), fill=BLUE):
    add_rect(slide, x, y, w, h, fill=fill)
    add_tb(slide, text, x, y, w, h,
           size=11, bold=True, color=WHITE, align=PP_ALIGN.CENTER)


def bullets(slide, items, x, y, w, h,
            size=13, title=None, title_size=14):
    """
    items: list of (indent_level, text_str)  or  just text_str (level=0)
    indent_level 0 → bullet •   1 → dash –
    """
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    if title:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        r = p.add_run()
        r.text = title
        r.font.size  = Pt(title_size)
        r.font.bold  = True
        r.font.color.rgb = NAVY
        sp = tf.add_paragraph(); sp.add_run().text = ""  # blank line
    for item in items:
        lvl, text = item if isinstance(item, tuple) else (0, item)
        p = tf.add_paragraph() if not first else tf.paragraphs[0]
        first = False
        p.level = lvl
        r = p.add_run()
        r.text = ("• " if lvl == 0 else "  – ") + text
        r.font.size  = Pt(size - lvl * 1)
        r.font.color.rgb = BLACK


def make_table(slide, headers, rows, x, y, w, h,
               col_widths=None, hdr_fill=BLUE, alt=LTBLUE,
               hdr_font=11, body_font=10):
    n_cols = len(headers)
    n_rows = len(rows) + 1
    tbl = slide.shapes.add_table(n_rows, n_cols, x, y, w, h).table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = cw

    def sc(cell, text, bold=False, fill=None, fs=12,
           align=PP_ALIGN.CENTER, color=BLACK):
        cell.text = text
        cell.text_frame.paragraphs[0].alignment = align
        runs = cell.text_frame.paragraphs[0].runs
        if runs:
            runs[0].font.bold  = bold
            runs[0].font.size  = Pt(fs)
            runs[0].font.color.rgb = color
        if fill:
            cell.fill.solid(); cell.fill.fore_color.rgb = fill

    for j, h_txt in enumerate(headers):
        sc(tbl.cell(0, j), h_txt, bold=True, fill=hdr_fill,
           fs=hdr_font, color=WHITE)
    for i, row in enumerate(rows):
        fill = alt if i % 2 == 0 else None
        for j, cell_txt in enumerate(row):
            sc(tbl.cell(i+1, j), str(cell_txt), fill=fill, fs=body_font,
               align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER)


def code_box(slide, lines, x, y, w, h, bg=RGBColor(0x2B, 0x2B, 0x2B)):
    add_rect(slide, x, y, w, h, fill=bg)
    tb = slide.shapes.add_textbox(
        x + Inches(0.1), y + Inches(0.08),
        w - Inches(0.2), h - Inches(0.15))
    tf = tb.text_frame
    tf.word_wrap = False
    first = True
    for line in lines:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        r = p.add_run()
        r.text = line
        r.font.size = Pt(10)
        r.font.color.rgb = RGBColor(0xF8, 0xF8, 0xF2)
        r.font.name = "Courier New"


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDE 1 — Title
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
add_rect(sl, 0, 0, W, H, fill=NAVY)
add_rect(sl, 0, Inches(2.4), W, Inches(3.0), fill=BLUE)

add_tb(sl, "Replicating Self-Consistency",
       Inches(0.6), Inches(2.5), Inches(12), Inches(0.9),
       size=38, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
add_tb(sl, "Chain-of-Thought vs. Self-Consistency on Modern LLMs",
       Inches(0.6), Inches(3.38), Inches(12), Inches(0.6),
       size=22, color=LTBLUE, align=PP_ALIGN.CENTER)
add_tb(sl, "17-630 Prompt Engineering  |  Final Project",
       Inches(0.6), Inches(4.55), Inches(12), Inches(0.42),
       size=16, color=LTBLUE, align=PP_ALIGN.CENTER)
add_tb(sl,
       'Reproducing: Wang et al., "Self-Consistency Improves Chain of Thought '
       'Reasoning in Language Models", ICLR 2023',
       Inches(0.6), Inches(5.1), Inches(12), Inches(0.42),
       size=12, italic=True,
       color=RGBColor(0xAA, 0xC4, 0xE0), align=PP_ALIGN.CENTER)


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDE 2 — Problem Statement (1): Chain-of-Thought Prompting
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
header_bar(sl, "Problem Statement (1): Chain-of-Thought Prompting",
           "Wei et al., 2022 — elicit step-by-step reasoning via few-shot examples")

# Left: concept
add_rect(sl, Inches(0.3), Inches(1.2), Inches(5.8), Inches(5.9), fill=GRAY)
bullets(sl, [
    "Standard prompting: model answers directly — no reasoning trace",
    "Chain-of-Thought (CoT): each few-shot exemplar shows a question + explicit reasoning steps + answer",
    "Model learns by imitation to produce its own reasoning chain for new questions",
    "Key insight: surfacing intermediate steps dramatically improves accuracy on multi-step tasks (math, commonsense, symbolic logic)",
    (1, "Arithmetic: 8 exemplars from Table 17 (paper Appendix A.3)"),
    (1, "ARC science MCQ: 4 exemplars (Table 15)"),
    (1, "CommonsenseQA: 7 exemplars (Wei et al. format)"),
    (1, "StrategyQA yes/no: 6 exemplars"),
], Inches(0.45), Inches(1.28), Inches(5.55), Inches(5.5),
   title="What is Chain-of-Thought?", size=13)

# Right: exemplar
add_rect(sl, Inches(6.4), Inches(1.2), Inches(6.6), Inches(5.9), fill=DKBLUE)
add_tb(sl, "Arithmetic Exemplar (from paper Appendix A.3)",
       Inches(6.55), Inches(1.28), Inches(6.3), Inches(0.38),
       size=12, bold=True, color=LTBLUE)

code_box(sl, [
    "Q: Jason had 20 lollipops. He gave Denny",
    "   some lollipops. Now Jason has 12.",
    "   How many lollipops did Jason give Denny?",
    "",
    "A: Jason had 20 lollipops. Since he only has",
    "   12 now, he must have given the rest to Denny.",
    "   The number he gave = 20 - 12 = 8 lollipops.",
    "   The answer is 8.",   # ← fixed format
], Inches(6.55), Inches(1.72), Inches(6.3), Inches(2.5))

add_tb(sl, "Format anchors used in this experiment:",
       Inches(6.55), Inches(4.32), Inches(6.3), Inches(0.35),
       size=12, bold=True, color=NAVY)

format_rows = [
    ("Task",         "Required closing phrase"),
    ("Arithmetic",   '"The answer is N."'),
    ("MCQ (ARC)",    '"The answer is (x)."'),
    ("CommonsenseQA",'"So the answer is (x)."'),
    ("StrategyQA",   '"So the answer is yes/no."'),
]
make_table(sl, [format_rows[0][0], format_rows[0][1]],
           [list(r) for r in format_rows[1:]],
           Inches(6.55), Inches(4.72), Inches(6.3), Inches(2.15),
           col_widths=[Inches(2.2), Inches(4.0)],
           hdr_font=10, body_font=10)


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDE 3 — Problem Statement (2): Self-Consistency
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
header_bar(sl, "Problem Statement (2): Self-Consistency",
           "Wang et al., ICLR 2023 — majority vote over multiple reasoning paths")

# Left: concept
add_rect(sl, Inches(0.3), Inches(1.2), Inches(6.1), Inches(5.9), fill=GRAY)
bullets(sl, [
    "Problem with CoT: a single greedy reasoning path can make mistakes",
    "Self-Consistency: sample k diverse reasoning paths, then take majority vote",
    "Intuition: different paths may reach the correct answer via different routes; the most common answer is likely correct",
    "Uses the EXACT SAME few-shot CoT prompt — only the decoding strategy changes",
    (1, "CoT:  temperature = 0.0 (greedy),  n = 1"),
    (1, "SC:   temperature = 0.7 (sampled), n = 9 (paper: 40)"),
    "Paper showed +17.9% on GSM8K, +11% on SVAMP with GPT-3",
    "Research question: Do these gains still hold for modern LLMs (2024-2025) with much higher baselines?",
], Inches(0.45), Inches(1.28), Inches(5.85), Inches(5.5),
   title="What is Self-Consistency?", size=13)

# Right: formula + illustration
add_rect(sl, Inches(6.7), Inches(1.2), Inches(6.3), Inches(5.9), fill=DKBLUE)
add_tb(sl, "Formal Definition",
       Inches(6.85), Inches(1.28), Inches(6.0), Inches(0.38),
       size=13, bold=True, color=LTBLUE)
add_tb(sl,
       "Given question x and k sampled outputs\n"
       "(reasoning chain rᵢ, answer aᵢ),  i = 1…k\n\n"
       "SC selects:\n\n"
       "  â = arg max_a  Σᵢ 𝟙[aᵢ = a]\n\n"
       "(= answer that appears most often across paths)",
       Inches(6.85), Inches(1.72), Inches(6.0), Inches(2.0),
       size=12, color=WHITE)

add_tb(sl, "Illustration (GSM8K example, Llama 8B)",
       Inches(6.85), Inches(3.85), Inches(6.0), Inches(0.38),
       size=12, bold=True, color=LTBLUE)
code_box(sl, [
    "Q: Marissa hikes 12 miles. First 4 mi in 1h,",
    "   next 2 mi in 1h. Avg speed target = 4 mph.",
    "   Speed needed for remaining distance?",
    "",
    "CoT (1 path, temp=0):  pred = 3  ✗",
    "",
    "SC paths (temp=0.7, n=9):",
    "  path 1: … 12/4=3h total, 6mi left, 6/1=6  → 6 ✓",
    "  path 2: … remaining = 6mi, time = 1h  → 6 ✓",
    "  path 3: … 12 – 6 = 6 mi, need 1h  → 6 ✓",
    "  …  (6 votes for 6,  2 votes for 3,  1 vote for 2)",
    "",
    "Majority vote → pred = 6  ✓",
], Inches(6.85), Inches(4.28), Inches(6.0), Inches(2.65))


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDE 4 — Project Goal & System Architecture
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
header_bar(sl, "Project Goal & System Architecture",
           "Reproduce Wang et al. 2023 with modern models under a budget constraint")

# Top: goal summary
add_rect(sl, Inches(0.3), Inches(1.2), Inches(12.7), Inches(0.85), fill=LTBLUE)
add_tb(sl,
       "Goal: evaluate CoT vs. SC on 3 modern LLMs × 11 benchmarks × 1,100 questions "
       "using the same few-shot prompts as the paper (Appendix A.3), "
       "with chat-model adaptations.",
       Inches(0.45), Inches(1.25), Inches(12.4), Inches(0.72),
       size=13, color=NAVY)

# Architecture flow
y0 = Inches(2.2)

def flow_box(text, x, fill=BLUE, w=Inches(2.1), h=Inches(0.75)):
    add_rect(sl, x, y0, w, h, fill=fill)
    add_tb(sl, text, x, y0, w, h, size=11, bold=True,
           color=WHITE, align=PP_ALIGN.CENTER)

def arrow_tb(x):
    add_tb(sl, "→", x, y0 + Inches(0.18), Inches(0.4), Inches(0.35),
           size=18, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

flow_box("11 Benchmarks\n(1,100 questions)", Inches(0.3), fill=NAVY, w=Inches(2.2))
arrow_tb(Inches(2.55))
flow_box("CoT Prompt\nBuilder",              Inches(2.98))
arrow_tb(Inches(5.12))
flow_box("Together.ai\nLLM API",             Inches(5.55), fill=NAVY)
arrow_tb(Inches(7.69))
flow_box("Answer\nExtraction",               Inches(8.12))
arrow_tb(Inches(10.26))
flow_box("Majority\nVote (SC)\nor 1-best (CoT)", Inches(10.69), fill=GREEN)

# Annotations below boxes
ann = [
    (Inches(0.3),   "GSM8K, SVAMP, MAWPS\nASDiv, CSQA, StrategyQA\nARC-e, ARC-c"),
    (Inches(2.98),  "cot_prompting.py\nFew-shot exemplars\n(paper Appendix A.3)"),
    (Inches(5.55),  "Llama 3.1 8B\nQwen2.5 7B\nQwen3 235B"),
    (Inches(8.12),  "Cascading regex\npipeline + answer\nnormalization"),
    (Inches(10.69), "CoT: n=1, T=0\nSC:  n=9, T=0.7\nMajority vote"),
]
for xa, txt in ann:
    add_tb(sl, txt, xa, y0 + Inches(0.82), Inches(2.2), Inches(0.85),
           size=9, color=RGBColor(0x40, 0x40, 0x40), align=PP_ALIGN.CENTER)

# Models + datasets
add_rect(sl, Inches(0.3), Inches(4.1), Inches(12.7), Inches(2.65), fill=GRAY)
add_tb(sl, "Models", Inches(0.5), Inches(4.15), Inches(4), Inches(0.35),
       size=13, bold=True, color=NAVY)

model_info = [
    ("Meta-Llama-3.1-8B-Instruct-Turbo",   "8B params  |  Together.ai serverless"),
    ("Qwen2.5-7B-Instruct-Turbo",           "7B params  |  Together.ai serverless"),
    ("Qwen3-235B-A22B-Instruct-2507-tput",  "235B params |  Together.ai serverless"),
]
for i, (m, p) in enumerate(model_info):
    add_tb(sl, f"• {m}  ({p})",
           Inches(0.5), Inches(4.52) + i * Inches(0.37), Inches(12.3), Inches(0.35),
           size=12, color=BLACK)

add_tb(sl, "Datasets", Inches(0.5), Inches(5.65), Inches(4), Inches(0.35),
       size=13, bold=True, color=NAVY)
add_tb(sl,
       "Arithmetic (MAWPS: AddSub, MultiArith, SingleOp, SingleQ)  |  ASDiv  |  SVAMP  |  GSM8K\n"
       "Commonsense: CommonsenseQA  |  StrategyQA  |  ARC-Easy  |  ARC-Challenge",
       Inches(0.5), Inches(6.0), Inches(12.3), Inches(0.65), size=12, color=BLACK)


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDE 5 — Output Format Control
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
header_bar(sl, "Approach: Output Format Control",
           "Two-layer enforcement to guarantee machine-readable answers from chat models")

# Left: Layer 1
add_rect(sl, Inches(0.3), Inches(1.2), Inches(6.1), Inches(5.9), fill=GRAY)
add_rect(sl, Inches(0.3), Inches(1.2), Inches(6.1), Inches(0.48), fill=BLUE)
add_tb(sl, "Layer 1 — Few-shot Exemplars (implicit format)",
       Inches(0.4), Inches(1.23), Inches(5.9), Inches(0.42),
       size=13, bold=True, color=WHITE)

add_tb(sl,
       "Every exemplar ends with the target phrase.  "
       "After seeing 4–8 consecutive examples all ending the same way, "
       "the model learns by imitation to terminate with that phrase:",
       Inches(0.45), Inches(1.75), Inches(5.8), Inches(0.75), size=12, color=BLACK)

code_box(sl, [
    "# Arithmetic (8 exemplars)",
    "A: … 20 - 12 = 8 lollipops.",
    '   The answer is 8.',
    "",
    "# MCQ — ARC (4 exemplars)",
    '   The answer is (b).',
    "",
    "# MCQ — CommonsenseQA (7 exemplars)",
    '   So the answer is (e).',
    "",
    "# Yes/No — StrategyQA (6 exemplars)",
    '   So the answer is yes.',
], Inches(0.45), Inches(2.55), Inches(5.8), Inches(2.7))

add_tb(sl,
       "Stop sequence  \\nQ:  cuts generation before the model\n"
       "can hallucinate the next fake few-shot question.",
       Inches(0.45), Inches(5.35), Inches(5.8), Inches(0.6),
       size=12, color=RED, bold=True)

# Right: Layer 2
add_rect(sl, Inches(6.65), Inches(1.2), Inches(6.35), Inches(5.9), fill=GRAY)
add_rect(sl, Inches(6.65), Inches(1.2), Inches(6.35), Inches(0.48), fill=NAVY)
add_tb(sl, "Layer 2 — System Prompt (chat models only)",
       Inches(6.75), Inches(1.23), Inches(6.15), Inches(0.42),
       size=13, bold=True, color=WHITE)

add_tb(sl,
       "The original paper used completion models (GPT-3, PaLM) that naturally "
       "continue the few-shot pattern.  Chat-tuned models (Llama, Qwen) can drift "
       "into conversational style.  We add an explicit system prompt:",
       Inches(6.75), Inches(1.75), Inches(6.1), Inches(0.75), size=12, color=BLACK)

sys_rows = [
    ("Task",      "System prompt ends with …"),
    ("Arithmetic","\"Always end with 'The answer is N.' where N is a single number.\""),
    ("MCQ",       "\"Always end with 'The answer is (x).' where x is a lowercase letter.\""),
    ("Yes/No",    "\"Always end with 'So the answer is yes.' or '…no.'\""),
]
make_table(sl, [sys_rows[0][0], sys_rows[0][1]],
           [list(r) for r in sys_rows[1:]],
           Inches(6.75), Inches(2.56), Inches(6.1), Inches(1.5),
           col_widths=[Inches(1.45), Inches(4.55)],
           hdr_font=10, body_font=9)

add_tb(sl, "Additional constraints in system prompt:",
       Inches(6.75), Inches(4.15), Inches(6.1), Inches(0.35),
       size=12, bold=True, color=NAVY)
bullets(sl, [
    '"Keep reasoning concise (2–4 sentences)"',
    '"Use plain arithmetic, not LaTeX" — prevents \\frac{8}{1} instead of 8',
], Inches(6.75), Inches(4.52), Inches(6.1), Inches(0.8), size=12)

add_tb(sl,
       "Without Layer 2, chat models add caveats, markdown, or restate the question\n"
       "— breaking the regex extraction pipeline.",
       Inches(6.75), Inches(5.4), Inches(6.1), Inches(0.65),
       size=11, italic=True, color=RED)


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDE 6 — Answer Extraction Pipeline
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
header_bar(sl, "Approach: Answer Extraction Pipeline",
           "Cascading fallback → normalization (consistent with paper footnote 1, p. 3)")

# Five steps as horizontal flow
step_colors = [BLUE, BLUE, BLUE, BLUE, RGBColor(0x75, 0x75, 0x75)]
step_labels  = ["Step 1", "Step 2", "Step 3", "Step 4", "Step 5"]
step_titles  = [
    "Truncate\nat \\nQ:",
    'Last "The\nanswer is X"',
    'Fallback:\n"Answer: X"',
    'Fallback:\nlast "= N"',
    "Last resort:\nfinal line",
]
step_descs = [
    "Cut at first \\nQ: to prevent a\nhallucinated fake question's\nanswer from overwriting the real one.",
    "Apply regex:\n[Tt]he\\s+…answer\\s+is\\s*(.+?)\nTake the LAST match (not first)\nbecause intermediate mentions exist.",
    "Regex: \\b[Aa]nswer\\s*:\\s*(.+?)\nCatches colon-format responses\nthat bypass the target phrase.",
    "For arithmetic: extract last\n= <number> expression.\nHandles 'so 62-35 = 27' chains.",
    "Return final non-empty line.\nNoisy fallback — avoids marking\nthe example as unanswerable.",
]
step_w = Inches(2.4)
gap    = Inches(0.18)
x0     = Inches(0.25)

for i in range(5):
    xi = x0 + i * (step_w + gap)
    add_rect(sl, xi, Inches(1.2), step_w, Inches(0.5), fill=step_colors[i])
    add_tb(sl, step_labels[i], xi, Inches(1.2), step_w, Inches(0.5),
           size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_rect(sl, xi, Inches(1.75), step_w, Inches(0.5), fill=LTBLUE if i < 4 else DKGRAY)
    add_tb(sl, step_titles[i], xi, Inches(1.75), step_w, Inches(0.5),
           size=10, bold=True, color=NAVY if i < 4 else BLACK, align=PP_ALIGN.CENTER)
    add_rect(sl, xi, Inches(2.3), step_w, Inches(2.0), fill=GRAY)
    add_tb(sl, step_descs[i], xi + Inches(0.06), Inches(2.38),
           step_w - Inches(0.12), Inches(1.85), size=10, color=BLACK)
    if i < 4:
        add_tb(sl, "→", xi + step_w, Inches(1.65), gap + Inches(0.02), Inches(0.5),
               size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

# Normalization table
add_tb(sl, "Post-extraction Normalization",
       Inches(0.3), Inches(4.45), Inches(6), Inches(0.38),
       size=14, bold=True, color=NAVY)

norm_data = [
    ["Raw extracted", "After normalization", "Reason"],
    ["(a)",       "a",      "Strip parentheses for MCQ"],
    ["1,000",     "1000",   "Remove thousands separator"],
    ["19766.0",   "19766",  "Strip trailing .0 from floats"],
    ["0.375,",    "0.375",  "Strip trailing punctuation"],
    ["YES / Yes", "yes",    "Lowercase for yes/no"],
    ["**8**",     "8",      "Strip markdown bold markers"],
]
make_table(sl, norm_data[0], norm_data[1:],
           Inches(0.3), Inches(4.88), Inches(7.0), Inches(2.38),
           col_widths=[Inches(1.7), Inches(1.9), Inches(3.3)],
           hdr_font=10, body_font=9)

# SC-specific note
add_rect(sl, Inches(7.6), Inches(4.45), Inches(5.4), Inches(2.81), fill=LTBLUE)
add_tb(sl, "SC-specific: Majority Vote",
       Inches(7.75), Inches(4.52), Inches(5.1), Inches(0.38),
       size=13, bold=True, color=NAVY)
bullets(sl, [
    "Extract answer from each of n=9 paths using the pipeline above",
    "Paths returning empty string are excluded from vote",
    "Tie-breaking: lexicographically smallest answer (deterministic)",
    "Counter(answers).most_common(1) → SC prediction",
], Inches(7.75), Inches(4.95), Inches(5.1), Inches(2.2), size=12)


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDE 7 — Modifications Relative to the Paper
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
header_bar(sl, "Modifications Relative to the Original Paper",
           "Same methodology, adapted for modern chat LLMs and budget constraints")

make_table(sl,
    ["Aspect", "Original Paper (Wang et al. 2023)", "This Experiment"],
    [
        ["SC paths / question",  "40 paths",                      "9 paths  (budget constraint)"],
        ["Total questions",       "Full test / val sets",           "1,100 total, ≥ 100 per subset"],
        ["Models",               "GPT-3 (175B), PaLM (540B)",     "Llama 3.1 8B, Qwen2.5 7B, Qwen3 235B"],
        ["Model type",           "Completion models (text-davinci)", "Chat instruction-tuned models"],
        ["System prompt",        "None needed",                   "Added per dataset (arithmetic / MCQ / yes-no)"],
        ["max_tokens",           "~128",                          "2048 (longer reasoning allowed)"],
        ["Temperature (CoT)",    "0.0",                           "0.0  (identical)"],
        ["Temperature (SC)",     "0.7",                           "0.7  (identical)"],
        ["AQuA dataset",         "Included",                      "Removed (LaTeX + truncation failures → empty paths)"],
        ["Parallelism",          "—",                             "12-way concurrent API calls"],
        ["Fault tolerance",      "—",                             "Line-by-line checkpointing; resume from failure"],
        ["Answer extraction",    "Take last number in solution",   "Cascading regex pipeline + normalization"],
    ],
    Inches(0.3), Inches(1.2), Inches(12.7), Inches(5.7),
    col_widths=[Inches(2.6), Inches(4.5), Inches(5.5)],
    hdr_font=11, body_font=10,
)

slide_note(sl,
    "Decoding parameters (temperature, stop sequence \\nQ:) are kept identical to the paper. "
    "Few-shot exemplars taken verbatim from Appendix A.3 (arithmetic) and Table 15 (ARC).")


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDE 8 — Results: Arithmetic Reasoning
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
header_bar(sl, "Results — Arithmetic Reasoning",
           "Table 1 (paper format): AddSub, MultiArith (MAWPS), ASDiv, SVAMP, GSM8K")

make_table(sl,
    ["Model & Method",          "AddSub\n(MAWPS)", "MultiArith\n(MAWPS)", "ASDiv", "SVAMP", "GSM8K"],
    [
        ["Llama 3.1 8B  —  CoT",         "77.0", "100.0", "98.0", "90.0", "84.0"],
        ["Llama 3.1 8B  —  SC (n=9)",    "75.0", "100.0", "98.0", "96.0", "86.0"],
        ["Qwen2.5 7B    —  CoT",          "93.0", "100.0", "99.0", "94.0", "89.0"],
        ["Qwen2.5 7B    —  SC (n=9)",     "92.0", "100.0", "99.0", "95.0", "93.0"],
        ["Qwen3 235B    —  CoT",          "93.0", "100.0", "98.0", "98.0", "97.0"],
        ["Qwen3 235B    —  SC (n=9)",     "93.0", "100.0", "99.0", "98.0", "97.0"],
    ],
    Inches(0.3), Inches(1.25), Inches(12.7), Inches(3.1),
    col_widths=[Inches(3.5), Inches(1.7), Inches(1.8), Inches(1.6), Inches(1.6), Inches(1.6)],
    hdr_font=11, body_font=10,
)

bullets(sl, [
    "SC ≥ CoT direction holds on most datasets — consistent with the paper",
    "Largest single-dataset gain: Llama 8B SVAMP  +6%  (90 → 96) ;  Qwen2.5 GSM8K  +4%  (89 → 93)",
    "Ceiling effect: MultiArith at 100% for all models — no room for SC to improve",
    "AddSub slight drop for Llama (77 → 75) and Qwen2.5 (93 → 92) — within n=9 sampling noise",
    "Paper reference (GPT-3): GSM8K CoT 56.5% → SC 74.4%  (+17.9%); SVAMP CoT 69.9% → SC 80.9%  (+11.0%)",
], Inches(0.3), Inches(4.5), Inches(12.7), Inches(2.8), size=13)


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDE 9 — Results: Commonsense Reasoning
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
header_bar(sl, "Results — Commonsense Reasoning",
           "Table 2 (paper format): CommonsenseQA, StrategyQA, ARC-Easy, ARC-Challenge")

make_table(sl,
    ["Model & Method",          "CommonsenseQA", "StrategyQA", "ARC-Easy", "ARC-Challenge"],
    [
        ["Llama 3.1 8B  —  CoT",         "75.0", "77.0", "87.0", "89.0"],
        ["Llama 3.1 8B  —  SC (n=9)",    "79.0", "76.0", "90.0", "89.0"],
        ["Qwen2.5 7B    —  CoT",          "87.0", "75.0", "94.0", "89.9"],
        ["Qwen2.5 7B    —  SC (n=9)",     "85.0", "77.0", "95.0", "88.0"],
        ["Qwen3 235B    —  CoT",          "89.0", "83.0", "96.0", "96.0"],
        ["Qwen3 235B    —  SC (n=9)",     "89.0", "84.0", "97.0", "96.0"],
    ],
    Inches(0.3), Inches(1.25), Inches(12.7), Inches(3.1),
    col_widths=[Inches(3.5), Inches(2.35), Inches(2.1), Inches(2.0), Inches(2.1)],
    hdr_font=11, body_font=10,
)

bullets(sl, [
    "Results more mixed than arithmetic — some SC < CoT (within sampling noise at n=9)",
    "Best commonsense gain: Llama 8B CommonsenseQA  +4%  (75 → 79), ARC-Easy  +3%  (87 → 90)",
    "Qwen2.5: CSQA drops 87 → 85, ARC-Challenge drops 89.9 → 88.0 — likely random noise with only 100 questions",
    "Qwen3 235B: minimal change; already near-ceiling (ARC-e 96%, ARC-c 96%)",
    "Paper reference (GPT-3): StrategyQA CoT 65.4% → SC 71.8%  (+6.4%); ARC-Challenge CoT 77.8% → SC 81.7%  (+3.9%)",
], Inches(0.3), Inches(4.5), Inches(12.7), Inches(2.8), size=13)


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDE 10 — Overall Summary & Paper Comparison
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
header_bar(sl, "Overall Summary & Comparison with the Paper",
           "SC consistently helps — but gains are far smaller than the paper's era")

# Summary table
make_table(sl,
    ["Model", "CoT Overall Accuracy", "SC Overall (n=9)", "SC Gain"],
    [
        ["Llama 3.1 8B\n(weakest baseline)",  "88.27%  (971/1100)",  "89.45%  (984/1100)",  "+1.18%"],
        ["Qwen2.5 7B",                          "92.45%  (1016/1099)", "92.73%  (1020/1100)", "+0.28%"],
        ["Qwen3 235B\n(strongest baseline)",   "95.45%  (1050/1100)", "95.73%  (1053/1100)", "+0.28%"],
    ],
    Inches(0.3), Inches(1.2), Inches(12.7), Inches(2.1),
    col_widths=[Inches(3.3), Inches(3.15), Inches(3.15), Inches(1.9)],
    hdr_font=11, body_font=10,
)

# Paper comparison breakdown
add_tb(sl, "Dataset-level comparison with paper (GPT-3 / 2022-era model):",
       Inches(0.3), Inches(3.45), Inches(12.7), Inches(0.38),
       size=13, bold=True, color=NAVY)

make_table(sl,
    ["Dataset",       "Paper SC gain\n(GPT-3)",
     "Llama 8B SC gain", "Qwen2.5 7B SC gain", "Qwen3 235B SC gain"],
    [
        ["GSM8K",      "+17.9%",  "+2.0%  (84→86)", "+4.0%  (89→93)",  "+0%   (97→97)"],
        ["SVAMP",      "+11.0%",  "+6.0%  (90→96)", "+1.0%  (94→95)",  "+0%   (98→98)"],
        ["StrategyQA", "+6.4%",   "−1.0%  (77→76)", "+2.0%  (75→77)",  "+1.0% (83→84)"],
        ["ARC-Challenge","+3.9%", "+0%   (89→89)",  "−1.9%  (89.9→88)","±0    (96→96)"],
    ],
    Inches(0.3), Inches(3.9), Inches(12.7), Inches(2.3),
    col_widths=[Inches(2.4), Inches(1.9), Inches(2.65), Inches(2.65), Inches(2.65)],
    hdr_font=10, body_font=9,
)

bullets(sl, [
    "Key finding: SC gain is inversely related to baseline accuracy — stronger models benefit less",
    "Weaker models (lower baseline) see the most benefit: Llama 8B gains +1.18% overall vs. +0.28% for Qwen7B/235B",
], Inches(0.3), Inches(6.35), Inches(12.7), Inches(0.9), size=13)


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDE 11 — Positive & Negative Evidence
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
header_bar(sl, "Positive & Negative Evidence",
           "Real examples from Llama 3.1 8B on GSM8K — when SC helps and when it hurts")

# ── Positive
add_rect(sl, Inches(0.3), Inches(1.2), Inches(6.1), Inches(6.05), fill=LTGRN)
add_rect(sl, Inches(0.3), Inches(1.2), Inches(6.1), Inches(0.48), fill=GREEN)
add_tb(sl, "✓  Positive: SC corrects a CoT error",
       Inches(0.4), Inches(1.23), Inches(5.9), Inches(0.42),
       size=13, bold=True, color=WHITE)

pos = [
    "Q: Marissa is hiking a 12-mile trail. She took 1 hour",
    "   for the first 4 miles, another hour for the next 2.",
    '   If avg speed target = 4 mph, what speed does she',
    "   need for the remaining distance?",
    "",
    "Gold answer: 6",
    "",
    "CoT (greedy, single path):  pred = 3  ✗",
    '  "She needs to cover 6 miles in 3 hours → speed = 2"',
    "",
    "SC (9 sampled paths, temp=0.7):",
    "  path 1: 12/4=3h total; 6mi left, done in 1h → 6 ✓",
    "  path 2: remaining = 6mi; needed in 1h → 6 ✓",
    "  path 3: 6mi / (3-2)h = 6 mph → 6 ✓",
    "  …  6 votes for 6 | 2 votes for 3 | 1 vote for 2",
    "",
    "Majority vote → pred = 6  ✓",
    "",
    "Why SC helps: diverse sampling explores different",
    "reasoning routes; correct paths dominate the vote",
    "even when the greedy path fails.",
]
code_box(sl, pos, Inches(0.4), Inches(1.75), Inches(5.9), Inches(5.35))

# ── Negative
add_rect(sl, Inches(6.7), Inches(1.2), Inches(6.3), Inches(6.05), fill=LTRED)
add_rect(sl, Inches(6.7), Inches(1.2), Inches(6.3), Inches(0.48), fill=RED)
add_tb(sl, "✗  Negative: SC amplifies a systematic error",
       Inches(6.8), Inches(1.23), Inches(6.1), Inches(0.42),
       size=13, bold=True, color=WHITE)

neg = [
    "Q: A merchant chooses between jewelry ($5,000,",
    "   +2.5%) or electronics ($8,000, +1.2%).",
    "   Which maximizes profit?  How much profit?",
    "",
    "Gold answer: 125",
    "  (jewelry: 5000 × 0.025 = $125)",
    "",
    "CoT (greedy):  pred = 125  ✓",
    '  "5000 × 0.025 = 125.  The answer is 125."',
    "",
    "SC (9 paths, temp=0.7):",
    "  path 1: 8000 × 0.012 = 96 → 96",
    "  path 2: 8000 × 0.012 = 96 → 96  (same wrong logic)",
    "  path 3: 5000 × 0.025 = 125 → 125 ✓",
    "  …  3 votes for 96 | 3 votes for 125 | …",
    "",
    "Majority vote → pred = 96  ✗",
    "",
    "Why SC fails: wrong reasoning (compute electronics",
    "profit instead of jewelry) is systematic across paths.",
    "Majority vote amplifies, not corrects, this error.",
]
code_box(sl, neg, Inches(6.8), Inches(1.75), Inches(6.1), Inches(5.35),
         bg=RGBColor(0x3B, 0x1A, 0x1A))


# ═══════════════════════════════════════════════════════════════════════════
#  SLIDE 12 — Conclusions & Next Steps
# ═══════════════════════════════════════════════════════════════════════════
sl = prs.slides.add_slide(BLANK)
header_bar(sl, "Conclusions & Next Steps",
           "What we found and what to try with 3–6 more months")

# Left: Conclusions
add_rect(sl, Inches(0.3), Inches(1.2), Inches(6.3), Inches(5.9), fill=GRAY)
add_rect(sl, Inches(0.3), Inches(1.2), Inches(6.3), Inches(0.45), fill=NAVY)
add_tb(sl, "Conclusions", Inches(0.4), Inches(1.23),
       Inches(6.1), Inches(0.4), size=14, bold=True, color=WHITE)

bullets(sl, [
    "SC direction confirmed: SC ≥ CoT overall for all 3 models",
    "Diminishing returns with stronger models",
    (1, "Llama 8B (weakest CoT baseline 88.27%): +1.18%"),
    (1, "Qwen2.5 7B (baseline 92.45%): +0.28%"),
    (1, "Qwen3 235B (baseline 95.45%): +0.28%"),
    (1, "Paper (GPT-3, baseline ~57% on GSM8K): +17.9%"),
    "Ceiling effect is real: datasets at ≥ 99% leave no room for SC improvement",
    "SC most cost-effective for weaker models — 9× API cost unjustified when baseline is already 95%+",
    "Chat model adaptation is essential: system prompt prevents format drift that breaks extraction",
    "Possible reasons for small gains: (1) stronger model reasoning is more stable; (2) n=9 << 40; (3) many tasks near-ceiling",
], Inches(0.4), Inches(1.72), Inches(6.15), Inches(5.2), size=12)

# Right: Next Steps
add_rect(sl, Inches(6.85), Inches(1.2), Inches(6.15), Inches(5.9), fill=GRAY)
add_rect(sl, Inches(6.85), Inches(1.2), Inches(6.15), Inches(0.45), fill=BLUE)
add_tb(sl, "Next Steps (3–6 months)", Inches(6.95), Inches(1.23),
       Inches(5.95), Inches(0.4), size=14, bold=True, color=WHITE)

bullets(sl, [
    "Scale SC paths to 40 (paper standard): test if larger k recovers bigger gains",
    "Harder benchmarks: MATH dataset (Hendrycks et al.) where even 235B models struggle → SC should help more",
    "Add direct baseline (zero-shot, no CoT) to quantify the full chain-of-thought benefit",
    "Adaptive SC: use fewer paths for high-confidence questions, more for low-confidence — cut cost while preserving accuracy",
    "Error classification: distinguish systematic errors (SC amplifies) from random errors (SC corrects) to predict when SC will help",
    "Explore retrieval-augmented CoT for questions with fact-retrieval errors (SC cannot fix those)",
], Inches(6.95), Inches(1.72), Inches(5.95), Inches(5.2), size=12)


# ── Save ─────────────────────────────────────────────────────────────────────
out = r"c:\学习资料\研1\mini3\prompt engineering\final project\Replicate\presentation.pptx"
prs.save(out)
print(f"Saved: {out}  ({len(prs.slides)} slides)")
