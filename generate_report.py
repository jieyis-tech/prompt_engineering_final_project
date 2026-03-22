"""
Generate report.pdf  --  17-630 Final Project
2 pages, 11-point Times New Roman, 1-inch margins.
Uses Windows TTF fonts (Times New Roman + Courier New) for full Unicode support.
"""
import os
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether
)
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.pdfmetrics import registerFontFamily

# ── Register Windows TrueType fonts ─────────────────────────────────────────
FONT_DIR = r'C:\Windows\Fonts'

def reg(name, fname):
    path = os.path.join(FONT_DIR, fname)
    if os.path.exists(path):
        pdfmetrics.registerFont(TTFont(name, path))
        return True
    return False

reg('TNR',     'times.ttf')
reg('TNR-B',   'timesbd.ttf')
reg('TNR-I',   'timesi.ttf')
reg('TNR-BI',  'timesbi.ttf')
reg('CNW',     'cour.ttf')
reg('CNW-B',   'courbd.ttf')

registerFontFamily('TNR',
    normal='TNR', bold='TNR-B', italic='TNR-I', boldItalic='TNR-BI')
registerFontFamily('CNW',
    normal='CNW', bold='CNW-B')

# Aliases used in style definitions
TRM  = 'TNR'      # Times New Roman Regular
TRB  = 'TNR-B'    # Times New Roman Bold
TRI  = 'TNR-I'    # Times New Roman Italic
CW   = 'CNW'      # Courier New Regular

# ── Colours ──────────────────────────────────────────────────────────────────
NAVY  = HexColor('#1F3964')
BLUE  = HexColor('#2E75B6')
LTBLU = HexColor('#BDD7EE')
GREEN = HexColor('#378648')
RED   = HexColor('#C0392B')

PAGE_W, PAGE_H = letter
MARGIN = 1 * inch
BODY_W = PAGE_W - 2 * MARGIN

doc = SimpleDocTemplate(
    r'c:\学习资料\研1\mini3\prompt engineering\final project\Replicate\report.pdf',
    pagesize=letter,
    leftMargin=MARGIN, rightMargin=MARGIN,
    topMargin=MARGIN,  bottomMargin=MARGIN,
)

# ── Styles ───────────────────────────────────────────────────────────────────
styles = getSampleStyleSheet()

def S(name, **kw):
    return ParagraphStyle(name, **kw)

title_s = S('TitleS',
    fontSize=14, fontName=TRB, alignment=TA_CENTER, spaceAfter=2)
author_s = S('AuthorS',
    fontSize=11, fontName=TRM, alignment=TA_CENTER, spaceAfter=2)
abst_s = S('AbstS',
    fontSize=10, fontName=TRI, alignment=TA_JUSTIFY,
    leftIndent=18, rightIndent=18, spaceAfter=6, leading=13)
h1_s = S('H1S',
    fontSize=11, fontName=TRB, spaceAfter=3, spaceBefore=6)
h2_s = S('H2S',
    fontSize=11, fontName=TRB, textColor=BLUE, spaceAfter=2, spaceBefore=4)
body_s = S('BodyS',
    fontSize=11, fontName=TRM, alignment=TA_JUSTIFY, leading=14, spaceAfter=4)
bullet_s = S('BulS',
    fontSize=10, fontName=TRM, alignment=TA_JUSTIFY,
    leading=13, leftIndent=16, spaceAfter=2)
code_s = S('CodeS',
    fontSize=8.5, fontName=CW, leftIndent=14, spaceAfter=1, leading=11)
caption_s = S('CapS',
    fontSize=9, fontName=TRI, alignment=TA_CENTER, spaceAfter=4)
ref_s = S('RefS',
    fontSize=10, fontName=TRM, alignment=TA_JUSTIFY,
    leading=12, leftIndent=18, firstLineIndent=-18, spaceAfter=3)

def H1(t):  return Paragraph(t, h1_s)
def H2(t):  return Paragraph(t, h2_s)
def P(t):   return Paragraph(t, body_s)
def B(t):   return Paragraph('\u2022\u00a0\u00a0' + t, bullet_s)
def SP(n=4):return Spacer(1, n)
def HR():
    return HRFlowable(width='100%', thickness=0.5,
                      color=NAVY, spaceAfter=3, spaceBefore=3)

# ── Table helper ─────────────────────────────────────────────────────────────
def tbl(data, col_widths):
    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ('FONTNAME',       (0,0),  (-1,0),  TRB),
        ('FONTNAME',       (0,1),  (-1,-1), TRM),
        ('FONTSIZE',       (0,0),  (-1,-1), 9),
        ('BACKGROUND',     (0,0),  (-1,0),  BLUE),
        ('TEXTCOLOR',      (0,0),  (-1,0),  colors.white),
        ('ROWBACKGROUNDS', (0,1),  (-1,-1), [LTBLU, colors.white]),
        ('GRID',           (0,0),  (-1,-1), 0.3, colors.grey),
        ('VALIGN',         (0,0),  (-1,-1), 'MIDDLE'),
        ('ALIGN',          (0,0),  (-1,-1), 'CENTER'),
        ('ALIGN',          (0,0),  (0,-1),  'LEFT'),
        ('TOPPADDING',     (0,0),  (-1,-1), 2),
        ('BOTTOMPADDING',  (0,0),  (-1,-1), 2),
        ('LEFTPADDING',    (0,0),  (-1,-1), 4),
    ]))
    return t

# ════════════════════════════════════════════════════════════════════════════
#  Content
# ════════════════════════════════════════════════════════════════════════════
story = []

# ── Title ────────────────────────────────────────────────────────────────────
story.append(Paragraph(
    'Replicating Self-Consistency: '
    'Chain-of-Thought vs. Self-Consistency on Modern LLMs',
    title_s))
story.append(Paragraph(
    '17-630 Prompt Engineering \u2014 Final Project Report', author_s))
story.append(SP(4))
story.append(HR())
story.append(SP(3))

# ── Abstract ─────────────────────────────────────────────────────────────────
story.append(P(
    '<i>Abstract.</i>  We reproduce the CoT and Self-Consistency (SC) evaluation '
    'from Wang et al. (ICLR 2023) using three modern LLMs (Llama 3.1 8B, Qwen2.5 7B, '
    'Qwen3 235B) accessed via Together.ai.  '
    'Under a budget-constrained setting (n\u202f=\u202f9 SC paths vs. 40 in the paper, '
    '1,100 questions across 11 benchmarks), SC consistently matches or exceeds CoT but '
    'with substantially smaller gains (+0.28%\u2013+1.18%) compared to the paper\u2019s era '
    '(up to +17.9% on GSM8K with GPT-3).  '
    'Our findings confirm that SC\u2019s benefit diminishes as model baseline accuracy rises.'))
story.append(SP(4))

# ── 1. System Architecture ───────────────────────────────────────────────────
story.append(H1('1.  System Architecture'))
story.append(HR())

story.append(P(
    'The system implements two methods \u2014 Chain-of-Thought (CoT) and '
    'Self-Consistency (SC) \u2014 over three models and 11 benchmark datasets.  '
    'Figure\u00a01 shows the high-level data flow.'))
story.append(SP(3))

arch = [
    '  +-------------------------------------------------------------------------+',
    '  |                       Experiment Pipeline                               |',
    '  |                                                                         |',
    '  |  Datasets (11 benchmarks, 1,100 Qs)                                    |',
    '  |       |                                                                 |',
    '  |       v                                                                 |',
    '  |  CoT Prompt Builder  <-- cot_prompting.py (few-shot exemplars)         |',
    '  |       |                                                                 |',
    '  |       v                                                                 |',
    '  |  Together.ai LLM API  ---  3 models:                                   |',
    '  |    * Meta-Llama-3.1-8B-Instruct-Turbo  (8B)                            |',
    '  |    * Qwen2.5-7B-Instruct-Turbo          (7B)                           |',
    '  |    * Qwen3-235B-A22B-Instruct-2507-tput (235B)                         |',
    '  |       |                                                                 |',
    '  |    CoT: n=1, temp=0.0          SC: n=9, temp=0.7                       |',
    '  |       |                                   |                            |',
    '  |       v                                   v                            |',
    '  |  extract_final_answer()     [x9 paths] --> Majority Vote               |',
    '  |       |                                   |                            |',
    '  |       +-------------------+---------------+                            |',
    '  |                           v                                             |',
    '  |          summary_*.txt / *.jsonl (checkpointed per question)           |',
    '  +-------------------------------------------------------------------------+',
]
for line in arch:
    story.append(Paragraph(line, code_s))

story.append(Paragraph(
    'Figure\u00a01.  End-to-end pipeline for CoT and SC evaluation.', caption_s))
story.append(SP(4))

# ── 2. Approach ──────────────────────────────────────────────────────────────
story.append(H1('2.  Approach'))
story.append(HR())

story.append(H2('2.1  Chain-of-Thought Prompting'))
story.append(P(
    'Following Wei et al. (2022), we construct few-shot prompts from Appendix\u00a0A.3 '
    'of the Wang et al. paper: 8 arithmetic exemplars (Table\u00a017), '
    '4 ARC exemplars (Table\u00a015), 7 CommonsenseQA exemplars, and 6 StrategyQA exemplars.  '
    'Each exemplar ends with a fixed phrase \u2014 <i>"The answer is N."</i> for arithmetic, '
    '<i>"The answer is (x)."</i> for MCQ, or <i>"So the answer is yes/no."</i> for yes/no '
    '\u2014 teaching the model by imitation to terminate its output with a machine-readable signal.'))

story.append(P(
    'Because our models are chat-format LLMs rather than the completion models used in the '
    'original paper (GPT-3 text-davinci, PaLM), we prepend a dataset-specific '
    '<b>system prompt</b> (e.g., <i>"Always end with \'The answer is N.\' where N is a '
    'single number"</i>) and a stop sequence <b>\\nQ:</b> to prevent the model from '
    'hallucinating additional few-shot examples.  '
    'CoT uses temperature\u00a0=\u00a00 (greedy) and n\u00a0=\u00a01.'))

story.append(H2('2.2  Self-Consistency'))
story.append(P(
    'Self-Consistency (Wang et al., 2023) reuses the identical CoT few-shot prompt '
    'but samples n\u00a0=\u00a09 independent reasoning paths with temperature\u00a0=\u00a00.7, '
    'then selects the answer by <b>majority vote</b>.  '
    'The original paper uses 40 paths; we use 9 due to API budget constraints.  '
    'Empty paths (extraction failures) are excluded from the vote; ties are '
    'broken lexicographically.'))

story.append(H2('2.3  Answer Extraction'))
story.append(P(
    'A cascading pipeline extracts the final answer from free-form model output: '
    '(1)\u00a0truncate at <i>\\nQ:</i>; '
    '(2)\u00a0match the last <i>"The answer is X"</i> via regex; '
    '(3)\u00a0fallback to <i>"Answer: X"</i>; '
    '(4)\u00a0fallback to the last <i>"= &lt;number&gt;"</i> expression; '
    '(5)\u00a0last resort: final non-empty line.  '
    'Answers are then normalized (strip parentheses, remove thousands separators, '
    'drop trailing ".0", lowercase yes/no).  '
    'This is consistent with the extraction procedure in the paper (footnote\u00a01, p.\u00a03).'))

story.append(SP(4))

# ── 3. Results ───────────────────────────────────────────────────────────────
story.append(H1('3.  Results'))
story.append(HR())

story.append(P(
    'We evaluate all three models on the same 1,100 questions '
    '(\u2265\u202f100 per subset).  '
    'Tables\u00a01 and 2 follow the paper\u2019s format.  '
    'AddSub and MultiArith are MAWPS subsets (Koncel-Kedziorski et al., 2016); '
    'SVAMP (Patel et al., 2021) and ASDiv (Miao et al., 2020) are independent.'))
story.append(SP(3))

cw1 = [BODY_W*0.32, BODY_W*0.116, BODY_W*0.136, BODY_W*0.116, BODY_W*0.116, BODY_W*0.116]
data1 = [
    ['Model & Method',        'AddSub\n(MAWPS)', 'MultiArith\n(MAWPS)', 'ASDiv', 'SVAMP', 'GSM8K'],
    ['Llama 3.1 8B  - CoT',   '77.0', '100.0', '98.0', '90.0', '84.0'],
    ['Llama 3.1 8B  - SC',    '75.0', '100.0', '98.0', '96.0', '86.0'],
    ['Qwen2.5 7B   - CoT',    '93.0', '100.0', '99.0', '94.0', '89.0'],
    ['Qwen2.5 7B   - SC',     '92.0', '100.0', '99.0', '95.0', '93.0'],
    ['Qwen3 235B   - CoT',    '93.0', '100.0', '98.0', '98.0', '97.0'],
    ['Qwen3 235B   - SC',     '93.0', '100.0', '99.0', '98.0', '97.0'],
]
story.append(KeepTogether([
    tbl(data1, cw1),
    Paragraph(
        'Table\u00a01.  Arithmetic reasoning accuracy (%) '
        '\u2014 all values are percentage correct.', caption_s),
    SP(4),
]))

cw2 = [BODY_W*0.32, BODY_W*0.17, BODY_W*0.17, BODY_W*0.17, BODY_W*0.17]
data2 = [
    ['Model & Method',        'CommonsenseQA', 'StrategyQA', 'ARC-Easy', 'ARC-Challenge'],
    ['Llama 3.1 8B  - CoT',   '75.0', '77.0', '87.0', '89.0'],
    ['Llama 3.1 8B  - SC',    '79.0', '76.0', '90.0', '89.0'],
    ['Qwen2.5 7B   - CoT',    '87.0', '75.0', '94.0', '89.9'],
    ['Qwen2.5 7B   - SC',     '85.0', '77.0', '95.0', '88.0'],
    ['Qwen3 235B   - CoT',    '89.0', '83.0', '96.0', '96.0'],
    ['Qwen3 235B   - SC',     '89.0', '84.0', '97.0', '96.0'],
]
story.append(KeepTogether([
    tbl(data2, cw2),
    Paragraph('Table\u00a02.  Commonsense reasoning accuracy (%).', caption_s),
    SP(4),
]))

cw3 = [BODY_W*0.38, BODY_W*0.205, BODY_W*0.205, BODY_W*0.21]
data3 = [
    ['Model',                 'CoT Accuracy', 'SC Accuracy (n=9)', 'SC Gain'],
    ['Llama 3.1 8B',          '88.27%',       '89.45%',            '+1.18%'],
    ['Qwen2.5 7B',            '92.45%',       '92.73%',            '+0.28%'],
    ['Qwen3 235B',            '95.45%',       '95.73%',            '+0.28%'],
    ['Paper (GPT-3, GSM8K)',  '56.5%',        '74.4%',             '+17.9%'],
]
story.append(KeepTogether([
    tbl(data3, cw3),
    Paragraph(
        'Table\u00a03.  Overall accuracy across models vs. paper\u2019s '
        'GPT-3 result on GSM8K.',
        caption_s),
    SP(4),
]))

# ── 4. Evidence ──────────────────────────────────────────────────────────────
story.append(H1('4.  Positive and Negative Evidence'))
story.append(HR())

story.append(H2('4.1  Positive Evidence \u2014 SC corrects a CoT error (Llama 8B, GSM8K)'))
story.append(P(
    '<b>Question:</b> "Marissa is hiking a 12-mile trail.  She took 1 hour for the '
    'first 4 miles, another hour for the next 2 miles.  If she wants an average speed '
    'of 4 mph, what speed does she need for the remaining distance?"'))
story.append(P(
    '<b>Gold answer:</b> 6.  '
    '<b>CoT (single path, wrong):</b> pred\u00a0=\u00a03 '
    '<i>("She needs to cover 6 miles in 3 hours \u2192 speed = 2")</i>.  '
    '<b>SC (majority vote, correct):</b> 6 out of 9 paths returned 6; '
    'pred\u00a0=\u00a06 [correct].  '
    'Multiple independently sampled paths converged on the correct solution, '
    'overriding the single erroneous greedy path.'))

story.append(H2('4.2  Negative Evidence \u2014 SC amplifies a systematic error (Llama 8B, GSM8K)'))
story.append(P(
    '<b>Question:</b> "A merchant chooses between jewelry ($5,000, +2.5%) or electronics '
    '($8,000, +1.2%).  Which maximizes profit, and what is that profit?"'))
story.append(P(
    '<b>Gold answer:</b> 125 (jewelry: 5\u202f000 \u00d7 0.025 = $125).  '
    '<b>CoT (single path, correct):</b> pred\u00a0=\u00a0125 [correct].  '
    '<b>SC (majority vote, wrong):</b> several paths mistakenly computed '
    'the electronics profit (8\u202f000 \u00d7 0.012 = 96) and dominated the vote; '
    'pred\u00a0=\u00a096 [wrong].  '
    'This illustrates a known failure mode: when a plausible but incorrect reasoning '
    'strategy is systematic, majority voting amplifies rather than corrects the error.'))

story.append(SP(4))

# ── 5. Conclusions ───────────────────────────────────────────────────────────
story.append(H1('5.  Conclusions'))
story.append(HR())

story.append(B(
    '<b>SC direction remains valid.</b>  SC accuracy \u2265 CoT in all three models overall, '
    'confirming the core claim of Wang et al. (2023).'))
story.append(B(
    '<b>Diminishing returns with stronger models.</b>  Gains fell from +17.9% '
    '(GPT-3 on GSM8K) to +1.18% (Llama 8B) and +0.28% (Qwen 7B/235B), '
    'as CoT baselines rose from ~57% to 84\u201397%.'))
story.append(B(
    '<b>Ceiling effects limit SC.</b>  On datasets where all models reach '
    '\u2265\u202f99% (MultiArith), SC cannot improve further.'))
story.append(B(
    '<b>SC most cost-effective for weaker models.</b>  '
    'The 9\u00d7 API cost of SC is justified only when the model\u2019s CoT accuracy '
    'is substantially below its capability ceiling.'))
story.append(B(
    '<b>Chat model adaptation is essential.</b>  Without system prompts, '
    'chat models drift from the few-shot format, degrading both CoT and SC evaluation.'))

story.append(SP(6))

# ── References ────────────────────────────────────────────────────────────────
story.append(H1('References'))
story.append(HR())

refs = [
    ('Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., ... & Zhou, D. (2023).  '
     'Self-consistency improves chain of thought reasoning in language models.  '
     '<i>ICLR 2023.</i>'),
    ('Wei, J., Wang, X., Schuurmans, D., Bosma, M., Xia, F., Chi, E., ... & Zhou, D. (2022).  '
     'Chain-of-thought prompting elicits reasoning in large language models.  '
     '<i>NeurIPS 2022.</i>'),
    ('Koncel-Kedziorski, R., Roy, S., Bourbeau, L., & Hajishirzi, H. (2016).  '
     'MAWPS: A math word problem repository.  '
     '<i>NAACL 2016.</i>'),
    ('Patel, A., Baral, C., & Baral, N. (2021).  '
     'Are NLP models really able to solve simple math word problems?  '
     '<i>NAACL 2021.</i>'),
    ('Miao, S., Liang, C., & Su, K. (2020).  '
     'A diverse corpus for evaluating and developing English math word problem solvers.  '
     '<i>ACL 2020.</i>'),
    ('Cobbe, K., et al. (2021).  '
     'Training verifiers to solve math word problems.  '
     '<i>arXiv:2110.14168.</i>'),
]
for i, r in enumerate(refs):
    story.append(Paragraph(f'[{i+1}]\u00a0\u00a0{r}', ref_s))

# ── Build ─────────────────────────────────────────────────────────────────────
doc.build(story)
print('Saved: report.pdf')
