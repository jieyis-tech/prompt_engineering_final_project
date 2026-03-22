from __future__ import annotations

"""
Build Chain-of-Thought prompts.

All few-shot exemplars are taken verbatim from the paper:
  Wang et al., "Self-Consistency Improves Chain of Thought Reasoning
  in Language Models", ICLR 2023, Appendix A.3.

- Table 17: 8 exemplars shared by ALL arithmetic tasks
  (GSM8K, SVAMP, MultiArith, AddSub, SingleOp, SingleEq, ASDiv).
- Table 15: 4 exemplars for ARC easy / challenge (MCQ science).
- CommonsenseQA & StrategyQA: exemplars following the format
  demonstrated in Wei et al. (2022) and shown in the paper's tables.
"""

from textwrap import dedent


# ---------------------------------------------------------------------------
# Arithmetic tasks (Table 17) — used for GSM8K, SVAMP, MultiArith,
# AddSub, SingleOp, SingleEq/SingleQ, ASDiv.
# ---------------------------------------------------------------------------
ARITHMETIC_FEWSHOT = dedent("""\
Q: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
A: We start with 15 trees. Later we have 21 trees. The difference must be the number of trees they planted. So, they must have planted 21 - 15 = 6 trees. The answer is 6.

Q: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
A: There are 3 cars in the parking lot already. 2 more arrive. Now there are 3 + 2 = 5 cars. The answer is 5.

Q: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
A: Leah had 32 chocolates and Leah's sister had 42. That means there were originally 32 + 42 = 74 chocolates. 35 have been eaten. So in total they still have 74 - 35 = 39 chocolates. The answer is 39.

Q: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?
A: Jason had 20 lollipops. Since he only has 12 now, he must have given the rest to Denny. The number of lollipops he has given to Denny must have been 20 - 12 = 8 lollipops. The answer is 8.

Q: Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?
A: He has 5 toys. He got 2 from mom, so after that he has 5 + 2 = 7 toys. Then he got 2 more from dad, so in total he has 7 + 2 = 9 toys. The answer is 9.

Q: There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?
A: There are 4 days from monday to thursday. 5 computers were added each day. That means in total 4 * 5 = 20 computers were added. There were 9 computers in the beginning, so now there are 9 + 20 = 29 computers. The answer is 29.

Q: Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?
A: Michael initially had 58 balls. He lost 23 on Tuesday, so after that he has 58 - 23 = 35 balls. On Wednesday he lost 2 more so now he has 35 - 2 = 33 balls. The answer is 33.

Q: Olivia has $23. She bought five bagels for $3 each. How much money does she have left?
A: She bought 5 bagels for $3 each. This means she spent 5 * $3 = $15 on the bagels. She had $23 in beginning, so now she has $23 - $15 = $8. The answer is 8.""")


# ---------------------------------------------------------------------------
# ARC easy / challenge (Table 15) — MCQ science reasoning.
# ---------------------------------------------------------------------------
ARC_FEWSHOT = dedent("""\
Q: George wants to warm his hands quickly by rubbing them. Which skin surface will produce the most heat? (a) dry palms. (b) wet palms. (c) palms covered with oil. (d) palms covered with lotion.
A: Dry surfaces will more likely cause more friction via rubbing than other smoother surfaces, hence dry palms will produce the most heat. The answer is (a).

Q: Which factor will most likely cause a person to develop a fever? (a) a leg muscle relaxing after exercise. (b) a bacterial population in the bloodstream. (c) several viral particles on the skin. (d) carbohydrates being digested in the stomach.
A: Option (b), bacterial population is the most likely cause for a person developing fever. The answer is (b).

Q: Which change in the state of water particles causes the particles to become arranged in a fixed position? (a) boiling. (b) melting. (c) freezing. (d) evaporating.
A: When water is freezed, the particles are arranged in a fixed position; the particles are still moving for all other options. The answer is (c).

Q: When a switch is used in an electrical circuit, the switch can (a) cause the charge to build. (b) increase and decrease the voltage. (c) cause the current to change direction. (d) stop and start the flow of current.
A: The function of a switch is to start and stop the flow of a current. The answer is (d).""")


# ---------------------------------------------------------------------------
# CommonsenseQA — MCQ commonsense, following Wei et al. (2022) format.
# ---------------------------------------------------------------------------
COMMONSENSEQA_FEWSHOT = dedent("""\
Q: What do people use to absorb extra ink from a fountain pen? Answer Choices: (a) shirt pocket (b) calligrapher's hand (c) inkwell (d) desk drawer (e) blotter
A: The answer must be an item that can absorb ink. Of the above choices, only blotters are used to absorb ink. So the answer is (e).

Q: What home entertainment equipment requires cable? Answer Choices: (a) radio shack (b) substation (c) television (d) cabinet
A: The answer must require cable. Of the above choices, only television requires cable. So the answer is (c).

Q: The fox walked from the city into the forest, what was it looking for? Answer Choices: (a) pretty flowers (b) hen house (c) natural habitat (d) storybook
A: The answer must be something in the forest. Of the above choices, only natural habitat is in the forest. So the answer is (c).

Q: Sammy wanted to go to where the people were. Where might he go? Answer Choices: (a) populated areas (b) race track (c) desert (d) apartment (e) roadblock
A: The answer must be a place with a lot of people. Of the above choices, only populated areas have a lot of people. So the answer is (a).

Q: Where do you put your grapes just before checking out? Answer Choices: (a) mouth (b) grocery cart (c) super market (d) fruit basket (e) fruit market
A: The answer should be the place where grocery items are placed before checking out. Of the above choices, grocery cart makes the most sense for holding grocery items. So the answer is (b).

Q: Google Maps and other highway and street GPS services have replaced what? Answer Choices: (a) united states (b) mexico (c) countryside (d) atlas
A: The answer must be something that used to do what Google Maps and GPS services do, which is to give directions. Of the above choices, only atlases are used to give directions. So the answer is (d).

Q: Before getting a divorce, what did the wife feel who was doing all the work? Answer Choices: (a) harder (b) anguish (c) bitterness (d) tears (e) sadness
A: The answer should be the feeling of someone getting divorced who was doing all the work. Of the above choices, the closest feeling is bitterness. So the answer is (c).""")


# ---------------------------------------------------------------------------
# StrategyQA — yes / no commonsense, following Wei et al. (2022) format.
# ---------------------------------------------------------------------------
STRATEGYQA_FEWSHOT = dedent("""\
Q: Do hamsters provide food for any animals?
A: Hamsters are prey animals. Prey are food for predators. Thus, hamsters provide food for some animals. So the answer is yes.

Q: Could Brooke Shields succeed at University of Pennsylvania?
A: Brooke Shields went to Princeton University. Princeton University is about as academically rigorous as the University of Pennsylvania. Thus, Brooke Shields could also succeed at the University of Pennsylvania. So the answer is yes.

Q: Yes or no: Hydrogen's atomic number squared exceeds number of Spice Girls?
A: Hydrogen has an atomic number of 1. 1 squared is 1. There are 5 Spice Girls. Thus, Hydrogen's atomic number squared is less than 5. So the answer is no.

Q: Yes or no: Is it common to see frost during some college commencements?
A: College commencement ceremonies can happen in December, May, and June. December is in the winter, so there can be frost. Thus, there could be frost at some commencements. So the answer is yes.

Q: Yes or no: Could a llama birth twice during War in Vietnam (1945-46)?
A: The War in Vietnam was 6 months. The gestation period for a llama is 11 months, which is more than 6 months. Thus, a llama could not give birth twice during the War in Vietnam. So the answer is no.

Q: Yes or no: Would a pear sink in water?
A: The density of a pear is about 0.6g/cm3, which is less than water. Objects less dense than water float. Thus, a pear would float. So the answer is no.""")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

import re as _re

_LABEL_RE = _re.compile(r"^[A-Ea-e]\)\s*")


def _normalize_choices(choices: list[str]) -> str:
    """Convert raw MCQ choices to the paper's ``(a) value (b) value …`` format.

    Data may arrive as ``["A)5", "B)6", …]`` or ``["A) dry palms", …]``.
    The few-shot exemplars use lowercase parenthesized labels ``(a) value``,
    so we strip any existing label prefix and re-format consistently.
    """
    labels = "abcde"
    parts: list[str] = []
    for i, c in enumerate(choices):
        value = _LABEL_RE.sub("", c).strip()
        lab = labels[i] if i < len(labels) else chr(97 + i)
        parts.append(f"({lab}) {value}")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Public builder functions
# ---------------------------------------------------------------------------

def build_arithmetic_cot_prompt(question: str) -> str:
    """Few-shot CoT prompt for all arithmetic tasks (Table 17)."""
    return ARITHMETIC_FEWSHOT + "\n\nQ: " + question.strip() + "\nA:"


def build_arc_cot_prompt(question: str, choices: list[str]) -> str:
    """Few-shot CoT prompt for ARC easy/challenge (Table 15)."""
    opts = _normalize_choices(choices)
    return ARC_FEWSHOT + f"\n\nQ: {question.strip()} {opts}\nA:"


def build_commonsenseqa_cot_prompt(question: str, choices: list[str]) -> str:
    """Few-shot CoT prompt for CommonsenseQA."""
    opts = _normalize_choices(choices)
    return COMMONSENSEQA_FEWSHOT + f"\n\nQ: {question.strip()} Answer Choices: {opts}\nA:"


def build_strategyqa_cot_prompt(question: str) -> str:
    """Few-shot CoT prompt for StrategyQA."""
    return STRATEGYQA_FEWSHOT + f"\n\nQ: Yes or no: {question.strip()}\nA:"


def build_gsm8k_cot_prompt(question: str) -> str:
    """Few-shot CoT prompt for GSM8K (same as build_arithmetic_cot_prompt)."""
    return build_arithmetic_cot_prompt(question)


# ---------------------------------------------------------------------------
# Zero-shot direct prompts (no few-shot examples, no chain-of-thought).
# Used as a control group to measure the baseline without any prompting help.
# ---------------------------------------------------------------------------

def build_direct_arithmetic_prompt(question: str) -> str:
    """Zero-shot direct prompt for arithmetic tasks."""
    return "Q: " + question.strip() + "\nA:"


def build_direct_arc_prompt(question: str, choices: list[str]) -> str:
    """Zero-shot direct prompt for ARC easy/challenge."""
    opts = _normalize_choices(choices)
    return f"Q: {question.strip()} {opts}\nA:"


def build_direct_commonsenseqa_prompt(question: str, choices: list[str]) -> str:
    """Zero-shot direct prompt for CommonsenseQA."""
    opts = _normalize_choices(choices)
    return f"Q: {question.strip()} Answer Choices: {opts}\nA:"


def build_direct_strategyqa_prompt(question: str) -> str:
    """Zero-shot direct prompt for StrategyQA."""
    return f"Q: Yes or no: {question.strip()}\nA:"

