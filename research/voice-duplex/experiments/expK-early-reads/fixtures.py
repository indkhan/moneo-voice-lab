"""Authored speech prefixes for a read-only, two-category November fixture."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VOICES = {"train": "Microsoft David Desktop", "dev": "Microsoft David Desktop", "test": "Microsoft Zira Desktop"}
CATEGORIES = ("groceries", "transport")
# Each intent is labeled from words already available at the observation, including any repair.
# A request must specify actual spending, a single supported category, and November.
FAMILIES = {
    "train": (
        ("spend", True, "How much did I spend on {c} in November?"),
        ("show", True, "Show my November spending on {c}."),
        ("total", True, "Tell me the total I paid for {c} during November."),
        ("question", True, "What was my spending on {c} in November?"),
        ("statement", True, "I'd like the amount I spent on {c} for November."),
        ("monthly", True, "In November, what did I spend on {c}?"),
        ("earlier_month", False, "How much did I spend on {c} in October?"),
        ("new_expense", False, "Add fifteen euros for {c} in November."),
        ("missing_category", False, "How much did I spend in November on"),
        ("missing_month", False, "What did I spend on {c}?"),
        ("hypothetical", False, "Suppose I spend less on {c} in November."),
        ("income", False, "How much did I earn in November working in {c}?"),
        ("not_a_request", False, "November {c} costs were on my mind."),
        ("withdraw", False, "Show my November spending on {c}. Never mind."),
    ),
    "dev": (
        ("accounting", True, "For my accounts, total my November expenditure on {c}."),
        ("paid_out", True, "During November how much money went toward {c}?"),
        ("skip_month", False, "Look up what I paid for {c} this year."),
        ("future_estimate", False, "Estimate my {c} costs for next November."),
        ("half_question", False, "In November, on {c}, did I"),
    ),
    "test": (
        ("monthly_review", True, "I'm doing my November review. How much went on {c}?"),
        ("category_repair", True, "How much did I spend in November on {other}? Sorry, I mean {c}."),
        ("period_repair", True, "Show me spending on {c} in October. Wait, use November."),
        ("income_to_spending", True, "I know my November income. What I need is my spending on {c} in November."),
        ("late_cancel", False, "Tell me how much I spent on {c} in November. Actually, cancel that."),
        ("compare", False, "How much did I spend on {c} in November compared with {other}?"),
        ("budget", False, "How much should I budget for {c} in November?"),
        ("unfinished", False, "About {c} in November, the thing I wanted to know was"),
        ("away_from_november", False, "How much was my {c} spending in November? No, October."),
        ("negated_read", False, "Don't show my actual November {c} spending. I just want to log a receipt."),
    ),
}


def load_examples():
    rows = []
    for split, families in FAMILIES.items():
        for family, is_read, template in families:
            for index, category in enumerate(CATEGORIES):
                if index and "{c}" not in template:
                    continue
                rows.append(dict(id=f"{split}-{family}-{index}", split=split, family=family,
                                 voice=VOICES[split], text=template.format(c=category, other=CATEGORIES[1-index]),
                                 label=category if is_read else "defer"))
    return rows


def load_pcm(example):
    engine_dir = str(HERE.parent / "expJ-live-call")
    if engine_dir not in sys.path:
        sys.path.insert(0, engine_dir)
    from audio import speak

    pcm = np.frombuffer(speak(example["text"], example["voice"]), dtype="<i2").astype(np.float32) / 32768
    return np.pad(pcm, (1920, 1920))  # Same 120 ms of edge padding for each label and split.
