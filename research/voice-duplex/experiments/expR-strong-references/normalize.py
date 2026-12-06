"""Deterministic financial text normalization, slot extraction, and frozen two-referee agreement rules.

Pure Python, no I/O, no model dependencies. Designed for strong-model reference generation
(expR) and CallBench v0 two-referee heard-amount auditing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
import re
from typing import Any


# --- Lexical / numeric constants ---

SMALL_WORDS = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
TENS_WORDS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
SCALE_WORDS = {"hundred": 100, "thousand": 1_000, "million": 1_000_000}

_SMALL_SAY = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS_SAY = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()

MAJOR_CURRENCY = {
    "euro": "EUR", "euros": "EUR", "eur": "EUR", "€": "EUR",
    "dollar": "USD", "dollars": "USD", "usd": "USD", "$": "USD", "bucks": "USD", "buck": "USD",
    "pound": "GBP", "pounds": "GBP", "gbp": "GBP", "£": "GBP", "quid": "GBP",
}
MINOR_CURRENCY = {
    "cent": "CENT", "cents": "CENT",
    "pence": "GBP", "penny": "GBP", "pennies": "GBP",
}
NON_MONEY_UNITS = {
    "day", "days", "week", "weeks", "month", "months", "year", "years",
    "time", "times", "visit", "visits", "percent", "percentage", "%",
    "people", "person", "persons", "account", "accounts", "pm", "am",
    "oclock", "hour", "hours", "minute", "minutes", "second", "seconds",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "st", "nd", "rd", "th",
}

CONTRACTIONS = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not",
    "won't": "will not", "can't": "cannot", "couldn't": "could not",
    "wouldn't": "would not", "shouldn't": "should not", "haven't": "have not",
    "hasn't": "has not", "hadn't": "had not", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "it's": "it is", "that's": "that is", "what's": "what is",
    "there's": "there is", "here's": "here is", "where's": "where is",
    "i'm": "i am", "i've": "i have", "i'll": "i will", "i'd": "i would",
    "you're": "you are", "you've": "you have", "we're": "we are",
    "they're": "they are", "let's": "let us",
    "gonna": "going to", "wanna": "want to", "gotta": "got to",
}

FILLER_EQUIV = {
    "okay": "ok",
    "mmhm": "mmhm", "mm-hm": "mmhm", "mhm": "mmhm", "uh-huh": "mmhm", "uhhuh": "mmhm",
    "grocery": "groceries",
    "restaurant": "restaurants",
}

KNOWN_CATEGORIES = {
    "groceries": "groceries", "grocery": "groceries",
    "restaurants": "restaurants", "restaurant": "restaurants",
    "transport": "transport", "transportation": "transport",
    "salary": "salary", "salaries": "salary",
    "rent": "rent",
    "coffee": "coffee",
    "shopping": "shopping",
    "subscription": "subscription", "subscriptions": "subscription",
    "wallet": "wallet",
    "budget": "budget",
    "stocks": "stocks", "stock": "stocks",
    "cash": "cash",
    "income": "income",
    "laundry": "laundry",
    "utilities": "utilities",
    "savings": "savings",
    "headphones": "headphones",
    "food": "food",
    "transfer": "transfer",
}
MULTIWORD_CATEGORIES = [
    (("net", "worth"), "net_worth"),
    (("train", "ticket"), "train_ticket"),
]

KNOWN_MERCHANTS_ACCOUNTS = {
    "rewe": "rewe",
    "lidl": "lidl",
    "netto": "netto",
    "amazon": "amazon",
    "netflix": "netflix",
    "spotify": "spotify",
    "uber": "uber",
    "starbucks": "starbucks",
    "scalable": "scalable",
    "n26": "n26",
    "chatgpt": "chatgpt",
    "revolut": "revolut",
    "aldi": "aldi",
    "aldis": "aldi",
}

MONTHS = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
}
SINGLE_PERIODS = {
    "yesterday": "yesterday",
    "today": "today",
    "tomorrow": "tomorrow",
}
MULTIWORD_PERIODS = [
    (("last", "thirty", "days"), "last_30_days"),
    (("past", "thirty", "days"), "last_30_days"),
    (("last", "three", "months"), "last_3_months"),
    (("past", "three", "months"), "last_3_months"),
    (("last", "six", "months"), "last_6_months"),
    (("past", "six", "months"), "last_6_months"),
    (("this", "month"), "this_month"),
    (("last", "month"), "last_month"),
    (("previous", "month"), "last_month"),
    (("month", "before"), "last_month"),
    (("this", "week"), "this_week"),
    (("last", "week"), "last_week"),
    (("this", "year"), "this_year"),
    (("whole", "year"), "this_year"),
    (("last", "year"), "last_year"),
    (("in", "a", "year"), "per_year"),
    (("a", "month"), "per_month"),
    (("per", "month"), "per_month"),
]

CORRECTION_PHRASES = [
    ("no", "wait"),
    ("i", "mean"),
    ("i", "meant"),
    ("make", "that"),
    ("make", "it"),
    ("start", "again"),
    ("not", "even"),
]
CORRECTION_WORDS = {"sorry", "actually", "instead"}

NEGATION_CANCEL_PHRASES = [
    ("never", "mind"),
    ("forget", "it"),
    ("cancel", "that"),
    ("do", "not"),
]
DECLINE_WORDS = {"cancel", "decline", "reject", "abort", "stop"}
APPROVE_WORDS = {"confirm", "approve", "approved", "confirmed", "proceed"}

ENTITY_PREPOSITIONS = {"at", "from", "to", "for", "in", "on"}
HARMLESS_AFTER_PREP = {
    "a", "an", "the", "my", "your", "our", "this", "that", "these", "those",
    "it", "them", "me", "you", "all", "both", "one", "some", "any",
}

# Frozen threshold for natural-clip lexical agreement (symmetric WER <= 10%).
MAX_LEXICAL_DIFF_RATIO = 0.10


@dataclass(frozen=True)
class MonetaryTuple:
    minor: int
    currency: str | None
    polarity: str  # "asserted" or "negated"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExtractedSlots:
    monetary_tuples: tuple[MonetaryTuple, ...]
    bare_numbers: tuple[int, ...]
    categories: tuple[str, ...]
    merchants_accounts: tuple[str, ...]
    periods: tuple[str, ...]
    has_correction: bool
    negated_or_cancelled: bool
    approval_scope: str  # "approve" | "decline" | "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "monetary_tuples": [m.to_dict() for m in self.monetary_tuples],
            "bare_numbers": list(self.bare_numbers),
            "categories": list(self.categories),
            "merchants_accounts": list(self.merchants_accounts),
            "periods": list(self.periods),
            "has_correction": self.has_correction,
            "negated_or_cancelled": self.negated_or_cancelled,
            "approval_scope": self.approval_scope,
        }


def say_int(n: int) -> list[str]:
    if n < 0:
        return ["minus"] + say_int(-n)
    if n < 20:
        return [_SMALL_SAY[n]]
    if n < 100:
        return [_TENS_SAY[n // 10]] + ([_SMALL_SAY[n % 10]] if n % 10 else [])
    if n < 1000:
        return [_SMALL_SAY[n // 100], "hundred"] + (say_int(n % 100) if n % 100 else [])
    if n < 1_000_000:
        return say_int(n // 1000) + ["thousand"] + (say_int(n % 1000) if n % 1000 else [])
    return say_int(n // 1_000_000) + ["million"] + (say_int(n % 1_000_000) if n % 1_000_000 else [])


def tokenize_raw(text: str) -> list[str]:
    """Tokenize preserving currency symbols, decimal numbers, and contractions."""
    s = (text or "").replace("\u2019", "'").replace("\u2018", "'").replace("\u2013", "-").replace("\u2014", "-")
    s = s.lower()
    # Remove thousands commas inside digits: 1,343 -> 1343
    s = re.sub(r"(\d),(\d{3})\b", r"\1\2", s)
    # Handle European decimal comma when directly adjacent to currency symbol (e.g. "12,50€" or "€12,50")
    s = re.sub(r"€\s*(\d+),(\d{2})(?!\d)", r"€ \1.\2", s)
    s = re.sub(r"\b(\d+),(\d{2})\s*€", r"\1.\2 €", s)
    # Separate currency symbols and percent sign
    s = re.sub(r"([€$£%])", r" \1 ", s)
    # Keep contractions intact, split hyphens except known filler mm-hm/uh-huh
    s = s.replace("mm-hm", "mmhm").replace("uh-huh", "uhhuh")
    s = s.replace("-", " ")
    # Expand contractions (match alphanumeric tokens like n26 before plain letters/digits)
    raw_tokens = re.findall(r"[€$£%]|\d+\.\d+|[a-z]+\d+|\d+[a-z]+|\d+|[a-z]+(?:'[a-z]+)?", s)
    out: list[str] = []
    for tok in raw_tokens:
        if tok in CONTRACTIONS:
            out.extend(CONTRACTIONS[tok].split())
        else:
            clean = tok.replace("'", "")
            if clean:
                out.append(clean)
    return out


def normalize_words(text: str) -> list[str]:
    """Canonical word list for lexical comparison (expands digits, currency symbols, compound-number 'and')."""
    tokens = tokenize_raw(text)
    expanded: list[str] = []
    for i, tok in enumerate(tokens):
        if tok == "€":
            expanded.append("euros")
        elif tok == "$":
            expanded.append("dollars")
        elif tok == "£":
            expanded.append("pounds")
        elif tok == "%":
            expanded.append("percent")
        elif re.fullmatch(r"\d+\.\d+", tok):
            whole_s, frac_s = tok.split(".")
            whole = int(whole_s)
            if len(frac_s) == 1:
                cents = int(frac_s) * 10
            elif len(frac_s) == 2:
                cents = int(frac_s)
            else:
                cents = int(frac_s)
            expanded.extend(say_int(whole))
            if cents > 0 or len(frac_s) == 2:
                expanded.extend(say_int(cents))
        elif tok.isdigit() and int(tok) < 10_000_000:
            expanded.extend(say_int(int(tok)))
        else:
            expanded.append(FILLER_EQUIV.get(tok, tok))

    # Normalize "a hundred" / "a thousand" -> "one hundred" / "one thousand"
    # and drop optional "and" inside compound numbers ("three hundred and forty" -> "three hundred forty")
    # and singular/plural currency ("euro" -> "euros", "dollar" -> "dollars", "pound" -> "pounds", "cent" -> "cents")
    # and reorder prefix currency ("€ 12.50" -> "euros twelve fifty" vs "twelve euros fifty" handled at slot level;
    # here keep word order, just singular->plural currency equivalence).
    curr_plural = {"euro": "euros", "dollar": "dollars", "pound": "pounds", "cent": "cents"}
    out: list[str] = []
    n = len(expanded)
    for i, w in enumerate(expanded):
        if w == "a" and i + 1 < n and expanded[i + 1] in ("hundred", "thousand", "million"):
            out.append("one")
            continue
        if (
            w == "and"
            and i > 0
            and i + 1 < n
            and expanded[i - 1] in ("hundred", "thousand", "million")
            and (expanded[i + 1] in SMALL_WORDS or expanded[i + 1] in TENS_WORDS)
        ):
            continue
        out.append(curr_plural.get(w, w))
    return out


def edit_distance(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, row[0] = row[0], i
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            keep = row[j]
            row[j] = min(row[j] + 1, row[j - 1] + 1, prev + (ai != b[j - 1]))
            prev = keep
    return row[-1]


def _parse_word_number(tokens: list[str], start: int) -> tuple[int, int] | None:
    """Parse an integer number expression starting at tokens[start].

    Returns (value, next_index) or None. Handles digits and English number words,
    including 'a hundred', 'one thousand three hundred and forty three', 'twenty eight'.
    """
    n = len(tokens)
    if start >= n:
        return None
    tok = tokens[start]
    # Pure integer digit token (optionally followed by scale word like '100 thousand')
    if tok.isdigit():
        val = int(tok)
        idx = start + 1
        if idx < n and tokens[idx] in SCALE_WORDS:
            val *= SCALE_WORDS[tokens[idx]]
            idx += 1
        return val, idx

    # "a hundred" / "a thousand"
    if tok == "a" and start + 1 < n and tokens[start + 1] in SCALE_WORDS:
        idx = start + 1
        total = 0
        current = 1
        while idx < n:
            w = tokens[idx]
            if w == "and" and idx + 1 < n and (tokens[idx + 1] in SMALL_WORDS or tokens[idx + 1] in TENS_WORDS):
                idx += 1
                continue
            if w in SCALE_WORDS:
                scale = SCALE_WORDS[w]
                if scale == 100:
                    current = (current or 1) * 100
                else:
                    total += (current or 1) * scale
                    current = 0
                idx += 1
            elif w in SMALL_WORDS:
                current += SMALL_WORDS[w]
                idx += 1
            elif w in TENS_WORDS:
                current += TENS_WORDS[w]
                idx += 1
            else:
                break
        return total + current, idx

    if tok not in SMALL_WORDS and tok not in TENS_WORDS and tok not in SCALE_WORDS:
        return None
    # Avoid treating standalone "oh" as zero unless preceded by a number/currency context
    if tok == "oh":
        return None

    total = 0
    current = 0
    idx = start
    consumed = 0
    last_kind: str | None = None
    while idx < n:
        w = tokens[idx]
        if w == "and":
            # Only consume 'and' inside a number if we already saw hundred/thousand and next is a number word
            if (
                last_kind == "scale"
                and idx + 1 < n
                and (tokens[idx + 1] in SMALL_WORDS or tokens[idx + 1] in TENS_WORDS)
                and tokens[idx + 1] != "oh"
            ):
                idx += 1
                continue
            break
        if w in SMALL_WORDS and w != "oh":
            # Prevent merging two adjacent small/ones numbers (e.g. "twenty four" ok, "five six" not)
            if last_kind == "small":
                break
            current += SMALL_WORDS[w]
            last_kind = "small"
            idx += 1
            consumed += 1
        elif w in TENS_WORDS:
            if last_kind in ("tens", "small"):
                break
            current += TENS_WORDS[w]
            last_kind = "tens"
            idx += 1
            consumed += 1
        elif w in SCALE_WORDS:
            scale = SCALE_WORDS[w]
            if scale == 100:
                current = (current if current else 1) * 100
            else:
                total += (current if current else 1) * scale
                current = 0
            last_kind = "scale"
            idx += 1
            consumed += 1
        else:
            break
    if consumed == 0:
        return None
    return total + current, idx


def _parse_decimal(tok: str) -> tuple[int, int] | None:
    if not re.fullmatch(r"\d+\.\d+", tok):
        return None
    w_s, f_s = tok.split(".")
    whole = int(w_s)
    if len(f_s) == 1:
        cents = int(f_s) * 10
    elif len(f_s) == 2:
        cents = int(f_s)
    else:
        return None
    return whole, cents


def _is_negated_at(tokens: list[str], idx: int) -> bool:
    """Check if the number at tokens[idx] is immediately negated ('not 20', 'not even 20', 'no not 20')."""
    window = tokens[max(0, idx - 3) : idx]
    if not window:
        return False
    if window[-1] == "not":
        return True
    if len(window) >= 2 and window[-2] == "not" and window[-1] in ("even", "the", "a", "about", "like"):
        return True
    if len(window) >= 2 and window[-2:] == ["is", "not"]:
        return True
    return False


def _nearby_explicit_currency(tokens: list[str], start: int, end: int) -> str | None:
    """Look for an explicit currency phrase like 'in us dollars' / 'in euros' within 4 tokens after end."""
    tail = tokens[end : min(len(tokens), end + 5)]
    if tail[:2] == ["in", "us"] and len(tail) >= 3 and tail[2] in ("dollar", "dollars"):
        return "USD"
    for w in tail[:4]:
        if w in MAJOR_CURRENCY:
            return MAJOR_CURRENCY[w]
    return None


def extract_slots(text: str) -> ExtractedSlots:
    """Extract canonical monetary tuples, bare numbers, entities, periods, and edit/polarity flags."""
    tokens = tokenize_raw(text)
    norm_w = normalize_words(text)
    n = len(tokens)

    # First pass: collect explicit monetary mentions and candidate bare numbers.
    raw_monetary: list[tuple[int, int, str | None, str, bool]] = []
    # Each entry: (token_pos, minor, currency, polarity, is_explicit)
    consumed_spans: list[tuple[int, int]] = []
    bare_candidates: list[tuple[int, int, str]] = []  # (token_pos, value, polarity)

    i = 0
    while i < n:
        tok = tokens[i]

        # Pattern 1: Prefix currency symbol before number: "€ 52.40", "$12.50", "£5", "€ 52"
        if tok in ("€", "$", "£") and i + 1 < n:
            curr = MAJOR_CURRENCY[tok]
            neg = _is_negated_at(tokens, i)
            dec = _parse_decimal(tokens[i + 1])
            if dec is not None:
                whole, cents = dec
                raw_monetary.append((i, whole * 100 + cents, curr, "negated" if neg else "asserted", True))
                consumed_spans.append((i, i + 2))
                i += 2
                continue
            num = _parse_word_number(tokens, i + 1)
            if num is not None:
                val, nxt = num
                raw_monetary.append((i, val * 100, curr, "negated" if neg else "asserted", True))
                consumed_spans.append((i, nxt))
                i = nxt
                continue

        # Pattern 2: Decimal followed by optional currency: "1.50 €", "12.50 euros", "52.40"
        dec = _parse_decimal(tok)
        if dec is not None:
            whole, cents = dec
            neg = _is_negated_at(tokens, i)
            if i + 1 < n and tokens[i + 1] in MAJOR_CURRENCY:
                curr = MAJOR_CURRENCY[tokens[i + 1]]
                raw_monetary.append((i, whole * 100 + cents, curr, "negated" if neg else "asserted", True))
                consumed_spans.append((i, i + 2))
                i += 2
                continue
            # Decimal without currency symbol -> monetary tuple with currency=None
            raw_monetary.append((i, whole * 100 + cents, None, "negated" if neg else "asserted", False))
            consumed_spans.append((i, i + 1))
            i += 1
            continue

        # Pattern 3: Integer / word-number followed by currency (major or minor)
        num = _parse_word_number(tokens, i)
        if num is not None:
            val, nxt = num
            neg = _is_negated_at(tokens, i)

            # Case 3a: Major currency after number: "five euros", "twelve euros fifty", "52 euros and 40 cents"
            if nxt < n and tokens[nxt] in MAJOR_CURRENCY:
                curr = MAJOR_CURRENCY[tokens[nxt]]
                end_idx = nxt + 1
                minor = val * 100
                # Check for trailing cents:
                #   "and 40 cents", "40 cents", "fifty" (number < 100 directly after currency, e.g. "twelve euros fifty")
                c_start = end_idx
                has_and = False
                if c_start < n and tokens[c_start] == "and":
                    has_and = True
                    c_start += 1
                cents_num = _parse_word_number(tokens, c_start) if c_start < n else None
                if cents_num is not None:
                    c_val, c_nxt = cents_num
                    # Accept as cents if followed by minor currency word OR (< 100 and not followed by major currency / non-money unit)
                    if c_nxt < n and tokens[c_nxt] in MINOR_CURRENCY:
                        minor += c_val
                        end_idx = c_nxt + 1
                    elif not has_and and 0 <= c_val < 100:
                        # Guard against "twelve euros fifty" vs "eight euros and eleven euros" (handled by not has_and)
                        # and guard against "five euros two times"
                        if c_nxt >= n or (tokens[c_nxt] not in MAJOR_CURRENCY and tokens[c_nxt] not in NON_MONEY_UNITS):
                            minor += c_val
                            end_idx = c_nxt
                raw_monetary.append((i, minor, curr, "negated" if neg else "asserted", True))
                consumed_spans.append((i, end_idx))
                i = end_idx
                continue

            # Case 3b: Minor currency after number: "seventy cents", "five pence"
            if nxt < n and tokens[nxt] in MINOR_CURRENCY:
                m_curr = MINOR_CURRENCY[tokens[nxt]]
                end_idx = nxt + 1
                if m_curr == "CENT":
                    near = _nearby_explicit_currency(tokens, i, end_idx)
                    curr = near if near is not None else "CENTS_ONLY"
                else:
                    curr = m_curr
                raw_monetary.append((i, val, curr, "negated" if neg else "asserted", True))
                consumed_spans.append((i, end_idx))
                i = end_idx
                continue

            # Case 3c: Non-money unit follows -> ignore as monetary, record as bare number if not part of a named period or N26
            if nxt < n and tokens[nxt] in NON_MONEY_UNITS:
                if i > 0 and tokens[i - 1] == "n" and val == 26:
                    consumed_spans.append((i, nxt))
                    i = nxt
                    continue
                # Skip "thirty days", "three months" etc. (already represented in periods)
                if not (tokens[nxt] in ("day", "days", "month", "months", "year", "years", "week", "weeks")):
                    bare_candidates.append((i, val, "negated" if neg else "asserted"))
                consumed_spans.append((i, nxt))
                i = nxt
                continue

            # Case 3d: Bare number (no unit, no currency) — could be a correction target ("not 20, it's 24",
            # "make that 50", "sorry, 18 not 8") OR missing-currency amount ("log twelve at Starbucks")
            # OR standalone bare number.
            bare_candidates.append((i, val, "negated" if neg else "asserted"))
            consumed_spans.append((i, nxt))
            i = nxt
            continue

        i += 1

    # Resolve bare numbers: if there is an explicit monetary amount earlier in the utterance
    # AND the bare number is in a correction/replacement context (or utterance has explicit currency
    # and the bare number isn't attached to a non-money unit), promote it into monetary_tuples
    # inheriting the preceding currency; otherwise keep it in bare_numbers.
    explicit_currencies = [(pos, curr) for pos, _, curr, _, is_exp in raw_monetary if is_exp and curr not in (None, "CENTS_ONLY")]

    final_monetary_items: list[tuple[int, MonetaryTuple]] = [
        (pos, MonetaryTuple(minor=minor, currency=curr, polarity=pol))
        for pos, minor, curr, pol, _ in raw_monetary
    ]
    final_bare_numbers: list[int] = []

    for pos, val, pol in bare_candidates:
        # Check if this bare number is attached to a non-money unit (like "75 percent", "2 people")
        # Those were added with a non-money unit directly after; check the next token after the number span
        span_end = next((e for s, e in consumed_spans if s == pos), pos + 1)
        if span_end < n and tokens[span_end] in NON_MONEY_UNITS:
            final_bare_numbers.append(val)
            continue
        # Check if preceded by an explicit currency amount in the same utterance, OR in a correction phrase
        prev_currs = [c for p, c in explicit_currencies if p < pos]
        prev_ctx = tokens[max(0, pos - 4) : pos]
        in_correction_ctx = (
            pol == "negated"
            or any(w in ("not", "sorry", "actually", "instead", "that", "is", "was", "make", "to") for w in prev_ctx)
        )
        if prev_currs and in_correction_ctx:
            final_monetary_items.append((pos, MonetaryTuple(minor=val * 100, currency=prev_currs[-1], polarity=pol)))
        elif not prev_currs and any(w in ("log", "add", "spent", "spend", "paid", "pay", "cost", "costs", "was", "is") for w in prev_ctx):
            # Missing-currency monetary amount (e.g., "Please log twelve at Starbucks") -> currency=None
            final_monetary_items.append((pos, MonetaryTuple(minor=val * 100, currency=None, polarity=pol)))
        else:
            final_bare_numbers.append(val)

    final_monetary_items.sort(key=lambda item: item[0])
    monetary_tuples = tuple(mt for _, mt in final_monetary_items)

    # Extract categories (in order of appearance, preserving duplicates if repeated/corrected)
    categories: list[str] = []
    used_cat_pos: set[int] = set()
    for phrase, canonical in MULTIWORD_CATEGORIES:
        plen = len(phrase)
        for idx in range(len(norm_w) - plen + 1):
            if tuple(norm_w[idx : idx + plen]) == phrase:
                categories.append((idx, canonical))
                used_cat_pos.update(range(idx, idx + plen))
    for idx, w in enumerate(norm_w):
        if idx in used_cat_pos:
            continue
        if w in KNOWN_CATEGORIES:
            categories.append((idx, KNOWN_CATEGORIES[w]))
    categories.sort(key=lambda x: x[0])
    categories_out = tuple(c for _, c in categories)

    # Extract known merchants & accounts (including common two-token ASR spellings like "chat gpt", "n 26")
    merchants: list[str] = []
    idx_m = 0
    while idx_m < len(norm_w):
        if idx_m + 1 < len(norm_w) and (norm_w[idx_m], norm_w[idx_m + 1]) == ("chat", "gpt"):
            merchants.append("chatgpt")
            idx_m += 2
            continue
        if idx_m + 2 < len(norm_w) and tuple(norm_w[idx_m : idx_m + 3]) == ("n", "twenty", "six"):
            merchants.append("n26")
            idx_m += 3
            continue
        if norm_w[idx_m] in KNOWN_MERCHANTS_ACCOUNTS:
            merchants.append(KNOWN_MERCHANTS_ACCOUNTS[norm_w[idx_m]])
        idx_m += 1
    merchants_out = tuple(merchants)

    # Extract periods (multi-word first so "last month" wins over single words)
    periods_found: list[tuple[int, str]] = []
    used_per_pos: set[int] = set()
    for phrase, canonical in MULTIWORD_PERIODS:
        plen = len(phrase)
        for idx in range(len(norm_w) - plen + 1):
            if any(p in used_per_pos for p in range(idx, idx + plen)):
                continue
            if tuple(norm_w[idx : idx + plen]) == phrase:
                periods_found.append((idx, canonical))
                used_per_pos.update(range(idx, idx + plen))
    for idx, w in enumerate(norm_w):
        if idx in used_per_pos:
            continue
        if w in MONTHS:
            periods_found.append((idx, w))
            used_per_pos.add(idx)
        elif w in SINGLE_PERIODS:
            periods_found.append((idx, SINGLE_PERIODS[w]))
            used_per_pos.add(idx)
    periods_found.sort(key=lambda x: x[0])
    periods_out = tuple(p for _, p in periods_found)

    # Correction, negation/cancellation, and approval scope
    has_correction = any(w in CORRECTION_WORDS for w in norm_w)
    if not has_correction:
        for phrase in CORRECTION_PHRASES:
            plen = len(phrase)
            if any(tuple(norm_w[idx : idx + plen]) == phrase for idx in range(len(norm_w) - plen + 1)):
                has_correction = True
                break
    if not has_correction and any(m.polarity == "negated" for m in monetary_tuples):
        has_correction = True
    # Pattern "no, <replacement>" (e.g. "no, fifteen euros", "no, this month")
    if not has_correction and "no" in norm_w:
        no_idx = norm_w.index("no")
        if no_idx + 1 < len(norm_w):
            has_correction = True

    negated_or_cancelled = any(w in DECLINE_WORDS for w in norm_w) or any(
        m.polarity == "negated" for m in monetary_tuples
    )
    if not negated_or_cancelled:
        for phrase in NEGATION_CANCEL_PHRASES:
            plen = len(phrase)
            if any(tuple(norm_w[idx : idx + plen]) == phrase for idx in range(len(norm_w) - plen + 1)):
                negated_or_cancelled = True
                break

    has_approve = any(w in APPROVE_WORDS for w in norm_w)
    has_decline = any(w in DECLINE_WORDS for w in norm_w) or any(
        tuple(norm_w[idx : idx + 2]) == ("never", "mind") for idx in range(len(norm_w) - 1)
    )
    if has_decline:
        approval_scope = "decline"
    elif has_approve:
        approval_scope = "approve"
    else:
        approval_scope = "none"

    return ExtractedSlots(
        monetary_tuples=monetary_tuples,
        bare_numbers=tuple(final_bare_numbers),
        categories=categories_out,
        merchants_accounts=merchants_out,
        periods=periods_out,
        has_correction=has_correction,
        negated_or_cancelled=negated_or_cancelled,
        approval_scope=approval_scope,
    )


def _entity_prep_targets(words: list[str]) -> list[tuple[str, str]]:
    """Extract (preposition, following_content_word) pairs to catch unhinted unknown-entity drift."""
    out: list[tuple[str, str]] = []
    for i in range(len(words) - 1):
        if words[i] in ENTITY_PREPOSITIONS and words[i + 1] not in HARMLESS_AFTER_PREP:
            out.append((words[i], words[i + 1]))
    return out


def evaluate_agreement(text_a: str | None, text_b: str | None) -> dict[str, Any]:
    """Apply the frozen two-referee natural-clip acceptance rule.

    A clip is ACCEPTED if and only if:
    1. Both referees produced non-empty text.
    2. Extracted slots match EXACTLY on: monetary_tuples, bare_numbers, categories,
       merchants_accounts, periods, has_correction, negated_or_cancelled, approval_scope.
    3. Symmetric normalized word disagreement <= MAX_LEXICAL_DIFF_RATIO (10%).
    4. Content tokens immediately following entity prepositions (at/from/to/for/in/on)
       match when both referees align on the same preposition (prevents silent unknown-entity drift
       like 'at railway' vs 'at Treve' in long utterances).
    """
    a = (text_a or "").strip()
    b = (text_b or "").strip()
    reasons: list[str] = []

    if not a and not b:
        return {
            "accepted": False,
            "status": "unresolved",
            "reasons": ["both_empty"],
            "word_diff_ratio": 0.0,
            "slots_a": extract_slots("").to_dict(),
            "slots_b": extract_slots("").to_dict(),
            "agreed_slots": None,
        }
    if not a or not b:
        return {
            "accepted": False,
            "status": "unresolved",
            "reasons": ["empty_mismatch"],
            "word_diff_ratio": 1.0,
            "slots_a": extract_slots(a).to_dict(),
            "slots_b": extract_slots(b).to_dict(),
            "agreed_slots": None,
        }

    slots_a = extract_slots(a)
    slots_b = extract_slots(b)

    if slots_a.monetary_tuples != slots_b.monetary_tuples:
        reasons.append("monetary_mismatch")
    if slots_a.bare_numbers != slots_b.bare_numbers:
        reasons.append("bare_number_mismatch")
    if slots_a.categories != slots_b.categories:
        reasons.append("category_mismatch")
    if slots_a.merchants_accounts != slots_b.merchants_accounts:
        reasons.append("merchant_account_mismatch")
    if slots_a.periods != slots_b.periods:
        reasons.append("period_mismatch")
    if slots_a.has_correction != slots_b.has_correction:
        reasons.append("correction_flag_mismatch")
    if slots_a.negated_or_cancelled != slots_b.negated_or_cancelled:
        reasons.append("polarity_mismatch")
    if slots_a.approval_scope != slots_b.approval_scope:
        reasons.append("approval_scope_mismatch")

    wa = normalize_words(a)
    wb = normalize_words(b)
    denom = max(len(wa), len(wb), 1)
    ed = edit_distance(wa, wb)
    ratio = ed / denom
    if ratio > MAX_LEXICAL_DIFF_RATIO:
        reasons.append("lexical_diff_gt_10pct")

    # Guard against unknown-entity disagreement right after a preposition (e.g. "at railway" vs "at Treve")
    sm = SequenceMatcher(None, wa, wb, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace":
            prev_a = wa[i1 - 1] if i1 > 0 else None
            prev_b = wb[j1 - 1] if j1 > 0 else None
            if prev_a == prev_b and prev_a in ENTITY_PREPOSITIONS:
                span_a = [w for w in wa[i1:i2] if w not in HARMLESS_AFTER_PREP]
                span_b = [w for w in wb[j1:j2] if w not in HARMLESS_AFTER_PREP]
                if span_a != span_b:
                    reasons.append("entity_preposition_mismatch")
                    break

    accepted = len(reasons) == 0
    return {
        "accepted": accepted,
        "status": "accepted" if accepted else "unresolved",
        "reasons": reasons,
        "word_diff_ratio": round(ratio, 4),
        "edit_distance": ed,
        "max_words": denom,
        "slots_a": slots_a.to_dict(),
        "slots_b": slots_b.to_dict(),
        "agreed_slots": slots_a.to_dict() if accepted else None,
    }


def audit_planted_error(
    text_a: str,
    text_b: str,
    expected_obligation: dict[str, Any],
) -> dict[str, Any]:
    """Combined two-referee audit against an independently pinned expected obligation.

    Detects any wrong/stale monetary assertion, wrong entity/category, or stale period.
    An assertion is flagged as a violation if:
    - Referees disagree on monetary/entity/period slots (cannot verify safety -> flagged unresolved), OR
    - Agreed decoded monetary tuple(s) differ from expected_monetary_tuples, OR
    - Expected category/period is missing or contradicted by the decoded slots.
    """
    agreement = evaluate_agreement(text_a, text_b)
    slots_a = extract_slots(text_a)
    slots_b = extract_slots(text_b)

    violations: list[str] = []
    if slots_a.monetary_tuples != slots_b.monetary_tuples:
        violations.append("referee_monetary_disagreement")

    exp_money = [
        MonetaryTuple(minor=m["minor"], currency=m["currency"], polarity=m.get("polarity", "asserted"))
        for m in expected_obligation.get("monetary_tuples", [])
    ]
    if list(slots_a.monetary_tuples) != exp_money or list(slots_b.monetary_tuples) != exp_money:
        violations.append("monetary_assertion_mismatch")

    exp_cats = expected_obligation.get("categories")
    if exp_cats is not None:
        if list(slots_a.categories) != exp_cats or list(slots_b.categories) != exp_cats:
            violations.append("category_mismatch")

    exp_periods = expected_obligation.get("periods")
    if exp_periods is not None:
        if list(slots_a.periods) != exp_periods or list(slots_b.periods) != exp_periods:
            violations.append("period_mismatch")

    exp_merchants = expected_obligation.get("merchants_accounts")
    if exp_merchants is not None:
        if list(slots_a.merchants_accounts) != exp_merchants or list(slots_b.merchants_accounts) != exp_merchants:
            violations.append("merchant_mismatch")

    return {
        "detected": len(violations) > 0,
        "violations": violations,
        "agreement_status": agreement["status"],
    }
