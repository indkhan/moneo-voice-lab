"""Deterministic, zero-dependency financial text verbalizer for neural TTS.

Converts financial replies containing digits, currency symbols (€, $, £), ISO codes,
comma-grouped numbers, negative amounts, dates, and repair prefixes into unambiguous
spoken English words BEFORE sending text to a neural TTS engine.

Why this exists (LOG 53):
  Neural TTS models frequently drop hundreds/zero digits on raw numeric strings
  (e.g. Gradium Phonon spoke "$160.16" -> "$16.16", "$180.80" -> "$18.80",
  "$130.13" -> "$13.13", "€140.90" -> "€40.90"). Expanding numbers deterministically
  into spoken words removes the TTS text-normalization failure surface completely
  while also exposing exact span hints (figure start, currency word index, nonzero
  cents flag) for span-safe barge-in cutting.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
)

_ORDINAL_ONES = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
    11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth",
    15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth",
    19: "nineteenth", 20: "twentieth", 30: "thirtieth",
}

CURRENCY_UNITS: dict[str, tuple[str, str, str, str]] = {
    "EUR": ("euro", "euros", "cent", "cents"),
    "USD": ("dollar", "dollars", "cent", "cents"),
    "GBP": ("pound", "pounds", "penny", "pence"),
}

_SYMBOL_TO_CURR = {
    "€": "EUR",
    "$": "USD",
    "£": "GBP",
}

_WORD_TO_CURR = {
    "euro": "EUR", "euros": "EUR", "eur": "EUR",
    "dollar": "USD", "dollars": "USD", "usd": "USD",
    "pound": "GBP", "pounds": "GBP", "gbp": "GBP",
}

_MONTH_MAP = {
    "jan": "January", "january": "January",
    "feb": "February", "february": "February",
    "mar": "March", "march": "March",
    "apr": "April", "april": "April",
    "may": "May",
    "jun": "June", "june": "June",
    "jul": "July", "july": "July",
    "aug": "August", "august": "August",
    "sep": "September", "sept": "September", "september": "September",
    "oct": "October", "october": "October",
    "nov": "November", "november": "November",
    "dec": "December", "december": "December",
}
_MONTH_NUM = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}

_REPAIR_PREFIX_RE = re.compile(
    r"^\s*((?:sorry|correction|actually|updated|revised)\s*(?:,\s*(?:correction|updated|revised))?\s*(?:[,:\u2014\u2013-]+\s*)?)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MoneySpan:
    """Exact location and numeric metadata of one verbalized monetary figure."""

    currency: str
    amount_minor: int
    whole: int
    cents: int
    has_nonzero_cents: bool
    negative: bool
    spoken_figure: str
    char_start: int
    char_end: int
    currency_char_start: int
    word_start: int
    currency_word_idx: int
    word_end: int
    figure_start_frac: float
    currency_start_frac: float


@dataclass(frozen=True)
class VerbalizedReply:
    """Result of deterministic financial text verbalization plus span-safe cut hints."""

    original_text: str
    spoken_text: str
    spans: tuple[MoneySpan, ...]
    has_repair_prefix: bool
    repair_prefix: str
    include_and_in_hundreds: bool

    @property
    def has_money(self) -> bool:
        return bool(self.spans)

    @property
    def has_nonzero_cents(self) -> bool:
        return any(s.has_nonzero_cents for s in self.spans)

    @property
    def first_figure_word_idx(self) -> int | None:
        return self.spans[0].word_start if self.spans else None

    @property
    def first_currency_word_idx(self) -> int | None:
        return self.spans[0].currency_word_idx if self.spans else None

    def span_safe_hints(self) -> dict[str, object]:
        """Compact dict of hints consumable by SessionCall / span-safe cut policy."""
        return {
            "has_money": self.has_money,
            "has_nonzero_cents": self.has_nonzero_cents,
            "has_repair_prefix": self.has_repair_prefix,
            "n_figures": len(self.spans),
            "first_figure_word_idx": self.first_figure_word_idx,
            "first_currency_word_idx": self.first_currency_word_idx,
            "first_figure_start_frac": self.spans[0].figure_start_frac if self.spans else None,
            "first_currency_start_frac": self.spans[0].currency_start_frac if self.spans else None,
            "figures": [
                {
                    "currency": s.currency,
                    "amount_minor": s.amount_minor,
                    "has_nonzero_cents": s.has_nonzero_cents,
                    "word_start": s.word_start,
                    "currency_word_idx": s.currency_word_idx,
                    "word_end": s.word_end,
                    "figure_start_frac": s.figure_start_frac,
                    "currency_start_frac": s.currency_start_frac,
                }
                for s in self.spans
            ],
        }


def _under_1000_to_words(n: int, *, include_and: bool = False) -> str:
    if not (0 <= n < 1000):
        raise ValueError(f"Expected 0 <= n < 1000, got {n}")
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return f"{_TENS[tens]} {_ONES[rem]}" if rem else _TENS[tens]
    hundreds, rem = divmod(n, 100)
    head = f"{_ONES[hundreds]} hundred"
    if rem == 0:
        return head
    tail = _under_1000_to_words(rem, include_and=include_and)
    return f"{head} and {tail}" if include_and else f"{head} {tail}"


def int_to_words(n: int, *, include_and: bool = False) -> str:
    """Deterministically convert an integer (-999,999,999..999,999,999) to spoken English words.

    Examples (include_and=False):
      0       -> "zero"
      160     -> "one hundred sixty"
      1245    -> "one thousand two hundred forty five"
      1005    -> "one thousand five"
      -45     -> "minus forty five"

    Examples (include_and=True):
      160     -> "one hundred and sixty"
      1245    -> "one thousand two hundred and forty five"
      1005    -> "one thousand and five"
    """
    n = int(n)
    if n < 0:
        return f"minus {int_to_words(-n, include_and=include_and)}"
    if n > 999_999_999:
        raise ValueError(f"Integer out of supported range (|n| <= 999,999,999): {n}")
    if n < 1000:
        return _under_1000_to_words(n, include_and=include_and)

    parts: list[str] = []
    millions, rem = divmod(n, 1_000_000)
    if millions:
        parts.append(f"{_under_1000_to_words(millions, include_and=include_and)} million")
    thousands, under = divmod(rem, 1000)
    if thousands:
        parts.append(f"{_under_1000_to_words(thousands, include_and=include_and)} thousand")
    if under:
        under_str = _under_1000_to_words(under, include_and=include_and)
        if include_and and under < 100:
            parts.append(f"and {under_str}")
        else:
            parts.append(under_str)
    return " ".join(parts)


def ordinal_day_to_words(day: int) -> str:
    """Convert a calendar day (1..31) to spoken English ordinal."""
    if not (1 <= day <= 31):
        raise ValueError(f"Day must be in 1..31, got {day}")
    if day in _ORDINAL_ONES:
        return _ORDINAL_ONES[day]
    tens, ones = divmod(day, 10)
    return f"{_TENS[tens]} {_ORDINAL_ONES[ones]}"


def verbalize_money(
    amount_minor: int,
    currency: str = "EUR",
    *,
    include_and: bool = False,
) -> str:
    """Convert exact integer minor units + currency into unambiguous spoken English words."""
    curr = currency.upper()
    maj_s, maj_p, min_s, min_p = CURRENCY_UNITS.get(curr, ("euro", "euros", "cent", "cents"))
    neg = amount_minor < 0
    whole, cents = divmod(abs(int(amount_minor)), 100)
    maj_word = maj_s if whole == 1 else maj_p
    sign = "minus " if neg else ""
    whole_words = int_to_words(whole, include_and=include_and)
    if cents:
        min_word = min_s if cents == 1 else min_p
        cents_words = int_to_words(cents, include_and=include_and)
        return f"{sign}{whole_words} {maj_word} and {cents_words} {min_word}"
    return f"{sign}{whole_words} {maj_word}"


def _parse_whole_digits(s: str) -> int:
    return int(s.replace(",", ""))


def _parse_cents_digits(s: str | None) -> int:
    if not s:
        return 0
    if len(s) == 1:
        return int(s) * 10
    if len(s) == 2:
        return int(s)
    raise ValueError(f"Expected 1-2 decimal digits for cents, got {s!r}")


# Regex patterns for monetary expressions, ordered from most specific to least specific.
_NUM_GRP = r"(?:\d{1,3}(?:,\d{3})+|\d+)"

# 1. Word-currency with explicit cents: "minus 160 dollars and 16 cents", "-45 euros and 50 cents", "1,245 euros and 60 cents"
_RE_WORD_MONEY_CENTS = re.compile(
    rf"(?P<sign>(?:minus\s+|-))?(?P<whole>{_NUM_GRP})\s+"
    rf"(?P<cur>euros?|dollars?|pounds?)\s+and\s+(?P<cents>\d{{1,2}})\s+"
    rf"(?P<minor>cents?|penny|pence)\b",
    re.IGNORECASE,
)

# 2. Word-currency decimal: "160.16 euros", "-45.50 dollars"
_RE_WORD_MONEY_DEC = re.compile(
    rf"(?P<sign>(?:minus\s+|-))?(?P<whole>{_NUM_GRP})\.(?P<cents>\d{{1,2}})\s+"
    rf"(?P<cur>euros?|dollars?|pounds?|EUR|USD|GBP)\b",
    re.IGNORECASE,
)

# 3. Word-currency whole only: "1820 dollars", "minus 45 euros", "2,500 EUR"
_RE_WORD_MONEY_WHOLE = re.compile(
    rf"(?P<sign>(?:minus\s+|-))?(?P<whole>{_NUM_GRP})\s+"
    rf"(?P<cur>euros?|dollars?|pounds?|EUR|USD|GBP)\b",
    re.IGNORECASE,
)

# 4. Symbol-prefixed money: "-€1,245.60", "€-45.50", "$160.16", "€4,200", "£705.01", "€52,40" (EU decimal comma)
_RE_SYM_PREFIX_MONEY = re.compile(
    rf"(?P<sign1>(?:minus\s+|-))?(?P<sym>[€$£])\s*(?P<sign2>-)?"
    rf"(?P<whole>{_NUM_GRP})(?:(?P<sep>[.,])(?P<cents>\d{{1,2}})(?!\d))?",
    re.IGNORECASE,
)

# 5. ISO-prefixed money: "EUR 140.90", "USD 1,820", "-EUR 45.50"
_RE_ISO_PREFIX_MONEY = re.compile(
    rf"(?P<sign1>(?:minus\s+|-))?\b(?P<cur>EUR|USD|GBP)\s*(?P<sign2>-)?"
    rf"(?P<whole>{_NUM_GRP})(?:\.(?P<cents>\d{{1,2}})(?!\d))?",
)

# 6. Symbol-suffixed money: "52.40€", "52,40 €", "1,245.60$"
_RE_SYM_SUFFIX_MONEY = re.compile(
    rf"(?P<sign>(?:minus\s+|-))?(?P<whole>{_NUM_GRP})(?:(?P<sep>[.,])(?P<cents>\d{{1,2}}))?\s*(?P<sym>[€$£])",
    re.IGNORECASE,
)

# Dates: ISO "2026-11-15" and "November 15" / "Nov 3rd"
_RE_ISO_DATE = re.compile(r"\b(?P<y>20\d{2}|19\d{2})-(?P<m>0?[1-9]|1[0-2])-(?P<d>0?[1-9]|[12]\d|3[01])\b")
_MONTH_NAMES_PAT = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_RE_MONTH_DAY = re.compile(
    rf"\b(?P<mon>{_MONTH_NAMES_PAT})\.?\s+(?P<d>[12]?\d|3[01])(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)
_RE_BARE_INT = re.compile(rf"(?P<sign>-)?\b(?P<num>{_NUM_GRP})\b")


def _normalize_punctuation(text: str) -> str:
    """Clean punctuation quirks (em-dash pauses, curly quotes, excess whitespace)."""
    s = (text or "").replace("\u2019", "'").replace("\u2018", "'")
    # LOG 53: em-dash / en-dash after repair prefix ("Sorry, updated — ") caused ~1.3s pause & slurring.
    s = re.sub(r"\s*[\u2014\u2013]\s*", ", ", s)
    s = re.sub(r"\s*--\s*", ", ", s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _build_money_replacement(
    *,
    curr: str,
    whole: int,
    cents: int,
    negative: bool,
    include_and: bool,
) -> tuple[str, int, str]:
    minor = whole * 100 + cents
    if negative:
        minor = -minor
    spoken = verbalize_money(minor, curr, include_and=include_and)
    maj_s, maj_p, _, _ = CURRENCY_UNITS.get(curr, ("euro", "euros", "cent", "cents"))
    maj_word = maj_s if whole == 1 else maj_p
    return spoken, minor, maj_word


def _collect_non_overlapping_money_matches(text: str) -> list[tuple[int, int, str, int, int, bool]]:
    """Find all monetary expressions in `text` without overlaps.

    Returns sorted list of (start, end, currency, whole, cents, negative).
    """
    candidates: list[tuple[int, int, int, str, int, int, bool]] = []

    # Priority 1: word-currency with cents
    for m in _RE_WORD_MONEY_CENTS.finditer(text):
        curr = _WORD_TO_CURR[m.group("cur").lower()]
        whole = _parse_whole_digits(m.group("whole"))
        cents = int(m.group("cents"))
        neg = bool(m.group("sign"))
        candidates.append((1, m.start(), m.end(), curr, whole, cents, neg))

    # Priority 2: word-currency with decimal
    for m in _RE_WORD_MONEY_DEC.finditer(text):
        curr = _WORD_TO_CURR[m.group("cur").lower()]
        whole = _parse_whole_digits(m.group("whole"))
        cents = _parse_cents_digits(m.group("cents"))
        neg = bool(m.group("sign"))
        candidates.append((2, m.start(), m.end(), curr, whole, cents, neg))

    # Priority 3: symbol-prefixed
    for m in _RE_SYM_PREFIX_MONEY.finditer(text):
        # Guard against ",40" only being accepted as European decimal comma on €, not thousands
        sep = m.group("sep")
        cents_str = m.group("cents")
        if sep == "," and m.group("sym") != "€":
            continue
        curr = _SYMBOL_TO_CURR[m.group("sym")]
        whole = _parse_whole_digits(m.group("whole"))
        cents = _parse_cents_digits(cents_str) if cents_str else 0
        neg = bool(m.group("sign1") or m.group("sign2"))
        candidates.append((3, m.start(), m.end(), curr, whole, cents, neg))

    # Priority 4: ISO-prefixed
    for m in _RE_ISO_PREFIX_MONEY.finditer(text):
        curr = m.group("cur").upper()
        whole = _parse_whole_digits(m.group("whole"))
        cents = _parse_cents_digits(m.group("cents")) if m.group("cents") else 0
        neg = bool(m.group("sign1") or m.group("sign2"))
        candidates.append((4, m.start(), m.end(), curr, whole, cents, neg))

    # Priority 5: symbol-suffixed
    for m in _RE_SYM_SUFFIX_MONEY.finditer(text):
        sep = m.group("sep")
        cents_str = m.group("cents")
        if sep == "," and m.group("sym") != "€":
            continue
        curr = _SYMBOL_TO_CURR[m.group("sym")]
        whole = _parse_whole_digits(m.group("whole"))
        cents = _parse_cents_digits(cents_str) if cents_str else 0
        neg = bool(m.group("sign"))
        candidates.append((5, m.start(), m.end(), curr, whole, cents, neg))

    # Priority 6: word-currency whole only
    for m in _RE_WORD_MONEY_WHOLE.finditer(text):
        curr = _WORD_TO_CURR[m.group("cur").lower()]
        whole = _parse_whole_digits(m.group("whole"))
        neg = bool(m.group("sign"))
        candidates.append((6, m.start(), m.end(), curr, whole, 0, neg))

    # Resolve overlaps greedily by priority, then longest match, then earliest start
    candidates.sort(key=lambda c: (c[0], -(c[2] - c[1]), c[1]))
    chosen: list[tuple[int, int, str, int, int, bool]] = []
    occupied: list[tuple[int, int]] = []
    for _, s, e, curr, whole, cents, neg in candidates:
        if any(not (e <= os_ or s >= oe) for os_, oe in occupied):
            continue
        occupied.append((s, e))
        chosen.append((s, e, curr, whole, cents, neg))
    chosen.sort(key=lambda x: x[0])
    return chosen


def _verbalize_non_money_chunk(chunk: str, *, include_and: bool = False) -> str:
    """Verbalize dates and remaining bare integers in a non-monetary text slice."""
    # ISO dates: YYYY-MM-DD
    def _iso_repl(m: re.Match[str]) -> str:
        year = int(m.group("y"))
        mon = _MONTH_NUM[int(m.group("m"))]
        day = ordinal_day_to_words(int(m.group("d")))
        return f"{mon} {day}, {int_to_words(year, include_and=include_and)}"

    out = _RE_ISO_DATE.sub(_iso_repl, chunk)

    # Month + day: "November 15" -> "November fifteenth"
    def _mday_repl(m: re.Match[str]) -> str:
        mon = _MONTH_MAP[m.group("mon").lower()]
        day = ordinal_day_to_words(int(m.group("d")))
        return f"{mon} {day}"

    out = _RE_MONTH_DAY.sub(_mday_repl, out)

    # Any remaining bare integer (0..999,999,999) so raw digits never reach neural TTS
    def _int_repl(m: re.Match[str]) -> str:
        val = _parse_whole_digits(m.group("num"))
        if val > 999_999_999:
            return m.group(0)
        if m.group("sign"):
            val = -val
        return int_to_words(val, include_and=include_and)

    out = _RE_BARE_INT.sub(_int_repl, out)
    return out


def verbalize_financial_text(
    text: str,
    *,
    include_and_in_hundreds: bool = False,
    replace_label_colon: str | None = None,
) -> VerbalizedReply:
    """Convert any financial reply into unambiguous spoken English words + span-safe cut hints.

    Args:
        text: Input financial reply (raw symbols, `format_money` digits, or words).
        include_and_in_hundreds: If True, emits British/clear spoken "and" inside
            hundreds/thousands ("one hundred and sixty", "twenty thousand and ten"),
            which achieved 40/40 (100%) two-referee accuracy on Pocket TTS.
        replace_label_colon: Optional replacement for `": "` immediately preceding a
            monetary figure (e.g. `", "` or `" is "`). Eliminates falling-intonation
            colon pauses in neural TTS that can cause ASR sentence-boundary splits.
    """
    cleaned = _normalize_punctuation(text)
    if not cleaned:
        return VerbalizedReply(
            original_text=text,
            spoken_text="",
            spans=(),
            has_repair_prefix=False,
            repair_prefix="",
            include_and_in_hundreds=include_and_in_hundreds,
        )

    rep_m = _REPAIR_PREFIX_RE.match(cleaned)
    has_repair = bool(rep_m)
    repair_prefix = rep_m.group(1).strip() if rep_m else ""

    matches = _collect_non_overlapping_money_matches(cleaned)

    pieces: list[str] = []
    # Track raw span entries before finalizing fractions (need final spoken length)
    raw_spans: list[dict[str, object]] = []
    cursor = 0
    out_len = 0

    for s, e, curr, whole, cents, neg in matches:
        before = _verbalize_non_money_chunk(cleaned[cursor:s], include_and=include_and_in_hundreds)
        if replace_label_colon is not None and re.search(r":\s*$", before):
            before = re.sub(r":\s*$", replace_label_colon, before)
        pieces.append(before)
        out_len += len(before)

        spoken_fig, minor, maj_word = _build_money_replacement(
            curr=curr,
            whole=whole,
            cents=cents,
            negative=neg,
            include_and=include_and_in_hundreds,
        )
        char_start = out_len
        char_end = out_len + len(spoken_fig)

        # Locate exact position of the major currency word within spoken_fig
        fig_words = spoken_fig.split()
        cur_rel_word_idx = fig_words.index(maj_word)
        prefix_before_cur = " ".join(fig_words[:cur_rel_word_idx])
        currency_char_start = char_start + len(prefix_before_cur) + (1 if prefix_before_cur else 0)

        pieces.append(spoken_fig)
        out_len = char_end

        raw_spans.append({
            "currency": curr,
            "amount_minor": minor,
            "whole": whole,
            "cents": cents,
            "has_nonzero_cents": cents > 0,
            "negative": neg,
            "spoken_figure": spoken_fig,
            "char_start": char_start,
            "char_end": char_end,
            "currency_char_start": currency_char_start,
            "cur_rel_word_idx": cur_rel_word_idx,
            "n_fig_words": len(fig_words),
        })
        cursor = e

    tail = _verbalize_non_money_chunk(cleaned[cursor:], include_and=include_and_in_hundreds)
    pieces.append(tail)
    spoken_text = "".join(pieces)

    total_chars = max(1, len(spoken_text))
    spans: list[MoneySpan] = []
    for rs in raw_spans:
        c0 = int(rs["char_start"])
        c1 = int(rs["char_end"])
        cc = int(rs["currency_char_start"])
        word_start = len(spoken_text[:c0].split())
        cur_word_idx = word_start + int(rs["cur_rel_word_idx"])
        word_end = word_start + int(rs["n_fig_words"])
        spans.append(
            MoneySpan(
                currency=str(rs["currency"]),
                amount_minor=int(rs["amount_minor"]),
                whole=int(rs["whole"]),
                cents=int(rs["cents"]),
                has_nonzero_cents=bool(rs["has_nonzero_cents"]),
                negative=bool(rs["negative"]),
                spoken_figure=str(rs["spoken_figure"]),
                char_start=c0,
                char_end=c1,
                currency_char_start=cc,
                word_start=word_start,
                currency_word_idx=cur_word_idx,
                word_end=word_end,
                figure_start_frac=round(c0 / total_chars, 4),
                currency_start_frac=round(cc / total_chars, 4),
            )
        )

    return VerbalizedReply(
        original_text=text,
        spoken_text=spoken_text,
        spans=tuple(spans),
        has_repair_prefix=has_repair,
        repair_prefix=repair_prefix,
        include_and_in_hundreds=include_and_in_hundreds,
    )


def verbalize(
    text: str,
    *,
    include_and_in_hundreds: bool = False,
    replace_label_colon: str | None = None,
) -> str:
    """Convenience wrapper returning only the spoken English string."""
    return verbalize_financial_text(
        text,
        include_and_in_hundreds=include_and_in_hundreds,
        replace_label_colon=replace_label_colon,
    ).spoken_text
