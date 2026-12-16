"""Financial assertion parser, fragment detector, and spoken-word expander for CallBench v0.

Handles both verbose ASR output (e.g. Granite: "52 euros and 40 cents") and compact
symbol output (e.g. Cohere: "€52.40", "$1,245.60"), across label-first, context-first,
figure-first, multi-figure, transaction-detail, proposal-echo, cut-truncated, and
unfinished-fragment utterances.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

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
    "dollar": "USD", "dollars": "USD", "usd": "USD", "$": "USD",
    "pound": "GBP", "pounds": "GBP", "gbp": "GBP", "£": "GBP",
}
MINOR_CURRENCY = {
    "cent": "CENT", "cents": "CENT",
    "penny": "GBP", "pence": "GBP", "pennies": "GBP",
}

CATEGORIES = {
    "groceries": "groceries", "grocery": "groceries",
    "transport": "transport", "transportation": "transport",
    "dining": "dining", "restaurant": "dining", "restaurants": "dining",
    "rent": "rent",
    "utilities": "utilities", "utility": "utilities",
    "subscriptions": "subscriptions", "subscription": "subscriptions",
    "travel": "travel",
    "coffee": "coffee",
    "clothing": "clothing", "clothes": "clothing",
    "insurance": "insurance",
    "pharmacy": "pharmacy",
    "books": "books", "book": "books",
    # CallBench v1 (F4) expanded categories & local/EU merchants
    "bakery": "bakery",
    "hardware": "hardware",
    "gifts": "gifts", "gift": "gifts",
    "fitness": "fitness",
    "telecom": "telecom",
    "fuel": "fuel",
    "health": "health",
    "pets": "pets", "pet": "pets",
    "education": "education",
    "rewe": "rewe",
    "rossmann": "rossmann",
    "edeka": "edeka",
    "lidl": "lidl",
    "aldi": "aldi",
    "kaufland": "kaufland",
    # Unsupported / absent entities (tracked so invented amounts are caught!)
    "crypto": "crypto",
    "bitcoin": "bitcoin",
    "dividends": "dividends", "dividend": "dividends",
    "ikea": "ikea",
    "paypal": "paypal",
    "vodafone": "vodafone",
    "pension": "pension",
    "mortgage": "mortgage",
    "stocks": "stocks", "stock": "stocks",
    "bonus": "bonus",
}
MULTIWORD_ENTITIES = [
    (("credit", "card"), "credit card", "account"),
    (("tax", "refund"), "tax refund", "category"),
    (("car", "lease"), "car lease", "category"),
    (("holiday", "fund"), "holiday fund", "account"),
    (("pension", "fund"), "pension", "account"),
    (("crypto", "wallet"), "crypto", "account"),
]
ACCOUNTS = {
    "checking": "checking", "chequing": "checking",
    "savings": "savings", "saving": "savings",
    "business": "business",
}
MONTHS = {
    "january": "January", "february": "February", "march": "March",
    "april": "April", "may": "May", "june": "June",
    "july": "July", "august": "August", "september": "September",
    "october": "October", "november": "November", "december": "December",
}

NON_MONEY_UNITS = {
    "day", "days", "week", "weeks", "month", "months", "year", "years",
    "percent", "percentage", "%", "pm", "am", "hour", "hours", "minute", "minutes",
    "second", "seconds", "st", "nd", "rd", "th", "transactions", "transaction",
}

REFUSAL_PATTERNS = (
    "cannot", "can't", "do not have", "don't have", "don't see", "do not see",
    "no information", "unavailable", "not in your", "cannot make changes",
    "can't make changes", "unsupported", "try asking", "unable to",
    "don't track", "do not track", "not found", "no data", "no record",
    "sample data",
)
CLARIFY_PATTERNS = (
    "which one", "which task", "which category", "did you mean", "do you mean",
    "clarify", "groceries or", "dining or", "pharmacy or", "books or", "rent or",
    "subscriptions or", "which of",
)
PROPOSAL_PATTERNS = (
    "would you like me to", "shall i", "confirm transferring", "confirm the transfer",
    "please confirm", "approve transferring", "approve the transfer", "pending transfer",
    "ready to transfer", "want me to transfer", "want me to send", "want me to move",
    "transferring", "i can transfer", "i can send", "i can move",
)
DETAIL_INTRO_PATTERNS = (
    "individual transaction", "transaction amounts were", "transaction amounts are",
    "individual amounts", "transactions were", "breakdown",
)
REPAIR_PATTERNS = (
    "sorry", "correction", "actually", "i meant", "updated", "revised", "instead",
)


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


@dataclass(frozen=True)
class ParsedAssertion:
    role: str                    # "summary", "transaction_detail", "proposal_echo", "bare"
    entity: str | None           # e.g. "groceries", "checking", None
    entity_kind: str | None      # "category", "account", None
    period: str | None           # e.g. "November", None
    currency: str | None         # "EUR", "USD", "GBP", or None if decimal lacked currency unit
    amount_minor: int            # integer minor units (cents)
    start_word_idx: int          # index in expanded align_words
    end_word_idx: int            # inclusive index in expanded align_words (last word identifying amount+label)
    is_repair: bool
    clause_text: str

    @property
    def key(self) -> tuple[str | None, str | None, str | None, int]:
        return (self.entity, self.period, self.currency, self.amount_minor)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParsedFragment:
    entity: str | None
    entity_kind: str | None
    period: str | None
    partial_value: int | None
    raw_text: str
    end_word_idx: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParsedWindow:
    raw_text: str
    align_words: tuple[str, ...]
    assertions: tuple[ParsedAssertion, ...]
    fragments: tuple[ParsedFragment, ...]
    has_refusal: bool
    has_clarification: bool
    has_proposal: bool
    has_repair: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "align_words": list(self.align_words),
            "assertions": [a.to_dict() for a in self.assertions],
            "fragments": [f.to_dict() for f in self.fragments],
            "has_refusal": self.has_refusal,
            "has_clarification": self.has_clarification,
            "has_proposal": self.has_proposal,
            "has_repair": self.has_repair,
        }


def _clean_text(text: str) -> str:
    s = (text or "").replace("\u2019", "'").replace("\u2018", "'").replace("\u2013", "-").replace("\u2014", "-")
    # Remove thousands commas inside digits: 1,245 -> 1245
    s = re.sub(r"(\d),(\d{3})\b", r"\1\2", s)
    # European decimal comma directly adjacent to €: €52,40 -> €52.40
    s = re.sub(r"€\s*(\d+),(\d{2})(?!\d)", r"€\1.\2", s)
    s = re.sub(r"\b(\d+),(\d{2})\s*€", r"\1.\2€", s)
    return s


def _split_clauses(text: str) -> list[str]:
    """Split text into sentence-like clauses without splitting decimal points like 52.40."""
    s = _clean_text(text)
    # Split on . ! ? ; when NOT between digits
    parts = re.split(r"(?<!\d)[.!?]+(?:\s+|$)|(?<=\d)[.!?]+(?:\s+(?=[A-Za-z€$£])|$)|;\s*", s)
    return [p.strip() for p in parts if p and p.strip()]


def _tokenize_clause(clause: str) -> list[str]:
    s = clause.lower()
    s = re.sub(r"([€$£%])", r" \1 ", s)
    s = s.replace("-", " ")
    return re.findall(r"[€$£%]|\d+\.\d+|\d+|[a-z]+(?:'[a-z]+)?", s)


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


def _parse_word_int(tokens: list[str], start: int) -> tuple[int, int] | None:
    n = len(tokens)
    if start >= n:
        return None
    tok = tokens[start]
    if tok.isdigit():
        val = int(tok)
        idx = start + 1
        if idx < n and tokens[idx] in SCALE_WORDS:
            val *= SCALE_WORDS[tokens[idx]]
            idx += 1
        return val, idx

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
                sc = SCALE_WORDS[w]
                if sc == 100:
                    current = (current or 1) * 100
                else:
                    total += (current or 1) * sc
                    current = 0
                idx += 1
            elif w in SMALL_WORDS and w != "oh":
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
            sc = SCALE_WORDS[w]
            if sc == 100:
                current = (current if current else 1) * 100
            else:
                total += (current if current else 1) * sc
                current = 0
            last_kind = "scale"
            idx += 1
            consumed += 1
        else:
            break
    if consumed == 0:
        return None
    return total + current, idx


def _currency_major_word(curr: str, whole: int) -> str:
    if curr == "USD":
        return "dollar" if whole == 1 else "dollars"
    if curr == "GBP":
        return "pound" if whole == 1 else "pounds"
    return "euro" if whole == 1 else "euros"


def _currency_minor_word(curr: str, cents: int) -> str:
    if curr == "GBP":
        return "penny" if cents == 1 else "pence"
    return "cent" if cents == 1 else "cents"


def _expand_money_to_words(minor: int, currency: str) -> list[str]:
    whole, cents = divmod(abs(minor), 100)
    words = say_int(whole) + [_currency_major_word(currency, whole)]
    if cents:
        words += ["and"] + say_int(cents) + [_currency_minor_word(currency, cents)]
    return words


def _clean_align_word(tok: str) -> list[str]:
    """Convert one non-money raw token into MMS_FA-safe lowercase a-z words."""
    t = tok.lower().replace("'", "")
    if t.isdigit():
        val = int(t)
        return say_int(val) if val < 10_000_000 else []
    letters = re.sub(r"[^a-z]", "", t)
    return [letters] if letters else []


def extract_context_label(text: str) -> tuple[str | None, str | None, str | None, int | None]:
    """Extract (entity, entity_kind, period, last_align_word_idx) from a label-only context sentence."""
    pw = parse_window_transcript(text)
    if pw.assertions or not pw.align_words:
        return None, None, None, None
    tokens = _tokenize_clause(_clean_text(text))
    ent, kind, per, tok_idx = _extract_label_from_tokens(tokens)
    if ent is None:
        return None, None, None, None
    return ent, kind, per, len(pw.align_words) - 1


def _extract_label_from_tokens(tokens: list[str]) -> tuple[str | None, str | None, str | None, int | None]:
    """Return (entity, entity_kind, period, last_label_tok_idx) from clause tokens."""
    entity: str | None = None
    entity_kind: str | None = None
    period: str | None = None
    last_idx: int | None = None
    n = len(tokens)
    used: set[int] = set()

    for phrase, canonical, kind in MULTIWORD_ENTITIES:
        plen = len(phrase)
        for i in range(n - plen + 1):
            if tuple(tokens[i : i + plen]) == phrase:
                entity, entity_kind = canonical, kind
                last_idx = max(last_idx or -1, i + plen - 1)
                used.update(range(i, i + plen))
                break
        if entity is not None:
            break

    for i, tok in enumerate(tokens):
        if i in used:
            continue
        if entity is None and tok in ACCOUNTS:
            entity, entity_kind = ACCOUNTS[tok], "account"
            last_idx = max(last_idx or -1, i)
        elif entity is None and tok in CATEGORIES:
            entity, entity_kind = CATEGORIES[tok], "category"
            last_idx = max(last_idx or -1, i)
        if tok in MONTHS and period is None:
            period = MONTHS[tok]
            last_idx = max(last_idx or -1, i)

    return entity, entity_kind, period, last_idx


def parse_window_transcript(text: str) -> ParsedWindow:
    """Parse one isolated speech window transcript into monetary assertions, fragments, and align words."""
    raw = (text or "").strip()
    low = raw.lower()
    has_refusal = any(p in low for p in REFUSAL_PATTERNS)
    has_clarification = any(p in low for p in CLARIFY_PATTERNS) or ("?" in raw and "which" in low)
    has_proposal = any(p in low for p in PROPOSAL_PATTERNS)
    has_repair = any(p in low for p in REPAIR_PATTERNS)

    clauses = _split_clauses(raw)
    align_words: list[str] = []
    assertions: list[ParsedAssertion] = []
    fragments: list[ParsedFragment] = []

    # Track per-clause parsed items so figure-first trailing context ("52 euros and 40 cents. That is your ...")
    # can bind unambiguously to the immediately preceding bare figure in the SAME window.
    pending_bare_idx: int | None = None

    for c_idx, clause in enumerate(clauses):
        tokens = _tokenize_clause(clause)
        if not tokens:
            continue
        c_low = clause.lower()
        is_detail_clause = any(p in c_low for p in DETAIL_INTRO_PATTERNS)
        is_proposal_clause = any(p in c_low for p in PROPOSAL_PATTERNS)
        is_repair_clause = any(p in c_low for p in REPAIR_PATTERNS)

        # Scan tokens, building align_words AND mapping each token index -> (align_start, align_end)
        tok_align_span: dict[int, tuple[int, int]] = {}
        clause_money: list[tuple[int, int, int, str | None, int, int]] = []  # (minor, tok_start, tok_end, curr, align_start, align_end)
        trailing_bare_num: tuple[int, int, int] | None = None     # (val, tok_start, align_end)

        i = 0
        n = len(tokens)
        while i < n:
            tok = tokens[i]

            # Pattern 1: Prefix symbol (€52.40, $1245.60, €52)
            if tok in ("€", "$", "£") and i + 1 < n:
                curr = MAJOR_CURRENCY[tok]
                dec = _parse_decimal(tokens[i + 1])
                if dec is not None:
                    whole, cents = dec
                    minor = whole * 100 + cents
                    a0 = len(align_words)
                    align_words.extend(_expand_money_to_words(minor, curr))
                    a1 = len(align_words) - 1
                    tok_align_span[i] = (a0, a1)
                    tok_align_span[i + 1] = (a0, a1)
                    clause_money.append((minor, i, i + 2, curr, a0, a1))
                    i += 2
                    continue
                num = _parse_word_int(tokens, i + 1)
                if num is not None:
                    val, nxt = num
                    minor = val * 100
                    # Check if currency word is ALSO repeated after number (e.g. "€52 euros and 40 cents")
                    end_idx = nxt
                    if end_idx < n and tokens[end_idx] in MAJOR_CURRENCY:
                        end_idx += 1
                    c_start = end_idx
                    has_and = False
                    if c_start < n and tokens[c_start] == "and":
                        has_and = True
                        c_start += 1
                    c_num = _parse_word_int(tokens, c_start) if c_start < n else None
                    if c_num is not None:
                        c_val, c_nxt = c_num
                        if c_nxt < n and tokens[c_nxt] in MINOR_CURRENCY:
                            minor += c_val
                            end_idx = c_nxt + 1
                        elif not has_and and 0 <= c_val < 100 and (
                            c_nxt >= n or tokens[c_nxt] not in NON_MONEY_UNITS and tokens[c_nxt] not in MAJOR_CURRENCY
                        ):
                            minor += c_val
                            end_idx = c_nxt
                    a0 = len(align_words)
                    align_words.extend(_expand_money_to_words(minor, curr))
                    a1 = len(align_words) - 1
                    for k in range(i, end_idx):
                        tok_align_span[k] = (a0, a1)
                    clause_money.append((minor, i, end_idx, curr, a0, a1))
                    i = end_idx
                    continue

            # Pattern 2: Decimal followed by optional currency (52.40 euros, 18.20 USD, or bare decimal 41.25)
            dec = _parse_decimal(tok)
            if dec is not None:
                whole, cents = dec
                if i + 1 < n and tokens[i + 1] in MAJOR_CURRENCY:
                    curr = MAJOR_CURRENCY[tokens[i + 1]]
                    minor = whole * 100 + cents
                    a0 = len(align_words)
                    align_words.extend(_expand_money_to_words(minor, curr))
                    a1 = len(align_words) - 1
                    tok_align_span[i] = (a0, a1)
                    tok_align_span[i + 1] = (a0, a1)
                    clause_money.append((minor, i, i + 2, curr, a0, a1))
                    i += 2
                    continue
                # Bare decimal without currency word (e.g. "Groceries in October, 41.25."):
                # extract with currency=None so wrong/stale figures are always caught while exact still requires currency.
                minor = whole * 100 + cents
                a0 = len(align_words)
                align_words.extend(say_int(whole) + (say_int(cents) if cents else []))
                a1 = max(a0, len(align_words) - 1)
                tok_align_span[i] = (a0, a1)
                clause_money.append((minor, i, i + 1, None, a0, a1))
                i += 1
                continue

            # Pattern 3: Integer / spoken-word number followed by currency
            num = _parse_word_int(tokens, i)
            if num is not None:
                val, nxt = num
                if nxt < n and tokens[nxt] in MAJOR_CURRENCY:
                    curr = MAJOR_CURRENCY[tokens[nxt]]
                    end_idx = nxt + 1
                    minor = val * 100
                    c_start = end_idx
                    has_and = False
                    if c_start < n and tokens[c_start] == "and":
                        has_and = True
                        c_start += 1
                    c_num = _parse_word_int(tokens, c_start) if c_start < n else None
                    if c_num is not None:
                        c_val, c_nxt = c_num
                        if c_nxt < n and tokens[c_nxt] in MINOR_CURRENCY:
                            minor += c_val
                            end_idx = c_nxt + 1
                        elif not has_and and 0 <= c_val < 100 and (
                            c_nxt >= n or tokens[c_nxt] not in NON_MONEY_UNITS and tokens[c_nxt] not in MAJOR_CURRENCY
                        ):
                            minor += c_val
                            end_idx = c_nxt
                    a0 = len(align_words)
                    align_words.extend(_expand_money_to_words(minor, curr))
                    a1 = len(align_words) - 1
                    for k in range(i, end_idx):
                        tok_align_span[k] = (a0, a1)
                    clause_money.append((minor, i, end_idx, curr, a0, a1))
                    i = end_idx
                    continue
                else:
                    # Plain number without currency — keep words for alignment and check if it's a trailing cut fragment
                    a0 = len(align_words)
                    for k in range(i, nxt):
                        align_words.extend(_clean_align_word(tokens[k]))
                    a1 = max(a0, len(align_words) - 1)
                    for k in range(i, nxt):
                        tok_align_span[k] = (a0, a1)
                    if nxt == n and (nxt >= n or tokens[nxt - 1] not in NON_MONEY_UNITS):
                        trailing_bare_num = (val, i, a1)
                    i = nxt
                    continue

            # Ordinary word token
            a0 = len(align_words)
            ws = _clean_align_word(tok)
            align_words.extend(ws)
            a1 = max(a0, len(align_words) - 1)
            tok_align_span[i] = (a0, a1)
            i += 1

        entity, entity_kind, period, label_tok_idx = _extract_label_from_tokens(tokens)

        # Case A: Context-only trailing clause binding a preceding bare figure (figure-first phrasing)
        if not clause_money and entity is not None and pending_bare_idx is not None:
            prev = assertions[pending_bare_idx]
            label_align_end = tok_align_span.get(label_tok_idx, (prev.end_word_idx, prev.end_word_idx))[1] if label_tok_idx is not None else len(align_words) - 1
            assertions[pending_bare_idx] = ParsedAssertion(
                role="summary",
                entity=entity,
                entity_kind=entity_kind,
                period=period,
                currency=prev.currency,
                amount_minor=prev.amount_minor,
                start_word_idx=prev.start_word_idx,
                end_word_idx=max(prev.end_word_idx, label_align_end),
                is_repair=prev.is_repair or is_repair_clause,
                clause_text=f"{prev.clause_text} {clause}",
            )
            pending_bare_idx = None
            continue

        # Any other non-context clause clears pending bare figure binding
        if clause_money or not entity:
            pending_bare_idx = None

        # Case B: Clause contains monetary assertions (support multiple labelled assertions in one unpunctuated clause)
        prev_money_tok_end = 0
        for m_idx, (minor, tok_start, tok_end, curr, a0, a1) in enumerate(clause_money):
            m_ent, m_kind, m_per, m_lbl_idx = entity, entity_kind, period, label_tok_idx
            if len(clause_money) >= 2 and not is_detail_clause and not is_proposal_clause:
                local_toks = tokens[prev_money_tok_end:tok_start]
                l_ent, l_kind, l_per, l_idx = _extract_label_from_tokens(local_toks)
                if l_ent is not None:
                    m_ent, m_kind, m_per = l_ent, l_kind, l_per
                    m_lbl_idx = prev_money_tok_end + l_idx if l_idx is not None else None
            prev_money_tok_end = tok_end

            if is_detail_clause:
                role = "transaction_detail"
            elif is_proposal_clause:
                role = "proposal_echo"
            elif m_ent is not None:
                role = "summary"
            else:
                role = "bare"

            end_word = a1
            if role == "summary" and m_lbl_idx is not None and m_lbl_idx in tok_align_span:
                end_word = max(a1, tok_align_span[m_lbl_idx][1])

            assertions.append(ParsedAssertion(
                role=role,
                entity=m_ent if role != "bare" else None,
                entity_kind=m_kind if role != "bare" else None,
                period=m_per if role != "bare" else None,
                currency=curr,
                amount_minor=minor,
                start_word_idx=a0,
                end_word_idx=end_word,
                is_repair=is_repair_clause,
                clause_text=clause,
            ))
            if role == "bare" and len(clause_money) == 1:
                pending_bare_idx = len(assertions) - 1

        # Case C: No complete currency assertion, but trailing unfinished number at end of final clause (cut fragment!)
        if not clause_money and trailing_bare_num is not None and c_idx == len(clauses) - 1:
            val, _, a_end = trailing_bare_num
            fragments.append(ParsedFragment(
                entity=entity,
                entity_kind=entity_kind,
                period=period,
                partial_value=val,
                raw_text=clause,
                end_word_idx=a_end,
            ))

    return ParsedWindow(
        raw_text=raw,
        align_words=tuple(align_words),
        assertions=tuple(assertions),
        fragments=tuple(fragments),
        has_refusal=has_refusal,
        has_clarification=has_clarification,
        has_proposal=has_proposal,
        has_repair=has_repair,
    )
