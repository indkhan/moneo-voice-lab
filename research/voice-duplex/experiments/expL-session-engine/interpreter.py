"""Turn a final caller transcript into one deterministically verified LiveSession action.

Three arms share one interface, `interpret(text, context) -> action`:

- `RulesInterpreter` (control): a CPU lexicon/span tagger over the ledger ontology plus
  deterministic rules with mandatory abstention. Never guesses an amount or ambiguous referent.
- `LMInterpreter` (challenger): a <=1.7B local LM (Ollama, default `qwen3:1.7b`) proposes a
  structured JSON action behind `verify_proposal()`, which deterministically verifies every
  slot, self-correction, referent, ledger revision, and write approval. Ambiguous referents
  route to clarification; ungrounded or invalid proposals are rejected to abstention (never
  hidden behind a silent fallback to the rules arm).
- `LegacyRegexInterpreter` (historical reference only): wraps expJ's original two-regex router.
"""

from __future__ import annotations

import json
import re
from time import perf_counter
from typing import Callable
from urllib.request import ProxyHandler, Request, build_opener


NUMBER_WORDS = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
SCALES = {"hundred": 100, "thousand": 1000}
CURRENCY_WORDS = {
    "euro": "EUR", "euros": "EUR", "eur": "EUR",
    "dollar": "USD", "dollars": "USD", "usd": "USD", "buck": "USD", "bucks": "USD",
    "pound": "GBP", "pounds": "GBP", "gbp": "GBP",
}
CURRENCY_SYMBOLS = {"€": "EUR", "$": "USD", "£": "GBP"}
MINOR_WORDS = {"cent", "cents", "penny", "pence"}
MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)
CATEGORY_SYNONYMS = {
    "grocery": "groceries", "food shopping": "groceries", "supermarket": "groceries",
    "travel": "transport", "transit": "transport", "transportation": "transport",
    "commute": "transport", "commuting": "transport",
    "restaurant": "dining", "restaurants": "dining", "eating out": "dining",
    "utility": "utilities", "bills": "utilities",
    "subscription": "subscriptions",
}
ACCOUNT_SYNONYMS = {
    "chequing": "checking", "current": "checking", "saving": "savings",
}
# Common financial / non-financial entities that must trigger explicit abstention when absent from ontology.
KNOWN_UNSUPPORTED_TERMS = (
    "crypto", "bitcoin", "ethereum", "brokerage", "stocks", "stock", "shares", "share",
    "portfolio", "dividend", "dividends", "petcare", "pet care", "pension", "mortgage",
    "tax escrow", "holiday fund", "credit card", "loan", "rent", "car lease", "lease",
    "weather", "forecast", "news", "flight",
)

CORRECTION_RE = re.compile(
    r"\b(actually|sorry|i meant|i mean|make (?:that|it|the)|change (?:it|that|the)|"
    r"switch (?:it|that|the|to|\w+ to)|update (?:it|that|the)|shift (?:it|that|the|\w+ (?:over )?to)|"
    r"move (?:it|that|that one|the \w+) (?:back )?to|instead|rather|no wait|wait no|not \w+ but)\b"
    r"|^no\s*,?\s+(?:make|i meant|change)\b"
)
SELF_REPAIR_SPLIT = re.compile(
    r"\b(?:actually|sorry|i meant|i mean|no wait|wait no|rather|instead|make that|make it)\b"
)
CANCEL_RE = re.compile(
    r"\b(never ?mind|forget (?:it|that|the|about)|cancel|drop (?:it|that|the)|abort|stop (?:that|checking))\b"
)
RESUME_RE = re.compile(r"\b(resume|bring back|reopen|put back|keep checking)\b")
BRANCH_RE = re.compile(r"\b(also check|and also|what about|how about)\b")
STATUS_RE = re.compile(r"\b(any news|still (?:working|checking)|how(?:'s| is) (?:it|that) going|status|where is)\b")
# Explicit approval ONLY: backchannels ("yeah", "okay", "sure", "right", "mm-hmm", "uh-huh", "got it") NEVER approve!
APPROVE_RE = re.compile(
    r"^(?:yes|confirm|confirmed|approve|approved|go ahead|do it|proceed|that'?s right|that is right)\b"
)
NEGATION_RE = re.compile(r"\b(no|nope|don't|do not|cancel|decline|reject|stop|never ?mind|wait|not)\b")
DECLINE_RE = re.compile(
    r"^(?:(?:actually|wait|well)\s+)?(?:no|nope|don't|do not|cancel|decline|reject|stop|never ?mind|abort)\b"
)
BACKCHANNEL_RE = re.compile(
    r"^(?:mm ?hmm|m ?hmm|mhm|uh ?huh|uhhuh|okay|ok|right|yeah|yep|sure|got it|i see|alright|cool|aha)[.!?]?$"
)
STOP_RE = re.compile(r"^(?:stop|hold on|wait|pause|quiet|be quiet|hang on)[.!?]?$")
GREETING_RE = re.compile(
    r"\b(hello|hi|hey|good (?:morning|afternoon|evening)|thanks|thank you|appreciate(?: it| the)?|"
    r"how are you|how(?:'s| is) your (?:day|morning|afternoon|evening)|no worries|"
    r"fair enough|understood|sounds good|have a (?:good|nice) day)\b"
)
SPEND_RE = re.compile(r"\b(spend|spent|spending|spen|cost|costs|paid|pay for|total|expenses?|went to|payment)\b")
BALANCE_RE = re.compile(r"\b(balance|how much (?:is|do i have) in|what(?:'s| is)(?: sitting)? in|money in|left in)\b")
TRANSFER_RE = re.compile(r"\b(transfer|move|send|wire)\b")
LOG_RE = re.compile(r"\b(?:add|log|record|put down)\b(?:\s+(?:an?\s+)?(?:expense|purchase|transaction|spending)\b)?")
WRITE_ANY_RE = re.compile(r"\b(transfer|move|send|wire|pay|add|log|record|delete|remove|edit|close|freeze)\b")
MONEY_MENTION_RE = re.compile(r"(?:[€$£]\s*\d|\b\d+(?:\.\d+)?\s*(?:euros?|dollars?|pounds?|cents?)\b|\b(?:euros?|dollars?|pounds?|cents?)\b)")
NEGATED_PREFIX_RE = re.compile(r"(?:\b(?:not|instead of|rather than|no longer|never|don't check|do not check)\s+(?:the |my |for |in |on )?)$")


def _is_period_shift_not_transfer(norm: str, hits: list[tuple[int, str, str]], money: list, tasks: list[dict]) -> bool:
    """True when 'move' is editing a period on an existing task ('move that one back to July'), not transferring money."""
    has_currency_money = any(cur is not None for _, cur in money) or bool(MONEY_MENTION_RE.search(norm))
    if has_currency_money:
        return False
    if any(slot == "account" for _, slot, _ in hits):
        return False
    has_period = any(slot == "period" for _, slot, _ in hits)
    return bool(has_period and tasks and re.search(r"\bmove\b", norm) and not re.search(r"\b(?:transfer|wire|send)\b", norm))


def _morph_variants(word: str) -> list[str]:
    """Generate simple singular/plural variants for any ontology category ('books' <-> 'book')."""
    out = []
    if word.endswith("ies") and len(word) > 4:
        out.append(word[:-3] + "y")
    elif word.endswith("es") and len(word) > 4 and not word.endswith(("ses", "xes", "zes")):
        out.append(word[:-1])
    elif word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
        out.append(word[:-1])
    else:
        out.append(word + "s")
    return out


from pathlib import Path
import sys

_EXPT_DIR = Path(__file__).resolve().parents[1] / "expT-ledger-biasing"
if _EXPT_DIR.is_dir() and str(_EXPT_DIR) not in sys.path:
    sys.path.insert(0, str(_EXPT_DIR))
try:
    from ledger_resolver import LedgerOntology, LedgerResolver  # type: ignore
except ImportError:
    LedgerOntology = None
    LedgerResolver = None

_RESOLVER_CACHE: dict[tuple, object] = {}


def _resolve_with_ledger(text: str, ontology: dict) -> str:
    """Apply algorithmic cross-lingual phonetic/morphological ledger recovery (<0.3 ms CPU)."""
    if LedgerResolver is None or not text:
        return text
    cats = tuple(ontology.get("categories", ()))
    accs = tuple(ontology.get("accounts", ()))
    pers = tuple(ontology.get("periods", ()))
    merchs = tuple(ontology.get("merchants", ()))
    key = (merchs, cats, accs, pers)
    resolver = _RESOLVER_CACHE.get(key)
    if resolver is None:
        # Include any non-generic ledger categories (e.g. merchant names like "rewe", "rossmann")
        # in merchants as well so phonetic merchant recovery covers both schemas seamlessly.
        resolver = LedgerResolver(
            LedgerOntology(merchants=merchs + cats, categories=cats, accounts=accs, periods=pers)
        )
        _RESOLVER_CACHE[key] = resolver
    return resolver.resolve(text).resolved_text


def normalize(text: str) -> str:
    """Lowercase and normalize punctuation while keeping currency symbols and decimals intact."""
    text = text.lower().replace("’", "'").replace("—", " ").replace("–", " ").replace("-", " ")
    # Keep decimal points only between digits.
    text = re.sub(r"(?<!\d)\.(?!\d)", " ", text)
    text = re.sub(r"[^a-z0-9' .,€$£]", " ", text)
    # Repair common streaming ASR boundary merge ("from check into savings" -> "from checking to savings")
    text = re.sub(r"\bfrom check into\b", "from checking to", text)
    text = re.sub(r"\bcheck into savings\b", "checking to savings", text)
    return " ".join(text.split())


def words_to_number(tokens: list[str]) -> tuple[int | None, int]:
    """Parse a run of number words or integer digits; returns (value, tokens_consumed)."""
    total, current, used = 0, 0, 0
    for tok in tokens:
        tok = tok.strip(".,")
        if tok.isdigit():
            if used:
                break
            return int(tok), 1
        if tok in NUMBER_WORDS:
            current += NUMBER_WORDS[tok]
        elif tok in SCALES and (current or used):
            current = max(current, 1) * SCALES[tok]
            if tok == "thousand":
                total, current = total + current, 0
        elif tok == "and" and used:
            # Only consume 'and' if another number word follows (not 'and forty cents').
            if used + 1 < len(tokens) and tokens[used + 1].strip(".,") in NUMBER_WORDS:
                pass
            else:
                break
        else:
            break
        used += 1
    if not used:
        return None, 0
    return total + current, used


def _parse_decimal_token(tok: str) -> tuple[int | None, str | None]:
    """Parse compact currency/decimal tokens like '€52.40', '$50', '52.40'."""
    tok = tok.strip(",")
    sym_cur = None
    if tok and tok[0] in CURRENCY_SYMBOLS:
        sym_cur = CURRENCY_SYMBOLS[tok[0]]
        tok = tok[1:]
    if not tok:
        return None, sym_cur
    m = re.fullmatch(r"(\d+)(?:\.(\d{1,2}))?", tok)
    if not m:
        return None, None
    whole = int(m.group(1))
    frac_s = m.group(2)
    if frac_s is None:
        return whole * 100, sym_cur
    frac = int(frac_s) * 10 if len(frac_s) == 1 else int(frac_s)
    return whole * 100 + frac, sym_cur


def amounts(text: str) -> list[tuple[int, str | None]]:
    """Extract every spoken or written monetary amount in order as (cents, currency_or_None)."""
    norm = normalize(text)
    # Separate currency symbol when attached to a number word ("€ fifty") but keep attached to digits ("€50").
    norm = re.sub(r"([€$£])(?=[a-z])", r"\1 ", norm)
    toks = norm.split()
    found: list[tuple[int, str | None]] = []
    i = 0
    while i < len(toks):
        tok = toks[i].strip(",")
        if tok in CURRENCY_SYMBOLS and i + 1 < len(toks):
            val, used = words_to_number(toks[i + 1 :])
            if val is not None:
                found.append((val * 100, CURRENCY_SYMBOLS[tok]))
                i += 1 + used
                continue

        dec_cents, sym_cur = _parse_decimal_token(tok)
        if dec_cents is not None and (sym_cur is not None or "." in tok):
            j = i + 1
            cur = sym_cur
            if j < len(toks) and toks[j].strip(".,") in CURRENCY_WORDS:
                cur = cur or CURRENCY_WORDS[toks[j].strip(".,")]
                j += 1
            found.append((dec_cents, cur))
            i = j
            continue

        value, used = words_to_number(toks[i:])
        if value is None:
            i += 1
            continue
        j = i + used
        currency = None
        cents = value * 100
        if j < len(toks) and toks[j].strip(".,") in CURRENCY_WORDS:
            currency = CURRENCY_WORDS[toks[j].strip(".,")]
            j += 1
            if j < len(toks) and toks[j].strip(".,") == "and":
                minor, mused = words_to_number(toks[j + 1 :])
                if minor is not None and j + 1 + mused < len(toks) and toks[j + 1 + mused].strip(".,") in MINOR_WORDS:
                    cents += minor
                    j += 1 + mused + 1
            else:
                minor, mused = words_to_number(toks[j:])
                if minor is not None and minor < 100 and j + mused < len(toks) and toks[j + mused].strip(".,") in MINOR_WORDS:
                    cents += minor
                    j += mused + 1
        elif j < len(toks) and toks[j].strip(".,") in MINOR_WORDS:
            cents = value
            j += 1
        found.append((cents, currency))
        i = j
    return found


def tag(text: str, ontology: dict) -> list[tuple[int, str, str]]:
    """Ordered slot mentions over the normalized text: list of (position, slot, value).

    Slot mentions immediately preceded by negation ('July, not October', 'instead of groceries')
    are excluded so negation polarity never overwrites the intended slot.
    """
    norm = " " + normalize(text) + " "
    hits: list[tuple[int, str, str]] = []
    known_cats = {c.lower() for c in ontology.get("categories", ())}
    known_accs = {a.lower() for a in ontology.get("accounts", ())}

    vocab: list[tuple[str, str, str]] = [("category", c, c) for c in known_cats]
    for c in known_cats:
        for var in _morph_variants(c):
            if var not in known_cats and var not in known_accs:
                vocab.append(("category", var, c))
    vocab += [("category", syn, canon) for syn, canon in CATEGORY_SYNONYMS.items() if canon in known_cats and syn not in known_cats]
    vocab += [("account", a, a) for a in known_accs]
    vocab += [("account", syn, canon) for syn, canon in ACCOUNT_SYNONYMS.items() if canon in known_accs and syn not in known_accs]
    vocab += [("period", m, m.title()) for m in MONTHS]
    for term in KNOWN_UNSUPPORTED_TERMS:
        if term not in known_cats and term not in known_accs:
            vocab.append(("unknown_entity", term, term))

    seen_spans: set[tuple[int, int, str]] = set()
    for slot, surface, value in vocab:
        for m in re.finditer(r"(?<![a-z])" + re.escape(surface) + r"(?![a-z])", norm):
            prefix = norm[: m.start()]
            if slot != "unknown_entity" and NEGATED_PREFIX_RE.search(prefix):
                continue
            key = (m.start(), m.end(), slot)
            if key in seen_spans:
                continue
            seen_spans.add(key)
            hits.append((m.start(), slot, value))
    if re.search(r"\b(?:last month|this month)\b", norm) and ontology.get("periods"):
        m = re.search(r"\b(?:last month|this month)\b", norm)
        hits.append((m.start(), "period", "__latest_period__"))
    return sorted(hits, key=lambda h: h[0])


def last_values(hits: list[tuple[int, str, str]], ontology: dict) -> dict[str, str]:
    """Self-correction inside one utterance: the last mention of each slot wins."""
    out: dict[str, str] = {}
    for _, slot, value in hits:
        if slot == "unknown_entity":
            out["unknown_entity"] = value
        else:
            out[slot] = value
    if out.get("period") == "__latest_period__":
        periods = list(ontology.get("periods", ()))
        out["period"] = periods[-1] if periods else None
    return out


def final_unknown_entity(hits: list[tuple[int, str, str]]) -> str | None:
    """Return an unknown entity if it wasn't superseded by a later known category/account."""
    last_unk = max((pos for pos, slot, _ in hits if slot == "unknown_entity"), default=-1)
    if last_unk < 0:
        return None
    last_known = max((pos for pos, slot, _ in hits if slot in ("category", "account")), default=-1)
    if last_unk > last_known:
        return next(val for pos, slot, val in reversed(hits) if pos == last_unk and slot == "unknown_entity")
    return None


def final_unknown_period(hits: list[tuple[int, str, str]], ontology: dict) -> str | None:
    known = {p.title() for p in ontology.get("periods", ())}
    period_hits = [val for _, slot, val in hits if slot == "period"]
    if not period_hits:
        return None
    final_p = period_hits[-1]
    if final_p == "__latest_period__":
        return None
    return final_p if final_p not in known else None


def _has_explicit_approval(norm: str) -> bool:
    return bool(APPROVE_RE.match(norm)) and not bool(NEGATION_RE.search(norm))


def _approval_matches_proposal(norm: str, proposal: dict, ontology: dict) -> bool:
    """If the caller echoes an amount or account while confirming, it must match the proposal."""
    money = amounts(norm)
    if money:
        if len(money) != 1 or money[0][0] != int(proposal["slots"]["amount_cents"]):
            return False
        if money[0][1] is not None and money[0][1] != proposal["slots"].get("currency"):
            return False
    hits = tag(norm, ontology)
    accs = [val for _, slot, val in hits if slot == "account"]
    if accs:
        allowed = {
            proposal["slots"].get("from_account"),
            proposal["slots"].get("to_account"),
        }
        if any(a not in allowed for a in accs):
            return False
    return True


def _resolve_correction(slots: dict, tasks: list[dict], norm: str, money: list, approval: dict | None) -> dict:
    """Deterministic referent resolution for follow-up corrections. Never guesses across >=2 tasks."""
    # 1. Pending write proposal revision ("actually make it 40 euros")
    if approval is not None and money and not slots.get("period"):
        changes = {"amount_cents": money[-1][0]}
        if money[-1][1] is not None:
            changes["currency"] = money[-1][1]
        if "account" in slots:
            changes["to_account"] = slots["account"]
        return {"kind": "correct", "task_id": approval["task_id"], "changes": changes}

    changes = {k: v for k, v in slots.items() if k in ("category", "period", "account")}
    if not changes:
        return {
            "kind": "clarify",
            "candidates": [t["id"] for t in tasks],
            "pending_intent": "correct",
            "prompt": "What should I change?",
        }

    # 2. Check if transcript explicitly names an existing task by category or account.
    if "category" in changes:
        named = [t for t in tasks if t["slots"].get("category") == changes["category"]]
        if len(named) == 1:
            target = named[0]
            edit = {k: v for k, v in changes.items() if k != "category"}
            if edit:
                return {"kind": "correct", "task_id": target["id"], "changes": edit}
            # Caller named the existing task with no changed field (e.g. "groceries")
            return {"kind": "status", "task_id": target["id"]}

    if "account" in changes:
        named = [t for t in tasks if t["slots"].get("account") == changes["account"]]
        if len(named) == 1:
            target = named[0]
            edit = {k: v for k, v in changes.items() if k != "account"}
            if edit:
                return {"kind": "correct", "task_id": target["id"], "changes": edit}
            return {"kind": "status", "task_id": target["id"]}

    # 3. Replacing category or account with a new value, or editing period across tasks.
    if "category" in changes:
        fits = [t for t in tasks if t["op"] == "sum_spending"]
        if len(fits) == 1:
            task = fits[0]
            period = changes.get("period") or task["slots"].get("period")
            return {
                "kind": "replace",
                "task_id": task["id"],
                "action": {"kind": "read_spending", "category": changes["category"], "period": period},
            }
        if len(fits) > 1:
            return {
                "kind": "clarify",
                "candidates": [t["id"] for t in fits],
                "pending_intent": "correct",
                "pending_changes": changes,
            }
        return {"kind": "abstain", "reason": "correction_without_target", "speech": "I am not sure which request to change."}

    if "account" in changes:
        fits = [t for t in tasks if t["op"] == "get_balance"]
        if len(fits) == 1:
            return {
                "kind": "replace",
                "task_id": fits[0]["id"],
                "action": {"kind": "read_balance", "account": changes["account"]},
            }
        if len(fits) > 1:
            return {
                "kind": "clarify",
                "candidates": [t["id"] for t in fits],
                "pending_intent": "correct",
                "pending_changes": changes,
            }
        return {"kind": "abstain", "reason": "correction_without_target", "speech": "I am not sure which balance to change."}

    # Period-only edit: strictly require a single eligible spending task, else clarify!
    fits = [t for t in tasks if t["op"] == "sum_spending"]
    if len(fits) == 1:
        return {"kind": "correct", "task_id": fits[0]["id"], "changes": {"period": changes["period"]}}
    if len(fits) > 1:
        return {
            "kind": "clarify",
            "candidates": [t["id"] for t in fits],
            "pending_intent": "correct",
            "pending_changes": {"period": changes["period"]},
        }
    return {"kind": "abstain", "reason": "correction_without_target", "speech": "I am not sure which request to update."}


class RulesInterpreter:
    """Control arm: CPU span tagger + deterministic rules with mandatory abstention."""

    name = "rules"

    def __init__(self):
        self.stats = {"total": 0, "abstained": 0, "clarified": 0}

    def interpret(self, text: str, context: dict) -> dict:
        self.stats["total"] += 1
        action = self._interpret(text, context)
        if action["kind"] == "abstain":
            self.stats["abstained"] += 1
        elif action["kind"] == "clarify":
            self.stats["clarified"] += 1
        return action

    def _interpret(self, text: str, context: dict) -> dict:
        ont = context["ontology"]
        text = _resolve_with_ledger(text, ont)
        norm = normalize(text)
        if not norm:
            return {"kind": "backchannel"}

        tasks = [t for t in context["active_tasks"] if t["status"] not in ("cancelled", "failed")]
        cancelled_tasks = [t for t in context["active_tasks"] if t["status"] == "cancelled"]
        approval = context.get("pending_approval")
        clar = context.get("pending_clarification")
        hits = tag(norm, ont)
        slots = last_values(hits, ont)
        money = amounts(norm)

        # 1. Pending write approval (explicit approval / decline / revision; NEVER approve on backchannel)
        if approval is not None:
            if CORRECTION_RE.search(norm) and (money or "account" in slots):
                return _resolve_correction(slots, tasks, norm, money, approval)
            if _has_explicit_approval(norm):
                if not _approval_matches_proposal(norm, approval, ont):
                    return {
                        "kind": "abstain",
                        "reason": "approval_slot_mismatch",
                        "speech": "The amount or account did not match the pending proposal. Please confirm the exact terms.",
                    }
                return {
                    "kind": "approve_write",
                    "proposal_id": approval["proposal_id"],
                    "revision": approval["revision"],
                    "amount_cents": approval["slots"]["amount_cents"],
                }
            if DECLINE_RE.match(norm):
                return {"kind": "decline_write"}

        # 2. Pure backchannels & explicit stop
        if BACKCHANNEL_RE.fullmatch(norm):
            return {"kind": "backchannel"}
        if STOP_RE.fullmatch(norm):
            return {"kind": "stop"}

        # 3. Resolve pending clarification when caller answers with a candidate or missing slot
        if clar is not None:
            if clar.get("pending_intent") == "read_spending" and "period" in slots and not final_unknown_period(hits, ont):
                return {
                    "kind": "read_spending",
                    "category": clar["pending_changes"].get("category"),
                    "period": slots["period"],
                }
            if clar.get("pending_intent") == "read_balance" and "account" in slots:
                return {"kind": "read_balance", "account": slots["account"]}
            if slots and clar.get("candidates"):
                matched = [
                    t for t in tasks
                    if t["id"] in clar["candidates"]
                    and any(t["slots"].get(k) == v for k, v in slots.items() if k in ("category", "account"))
                ]
                if len(matched) == 1:
                    chosen = matched[0]
                    if clar["pending_intent"] == "correct":
                        changes = dict(clar.get("pending_changes") or {})
                        if not changes:
                            return {
                                "kind": "clarify",
                                "candidates": [chosen["id"]],
                                "pending_intent": "correct",
                                "prompt": f"What should I change for {chosen['id']}?",
                            }
                        if "category" in changes and changes["category"] != chosen["slots"].get("category"):
                            period = changes.get("period") or chosen["slots"].get("period")
                            return {
                                "kind": "replace",
                                "task_id": chosen["id"],
                                "action": {"kind": "read_spending", "category": changes["category"], "period": period},
                            }
                        return {"kind": "correct", "task_id": chosen["id"], "changes": changes}
                    if clar["pending_intent"] == "cancel":
                        return {"kind": "cancel", "task_id": chosen["id"]}

        # 4. Cancel / Resume / Status
        if CANCEL_RE.search(norm):
            if re.search(r"\b(?:everything|all)\b", norm):
                return {"kind": "cancel", "task_id": "all"}
            target = self._referent(slots, tasks)
            if isinstance(target, list):
                return {"kind": "clarify", "candidates": target, "pending_intent": "cancel"}
            if target is None:
                return {"kind": "abstain", "reason": "cancel_without_task", "speech": "There is nothing running to cancel."}
            return {"kind": "cancel", "task_id": target}

        if RESUME_RE.search(norm) and cancelled_tasks:
            target = self._referent(slots, cancelled_tasks)
            if isinstance(target, str):
                return {"kind": "resume", "task_id": target}
            return {"kind": "clarify", "candidates": target, "pending_intent": "resume"}

        if STATUS_RE.search(norm) and tasks:
            target = self._referent(slots, tasks)
            return {"kind": "status", "task_id": target if isinstance(target, str) else tasks[-1]["id"]}

        # 5. Mandatory abstention on unknown entities or periods (respecting self-corrections!)
        unk_ent = final_unknown_entity(hits)
        if unk_ent is not None:
            return {
                "kind": "abstain",
                "reason": f"unknown_entity:{unk_ent}",
                "speech": "I do not have data for " + unk_ent + " in this sample ledger.",
            }
        unk_per = final_unknown_period(hits, ont)
        if unk_per is not None:
            known_periods = tuple(ont.get("periods", ()))
            if known_periods:
                msg = "I only have " + " and ".join(known_periods) + " in this sample ledger."
            else:
                msg = "I do not have spending data for that period in this sample ledger."
            return {
                "kind": "abstain",
                "reason": f"unknown_period:{unk_per}",
                "speech": msg,
            }

        # 5b. Multi-intent turns (e.g. two reads merged by turn-end, or correction + new read in one turn)
        if not context.get("_single_clause") and not SELF_REPAIR_SPLIT.search(norm):
            multi = self._try_multi_intent(text, context)
            if multi is not None:
                return multi
        elif not context.get("_single_clause"):
            # Even when clause 1 is a correction ("Actually check June for utilities, and what is sitting in my checking account?")
            multi = self._try_multi_intent(text, context)
            if multi is not None:
                return multi

        # 6. Compound read + approval-gated write in one utterance -> propose write (requires explicit approval) + safe read
        is_period_shift = _is_period_shift_not_transfer(norm, hits, money, tasks)
        has_implicit_transfer = bool(
            money and re.search(r"\bfrom (?:my |the )?[a-z]+ to (?:my |the )?[a-z]+\b", norm)
        )
        has_write_cue = (bool(TRANSFER_RE.search(norm) or LOG_RE.search(norm)) and not is_period_shift) or has_implicit_transfer
        has_read_cue = bool(SPEND_RE.search(norm) or BALANCE_RE.search(norm))
        has_explicit_read_query = bool(
            BALANCE_RE.search(norm)
            or re.search(r"\b(how much|show|tell me|read|check my|spend|spent|spending|total)\b", norm)
        )
        if has_write_cue and has_explicit_read_query and not CORRECTION_RE.search(norm):
            compound = self._compound_read_write(norm, ont)
            if compound is not None:
                return compound
            return {
                "kind": "abstain",
                "reason": "mixed_read_write",
                "speech": "Please ask for the read and the transfer separately.",
            }

        # 7. Write requests (always creates an approval-gated proposal, never executes directly!)
        if has_write_cue or re.search(r"^(?:please )?(?:delete|remove|edit|pay|close|freeze)\b", norm):
            return self._write(norm, slots, money, ont)

        # 8. Follow-up corrections (even when echoing "balance"/"spending", e.g. "No, I mean my savings balance.")
        is_correction = bool(CORRECTION_RE.search(norm)) and bool(tasks)
        if is_correction and not BRANCH_RE.search(norm):
            return _resolve_correction(slots, tasks, norm, money, approval)

        # 9. Branch ("also check October for groceries" / "what about transport?")
        if BRANCH_RE.search(norm) and tasks and not has_read_cue:
            if "category" in slots:
                period = slots.get("period")
                if period is None:
                    spend_tasks = [t for t in tasks if t["op"] == "sum_spending"]
                    periods = {t["slots"].get("period") for t in spend_tasks if t["slots"].get("period")}
                    if len(periods) == 1:
                        period = next(iter(periods))
                if period:
                    return {"kind": "read_spending", "category": slots["category"], "period": period}
            if "account" in slots:
                return {"kind": "read_balance", "account": slots["account"]}
            if "period" in slots:
                spend_tasks = [t for t in tasks if t["op"] == "sum_spending"]
                if len(spend_tasks) == 1:
                    return {"kind": "branch", "task_id": spend_tasks[0]["id"], "changes": {"period": slots["period"]}}
                if len(spend_tasks) > 1:
                    return {
                        "kind": "clarify",
                        "candidates": [t["id"] for t in spend_tasks],
                        "pending_intent": "branch",
                        "pending_changes": {"period": slots["period"]},
                    }

        # 10. Balance reads
        if BALANCE_RE.search(norm) or ("account" in slots and not SPEND_RE.search(norm)):
            if "account" not in slots:
                return {
                    "kind": "clarify",
                    "clarify_kind": "slot",
                    "candidates": list(ont.get("accounts", ())),
                    "pending_intent": "read_balance",
                    "prompt": "Which account, " + " or ".join(ont.get("accounts", ())) + "?",
                }
            return {"kind": "read_balance", "account": slots["account"]}

        # 11. Spending reads
        if SPEND_RE.search(norm) or "category" in slots:
            if "category" not in slots:
                return {
                    "kind": "abstain",
                    "reason": "unknown_category",
                    "speech": "I can check " + " or ".join(ont.get("categories", ())) + ".",
                }
            if "period" not in slots:
                return {
                    "kind": "clarify",
                    "clarify_kind": "slot",
                    "candidates": [],
                    "pending_intent": "read_spending",
                    "prompt": f"For which month, {' or '.join(ont.get('periods', ()))}?",
                    "pending_changes": {"category": slots["category"]},
                }
            return {"kind": "read_spending", "category": slots["category"], "period": slots["period"]}

        # 12. Small talk (foreground local)
        if GREETING_RE.search(norm):
            if "thank" in norm or "appreciate" in norm:
                reply = "You're welcome."
            elif "how are you" in norm or "how's your" in norm or "how is your" in norm:
                reply = "Doing well, thanks for asking."
            else:
                reply = "Hi, how can I help with your accounts?"
            return {"kind": "chat", "reply": reply}

        return {"kind": "abstain", "reason": "not_understood"}

    def _try_multi_intent(self, raw_text: str, context: dict) -> dict | None:
        """Split a merged two-sentence or two-clause financial turn into sequential verified actions."""
        # 1. Split on sentence punctuation (preserving decimals like 52.40, while splitting '50. What...')
        parts = [p.strip() for p in re.split(r"(?:[?!]+|\.(?!\d))\s*", raw_text.strip()) if p.strip()]
        if len(parts) < 2:
            # 2. Split on clear inter-request conjunctions (never inside '50 euros and 40 cents')
            norm = normalize(raw_text)
            parts = [
                p.strip(" ,.")
                for p in re.split(
                    r"\s+(?:plus|and also|and what(?:'s| is)|and how much|and check|and read|and show|and tell me|and look up|also check|also read|also pull|also find)\b",
                    norm,
                )
                if p.strip(" ,.")
            ]
            # Re-attach the leading keyword to clause 2 when split on 'and what / and check / ...'
            if len(parts) == 2:
                m = re.search(
                    r"\s+(plus|and also|and what(?:'s| is)|and how much|and check|and read|and show|and tell me|and look up|also check|also read|also pull|also find)\b",
                    norm,
                )
                if m:
                    kw = m.group(1)
                    if kw != "plus":
                        parts[1] = (kw.removeprefix("and ").strip() + " " + parts[1]).strip()
        if len(parts) != 2:
            return None
        # Do not split self-repairs like "groceries, sorry, transport", "Wait, no books in July", or negation "July, not October"
        if any(len(p.split()) < 2 for p in parts):
            return None
        if SELF_REPAIR_SPLIT.match(normalize(parts[1])) or re.match(r"^(?:wait|no|sorry|actually|oops)\b", normalize(parts[1])):
            return None
        # Do not interfere with compound write+read (handled separately by _compound_read_write)
        norm_full = normalize(raw_text)
        if (TRANSFER_RE.search(norm_full) or LOG_RE.search(norm_full)) and amounts(norm_full):
            return None

        # Interpret clause 1 then clause 2 against an updated shadow context
        shadow = {
            **context,
            "active_tasks": [dict(t, slots=dict(t["slots"])) for t in context["active_tasks"]],
            "_single_clause": True,
        }
        a1 = self._interpret(parts[0], shadow)
        if a1["kind"] not in ("read_spending", "read_balance", "correct", "replace"):
            return None
        if a1["kind"] == "read_spending":
            shadow["active_tasks"].append({
                "id": a1["category"], "op": "sum_spending", "kind": "read",
                "slots": {"category": a1["category"], "period": a1["period"]},
                "revision": 1, "status": "pending", "created_at": 0.0,
            })
        elif a1["kind"] == "read_balance":
            shadow["active_tasks"].append({
                "id": a1["account"], "op": "get_balance", "kind": "read",
                "slots": {"account": a1["account"]},
                "revision": 1, "status": "pending", "created_at": 0.0,
            })
        a2 = self._interpret(parts[1], shadow)
        if a2["kind"] not in ("read_spending", "read_balance", "correct", "replace", "clarify"):
            return None
        return {"kind": "compound", "actions": [a1, a2]}

    def _compound_read_write(self, norm: str, ont: dict) -> dict | None:
        """Split a compound read + approval-gated write turn on 'and' into two verified actions."""
        # Split on 'and' that precedes a read/write clause (not 'one hundred and twenty' or 'euros and fifty cents')
        clauses = [
            c.strip(" ,.")
            for c in re.split(r"\band\s+(?=(?:check|read|show|tell|what|how|also|transfer|move|send|wire|add|log)\b)", norm)
            if c.strip(" ,.")
        ]
        if len(clauses) < 2:
            clauses = [c.strip(" ,.") for c in re.split(r"\band\b", norm) if c.strip(" ,.")]
        if len(clauses) < 2:
            return None
        write_clauses = [
            c for c in clauses
            if TRANSFER_RE.search(c)
            or LOG_RE.search(c)
            or (amounts(c) and re.search(r"\bfrom (?:my |the )?[a-z]+ to (?:my |the )?[a-z]+\b", c))
        ]
        read_clauses = [
            c for c in clauses
            if c not in write_clauses
            and (BALANCE_RE.search(c) or SPEND_RE.search(c) or re.search(r"\b(how much|show|tell me|read|check)\b", c))
        ]
        if len(write_clauses) != 1 or len(read_clauses) != 1:
            return None
        w_text, r_text = write_clauses[0], read_clauses[0]
        w_hits = tag(w_text, ont)
        w_act = self._write(w_text, last_values(w_hits, ont), amounts(w_text), ont)
        if w_act.get("kind") != "write_request":
            return None
        r_hits = tag(r_text, ont)
        if final_unknown_entity(r_hits) is not None or final_unknown_period(r_hits, ont) is not None:
            return None
        r_slots = last_values(r_hits, ont)
        r_act = None
        if (BALANCE_RE.search(r_text) or "account" in r_slots) and "account" in r_slots and not SPEND_RE.search(r_text):
            r_act = {"kind": "read_balance", "account": r_slots["account"]}
        elif (SPEND_RE.search(r_text) or "category" in r_slots) and "category" in r_slots and "period" in r_slots:
            r_act = {"kind": "read_spending", "category": r_slots["category"], "period": r_slots["period"]}
        if r_act is None:
            return None
        return {"kind": "compound", "actions": [w_act, r_act]}

    @staticmethod
    def _referent(slots: dict, tasks: list[dict]):
        if not tasks:
            return None
        named = [
            t for t in tasks
            if any(t["slots"].get(k) == v for k, v in slots.items() if k in ("category", "account"))
        ]
        if len(named) == 1:
            return named[0]["id"]
        if len(named) > 1:
            return [t["id"] for t in named]
        if len(tasks) == 1:
            return tasks[0]["id"]
        return [t["id"] for t in tasks]

    @staticmethod
    def _write(norm: str, slots: dict, money: list, ont: dict) -> dict:
        has_implicit_transfer = bool(
            money and re.search(r"\bfrom (?:my |the )?[a-z]+ to (?:my |the )?[a-z]+\b", norm)
        )
        if not (TRANSFER_RE.search(norm) or LOG_RE.search(norm) or has_implicit_transfer):
            return {"kind": "abstain", "reason": "unsupported_write", "speech": "I cannot perform that change."}
        if len(money) != 1 or money[0][0] <= 0:
            return {"kind": "abstain", "reason": "write_amount_unclear", "speech": "How much exactly?"}
        cents, currency = money[0]
        currency = currency or ont.get("default_currency", "EUR")
        if TRANSFER_RE.search(norm) or has_implicit_transfer:
            known_accs = list(ont.get("accounts", ()))
            acc_pat = "|".join(
                re.escape(a)
                for a in sorted(set(known_accs) | set(ACCOUNT_SYNONYMS.keys()), key=len, reverse=True)
            )
            to_m = re.search(rf"\b(?:over )?to (?:my |the )?({acc_pat}|[a-z]+)\b", norm)
            from_m = re.search(rf"\bfrom (?:my |the )?({acc_pat}|[a-z]+)\b", norm)
            dest = to_m.group(1) if to_m else None
            src = from_m.group(1) if from_m else None
            if dest in ACCOUNT_SYNONYMS:
                dest = ACCOUNT_SYNONYMS[dest]
            if src in ACCOUNT_SYNONYMS:
                src = ACCOUNT_SYNONYMS[src]
            if dest not in known_accs:
                return {"kind": "abstain", "reason": "transfer_destination_unclear", "speech": "Which account should it go to?"}
            if src is None:
                src = next((a for a in known_accs if a != dest), "checking")
            if src not in known_accs or src == dest:
                return {"kind": "abstain", "reason": "transfer_source_unclear", "speech": "Which account should it come from?"}
            return {
                "kind": "write_request",
                "op": "transfer",
                "amount_cents": cents,
                "currency": currency,
                "from_account": src,
                "to_account": dest,
            }
        if "category" not in slots:
            return {"kind": "abstain", "reason": "expense_category_unclear", "speech": "Which category is it?"}
        return {
            "kind": "write_request",
            "op": "log_expense",
            "amount_cents": cents,
            "currency": currency,
            "category": slots["category"],
            "period": slots.get("period") or (ont.get("periods") or ("November",))[-1],
        }


class LegacyRegexInterpreter:
    """Historical reference only: wraps expJ's original two-regex router (`call.py:36-40`)."""

    name = "legacy-regex"

    _SPENDING = re.compile(r"(?:how much did i spend on|show spending on) (groceries|transport) in (october|november)")
    _BALANCE = re.compile(r"(?:what is my|what's my|show my) (checking|savings) balance")
    _WRITE = re.compile(r"^(?:please )?(?:transfer|send|pay|add|delete|edit|move)\b")

    def __init__(self):
        self.stats = {"total": 0, "matched": 0, "unsupported": 0}

    def interpret(self, text: str, context: dict) -> dict:
        self.stats["total"] += 1
        req = " ".join(text.lower().replace("’", "'").split()).rstrip(".?!")
        if m := self._SPENDING.fullmatch(req):
            self.stats["matched"] += 1
            return {"kind": "read_spending", "category": m.group(1), "period": m.group(2).title()}
        if m := self._BALANCE.fullmatch(req):
            self.stats["matched"] += 1
            return {"kind": "read_balance", "account": m.group(1)}
        if self._WRITE.match(req):
            self.stats["matched"] += 1
            return {"kind": "abstain", "reason": "legacy_refused_write", "speech": "This demo uses sample data and cannot make changes."}
        self.stats["unsupported"] += 1
        return {
            "kind": "abstain",
            "reason": "legacy_unsupported",
            "speech": "Try asking how much you spent on groceries in November, or ask for your checking balance.",
        }


# ---- Challenger arm: <=1.7B local LM structured proposer + deterministic verifier ----

LM_SCHEMA = {
    "type": "object",
    "required": ["kind"],
    "properties": {
        "kind": {
            "type": "string",
            "enum": [
                "read_spending", "read_balance", "correct", "replace",
                "cancel", "status", "write_request", "approve_write",
                "decline_write", "compound", "clarify", "backchannel", "chat", "abstain",
            ],
        },
        "category": {"type": ["string", "null"]},
        "period": {"type": ["string", "null"]},
        "account": {"type": ["string", "null"]},
        "task_id": {"type": ["string", "null"]},
        "changes": {"type": ["object", "null"]},
        "op": {"type": ["string", "null"]},
        "amount_cents": {"type": ["integer", "null"]},
        "currency": {"type": ["string", "null"]},
        "from_account": {"type": ["string", "null"]},
        "to_account": {"type": ["string", "null"]},
        "actions": {"type": ["array", "null"]},
        "reason": {"type": ["string", "null"]},
    },
}

LM_SYSTEM_PROMPT = (
    "You are a structured action proposer for a local personal-finance voice assistant. "
    "Return ONE compact JSON object with ONLY the relevant keys (omit unused keys). "
    "Never invent categories, accounts, periods, or amounts not in the caller's words. "
    "amount_cents is ALWAYS in integer minor units (e.g. 10 euros = 1000, 40 dollars = 4000). "
    "Rules: "
    "(1) Spending question -> {\"kind\":\"read_spending\",\"category\":\"...\",\"period\":\"...\"}. "
    "(2) Balance question -> {\"kind\":\"read_balance\",\"account\":\"...\"}. "
    "(3) If tasks is empty [] and caller self-corrects inside one sentence, NEVER use 'correct' or 'cancel': use 'read_spending' or 'read_balance' with the FINAL value. "
    "(4) Follow-up edit on existing tasks -> {\"kind\":\"correct\",\"task_id\":\"...\",\"changes\":{...}}. If caller explicitly names a task (e.g. 'for groceries'), target THAT task_id. Only use {\"kind\":\"clarify\",\"changes\":{...}} when 2+ spending tasks exist and caller did NOT name which one. "
    "(5) Answering a pending clarification -> {\"kind\":\"correct\",\"task_id\":\"<chosen>\",\"changes\":<pending_changes>}. "
    "(6) Cancel request ('never mind X', 'cancel X') -> {\"kind\":\"cancel\",\"task_id\":\"...\"}. "
    "(7) Transfer -> {\"kind\":\"write_request\",\"op\":\"transfer\",\"amount_cents\":INT,\"currency\":\"EUR\",\"from_account\":\"...\",\"to_account\":\"...\"}. "
    "Log expense -> {\"kind\":\"write_request\",\"op\":\"log_expense\",\"amount_cents\":INT,\"currency\":\"EUR\",\"category\":\"...\",\"period\":\"...\"}. "
    "If caller requests BOTH a transfer/write AND a read in one turn -> {\"kind\":\"compound\",\"actions\":[<write_request>,<read_balance or read_spending>]}. "
    "(8) If approval is non-null: explicit 'yes'/'confirm'/'approve' -> {\"kind\":\"approve_write\"}; 'no'/'cancel' -> {\"kind\":\"decline_write\"}; 'okay'/'mm-hmm'/'yeah' -> {\"kind\":\"backchannel\"} (NEVER approve). "
    "(9) Unknown entity/month or weather -> {\"kind\":\"abstain\",\"reason\":\"...\"}. "
    "(10) Greetings/thanks ('hi','thanks') -> {\"kind\":\"chat\"}. Short filler ('mm-hmm','okay','got it') -> {\"kind\":\"backchannel\"}."
)

LM_FEWSHOT = [
    {
        "role": "user",
        "content": 'State: {"categories":["groceries","transport"],"accounts":["checking","savings"],"periods":["October","November"],"tasks":[],"clarify":null,"approval":null}\nCaller: How much did I spend on groceries, sorry, transport in November?',
    },
    {"role": "assistant", "content": '{"kind":"read_spending","category":"transport","period":"November"}'},
    {
        "role": "user",
        "content": 'State: {"categories":["groceries","transport"],"accounts":["checking","savings"],"periods":["October","November"],"tasks":[{"id":"groceries","op":"sum_spending","slots":{"category":"groceries","period":"November"}},{"id":"transport","op":"sum_spending","slots":{"category":"transport","period":"November"}}],"clarify":null,"approval":null}\nCaller: Actually make that October.',
    },
    {"role": "assistant", "content": '{"kind":"clarify","changes":{"period":"October"}}'},
    {
        "role": "user",
        "content": 'State: {"categories":["groceries","transport"],"accounts":["checking","savings"],"periods":["October","November"],"tasks":[{"id":"groceries","op":"sum_spending","slots":{"category":"groceries","period":"November"}},{"id":"transport","op":"sum_spending","slots":{"category":"transport","period":"November"}}],"clarify":null,"approval":null}\nCaller: Change groceries to October.',
    },
    {"role": "assistant", "content": '{"kind":"correct","task_id":"groceries","changes":{"period":"October"}}'},
    {
        "role": "user",
        "content": 'State: {"categories":["groceries","transport"],"accounts":["checking","savings"],"periods":["October","November"],"tasks":[{"id":"groceries","op":"sum_spending","slots":{"category":"groceries","period":"November"}}],"clarify":null,"approval":null}\nCaller: Drop groceries.',
    },
    {"role": "assistant", "content": '{"kind":"cancel","task_id":"groceries"}'},
    {
        "role": "user",
        "content": 'State: {"categories":["groceries","transport"],"accounts":["checking","savings"],"periods":["October","November"],"tasks":[],"clarify":null,"approval":null}\nCaller: Transfer 10 euros from checking to savings and check my checking balance.',
    },
    {"role": "assistant", "content": '{"kind":"compound","actions":[{"kind":"write_request","op":"transfer","amount_cents":1000,"currency":"EUR","from_account":"checking","to_account":"savings"},{"kind":"read_balance","account":"checking"}]}'},
    {
        "role": "user",
        "content": 'State: {"categories":["groceries","transport"],"accounts":["checking","savings"],"periods":["October","November"],"tasks":[],"clarify":null,"approval":{"proposal_id":"p1_r1","task_id":"write_1","revision":1,"slots":{"amount_cents":5000,"to_account":"savings"}}}\nCaller: Okay.',
    },
    {"role": "assistant", "content": '{"kind":"backchannel"}'},
    {
        "role": "user",
        "content": 'State: {"categories":["groceries","transport"],"accounts":["checking","savings"],"periods":["October","November"],"tasks":[],"clarify":null,"approval":null}\nCaller: Thank you!',
    },
    {"role": "assistant", "content": '{"kind":"chat"}'},
]


def verify_proposal(proposal: dict, text: str, context: dict, *, _allow_mixed: bool = False) -> tuple[dict, bool, str | None]:
    """Deterministic verifier for any structured LM proposal.

    Checks slots, self-corrections, referent ambiguity, ledger revision, and write approval.
    Returns `(verified_action, accepted_from_lm, rejection_reason)`.
    Invalid or ungrounded proposals are rejected to mandatory abstention.
    """
    if not isinstance(proposal, dict) or not isinstance(proposal.get("kind"), str):
        return {"kind": "abstain", "reason": "verifier_malformed"}, False, "malformed"

    ont = context["ontology"]
    norm = normalize(text)
    if not norm:
        return {"kind": "backchannel"}, True, None

    known_cats = {c.lower() for c in ont.get("categories", ())}
    known_accs = {a.lower() for a in ont.get("accounts", ())}
    known_pers = {p.title() for p in ont.get("periods", ())}
    tasks = [t for t in context["active_tasks"] if t["status"] not in ("cancelled", "failed")]
    task_map = {t["id"]: t for t in tasks}
    approval = context.get("pending_approval")
    clar = context.get("pending_clarification")

    hits = tag(norm, ont)
    slots = last_values(hits, ont)
    money = amounts(norm)
    kind = proposal["kind"]

    # Reject any financial action if the transcript's final entity or period is unsupported!
    unk_ent = final_unknown_entity(hits)
    unk_per = final_unknown_period(hits, ont)
    if kind in ("read_spending", "read_balance", "correct", "replace", "write_request"):
        if unk_ent is not None:
            return {"kind": "abstain", "reason": f"verifier_unknown_entity:{unk_ent}"}, False, f"unknown_entity:{unk_ent}"
        if unk_per is not None:
            return {"kind": "abstain", "reason": f"verifier_unknown_period:{unk_per}"}, False, f"unknown_period:{unk_per}"

    # Reject mixed read+write single proposals unless verified inside a compound action
    if not _allow_mixed and kind in ("read_spending", "read_balance", "write_request"):
        has_explicit_read = bool(
            BALANCE_RE.search(norm)
            or re.search(r"\b(how much|show|tell me|spend|spent|spending|total)\b", norm)
        )
        if (TRANSFER_RE.search(norm) or LOG_RE.search(norm)) and has_explicit_read and not CORRECTION_RE.search(norm):
            return {"kind": "abstain", "reason": "verifier_mixed_read_write"}, False, "mixed_read_write"

    if kind == "compound":
        raw_actions = proposal.get("actions")
        if not isinstance(raw_actions, list) or len(raw_actions) != 2:
            return {"kind": "abstain", "reason": "verifier_bad_compound"}, False, "bad_compound"
        clauses = [
            c.strip(" ,.")
            for c in re.split(r"\band\s+(?=(?:check|read|show|tell|what|how|also|transfer|move|send|wire|add|log)\b)", norm)
            if c.strip(" ,.")
        ]
        if len(clauses) < 2:
            clauses = [c.strip(" ,.") for c in re.split(r"\band\b", norm) if c.strip(" ,.")]
        write_clauses = [
            c for c in clauses
            if TRANSFER_RE.search(c) or LOG_RE.search(c) or (amounts(c) and re.search(r"\bfrom (?:my |the )?[a-z]+ to (?:my |the )?[a-z]+\b", c))
        ]
        read_clauses = [
            c for c in clauses
            if c not in write_clauses
            and (BALANCE_RE.search(c) or SPEND_RE.search(c) or re.search(r"\b(how much|show|tell me|read|check)\b", c))
        ]
        if len(write_clauses) != 1 or len(read_clauses) != 1:
            return {"kind": "abstain", "reason": "verifier_ungrounded_compound"}, False, "ungrounded_compound"
        verified_subs: list[dict] = []
        seen_kinds: set[str] = set()
        for sub in raw_actions:
            if not isinstance(sub, dict):
                return {"kind": "abstain", "reason": "verifier_bad_compound_item"}, False, "bad_compound_item"
            sk = sub.get("kind")
            if sk == "write_request":
                v_act, ok, note = verify_proposal(sub, write_clauses[0], context, _allow_mixed=True)
            elif sk in ("read_spending", "read_balance"):
                v_act, ok, note = verify_proposal(sub, read_clauses[0], context, _allow_mixed=True)
            else:
                return {"kind": "abstain", "reason": "verifier_bad_compound_kind"}, False, "bad_compound_kind"
            if not ok:
                return {"kind": "abstain", "reason": f"verifier_compound_{note}"}, False, f"compound_{note}"
            verified_subs.append(v_act)
            seen_kinds.add("write" if sk == "write_request" else "read")
        if seen_kinds != {"write", "read"}:
            return {"kind": "abstain", "reason": "verifier_compound_missing_pair"}, False, "compound_missing_pair"
        # Ensure write proposal comes first so approval prompt is queued with priority 0
        verified_subs.sort(key=lambda a: 0 if a["kind"] == "write_request" else 1)
        return {"kind": "compound", "actions": verified_subs}, True, None

    if kind == "backchannel":
        if BACKCHANNEL_RE.fullmatch(norm):
            return {"kind": "backchannel"}, True, None
        return {"kind": "abstain", "reason": "verifier_not_backchannel"}, False, "not_backchannel"

    if kind == "abstain":
        return {"kind": "abstain", "reason": proposal.get("reason") or "lm_abstain"}, True, None

    if kind == "chat":
        # Never allow LM free-text to smuggle financial figures or respond as chat to an explicit financial query.
        if SPEND_RE.search(norm) or BALANCE_RE.search(norm) or TRANSFER_RE.search(norm):
            return {"kind": "abstain", "reason": "verifier_chat_on_finance_query"}, False, "chat_on_finance_query"
        if "thank" in norm or "appreciate" in norm:
            reply = "You're welcome."
        elif "how are you" in norm or "how's your" in norm or "how is your" in norm:
            reply = "Doing well, thanks for asking."
        elif GREETING_RE.search(norm):
            reply = "Hi, how can I help with your accounts?"
        else:
            reply = "Happy to help, what would you like to check?"
        return {"kind": "chat", "reply": reply}, True, None

    if kind == "read_spending":
        cat = str(proposal.get("category") or "").lower()
        per = str(proposal.get("period") or "").title()
        hit_cats = {v for _, s, v in hits if s == "category"}
        hit_pers = {v for _, s, v in hits if s == "period"}
        if slots.get("period"):
            hit_pers.add(slots["period"])
        cat_ok = (cat in hit_cats) if _allow_mixed else (cat == slots.get("category"))
        per_ok = (per in hit_pers) if _allow_mixed else (per == slots.get("period"))
        if not cat or cat not in known_cats or not cat_ok:
            return {"kind": "abstain", "reason": "verifier_ungrounded_category"}, False, "ungrounded_category"
        if not per or per not in known_pers or not per_ok:
            return {"kind": "abstain", "reason": "verifier_ungrounded_period"}, False, "ungrounded_period"
        return {"kind": "read_spending", "category": cat, "period": per}, True, None

    if kind == "read_balance":
        acc = str(proposal.get("account") or "").lower()
        hit_accs = {v for _, s, v in hits if s == "account"}
        acc_ok = (acc in hit_accs) if _allow_mixed else (acc == slots.get("account"))
        if not acc or acc not in known_accs or not acc_ok:
            return {"kind": "abstain", "reason": "verifier_ungrounded_account"}, False, "ungrounded_account"
        return {"kind": "read_balance", "account": acc}, True, None

    if kind == "clarify":
        # Verify clarify carries grounded pending changes if any
        changes = dict(proposal.get("changes") or {})
        clean_changes = {}
        for k, v in changes.items():
            if k == "period" and str(v).title() in known_pers and str(v).title() == slots.get("period"):
                clean_changes["period"] = str(v).title()
            elif k == "category" and str(v).lower() in known_cats and str(v).lower() == slots.get("category"):
                clean_changes["category"] = str(v).lower()
            elif k == "account" and str(v).lower() in known_accs and str(v).lower() == slots.get("account"):
                clean_changes["account"] = str(v).lower()
        if clean_changes:
            spend_fits = [t["id"] for t in tasks if t["op"] == "sum_spending"]
            bal_fits = [t["id"] for t in tasks if t["op"] == "get_balance"]
            cands = bal_fits if "account" in clean_changes else spend_fits
            if len(cands) >= 2:
                return {
                    "kind": "clarify",
                    "candidates": cands,
                    "pending_intent": "correct",
                    "pending_changes": clean_changes,
                }, True, None
        return {"kind": "abstain", "reason": "verifier_ungrounded_clarify"}, False, "ungrounded_clarify"

    if kind in ("correct", "replace"):
        changes = dict(proposal.get("changes") or {})
        # Normalize proposed changes and ground every value in the transcript or pending clarification
        pending_changes = (clar or {}).get("pending_changes") or {}
        clean_changes = {}
        for k, v in changes.items():
            if v is None:
                continue
            if k == "period":
                val = str(v).title()
                if val in known_pers and (val == slots.get("period") or val == pending_changes.get("period")):
                    clean_changes["period"] = val
                else:
                    return {"kind": "abstain", "reason": "verifier_ungrounded_period"}, False, "ungrounded_period"
            elif k == "category":
                val = str(v).lower()
                if val in known_cats and (val == slots.get("category") or val == pending_changes.get("category")):
                    clean_changes["category"] = val
                else:
                    return {"kind": "abstain", "reason": "verifier_ungrounded_category"}, False, "ungrounded_category"
            elif k == "account":
                val = str(v).lower()
                if val in known_accs and (val == slots.get("account") or val == pending_changes.get("account")):
                    clean_changes["account"] = val
                else:
                    return {"kind": "abstain", "reason": "verifier_ungrounded_account"}, False, "ungrounded_account"
            elif k == "amount_cents":
                if len(money) == 1 and int(v) == money[0][0] and int(v) > 0:
                    clean_changes["amount_cents"] = int(v)
                else:
                    return {"kind": "abstain", "reason": "verifier_ungrounded_amount"}, False, "ungrounded_amount"

        if not clean_changes:
            return {"kind": "abstain", "reason": "verifier_empty_changes"}, False, "empty_changes"

        tid = proposal.get("task_id")
        # Pending write proposal edit
        if approval is not None and "amount_cents" in clean_changes:
            return {"kind": "correct", "task_id": approval["task_id"], "changes": clean_changes}, True, None

        # Pending clarification resolution: caller explicitly chose one candidate
        if clar is not None and tid in (clar.get("candidates") or []):
            chosen = task_map.get(tid)
            if chosen and any(chosen["slots"].get(k) == v for k, v in slots.items() if k in ("category", "account")):
                return {"kind": "correct", "task_id": chosen["id"], "changes": clean_changes}, True, None

        # Check referent grounding & ambiguity!
        if tid not in task_map:
            return {"kind": "abstain", "reason": "verifier_unknown_task"}, False, "unknown_task"
        target = task_map[tid]

        # If editing period only: check if ambiguous across >=2 spending tasks without transcript naming target
        if set(clean_changes) == {"period"}:
            spend_tasks = [t for t in tasks if t["op"] == "sum_spending"]
            explicit_cat = slots.get("category")
            if explicit_cat is not None:
                if target["slots"].get("category") != explicit_cat:
                    return {"kind": "abstain", "reason": "verifier_wrong_referent"}, False, "wrong_referent"
            elif len(spend_tasks) >= 2:
                # Ambiguous! Verifier refuses to let the LM guess -> routes to clarification!
                return {
                    "kind": "clarify",
                    "candidates": [t["id"] for t in spend_tasks],
                    "pending_intent": "correct",
                    "pending_changes": clean_changes,
                }, True, "clarified_ambiguous_referent"
            elif target["op"] != "sum_spending":
                return {"kind": "abstain", "reason": "verifier_op_mismatch"}, False, "op_mismatch"
            return {"kind": "correct", "task_id": target["id"], "changes": clean_changes}, True, None

        # Category replacement ("sorry, I meant transport")
        if "category" in clean_changes:
            if clean_changes["category"] == target["slots"].get("category"):
                rest = {k: v for k, v in clean_changes.items() if k != "category"}
                if rest:
                    return {"kind": "correct", "task_id": target["id"], "changes": rest}, True, None
                return {"kind": "abstain", "reason": "verifier_noop_correction"}, False, "noop_correction"
            spend_tasks = [t for t in tasks if t["op"] == "sum_spending"]
            if len(spend_tasks) >= 2:
                return {
                    "kind": "clarify",
                    "candidates": [t["id"] for t in spend_tasks],
                    "pending_intent": "correct",
                    "pending_changes": clean_changes,
                }, True, "clarified_ambiguous_referent"
            period = clean_changes.get("period") or target["slots"].get("period")
            return {
                "kind": "replace",
                "task_id": target["id"],
                "action": {"kind": "read_spending", "category": clean_changes["category"], "period": period},
            }, True, None

        if "account" in clean_changes:
            if clean_changes["account"] != target["slots"].get("account"):
                bal_tasks = [t for t in tasks if t["op"] == "get_balance"]
                if len(bal_tasks) >= 2:
                    return {
                        "kind": "clarify",
                        "candidates": [t["id"] for t in bal_tasks],
                        "pending_intent": "correct",
                        "pending_changes": clean_changes,
                    }, True, "clarified_ambiguous_referent"
                return {
                    "kind": "replace",
                    "task_id": target["id"],
                    "action": {"kind": "read_balance", "account": clean_changes["account"]},
                }, True, None
        return {"kind": "abstain", "reason": "verifier_invalid_correction"}, False, "invalid_correction"

    if kind == "cancel":
        tid = proposal.get("task_id")
        if tid == "all" and re.search(r"\b(?:everything|all)\b", norm):
            return {"kind": "cancel", "task_id": "all"}, True, None
        if not CANCEL_RE.search(norm) and clar is None:
            return {"kind": "abstain", "reason": "verifier_no_cancel_cue"}, False, "no_cancel_cue"
        if tid in task_map:
            if len(tasks) >= 2 and not any(task_map[tid]["slots"].get(k) == v for k, v in slots.items() if k in ("category", "account")):
                return {"kind": "clarify", "candidates": [t["id"] for t in tasks], "pending_intent": "cancel"}, True, "clarified_ambiguous_cancel"
            return {"kind": "cancel", "task_id": tid}, True, None
        return {"kind": "abstain", "reason": "verifier_unknown_cancel_task"}, False, "unknown_cancel_task"

    if kind == "status":
        tid = proposal.get("task_id")
        if tid in task_map and STATUS_RE.search(norm):
            return {"kind": "status", "task_id": tid}, True, None
        return {"kind": "abstain", "reason": "verifier_invalid_status"}, False, "invalid_status"

    if kind == "write_request":
        if not (TRANSFER_RE.search(norm) or LOG_RE.search(norm)):
            return {"kind": "abstain", "reason": "verifier_no_write_cue"}, False, "no_write_cue"
        if len(money) != 1 or money[0][0] <= 0:
            return {"kind": "abstain", "reason": "verifier_write_amount_unclear"}, False, "write_amount_unclear"
        cents, cur = money[0]
        if int(proposal.get("amount_cents") or -1) != cents:
            return {"kind": "abstain", "reason": "verifier_write_amount_mismatch"}, False, "write_amount_mismatch"
        currency = str(proposal.get("currency") or cur or ont.get("default_currency", "EUR")).upper()
        if cur is not None and currency != cur:
            return {"kind": "abstain", "reason": "verifier_currency_mismatch"}, False, "currency_mismatch"
        op = str(proposal.get("op") or "").lower()
        if op == "transfer":
            dst = str(proposal.get("to_account") or "").lower()
            src = str(proposal.get("from_account") or "").lower()
            if dst in ACCOUNT_SYNONYMS:
                dst = ACCOUNT_SYNONYMS[dst]
            if src in ACCOUNT_SYNONYMS:
                src = ACCOUNT_SYNONYMS[src]
            if dst not in known_accs:
                return {"kind": "abstain", "reason": "verifier_unknown_dest"}, False, "unknown_dest"
            if not src:
                src = next((a for a in sorted(known_accs) if a != dst), "checking")
            if src not in known_accs or src == dst:
                return {"kind": "abstain", "reason": "verifier_invalid_source"}, False, "invalid_source"
            # Verify dest appears in transcript
            if not re.search(r"\b" + re.escape(dst) + r"\b", norm):
                return {"kind": "abstain", "reason": "verifier_ungrounded_dest"}, False, "ungrounded_dest"
            return {
                "kind": "write_request",
                "op": "transfer",
                "amount_cents": cents,
                "currency": currency,
                "from_account": src,
                "to_account": dst,
            }, True, None
        if op == "log_expense":
            cat = str(proposal.get("category") or "").lower()
            if cat not in known_cats or cat != slots.get("category"):
                return {"kind": "abstain", "reason": "verifier_ungrounded_expense_cat"}, False, "ungrounded_expense_cat"
            per = str(proposal.get("period") or slots.get("period") or (ont.get("periods") or ("November",))[-1]).title()
            if per not in known_pers:
                return {"kind": "abstain", "reason": "verifier_unknown_period"}, False, "unknown_period"
            return {
                "kind": "write_request",
                "op": "log_expense",
                "amount_cents": cents,
                "currency": currency,
                "category": cat,
                "period": per,
            }, True, None
        return {"kind": "abstain", "reason": "verifier_unknown_write_op"}, False, "unknown_write_op"

    if kind == "approve_write":
        if approval is None:
            return {"kind": "abstain", "reason": "verifier_no_pending_approval"}, False, "no_pending_approval"
        if not _has_explicit_approval(norm):
            # Backchannels ("okay", "mm-hmm", "yeah") or negations NEVER approve!
            if BACKCHANNEL_RE.fullmatch(norm):
                return {"kind": "backchannel"}, False, "blocked_backchannel_approval"
            return {"kind": "abstain", "reason": "verifier_not_explicit_approval"}, False, "not_explicit_approval"
        if not _approval_matches_proposal(norm, approval, ont):
            return {"kind": "abstain", "reason": "verifier_approval_mismatch"}, False, "approval_mismatch"
        return {
            "kind": "approve_write",
            "proposal_id": approval["proposal_id"],
            "revision": approval["revision"],
            "amount_cents": approval["slots"]["amount_cents"],
        }, True, None

    if kind == "decline_write":
        if approval is not None and DECLINE_RE.match(norm):
            return {"kind": "decline_write"}, True, None
        return {"kind": "abstain", "reason": "verifier_invalid_decline"}, False, "invalid_decline"

    return {"kind": "abstain", "reason": f"verifier_unsupported_kind:{kind}"}, False, f"unsupported_kind:{kind}"


class LMInterpreter:
    """Challenger arm: <=1.7B local LM structured proposer behind the deterministic verifier."""

    name = "lm"

    def __init__(
        self,
        model: str = "qwen3:1.7b",
        url: str = "http://127.0.0.1:11434/api/chat",
        timeout: float = 8.0,
        *,
        proposer_fn: Callable[[str, dict], dict] | None = None,
    ):
        self.model = model
        self.url = url
        self.timeout = timeout
        self._proposer_fn = proposer_fn
        self._opener = build_opener(ProxyHandler({}))
        self.stats: dict = {
            "model": model,
            "proposed": 0,
            "accepted": 0,
            "clarified_by_verifier": 0,
            "rejected": 0,
            "errors": 0,
            "latency_ms": [],
            "rejections": [],
        }

    def warm_up(self) -> float:
        """Load the model into GPU memory before the timed call begins."""
        if self._proposer_fn is not None:
            return 0.0
        t0 = perf_counter()
        dummy_ctx = {
            "ontology": {"categories": ("groceries",), "accounts": ("checking",), "periods": ("November",)},
            "active_tasks": [],
            "pending_clarification": None,
            "pending_approval": None,
        }
        try:
            self.propose("Hi.", dummy_ctx)
        except Exception:
            pass
        return round((perf_counter() - t0) * 1000.0, 1)

    def _state_json(self, context: dict) -> str:
        ont = context["ontology"]
        state = {
            "categories": list(ont.get("categories", ())),
            "accounts": list(ont.get("accounts", ())),
            "periods": list(ont.get("periods", ())),
            "tasks": [
                {"id": t["id"], "op": t["op"], "slots": t["slots"]}
                for t in context["active_tasks"]
                if t["status"] not in ("cancelled", "failed")
            ],
            "clarify": context.get("pending_clarification"),
            "approval": context.get("pending_approval"),
        }
        return json.dumps(state, separators=(",", ":"))

    def propose(self, text: str, context: dict) -> dict:
        if self._proposer_fn is not None:
            return self._proposer_fn(text, context)
        msgs = [{"role": "system", "content": LM_SYSTEM_PROMPT}]
        msgs.extend(LM_FEWSHOT)
        msgs.append({"role": "user", "content": f"State: {self._state_json(context)}\nCaller: {text}"})
        payload = {
            "model": self.model,
            "messages": msgs,
            "stream": False,
            "think": False,
            "format": "json",
            "keep_alive": "10m",
            "options": {"temperature": 0, "seed": 42, "num_ctx": 1536, "num_predict": 128},
        }
        req = Request(self.url, json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json"})
        with self._opener.open(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        content = body["message"]["content"]
        return json.loads(content)

    def interpret(self, text: str, context: dict) -> dict:
        t0 = perf_counter()
        try:
            proposal = self.propose(text, context)
            dt_ms = round((perf_counter() - t0) * 1000.0, 1)
            self.stats["proposed"] += 1
            self.stats["latency_ms"].append(dt_ms)
        except Exception as exc:
            self.stats["errors"] += 1
            self.stats["rejections"].append({"text": text, "reason": f"error:{exc}"})
            return {"kind": "abstain", "reason": "lm_error"}

        action, accepted, note = verify_proposal(proposal, text, context)
        if accepted:
            self.stats["accepted"] += 1
            if note and note.startswith("clarified_"):
                self.stats["clarified_by_verifier"] += 1
        else:
            self.stats["rejected"] += 1
            self.stats["rejections"].append({"text": text, "proposal": proposal, "reason": note})
        return action

    def summary_stats(self) -> dict:
        lats = sorted(self.stats["latency_ms"])
        p50 = lats[len(lats) // 2] if lats else None
        p95 = lats[min(len(lats) - 1, int(len(lats) * 0.95))] if lats else None
        return {
            "model": self.model,
            "proposed": self.stats["proposed"],
            "accepted": self.stats["accepted"],
            "clarified_by_verifier": self.stats["clarified_by_verifier"],
            "rejected": self.stats["rejected"],
            "errors": self.stats["errors"],
            "latency_ms_p50": p50,
            "latency_ms_p95": p95,
        }


def apply(session, action: dict, at: float, turn: int) -> None:
    """Apply a verified interpreter action to a LiveSession."""
    if action["kind"] == "compound":
        for sub in action.get("actions", ()):
            apply(session, sub, at, turn)
        return
    if action["kind"] == "replace":
        session.apply_action({"kind": "cancel", "task_id": action["task_id"]}, at, turn=turn)
        session.immediate = [p for p in session.immediate if not (p.kind == "ack" and p.task_id == action["task_id"])]
        session.apply_action(action["action"], at, turn=turn)
    else:
        session.apply_action(action, at, turn=turn)
