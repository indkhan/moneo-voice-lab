"""Principled, algorithmic ledger-grounded entity recovery for voice ASR (CPU, <1 ms/turn).

Recovers garbled local/European merchant names, account names, categories, and
minor morphological/word-boundary ASR slips against the caller's live transaction
ledger ontology, WITHOUT hardcoded merchant lookup tables and WITHOUT inventing
entities absent from the ledger.

Core signals:
  1. English+German cross-lingual grapheme-to-phoneme canonicalization +
     Double-Metaphone-style coarse articulatory skeleton + weighted articulatory
     phoneme edit distance (handles German w<->v, v<->f, b<->v, t<->d flapping,
     k/c/ck/g, sch/ch/tz/ss/umlauts, final vowel reduction, syllabic -dl/-tl/-le,
     acronym/alphanumeric expansions like DM, H&M, N26).
  2. Morphological / stem normalization (e.g. book -> books, grocery -> groceries)
     and ASR word-boundary recovery (e.g. "from check into savings" ->
     "from checking to savings", consonant liaison "no trave" -> "not Rewe",
     multi-token splits "Ray Way" -> "Rewe", "Media Mart" -> "MediaMarkt").
  3. Context-slot gating: only resolves spans inside merchant/category/account
     slots (prepositions, financial verbs, contrast/correction clauses,
     possessive account/category phrases, or short entity utterances). Never
     corrupts numbers, currencies, dates/periods, or standard English stopwords.
  4. Strict confidence + margin gating + optional N-best/partial corroboration:
     absent entities stay untouched; ambiguous close ties emit confirm
     candidates rather than silent overwrites.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
import time
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Public Data Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LedgerOntology:
    """Caller's live ledger entities available for grounded recognition recovery."""

    merchants: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    accounts: tuple[str, ...] = ()
    recurring_payees: tuple[str, ...] = ()
    periods: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Sequence[str]]) -> "LedgerOntology":
        return cls(
            merchants=tuple(data.get("merchants", ())),
            categories=tuple(data.get("categories", ())),
            accounts=tuple(data.get("accounts", ())),
            recurring_payees=tuple(data.get("recurring_payees", ())),
            periods=tuple(data.get("periods", ())),
        )


@dataclass(frozen=True)
class Resolution:
    """A single resolved or candidate-confirm entity span."""

    span_text: str
    start_char: int
    end_char: int
    canonical: str
    entity_type: str
    score: float
    margin: float
    action: str  # "auto_resolve" | "confirm_candidate"
    reason: str


@dataclass(frozen=True)
class ResolveResult:
    """Outcome of resolving a transcript against a LedgerOntology."""

    original_text: str
    resolved_text: str
    resolutions: tuple[Resolution, ...]
    confirm_candidates: tuple[Resolution, ...]
    latency_ms: float


# ---------------------------------------------------------------------------
# Linguistic & Guard Tables (general English/financial grammar, NOT merchants)
# ---------------------------------------------------------------------------

NUMBER_WORDS = frozenset({
    "zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty",
    "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "million",
    "billion", "half", "quarter", "first", "second", "third", "double", "twice",
})

CURRENCY_WORDS = frozenset({
    "euro", "euros", "eur", "dollar", "dollars", "usd", "pound", "pounds", "gbp",
    "cent", "cents", "pence", "penny", "pennies", "buck", "bucks", "quid", "franc",
    "francs", "chf", "yen", "rupee", "rupees",
})

MONTH_WORDS = frozenset({
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
})

TIME_WORDS = frozenset({
    "yesterday", "today", "tomorrow", "now", "tonight", "morning", "afternoon",
    "evening", "night", "week", "weeks", "month", "months", "year", "years",
    "day", "days", "hour", "hours", "minute", "minutes", "second", "seconds",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "last", "this", "next", "previous", "past", "current", "recent", "recently",
    "ago", "since", "until", "daily", "weekly", "monthly", "yearly", "annual",
    "annually", "quarter", "quarterly",
}) | MONTH_WORDS

PROTECTED_STOPWORDS = frozenset({
    # Articles, pronouns, determiners, conjunctions, prepositions
    "a", "an", "the", "my", "your", "our", "his", "her", "its", "their",
    "i", "me", "you", "we", "us", "he", "him", "she", "they", "them", "it",
    "myself", "yourself", "ourselves", "itself", "own",
    "this", "that", "these", "those", "some", "any", "all", "both", "each",
    "every", "other", "another", "same", "such", "many", "much", "more", "most",
    "less", "least", "few", "several", "enough", "none", "nothing", "something",
    "everything", "anything", "someone", "everyone", "anyone",
    "and", "or", "but", "nor", "so", "yet", "if", "then", "than", "when", "while",
    "where", "which", "who", "whom", "whose", "what", "why", "how", "because",
    "although", "though", "unless", "whether", "as",
    "at", "from", "to", "for", "in", "on", "of", "by", "with", "without", "about",
    "around", "over", "under", "into", "onto", "out", "up", "down", "off", "away",
    "through", "via", "between", "among", "during", "before", "after", "above",
    "below", "near", "against", "across", "per",
    # Auxiliaries, modals, common verbs
    "be", "am", "is", "are", "was", "were", "been", "being",
    "have", "has", "had", "having", "do", "does", "did", "done", "doing",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "go", "goes", "went", "gone", "going", "gonna", "get", "gets", "got", "gotten",
    "make", "makes", "made", "take", "takes", "took", "give", "gives", "gave",
    "come", "comes", "came", "see", "saw", "know", "knew", "think", "thought",
    "want", "wanted", "wanna", "need", "needed", "use", "used", "using",
    "say", "said", "tell", "told", "ask", "asked", "show", "check", "checked",
    "put", "keep", "kept", "let", "help", "try", "start", "stop", "wait", "mean",
    "meant", "remove", "include", "cut", "drink", "buy", "bought", "sell", "sold",
    "spend", "spent", "spending", "pay", "paid", "paying", "earn", "earned",
    "save", "saved", "saving", "cost", "costs", "add", "added", "adding",
    "log", "logged", "cancel", "canceled", "cancelled", "confirm", "confirmed",
    "approve", "approved", "decline", "declined", "transfer", "transferred",
    "move", "moved", "send", "sent", "owe", "owed", "charge", "charged",
    "manage", "work", "live", "stay", "leave", "left", "find", "found",
    # Adverbs, discourse markers, filler words
    "not", "no", "yes", "yeah", "yep", "nope", "ok", "okay", "sure", "right",
    "just", "only", "also", "even", "still", "already", "yet", "ever", "never",
    "always", "often", "sometimes", "usually", "really", "very", "too", "quite",
    "kind", "sort", "like", "well", "actually", "basically", "probably", "maybe",
    "perhaps", "please", "thanks", "thank", "sorry", "hello", "hi", "hey", "bye",
    "oh", "uh", "um", "hmm", "mmhm", "here", "there", "again", "back", "forward",
    "instead", "together", "alone", "soon", "ago", "else", "however", "therefore",
    # Generic finance & everyday nouns that shouldn't be randomly turned into merchants
    "money", "total", "amount", "amounts", "sum", "balance", "balances",
    "expense", "expenses", "transaction", "transactions", "payment", "payments",
    "purchase", "purchases", "bill", "bills", "receipt", "receipts", "price",
    "account", "accounts", "card", "cards", "bank", "banks", "cash", "credit",
    "debit", "budget", "budgets", "income", "wallet", "worth", "net", "gross",
    "percent", "percentage", "rate", "tax", "taxes", "fee", "fees", "tip", "tips",
    "brand", "brands", "store", "stores", "shop", "shops", "place", "places",
    "thing", "things", "part", "parts", "way", "ways", "time", "times", "number",
    "question", "questions", "answer", "system", "plan", "list", "report",
    "people", "person", "friends", "friend", "family", "home", "work", "office",
    "city", "town", "country", "street", "road", "station", "ticket", "tickets",
    "train", "bus", "flight", "car", "trip", "trips", "hotel", "house", "room",
    "item", "items", "stuff", "order", "orders", "service", "services",
    "hobby", "hobbies", "activity", "activities", "necessity", "necessities",
    "health", "insurance", "drink", "drinks", "beverage", "beverages", "sugar",
    "energy", "water", "lunch", "dinner", "breakfast", "meal", "meals",
    "recurring", "category", "categories", "merchant", "merchants", "payee",
    "cheaper", "cheap", "expensive", "biggest", "big", "small", "high", "low",
    "good", "bad", "new", "old", "whole", "full", "half", "extra", "free",
    "frugal", "interesting", "problem", "easier", "step", "hustle", "hustles",
    "side", "data",
})

# Common English words that *could* be ASR garblings of a merchant in strong
# merchant slots (e.g. "at little" -> "at Lidl", "at railway" -> "at Rewe",
# "at river" -> "at Rewe", "at rave" -> "at Rewe", "at nato" -> "at Netto"),
# so they are NOT hard-blocked like stopwords, but require stricter evidence &
# grammatical disambiguation.
COMMON_ENGLISH_WORDS = frozenset({
    "little", "river", "railway", "rave", "nato", "cloud", "book", "books",
    "shell", "oral", "saturn", "net", "apple", "target", "coach", "mint",
    "chase", "ally", "wise", "prime", "steam", "spark", "metro", "penny",
    "oracle", "delta", "united", "virgin", "orange", "mango", "gap", "next",
    "boots", "pound", "crown", "royal", "star", "sun", "moon", "sky", "rain",
    "snow", "wind", "fire", "rock", "hill", "lake", "wood", "park", "green",
    "blue", "red", "black", "white", "gold", "silver", "iron", "steel",
    "bakery", "miller", "market", "mart", "media", "trade", "republic",
    "scalable", "uber", "amazon", "check", "saving", "savings", "checking",
    "trading", "dining", "shopping", "groceries", "grocery", "restaurants",
    "restaurant", "coffee", "rent", "salary", "transport", "food", "laundry",
    "stocks", "stock", "utilities", "utility", "subscription", "subscriptions",
    "headphones", "wallet", "crypto", "bitcoin", "mortgage", "brokerage",
    "holiday", "fund", "pet", "care", "petcare", "gym", "doctor", "pharmacy",
    "bakery", "cafe", "bar", "pub", "club", "cinema", "theater", "museum",
    "library", "school", "college", "hospital", "clinic", "airport", "port",
    "bridge", "tower", "center", "centre", "square", "plaza", "mall", "outlet",
    "ready", "really", "away", "alone", "alive", "early", "later", "never",
    "ever", "every", "under", "over", "after", "before", "letter", "leather",
    "leader", "ladder", "latter", "later", "butter", "better", "bitter",
    "water", "matter", "meter", "metal", "medal", "middle", "riddle", "fiddle",
    "paddle", "saddle", "battle", "bottle", "cattle", "kettle", "settle",
    "level", "rebel", "revel", "rival", "novel", "gravel", "travel", "ravel",
    "label", "table", "cable", "fable", "stable", "able", "angel", "angle",
    "ankle", "uncle", "apple", "maple", "sample", "simple", "single", "double",
    "trouble", "couple", "people", "purple", "circle", "cycle", "title", "vital",
    "total", "local", "vocal", "focal", "final", "canal", "panel", "tunnel",
    "funnel", "channel", "kennel", "flannel", "barrel", "quarrel", "squirrel",
    "normal", "formal", "manual", "annual", "mutual", "actual", "visual",
    "casual", "usual", "equal", "legal", "loyal", "royal", "moral", "coral",
    "floral", "rural", "mural", "plural", "spiral", "viral", "trial", "dial",
    "vial", "phial", "denial", "rental", "dental", "mental", "gentle", "mantle",
    "handle", "candle", "bundle", "jungle", "humble", "tumble", "rumble",
    "fumble", "mumble", "stumble", "crumble", "grumble", "nimble", "thimble",
    "symbol", "cymbal", "gospel", "hostel", "pastel", "postal", "coastal",
    "crystal", "pistol", "fossil", "vessel", "mussel", "tassel", "castle",
    "whistle", "bristle", "thistle", "hustle", "bustle", "rustle", "muscle",
    "puzzle", "muzzle", "nozzle", "guzzle", "dazzle", "fizzle", "drizzle",
    "sizzle", "grizzle", "frizzle", "sozzle", "embezzle", "ravine", "review",
    "revive", "reveal", "revenge", "reverse", "revert", "revolt", "reward",
    "wave", "save", "cave", "gave", "have", "pave", "brave", "crave", "grave",
    "shave", "slave", "stave", "knave", "behave", "deprave", "engrave",
    "raver", "rover", "lover", "cover", "hover", "mover", "shover", "clover",
    "plover", "dover", "over", "ever", "never", "sever", "lever", "fever",
    "clever", "beaver", "weaver", "heaver", "leaver", "reaver", "sliver",
    "shiver", "quiver", "deliver", "driver", "diver", "fiver", "giver", "liver",
    "silver", "waiver", "quaver", "saver", "paver", "waver", "favor", "flavor",
    "savor", "labor", "neighbor", "harbor", "arbor", "barber", "timber",
    "amber", "ember", "member", "number", "lumber", "slumber", "cucumber",
    "remember", "september", "november", "december", "october", "sober",
    "robber", "rubber", "blubber", "lubber", "clubber", "scrubber",
    "little", "brittle", "spittle", "whittle", "skittle", "tittle", "victual",
    "auto", "moto", "photo", "proto", "lotto", "motto", "grotto", "ditto",
    "ghetto", "stiletto", "amaretto", "falsetto", "libretto", "palmetto",
    "risotto", "sotto", "veto", "keto", "cheeto", "burrito", "dorito", "mojito",
    "mosquito", "tuxedo", "torpedo", "speedo", "credo", "albedo", "libido",
    "nato", "plato", "potato", "tomato", "gelato", "staccato", "legato",
    "vibrato", "obligato", "pizzicato", "mulatto", "strato", "relato",
    "train", "time", "today", "tomorrow", "total", "transfer", "transport",
    "ticket", "thirty", "twenty", "twelve", "two", "ten", "three", "that",
    "this", "the", "there", "then", "than", "them", "they", "thing", "things",
    "try", "true", "tax", "taxes", "trip", "tip", "tips", "top", "table",
    "talk", "take", "tell", "think", "travis", "travel",
})

# Words that immediately following a common word prove it is part of a normal
# English phrase rather than a merchant name (e.g. "little bit", "railway station").
NON_MERCHANT_RIGHT_COLLOCATIONS: dict[str, frozenset[str]] = {
    "little": frozenset({
        "bit", "more", "less", "while", "time", "money", "help", "thing",
        "things", "one", "ones", "extra", "over", "under", "too", "late",
        "early", "cheaper", "higher", "lower", "better", "worse", "closer",
    }),
    "railway": frozenset({"station", "stations", "ticket", "tickets", "line", "lines", "track", "tracks", "pass"}),
    "river": frozenset({"bank", "side", "walk", "cruise", "boat", "bridge", "road", "view", "front"}),
    "net": frozenset({"worth", "income", "pay", "salary", "profit", "loss", "amount", "total", "balance", "spend"}),
    "book": frozenset({"a", "an", "the", "my", "our", "flight", "hotel", "ticket", "tickets", "table", "room", "trip"}),
}

PROTECTED_BIGRAMS = frozenset({
    ("at", "all"), ("at", "least"), ("at", "most"), ("at", "once"),
    ("at", "first"), ("at", "last"), ("at", "home"), ("at", "work"),
    ("at", "night"), ("at", "best"), ("at", "worst"),
    ("for", "sure"), ("for", "now"), ("for", "me"), ("for", "you"),
    ("for", "example"), ("for", "instance"), ("for", "free"),
    ("in", "total"), ("in", "cash"), ("in", "fact"), ("in", "general"),
    ("in", "full"), ("in", "advance"), ("in", "person"),
    ("on", "average"), ("on", "top"), ("on", "time"), ("on", "sale"),
    ("from", "now"), ("from", "here"), ("from", "there"),
    ("to", "me"), ("to", "you"), ("to", "do"), ("to", "be"), ("to", "go"),
    ("to", "get"), ("to", "pay"), ("to", "buy"), ("to", "check"), ("to", "add"),
    ("net", "worth"), ("train", "ticket"), ("health", "insurance"),
    ("side", "hustles"), ("energy", "drinks"), ("zero", "sugar"),
})

STRONG_PREPS = frozenset({"at", "from", "via", "through"})
MEDIUM_PREPS = frozenset({"for", "on", "to", "in", "under", "with", "into"})
ALL_PREPS = STRONG_PREPS | MEDIUM_PREPS

MERCHANT_VERBS = frozenset({
    "pay", "paid", "paying", "spend", "spent", "spending", "buy", "bought",
    "check", "checked", "cancel", "canceled", "cancelled", "canceling", "cancelling",
    "add", "added", "log", "logged", "charge", "charged", "debit", "debited",
    "credit", "credited", "owe", "owed", "transfer", "transferred", "move", "moved",
    "put", "use", "used", "visit", "visited", "shop", "shopped",
})

CONTRAST_PRECEDERS = frozenset({"not", "was", "mean", "meant", "instead", "or"})

VERB_AUX_PRECEDERS = frozenset({
    "will", "ll", "would", "can", "could", "should", "shall", "might", "may",
    "must", "to", "i", "we", "you", "they", "he", "she", "please", "let",
    "going", "gonna", "want", "wanna", "need", "did", "do", "does", "not", "never",
    "just", "also", "then", "probably", "definitely",
})

ACCOUNT_FOLLOWERS = frozenset({
    "account", "accounts", "card", "cards", "balance", "balances", "budget",
    "budgets", "stocks", "stock", "wallet", "savings", "checking", "transfer",
    "subscription", "subscriptions", "spending", "expenses", "expense", "category",
})

DIGIT_WORDS_MAP: dict[int, str] = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
    7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
    13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen",
    18: "eighteen", 19: "nineteen", 20: "twenty", 30: "thirty", 40: "forty",
    50: "fifty", 60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety",
}

LETTER_PHONEMES: dict[str, tuple[str, ...]] = {
    "a": ("AI",), "b": ("B", "I"), "c": ("S", "I"), "d": ("D", "I"),
    "e": ("I",), "f": ("E", "F"), "g": ("JH", "I"), "h": ("AI", "CH"),
    "i": ("AI",), "j": ("JH", "AI"), "k": ("K", "AI"), "l": ("E", "L"),
    "m": ("E", "M"), "n": ("E", "N"), "o": ("O",), "p": ("P", "I"),
    "q": ("K", "Y", "U"), "r": ("A", "R"), "s": ("E", "S"), "t": ("T", "I"),
    "u": ("Y", "U"), "v": ("V", "I"), "w": ("D", "A", "B", "L", "Y", "U"),
    "x": ("E", "K", "S"), "y": ("W", "AI"), "z": ("Z", "I"),
}


# ---------------------------------------------------------------------------
# Cross-Lingual English + German Phonetic Encoder & Weighted Distance
# ---------------------------------------------------------------------------

_VOWEL_PHONEMES = frozenset({"A", "E", "I", "O", "U", "AI", "OI", "AU"})

_CLOSE_VOWEL_PAIRS = frozenset({
    frozenset(("E", "AI")), frozenset(("E", "I")), frozenset(("E", "A")),
    frozenset(("A", "O")), frozenset(("O", "U")), frozenset(("U", "I")),
    frozenset(("AU", "O")), frozenset(("AU", "A")), frozenset(("AI", "I")),
    frozenset(("AI", "A")), frozenset(("O", "E")), frozenset(("OI", "O")),
    frozenset(("OI", "AI")),
})

_CONSONANT_SUB_COSTS: dict[frozenset[str], float] = {
    frozenset(("V", "W")): 0.12,
    frozenset(("T", "D")): 0.18,
    frozenset(("S", "Z")): 0.18,
    frozenset(("K", "G")): 0.22,
    frozenset(("P", "B")): 0.25,
    frozenset(("V", "F")): 0.28,
    frozenset(("V", "B")): 0.30,
    frozenset(("W", "B")): 0.35,
    frozenset(("TS", "S")): 0.28,
    frozenset(("TS", "Z")): 0.28,
    frozenset(("SH", "CH")): 0.30,
    frozenset(("T", "TH")): 0.22,
    frozenset(("D", "TH")): 0.25,
    frozenset(("F", "P")): 0.45,
    frozenset(("F", "B")): 0.40,
    frozenset(("S", "SH")): 0.38,
    frozenset(("Z", "JH")): 0.38,
    frozenset(("CH", "JH")): 0.35,
    frozenset(("TS", "T")): 0.40,
    frozenset(("M", "N")): 0.38,
    frozenset(("L", "R")): 0.45,
    frozenset(("Y", "JH")): 0.35,
    frozenset(("K", "CH")): 0.40,
    frozenset(("K", "SH")): 0.50,
}

_ONSET_CLASS: dict[str, str] = {
    "A": "VOW", "E": "VOW", "I": "VOW", "O": "VOW", "U": "VOW",
    "AI": "VOW", "OI": "VOW", "AU": "VOW",
    "P": "LAB", "B": "LAB", "F": "LAB", "V": "LAB", "W": "LAB",
    "T": "ALV", "D": "ALV", "TH": "ALV",
    "K": "VEL", "G": "VEL",
    "S": "SIB", "Z": "SIB", "SH": "SIB", "CH": "SIB", "JH": "SIB", "TS": "SIB",
    "M": "NAS", "N": "NAS",
    "L": "LIQ", "R": "RHO",
    "Y": "GLI", "H": "ASP",
}

_COARSE_MAP: dict[str, str] = {
    "P": "P", "B": "P",
    "F": "F", "V": "F", "W": "F",
    "T": "T", "D": "T", "TH": "T",
    "K": "K", "G": "K",
    "S": "S", "Z": "S", "TS": "S",
    "SH": "X", "CH": "X", "JH": "X",
    "M": "N", "N": "N",
    "L": "L", "R": "R", "Y": "Y",
}


def ascii_fold(text: str) -> str:
    """Fold European diacritics and normalize punctuation for matching."""
    s = (text or "").lower()
    repl = (
        ("ä", "a"), ("ö", "o"), ("ü", "u"), ("ß", "ss"),
        ("é", "e"), ("è", "e"), ("ê", "e"), ("ë", "e"),
        ("á", "a"), ("à", "a"), ("â", "a"), ("ã", "a"),
        ("ó", "o"), ("ò", "o"), ("ô", "o"), ("õ", "o"),
        ("ú", "u"), ("ù", "u"), ("û", "u"),
        ("í", "i"), ("ì", "i"), ("î", "i"), ("ï", "i"),
        ("ñ", "n"), ("ç", "c"),
    )
    for k, v in repl:
        s = s.replace(k, v)
    return s


def _expand_german_diacritics_phonetic(word: str) -> list[str]:
    """Produce ASCII forms preserving German umlaut vowel readings (ä->e/a, ö->o/e, ü->u/i)."""
    w = word.lower().replace("ß", "ss")
    forms = {ascii_fold(w)}
    if any(ch in w for ch in ("ä", "ö", "ü")):
        alt = w.replace("ä", "e").replace("ö", "o").replace("ü", "u")
        forms.add(ascii_fold(alt))
        alt2 = w.replace("ä", "e").replace("ö", "e").replace("ü", "i")
        forms.add(ascii_fold(alt2))
    return sorted(forms)


def _spell_small_number(n: int) -> str:
    if n in DIGIT_WORDS_MAP:
        return DIGIT_WORDS_MAP[n]
    if 20 < n < 100:
        return f"{DIGIT_WORDS_MAP[(n // 10) * 10]} {DIGIT_WORDS_MAP[n % 10]}"
    return " ".join(DIGIT_WORDS_MAP.get(int(d), d) for d in str(n))


@lru_cache(maxsize=4096)
def _g2p_single_word(word: str) -> tuple[tuple[str, ...], ...]:
    """Rule-based English+German grapheme-to-phoneme encoder returning 1-3 variants."""
    w = re.sub(r"[^a-z0-9]", "", word.lower())
    if not w:
        return ((),)

    # Pure digits -> spell out
    if w.isdigit():
        val = int(w)
        if val < 100:
            spelled = _spell_small_number(val).replace(" ", "")
            return _g2p_single_word(spelled)
        return (tuple(w),)

    out: list[str] = []
    i = 0
    n = len(w)

    # Initial silent clusters
    if w.startswith(("kn", "gn", "pn")) and n > 2:
        i = 1
    elif w.startswith("wr") and n > 2:
        i = 1

    while i < n:
        ch = w[i]
        rem = w[i:]

        # Skip doubled identical consonants
        if i + 1 < n and w[i + 1] == ch and ch not in "aeiou":
            i += 1
            continue

        # Multi-character consonant rules
        if rem.startswith("tsch"):
            out.append("CH")
            i += 4
            continue
        if rem.startswith("sch"):
            out.append("SH")
            i += 3
            continue
        if rem.startswith("sh"):
            out.append("SH")
            i += 2
            continue
        if rem.startswith("ch"):
            # German/loanword 'ch' often realized as K or CH
            out.append("K" if (i > 0 and w[i - 1] in "aou") or rem == "ch" else "CH")
            i += 2
            continue
        if rem.startswith("ck"):
            out.append("K")
            i += 2
            continue
        if rem.startswith("ph"):
            out.append("F")
            i += 2
            continue
        if rem.startswith("th"):
            out.append("TH")
            i += 2
            continue
        if rem.startswith("qu"):
            out.extend(("K", "W"))
            i += 2
            continue
        if rem.startswith("tz"):
            out.append("TS")
            i += 2
            continue
        if rem.startswith("wh"):
            out.append("W")
            i += 2
            continue
        if rem.startswith("gh"):
            # 'ough'/'augh' -> F (e.g. Coughland -> Cofland), else silent
            if i >= 2 and w[i - 2 : i] in ("ou", "au"):
                out.append("F")
            i += 2
            continue
        if rem.startswith("ng"):
            out.append("N")
            i += 2
            continue

        # Final syllabic -le / -el / -al / -dl / -tl (e.g. little, Liddle, Lidl, scalable)
        if rem in ("le", "el", "al") and i >= 2 and w[i - 1] not in "aeiou":
            out.append("L")
            i = n
            continue
        # Final -ille (French/English ASR like Reveille) -> L I
        if rem == "ille" and i >= 2:
            out.extend(("L", "I"))
            i = n
            continue
        # Final -er -> E R (we add non-rhotic E variant below)
        if rem == "er" and i >= 2:
            out.extend(("E", "R"))
            i = n
            continue

        # Diphthongs & vowel digraphs
        if rem.startswith(("ai", "ay", "ei", "ey")):
            out.append("AI")
            i += 2
            continue
        if rem.startswith(("eu", "oi", "oy")):
            out.append("OI")
            i += 2
            continue
        if rem.startswith(("au", "aw", "ou", "ow")):
            out.append("AU")
            i += 2
            continue
        if rem.startswith(("ie", "ee", "ea")):
            out.append("I")
            i += 2
            continue
        if rem.startswith("oo"):
            out.append("U")
            i += 2
            continue

        # Single characters
        if ch in "aeiou":
            out.append(ch.upper())
        elif ch == "y":
            out.append("Y" if i == 0 else "I")
        elif ch == "c":
            if i + 1 < n and w[i + 1] in "eiy":
                out.append("S")
            else:
                out.append("K")
        elif ch == "x":
            out.extend(("K", "S"))
        elif ch == "z":
            out.append("TS")
        elif ch == "j":
            out.append("Y")
        elif ch == "h":
            # Keep word-initial H; drop silent post-vocalic H (e.g. Bahn, oh)
            if i == 0:
                out.append("H")
        elif ch in "pbfvwtdkgsmlrn":
            out.append(ch.upper())
        elif ch.isdigit():
            out.append(ch)
        i += 1

    # Collapse adjacent identical phonemes
    base: list[str] = []
    for p in out:
        if not base or base[-1] != p:
            base.append(p)
    if not base:
        return ((),)

    variants: list[tuple[str, ...]] = [tuple(base)]

    # Non-rhotic / German final -er -> schwa E (e.g. river -> RIVE, Müller -> MULE, leder -> LEDE)
    if len(base) >= 3 and base[-2:] == ["E", "R"]:
        variants.append(tuple(base[:-1]))
        # Also syllabic R/L equivalence for final -er after alveolar
        variants.append(tuple(base[:-2] + ["R"]))

    # Final silent-e variant for English spelling (e.g. Rave -> R AI V vs Rewe -> R E V E)
    if len(base) >= 3 and base[-1] == "E" and base[-2] not in _VOWEL_PHONEMES:
        variants.append(tuple(base[:-1]))

    # Deduplicate preserving order
    seen: set[tuple[str, ...]] = set()
    uniq: list[tuple[str, ...]] = []
    for v in variants:
        if v and v not in seen:
            seen.add(v)
            uniq.append(v)
    return tuple(uniq)


@lru_cache(maxsize=4096)
def phonetic_variants(phrase: str) -> tuple[tuple[str, ...], ...]:
    """Generate algorithmic English+German phoneme sequence variants for a word or phrase."""
    raw = (phrase or "").strip()
    if not raw:
        return ()

    variants: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()

    def _add(seq: tuple[str, ...]) -> None:
        if seq and seq not in seen:
            seen.add(seq)
            variants.append(seq)

    # 1. Standard word-by-word encoding across German diacritic foldings
    for folded in _expand_german_diacritics_phonetic(raw):
        cleaned = folded.replace("&", " and ")
        toks = re.findall(r"[a-z]+|\d+", cleaned)
        if not toks:
            continue
        # Concatenate primary G2P per token + alternate on last token
        word_vars = [_g2p_single_word(t) for t in toks]
        primary = tuple(p for wv in word_vars for p in wv[0])
        _add(primary)
        if len(word_vars[-1]) > 1:
            for alt_last in word_vars[-1][1:]:
                _add(tuple(p for wv in word_vars[:-1] for p in wv[0]) + alt_last)
        # Also try "&" dropped (e.g. H&M -> HM)
        if "&" in raw:
            toks_no_and = re.findall(r"[a-z]+|\d+", folded.replace("&", ""))
            if toks_no_and:
                _add(tuple(p for t in toks_no_and for p in _g2p_single_word(t)[0]))

    # 2. Algorithmic acronym / letter-name expansion (for all-caps 2-3 char tokens like DM, DB, H&M)
    letters_only = re.sub(r"[^A-Za-z]", "", raw)
    if raw.isupper() and 2 <= len(letters_only) <= 3:
        spelled_letters = tuple(p for ch in letters_only.lower() for p in LETTER_PHONEMES.get(ch, ()))
        _add(spelled_letters)
        _add(tuple(ch.upper() for ch in letters_only))
        if "&" in raw and len(letters_only) == 2:
            a, b = letters_only[0].lower(), letters_only[1].lower()
            _add(LETTER_PHONEMES[a] + ("A", "N", "D") + LETTER_PHONEMES[b])
            _add((a.upper(), "A", "N", "D", b.upper()))

    # 3. Single-letter + digits alphanumeric (e.g. N26 -> N twenty six)
    m_alnum = re.fullmatch(r"([A-Za-z])(\d{1,2})", raw.strip())
    if m_alnum:
        ltr = m_alnum.group(1).lower()
        num = int(m_alnum.group(2))
        num_words = _spell_small_number(num).split()
        num_ph = tuple(p for nw in num_words for p in _g2p_single_word(nw)[0])
        _add((ltr.upper(),) + num_ph)
        _add(LETTER_PHONEMES[ltr] + num_ph)

    return tuple(variants[:6])


def coarse_skeleton(phonemes: tuple[str, ...]) -> str:
    """Double-Metaphone-style coarse articulatory consonant skeleton with initial-vowel tag."""
    if not phonemes:
        return ""
    out: list[str] = []
    if phonemes[0] in _VOWEL_PHONEMES:
        out.append("0")  # Distinct initial-vowel marker (prevents Aldi <-> Lidl collision)
    for p in phonemes:
        c = _COARSE_MAP.get(p)
        if c and (not out or out[-1] != c):
            out.append(c)
    return "".join(out)


@lru_cache(maxsize=4096)
def phonetic_profile(phrase: str) -> tuple[tuple[tuple[str, ...], ...], frozenset[str], frozenset[str]]:
    """Cached (phoneme_variants, coarse_skeletons, onset_classes) for fast lookup."""
    ph = phonetic_variants(phrase)
    coarses = frozenset(c for v in ph if (c := coarse_skeleton(v)))
    onsets = {_ONSET_CLASS.get(p[0], p[0]) for p in ph if p}
    if "ASP" in onsets:
        onsets.add("VOW")
    elif "VOW" in onsets:
        onsets.add("ASP")
    return ph, coarses, frozenset(onsets)


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    a_v = a in _VOWEL_PHONEMES
    b_v = b in _VOWEL_PHONEMES
    if a_v and b_v:
        return 0.22 if frozenset((a, b)) in _CLOSE_VOWEL_PAIRS else 0.35
    if a_v != b_v:
        return 1.0
    return _CONSONANT_SUB_COSTS.get(frozenset((a, b)), 1.0)


def _ins_del_cost(p: str, pos: int, total_len: int) -> float:
    if p in _VOWEL_PHONEMES:
        if pos == total_len - 1:
            return 0.22
        return 0.32
    if p == "H":
        return 0.20
    if p in ("Y", "W"):
        return 0.42
    if pos == 0:
        return 1.15
    if p in ("L", "R"):
        return 0.42
    return 1.0


@lru_cache(maxsize=8192)
def phoneme_similarity(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    """Weighted articulatory phoneme edit similarity in [0.0, 1.0]."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    # Fast length lower-bound prune
    if min(la, lb) / max(la, lb) < 0.42:
        return 0.0

    prev = [0.0] * (lb + 1)
    for j in range(1, lb + 1):
        prev[j] = prev[j - 1] + _ins_del_cost(b[j - 1], j - 1, lb)

    for i in range(1, la + 1):
        ai = a[i - 1]
        del_c = _ins_del_cost(ai, i - 1, la)
        curr = [prev[0] + del_c] + [0.0] * lb
        for j in range(1, lb + 1):
            bj = b[j - 1]
            ins_c = _ins_del_cost(bj, j - 1, lb)
            sub_c = _sub_cost(ai, bj)
            curr[j] = min(
                prev[j] + del_c,
                curr[j - 1] + ins_c,
                prev[j - 1] + sub_c,
            )
        prev = curr

    dist = prev[lb]
    denom = max(la, lb)
    sim = max(0.0, 1.0 - dist / denom)

    # Onset compatibility check: penalize unrelated initial consonant classes
    oa = _ONSET_CLASS.get(a[0], a[0])
    ob = _ONSET_CLASS.get(b[0], b[0])
    if oa != ob:
        # Allow soft penalty only for close consonant pairs (e.g., H vs VOW)
        if not ({"ASP", "VOW"} == {oa, ob}):
            sim = max(0.0, sim - 0.14)
    return sim


@lru_cache(maxsize=8192)
def char_similarity(a: str, b: str) -> float:
    """Normalized character Levenshtein similarity in [0.0, 1.0] on ASCII-folded strings."""
    sa = re.sub(r"[^a-z0-9]", "", ascii_fold(a))
    sb = re.sub(r"[^a-z0-9]", "", ascii_fold(b))
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    la, lb = len(sa), len(sb)
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        ch_a = sa[i - 1]
        curr = [i] + [0] * lb
        for j in range(1, lb + 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ch_a != sb[j - 1]))
        prev = curr
    return max(0.0, 1.0 - prev[lb] / max(la, lb))


# ---------------------------------------------------------------------------
# Morphological Stemmer (lightweight, deterministic, zero dependencies)
# ---------------------------------------------------------------------------

def simple_stem(word: str) -> str:
    """Deterministic English singular/plural noun stemmer for category/account matching."""
    w = ascii_fold(word).strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith(("ches", "shes", "sses", "xes", "zes")) and len(w) > 5:
        return w[:-2]
    if w.endswith("s") and not w.endswith(("ss", "us", "is", "ics")):
        return w[:-1]
    return w


# ---------------------------------------------------------------------------
# Compiled Ontology Index & Resolver
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _EntityEntry:
    canonical: str
    entity_type: str  # "merchant" | "category" | "account" | "recurring_payee" | "period"
    folded: str
    compact: str
    tokens: tuple[str, ...]
    stem: str
    phonemes: tuple[tuple[str, ...], ...]
    coarse_codes: frozenset[str]
    is_ing_form: bool
    ing_stem: str


@dataclass(frozen=True)
class _TokSpan:
    raw: str
    low: str
    folded: str
    start: int
    end: int


_TOKEN_RE = re.compile(r"[A-Za-z0-9À-ÖØ-öø-ÿ&]+(?:'[A-Za-z]+)?")


def _tokenize_with_spans(text: str) -> list[_TokSpan]:
    out: list[_TokSpan] = []
    for m in _TOKEN_RE.finditer(text):
        raw = m.group(0)
        low = raw.lower()
        folded = ascii_fold(low)
        out.append(_TokSpan(raw=raw, low=low, folded=folded, start=m.start(), end=m.end()))
    return out


class LedgerResolver:
    """Fast, algorithmic ledger-grounded entity resolver (<1 ms/turn on CPU)."""

    def __init__(
        self,
        ontology: LedgerOntology | Mapping[str, Sequence[str]],
        *,
        auto_threshold: float = 0.75,
        common_word_threshold: float = 0.75,
        confirm_threshold: float = 0.67,
        min_margin: float = 0.06,
    ) -> None:
        if not isinstance(ontology, LedgerOntology):
            ontology = LedgerOntology.from_dict(ontology)
        self.ontology = ontology
        self.auto_threshold = auto_threshold
        self.common_word_threshold = common_word_threshold
        self.confirm_threshold = confirm_threshold
        self.min_margin = min_margin

        self._entries: list[_EntityEntry] = []
        self._exact_folded: dict[str, _EntityEntry] = {}
        self._exact_compact: dict[str, _EntityEntry] = {}
        self._stem_index: dict[str, list[_EntityEntry]] = {}
        self._ing_stem_index: dict[str, _EntityEntry] = {}

        self._compile()

    def _compile(self) -> None:
        buckets = (
            ("merchant", self.ontology.merchants),
            ("recurring_payee", self.ontology.recurring_payees),
            ("account", self.ontology.accounts),
            ("category", self.ontology.categories),
            ("period", self.ontology.periods),
        )
        seen_keys: set[tuple[str, str]] = set()
        for etype, items in buckets:
            for raw in items:
                canon = (raw or "").strip()
                if not canon:
                    continue
                folded = ascii_fold(canon)
                if (etype, folded) in seen_keys:
                    continue
                seen_keys.add((etype, folded))

                toks = tuple(re.findall(r"[a-z0-9&]+", folded))
                compact = re.sub(r"[^a-z0-9]", "", folded)
                ph = phonetic_variants(canon)
                coarses = frozenset(c for v in ph if (c := coarse_skeleton(v)))
                stem = simple_stem(toks[0]) if len(toks) == 1 else ""
                is_ing = (
                    etype in ("account", "category")
                    and len(toks) == 1
                    and len(folded) >= 5
                    and folded.endswith("ing")
                )
                ing_stem = folded[:-3] if is_ing else ""

                entry = _EntityEntry(
                    canonical=canon,
                    entity_type=etype,
                    folded=folded,
                    compact=compact,
                    tokens=toks,
                    stem=stem,
                    phonemes=ph,
                    coarse_codes=coarses,
                    is_ing_form=is_ing,
                    ing_stem=ing_stem,
                )
                self._entries.append(entry)
                self._exact_folded.setdefault(folded, entry)
                if compact:
                    self._exact_compact.setdefault(compact, entry)
                if stem and etype in ("category", "account"):
                    self._stem_index.setdefault(stem, []).append(entry)
                if is_ing and ing_stem:
                    self._ing_stem_index.setdefault(ing_stem, entry)

        # Entities eligible for phonetic merchant/account/payee resolution
        self._phonetic_entries = [
            e for e in self._entries
            if e.entity_type in ("merchant", "recurring_payee", "account")
        ]
        # Categories also searchable if phonetically very close in category slots
        self._category_entries = [
            e for e in self._entries if e.entity_type == "category"
        ]
        # Fast onset-class inverted index for O(1) candidate pruning
        self._phonetic_by_onset: dict[str, list[_EntityEntry]] = {}
        self._category_by_onset: dict[str, list[_EntityEntry]] = {}
        for e in self._phonetic_entries:
            onsets = {_ONSET_CLASS.get(p[0], p[0]) for p in e.phonemes if p}
            for oc in onsets:
                self._phonetic_by_onset.setdefault(oc, []).append(e)
        for e in self._category_entries:
            onsets = {_ONSET_CLASS.get(p[0], p[0]) for p in e.phonemes if p}
            for oc in onsets:
                self._category_by_onset.setdefault(oc, []).append(e)

    # -----------------------------------------------------------------------
    # Scoring & Context Analysis
    # -----------------------------------------------------------------------

    def _is_protected_token(self, tok: _TokSpan) -> bool:
        f = tok.folded.replace("'", "")
        if not f:
            return True
        if f.isdigit() or re.fullmatch(r"\d+(?:[.,]\d+)?", f):
            return True
        if f in NUMBER_WORDS or f in CURRENCY_WORDS or f in TIME_WORDS:
            return True
        if f in PROTECTED_STOPWORDS:
            return True
        return False

    def _context_strength(
        self,
        text: str,
        tokens: list[_TokSpan],
        i: int,
        j: int,
        *,
        has_fin: bool,
        resolved_indices: set[int] | None = None,
    ) -> str:
        """Classify entity slot context for tokens[i:j]: 'strong' | 'medium' | 'none'."""
        n = len(tokens)
        prev1 = tokens[i - 1].folded if i >= 1 else ""
        prev2 = tokens[i - 2].folded if i >= 2 else ""
        next1 = tokens[j].folded if j < n else ""

        # Block protected English idioms like "at all", "in total", "net worth"
        if prev1 and (prev1, tokens[i].folded) in PROTECTED_BIGRAMS:
            return "none"
        if next1 and (tokens[j - 1].folded, next1) in PROTECTED_BIGRAMS:
            return "none"

        # Block common words in non-merchant grammatical collocations
        if j - i == 1:
            w = tokens[i].folded
            if w in NON_MERCHANT_RIGHT_COLLOCATIONS and next1 in NON_MERCHANT_RIGHT_COLLOCATIONS[w]:
                return "none"
            # "a little", "a river", "the railway station"
            if w in COMMON_ENGLISH_WORDS and prev1 in ("a", "an"):
                return "none"
            if w in ("river", "railway") and prev1 == "the":
                return "none"

        # 1. Utterance-initial ledger shorthand or short entity reply
        # e.g. "Rewe", "Natto seventeen euros groceries"
        if i == 0:
            if n <= 3:
                return "strong"
            if j < n and (
                tokens[j].folded.isdigit()
                or tokens[j].folded in NUMBER_WORDS
                or tokens[j].folded in CURRENCY_WORDS
            ):
                return "strong"

        # 2. Direct strong preposition: "at <X>", "from <X>", "via <X>"
        if prev1 in STRONG_PREPS:
            return "strong"

        # 3. Direct financial verb: "paid <X>", "cancel <X>", "check <X>"
        if prev1 in MERCHANT_VERBS:
            return "strong"

        # 4. Medium preposition ("for/on/to/in/under/with <X>")
        if prev1 in MEDIUM_PREPS:
            for k in range(max(0, i - 7), i):
                tf = tokens[k].folded
                if tf in MERCHANT_VERBS or tf in CURRENCY_WORDS or tf in NUMBER_WORDS or tf.isdigit():
                    return "strong"
            return "medium"

        # 5. Possessive + account/category head: "my <X> account/budget/stocks"
        if prev1 == "my":
            if next1 in ACCOUNT_FOLLOWERS:
                return "strong"
            return "medium"
        if prev2 in ("from", "to", "in", "on", "at") and prev1 in ("my", "the"):
            if next1 in ACCOUNT_FOLLOWERS:
                return "strong"
            if tokens[i].folded not in COMMON_ENGLISH_WORDS:
                return "medium"

        # 6. Contrast / correction / list clause:
        # "not <X>", "it was <X>", "was <X>", "mean <X>", "or <X>"
        if prev1 in CONTRAST_PRECEDERS and has_fin:
            if prev1 == "was" and prev2 in ("it", "that", "this"):
                return "strong"
            if prev1 in ("not", "mean", "meant", "or"):
                return "strong"
            return "medium"

        # 7. Comma-separated entity list continuation: "at Rewe, Liddle, or NATO"
        if i >= 1 and "," in text[tokens[i - 1].end : tokens[i].start]:
            if (resolved_indices and (i - 1) in resolved_indices) or tokens[i - 1].folded in self._exact_folded:
                return "strong"

        # 8. Trailing account head without possessive: "<X> account"
        if next1 in ("account", "accounts", "card", "subscription", "subscriptions"):
            return "strong"

        return "none"

    def _score_candidate(
        self,
        span_text: str,
        span_ph: tuple[tuple[str, ...], ...],
        span_coarse: frozenset[str],
        entry: _EntityEntry,
        *,
        is_common_word: bool,
        alt_hits: set[str],
    ) -> float:
        """Compute calibrated multi-signal similarity score in [0.0, 1.0]."""
        compact_span = re.sub(r"[^a-z0-9]", "", ascii_fold(span_text))
        if not compact_span or not entry.compact:
            return 0.0

        # Exact normalized match
        if compact_span == entry.compact:
            return 1.0

        # Guard extreme length mismatch (unless acronym expansion matches via phoneme length)
        c_ratio = min(len(compact_span), len(entry.compact)) / max(len(compact_span), len(entry.compact))
        best_p = 0.0
        best_p_ratio = 0.0
        for sp in span_ph:
            for ep in entry.phonemes:
                if not sp or not ep:
                    continue
                pr = min(len(sp), len(ep)) / max(len(sp), len(ep))
                if pr < 0.45:
                    continue
                ps = phoneme_similarity(sp, ep)
                if ps > best_p:
                    best_p = ps
                    best_p_ratio = pr

        if best_p < 0.62:
            return 0.0
        if c_ratio < 0.42 and best_p_ratio < 0.65:
            return 0.0

        c_sim = char_similarity(compact_span, entry.compact)
        # For acronyms (e.g. DM vs Diem, N26 vs N twenty six), rely primarily on phonemes
        if len(entry.compact) <= 3 and best_p >= 0.88:
            c_sim = max(c_sim, best_p * 0.90)

        len_compat = best_p_ratio

        # ASR operates in acoustic/phonetic space: weight phoneme similarity
        # strongly so cross-lingual spellings (Rewe <-> Rabi/Reveille/railway,
        # Lidl <-> leder) aren't crushed by orthographic differences.
        score = 0.85 * best_p + 0.07 * c_sim + 0.08 * len_compat

        # Coarse articulatory skeleton match bonus
        if span_coarse and (span_coarse & entry.coarse_codes):
            score += 0.04

        # Common English word prior penalty (requires stronger phonetic match)
        if is_common_word:
            score -= 0.025

        # Bounded N-best / alternative corroboration boost (never invents from scratch)
        if entry.folded in alt_hits and best_p >= 0.70:
            score += 0.06

        return max(0.0, min(1.0, score))

    def _extract_alt_hits(self, alternatives: Sequence[str] | None) -> set[str]:
        """Find ontology entities directly present (or very close) in N-best/partials."""
        if not alternatives:
            return set()
        hits: set[str] = set()
        for alt in alternatives:
            if not alt:
                continue
            af = " " + re.sub(r"[^a-z0-9 ]+", " ", ascii_fold(alt)) + " "
            for entry in self._entries:
                if f" {entry.folded} " in af:
                    hits.add(entry.folded)
        return hits

    # -----------------------------------------------------------------------
    # Main Resolution Pipeline
    # -----------------------------------------------------------------------

    def resolve(
        self,
        transcript: str,
        alternatives: Sequence[str] | None = None,
    ) -> ResolveResult:
        """Resolve garbled ledger entities and morphological/boundary slips."""
        t0 = time.perf_counter()
        text = transcript or ""
        tokens = _tokenize_with_spans(text)
        n = len(tokens)
        if n == 0 or not self._entries:
            dt = (time.perf_counter() - t0) * 1000.0
            return ResolveResult(
                original_text=text,
                resolved_text=text,
                resolutions=(),
                confirm_candidates=(),
                latency_ms=round(dt, 3),
            )

        alt_hits = self._extract_alt_hits(alternatives)
        has_fin = any(
            t.folded in MERCHANT_VERBS
            or t.folded in CURRENCY_WORDS
            or t.folded in STRONG_PREPS
            or t.folded in self._exact_folded
            for t in tokens
        )
        auto_res: list[Resolution] = []
        conf_res: list[Resolution] = []
        consumed: list[bool] = [False] * n
        resolved_indices: set[int] = set()

        # --- Pass 1: Algorithmic word-boundary & liaison recoveries ---
        i = 0
        while i < n:
            if consumed[i]:
                i += 1
                continue

            # 1a. "<stem> into" -> "<account/category-ing> to" (e.g. "from check into savings")
            if i + 1 < n and tokens[i + 1].folded == "into" and tokens[i].folded in self._ing_stem_index:
                prev1 = tokens[i - 1].folded if i >= 1 else ""
                prev2 = tokens[i - 2].folded if i >= 2 else ""
                next1 = tokens[i + 2].folded if i + 2 < n else ""
                next2 = tokens[i + 3].folded if i + 3 < n else ""

                is_verb_phrase = prev1 in VERB_AUX_PRECEDERS
                has_transfer_left = (
                    prev1 in ("from", "my", "the")
                    or (prev2 == "from" and prev1 in ("my", "the"))
                )
                has_account_right = (
                    next1 in self._exact_folded
                    or next1 in ACCOUNT_FOLLOWERS
                    or (next1 in ("my", "the") and (next2 in self._exact_folded or next2 in ACCOUNT_FOLLOWERS))
                )
                if not is_verb_phrase and (has_transfer_left or has_account_right):
                    entry = self._ing_stem_index[tokens[i].folded]
                    span_txt = text[tokens[i].start : tokens[i + 1].end]
                    replacement = f"{entry.canonical} to"
                    auto_res.append(Resolution(
                        span_text=span_txt,
                        start_char=tokens[i].start,
                        end_char=tokens[i + 1].end,
                        canonical=replacement,
                        entity_type=entry.entity_type,
                        score=0.95,
                        margin=1.0,
                        action="auto_resolve",
                        reason="boundary_ing_to",
                    ))
                    consumed[i] = consumed[i + 1] = True
                    i += 2
                    continue

            # 1b. Consonant-liaison "no t<X>" -> "not <Merchant>" (e.g. "no trave" -> "not Rewe")
            if (
                i + 1 < n
                and tokens[i].folded == "no"
                and tokens[i + 1].folded.startswith("t")
                and len(tokens[i + 1].folded) >= 4
                and tokens[i + 1].folded not in COMMON_ENGLISH_WORDS
                and not self._is_protected_token(tokens[i + 1])
                and tokens[i + 1].folded not in self._exact_folded
            ):
                stripped = tokens[i + 1].folded[1:]
                sp_ph = phonetic_variants(stripped)
                sp_coarse = frozenset(c for v in sp_ph if (c := coarse_skeleton(v)))
                scored = sorted(
                    (
                        (
                            self._score_candidate(
                                stripped, sp_ph, sp_coarse, e,
                                is_common_word=False, alt_hits=alt_hits,
                            ),
                            e,
                        )
                        for e in self._phonetic_entries
                    ),
                    key=lambda x: x[0],
                    reverse=True,
                )
                if scored and scored[0][0] >= 0.84:
                    top_s, top_e = scored[0]
                    sec_s = scored[1][0] if len(scored) > 1 else 0.0
                    margin = top_s - sec_s
                    if margin >= self.min_margin:
                        span_txt = text[tokens[i].start : tokens[i + 1].end]
                        auto_res.append(Resolution(
                            span_text=span_txt,
                            start_char=tokens[i].start,
                            end_char=tokens[i + 1].end,
                            canonical=f"not {top_e.canonical}",
                            entity_type=top_e.entity_type,
                            score=round(top_s, 4),
                            margin=round(margin, 4),
                            action="auto_resolve",
                            reason="liaison_not",
                        ))
                        consumed[i] = consumed[i + 1] = True
                        i += 2
                        continue

            # 1c. Fused preposition "<X>in(e) <Month>" -> "<Merchant> in <Month>"
            # (e.g. "at Ravine October" -> "at Rewe in October")
            if (
                i + 1 < n
                and tokens[i + 1].folded in MONTH_WORDS
                and tokens[i].folded.endswith(("in", "ine"))
                and len(tokens[i].folded) >= 5
                and not self._is_protected_token(tokens[i])
                and tokens[i].folded not in self._exact_folded
                and self._context_strength(text, tokens, i, i + 1, has_fin=has_fin) == "strong"
            ):
                base_tok = tokens[i].folded[:-3] + "e" if tokens[i].folded.endswith("ine") else tokens[i].folded[:-2]
                sp_ph = phonetic_variants(base_tok)
                sp_coarse = frozenset(c for v in sp_ph if (c := coarse_skeleton(v)))
                scored = sorted(
                    (
                        (
                            self._score_candidate(
                                base_tok, sp_ph, sp_coarse, e,
                                is_common_word=False, alt_hits=alt_hits,
                            ),
                            e,
                        )
                        for e in self._phonetic_entries
                    ),
                    key=lambda x: x[0],
                    reverse=True,
                )
                if scored and scored[0][0] >= 0.84:
                    top_s, top_e = scored[0]
                    sec_s = scored[1][0] if len(scored) > 1 else 0.0
                    margin = top_s - sec_s
                    if margin >= self.min_margin:
                        span_txt = text[tokens[i].start : tokens[i].end]
                        auto_res.append(Resolution(
                            span_text=span_txt,
                            start_char=tokens[i].start,
                            end_char=tokens[i].end,
                            canonical=f"{top_e.canonical} in",
                            entity_type=top_e.entity_type,
                            score=round(top_s, 4),
                            margin=round(margin, 4),
                            action="auto_resolve",
                            reason="liaison_in_month",
                        ))
                        consumed[i] = True
                        i += 1
                        continue

            i += 1

        # --- Pass 2: Morphological/stem & compound prefix normalization for categories & accounts ---
        for i in range(n):
            if consumed[i]:
                continue
            tok = tokens[i]
            if tok.folded in self._exact_folded:
                continue
            if self._is_protected_token(tok):
                continue
            # 2a. Compound prefix split: e.g. "overbudget" -> "over budget", "underbudget" -> "under budget"
            # when the suffix exact-matches an ontology category (len >= 4).
            split_done = False
            for pref in ("over", "under"):
                if tok.folded.startswith(pref) and len(tok.folded) >= len(pref) + 4:
                    suf = tok.folded[len(pref) :]
                    suf_entry = self._exact_folded.get(suf)
                    if suf_entry is not None and suf_entry.entity_type == "category":
                        auto_res.append(Resolution(
                            span_text=tok.raw,
                            start_char=tok.start,
                            end_char=tok.end,
                            canonical=f"{pref} {suf_entry.canonical}",
                            entity_type=suf_entry.entity_type,
                            score=0.97,
                            margin=1.0,
                            action="auto_resolve",
                            reason="boundary_prefix_split",
                        ))
                        consumed[i] = True
                        split_done = True
                        break
            if split_done:
                continue

            stem = simple_stem(tok.folded)
            cands = self._stem_index.get(stem)
            if not cands:
                continue
            # Require at least medium context (e.g. "on book", "my grocery", "for restaurant")
            # and never trigger verb collocations like "book a flight"
            ctx = self._context_strength(text, tokens, i, i + 1, has_fin=has_fin)
            next1 = tokens[i + 1].folded if i + 1 < n else ""
            if ctx == "none" and next1 not in ACCOUNT_FOLLOWERS:
                continue
            if tok.folded in NON_MERCHANT_RIGHT_COLLOCATIONS and next1 in NON_MERCHANT_RIGHT_COLLOCATIONS[tok.folded]:
                continue
            prev1 = tokens[i - 1].folded if i >= 1 else ""
            if tok.folded == "book" and prev1 in VERB_AUX_PRECEDERS:
                continue
            # Only auto-resolve when stem maps unambiguously to one category/account
            if len(cands) == 1:
                entry = cands[0]
                if entry.folded != tok.folded:
                    auto_res.append(Resolution(
                        span_text=tok.raw,
                        start_char=tok.start,
                        end_char=tok.end,
                        canonical=entry.canonical,
                        entity_type=entry.entity_type,
                        score=0.96,
                        margin=1.0,
                        action="auto_resolve",
                        reason="morphological",
                    ))
                    consumed[i] = True

        # --- Pass 3: Context-gated phonetic entity recovery (3-gram, 2-gram, 1-gram) ---
        i = 0
        while i < n:
            if consumed[i]:
                i += 1
                continue

            # If single token already exact-matches a merchant/account/payee, protect it
            # (keep checking multi-word spans if it only matched a category like "bakery"
            # so "Bakery Muller" can still resolve to "Bäckerei Müller"!)
            tok_exact = self._exact_folded.get(tokens[i].folded)
            if tok_exact is not None and tok_exact.entity_type in ("merchant", "recurring_payee", "account"):
                i += 1
                continue

            # Fast O(1) skip for protected tokens unless they can start an
            # alphanumeric/acronym multi-word span (e.g. "N twenty six", "H and M")
            f0 = tokens[i].folded
            if self._is_protected_token(tokens[i]) and not (len(f0) <= 2 and f0.isalpha()):
                i += 1
                continue

            best_span_choice: tuple[int, float, float, _EntityEntry, str, str] | None = None
            # Tuple: (end_idx, top_score, margin, entry, action, reason)

            for width in (3, 2, 1):
                j = i + width
                if j > n or any(consumed[k] for k in range(i, j)):
                    continue
                if width == 1 and tok_exact is not None:
                    continue

                span_toks = tokens[i:j]
                # Multi-token span validation:
                # Never start or end on a preposition/currency/time word,
                # and never swallow numbers/currencies/time words unless matching
                # an alphanumeric entity (like "N twenty six" -> "N26").
                if width == 1:
                    if self._is_protected_token(span_toks[0]):
                        continue
                else:
                    # First token cannot be a stopword/prep/currency/time/number word
                    if span_toks[0].folded in ALL_PREPS | CURRENCY_WORDS | TIME_WORDS | NUMBER_WORDS:
                        continue
                    if span_toks[-1].folded in ALL_PREPS | CURRENCY_WORDS | TIME_WORDS:
                        continue
                    full_folded = " ".join(t.folded for t in span_toks)
                    if full_folded in self._exact_folded:
                        continue
                    # Don't span across sentence-ending punctuation (., ?, !, ;, ,)
                    between = text[span_toks[0].start : span_toks[-1].end]
                    if any(p in between for p in (".", "?", "!", ";", ",")):
                        continue
                    # Allow inner "and" (e.g. "H and M") or number words after single letter (e.g. "N twenty six")
                    is_alnum_like = (
                        len(span_toks[0].folded) <= 2
                        and span_toks[0].folded.isalpha()
                        and all(t.folded in NUMBER_WORDS or t.folded.isdigit() for t in span_toks[1:])
                    )
                    is_and_acronym = (
                        width == 3
                        and len(span_toks[0].folded) == 1
                        and span_toks[1].folded == "and"
                        and len(span_toks[2].folded) == 1
                    )
                    # Leading single-vowel ASR split before an uncommon syllable in a financial slot
                    # (e.g. "at a deca" -> "Edeka", "at a ral" -> "Aral"), never firing on protected nouns.
                    is_vowel_split = (
                        width == 2
                        and span_toks[0].folded in ("a", "e", "i", "o", "u")
                        and not self._is_protected_token(span_toks[1])
                        and span_toks[1].folded not in self._exact_folded
                        and len(span_toks[1].folded) >= 3
                        and i > 0
                        and tokens[i - 1].folded in ("at", "from", "to", "for", "on", "in")
                    )
                    if not is_alnum_like and not is_and_acronym and not is_vowel_split:
                        # First token must be non-protected; trailing token may be a short
                        # split syllable like "way" in "Ray Way", but never a prep/verb/pronoun/number
                        if self._is_protected_token(span_toks[0]):
                            continue
                        if any(
                            t.folded in ALL_PREPS | CURRENCY_WORDS | TIME_WORDS | NUMBER_WORDS | MERCHANT_VERBS | VERB_AUX_PRECEDERS
                            or t.folded.isdigit()
                            for t in span_toks[1:]
                        ):
                            continue
                        # Don't merge tokens if any already exact-matches a merchant/account
                        if any(
                            (e := self._exact_folded.get(t.folded)) is not None
                            and e.entity_type in ("merchant", "recurring_payee", "account")
                            for t in span_toks
                        ):
                            continue

                ctx = self._context_strength(text, tokens, i, j, has_fin=has_fin, resolved_indices=resolved_indices)
                if ctx == "none":
                    continue

                span_raw = text[span_toks[0].start : span_toks[-1].end]
                span_folded = " ".join(t.folded for t in span_toks)
                span_compact = re.sub(r"[^a-z0-9]", "", span_folded)
                if len(span_compact) < 2:
                    continue

                # Check exact compact match (e.g. "chat gpt" -> "ChatGPT", "media markt" -> "MediaMarkt")
                if span_compact in self._exact_compact:
                    entry = self._exact_compact[span_compact]
                    if entry.folded != span_folded:
                        best_span_choice = (j, 0.99, 1.0, entry, "auto_resolve", "boundary_merge")
                        break

                span_ph, span_coarse, span_onsets = phonetic_profile(span_raw)
                if not span_ph:
                    continue
                is_common = (
                    width == 1 and span_toks[0].folded in COMMON_ENGLISH_WORDS
                ) or (
                    width > 1 and all(t.folded in COMMON_ENGLISH_WORDS for t in span_toks)
                )

                # Fast onset-indexed candidate pool (merchants, recurring_payees, accounts only;
                # categories are handled via exact morphological stem matching in Pass 2 so
                # distinct English words like "snacks" never collide with "stocks").
                seen_ids: set[int] = set()
                pool: list[_EntityEntry] = []
                for oc in span_onsets:
                    for e in self._phonetic_by_onset.get(oc, ()):
                        eid = id(e)
                        if eid not in seen_ids:
                            seen_ids.add(eid)
                            pool.append(e)
                if not pool:
                    continue

                scored: list[tuple[float, _EntityEntry]] = []
                for entry in pool:
                    s = self._score_candidate(
                        span_raw, span_ph, span_coarse, entry,
                        is_common_word=is_common, alt_hits=alt_hits,
                    )
                    if s >= self.confirm_threshold:
                        scored.append((s, entry))

                if not scored:
                    continue
                scored.sort(key=lambda x: x[0], reverse=True)
                top_s, top_e = scored[0]
                # Second distinct canonical entity score for margin check
                sec_s = 0.0
                for s_val, e_val in scored[1:]:
                    if e_val.folded != top_e.folded:
                        sec_s = s_val
                        break
                margin = top_s - sec_s

                # Threshold selection based on context strength & common-word prior
                req_thresh = self.common_word_threshold if is_common else self.auto_threshold
                if ctx == "medium":
                    req_thresh += 0.05  # Stricter in weaker context
                if width > 1 and len(top_e.tokens) == 1 and not re.search(r"\d|&", top_e.canonical):
                    # Split single-word merchant like "Ray Way" -> "Rewe" needs very high confidence
                    req_thresh = max(req_thresh, 0.82)

                if top_s >= req_thresh and margin >= self.min_margin:
                    action = "auto_resolve"
                    reason = "phonetic_nbest" if top_e.folded in alt_hits else "phonetic_context"
                elif top_s >= self.confirm_threshold and ctx == "strong" and not is_common:
                    action = "confirm_candidate"
                    reason = "ambiguous_margin" if margin < self.min_margin else "borderline_phonetic"
                else:
                    continue

                # Prefer auto_resolve over confirm_candidate, and longer span if score is competitive
                if best_span_choice is None:
                    best_span_choice = (j, top_s, margin, top_e, action, reason)
                else:
                    prev_j, prev_s, _, _, prev_act, _ = best_span_choice
                    if action == "auto_resolve" and prev_act != "auto_resolve":
                        best_span_choice = (j, top_s, margin, top_e, action, reason)
                    elif action == prev_act and top_s > prev_s + 0.03:
                        best_span_choice = (j, top_s, margin, top_e, action, reason)

            if best_span_choice is not None:
                end_j, top_s, margin, top_e, action, reason = best_span_choice
                span_txt = text[tokens[i].start : tokens[end_j - 1].end]
                res = Resolution(
                    span_text=span_txt,
                    start_char=tokens[i].start,
                    end_char=tokens[end_j - 1].end,
                    canonical=top_e.canonical,
                    entity_type=top_e.entity_type,
                    score=round(top_s, 4),
                    margin=round(margin, 4),
                    action=action,
                    reason=reason,
                )
                if action == "auto_resolve":
                    auto_res.append(res)
                    for k in range(i, end_j):
                        consumed[k] = True
                        resolved_indices.add(k)
                    i = end_j
                    continue
                else:
                    conf_res.append(res)

            i += 1

        # Apply non-overlapping auto_resolve edits from left to right
        auto_res.sort(key=lambda r: r.start_char)
        parts: list[str] = []
        cursor = 0
        applied: list[Resolution] = []
        for r in auto_res:
            if r.start_char < cursor:
                continue
            parts.append(text[cursor : r.start_char])
            parts.append(r.canonical)
            cursor = r.end_char
            applied.append(r)
        parts.append(text[cursor:])
        resolved_text = "".join(parts)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return ResolveResult(
            original_text=text,
            resolved_text=resolved_text,
            resolutions=tuple(applied),
            confirm_candidates=tuple(conf_res),
            latency_ms=round(dt_ms, 3),
        )


def resolve_transcript(
    transcript: str,
    ontology: LedgerOntology | Mapping[str, Sequence[str]],
    alternatives: Sequence[str] | None = None,
    **kwargs: Any,
) -> ResolveResult:
    """Convenience wrapper compiling ontology and resolving a single transcript."""
    return LedgerResolver(ontology, **kwargs).resolve(transcript, alternatives=alternatives)
