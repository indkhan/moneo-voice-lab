"""Frozen protocol constants for expP: voices, texts, splits and paths. Changing any of these starts a new comparison."""
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
AUDIO = ROOT / "audio"
PRIVATE = AUDIO / "experiments" / "expP"
RIGHTNOW = AUDIO / "experiments" / "expM" / "hf" / "RightNowAI-duplex-v0"
RIGHTNOW_REVISION = "559402811c93894cdf7f4ddcebf7f5061bc61daa"
VOICE_CATALOG = ("gradium/phonon-voices", "da6c9ec0d47be8df5c87c730a3aa97187f3229c3")
RATE = 16_000

# Phonon's 25 ordinary English catalog voices. Character voices are excluded. The SAPI voices used by the
# expM probes (David, Zira) are never used for training, so that probe stays a new-voice check.
EN_VOICES = ["Zoey", "Juniper", "Everly", "Harper", "Hadley", "Delia", "Easton", "Micah", "Trevor", "Russell",
             "Preston", "Miles", "Maeve", "Freya", "Pippa", "Elodie-Rose", "Imogen", "Lottie", "Alfie", "Hugh",
             "Edwin", "Spencer", "Toby", "Teddy", "Bryony"]
DEV_VOICES = ["Hadley", "Miles", "Imogen", "Teddy", "Bryony"]
TRAIN_VOICES = [v for v in EN_VOICES if v not in DEV_VOICES]

# Backchannels and floor-takes. Some words also occur in the expM SAPI probe ("mm-hmm", "okay", "right",
# "yeah", "wait", "stop", "hold on"); its exact long floor-take "no, actually make it March" is excluded.
BACKCHANNELS = ["mm-hmm", "uh-huh", "yeah", "right", "okay", "I see", "mhm", "sure", "got it", "oh, okay", "yep",
                "alright", "makes sense", "uh huh, yeah", "okay, right"]
FLOOR_TAKES = ["wait", "hold on", "stop", "no, actually make it April", "sorry, that's wrong", "wait, which account?",
               "hang on a second", "no no, the other one", "can you repeat that", "actually, cancel that",
               "excuse me", "stop there", "one second", "hold on, that's not right", "no, I meant groceries",
               "wait, how much was that?"]

CATS = ["groceries", "restaurants", "transport", "rent", "electricity", "subscriptions", "travel", "clothing"]
MERCHANTS = ["Lidl", "Aldi", "Rewe", "Edeka", "the bakery", "the pharmacy", "the cinema", "the petrol station"]
PERIODS = ["last month", "this week", "since Monday", "in October", "this month", "yesterday"]
AMOUNTS = ["forty two euros and ten cents", "three hundred and eighteen euros", "seven euros fifty",
           "one thousand and twenty euros", "sixty one euros and five cents", "nineteen euros ninety nine",
           "two hundred and four euros", "eighty eight euros and forty cents", "twelve euros", "five hundred euros"]


def assistant_texts(seed=7, n=60):
    """Finance answers spoken by the assistant (own channel). Deterministic."""
    import random
    r = random.Random(seed)
    templates = [
        "Your {cat} spending {period} was {amt}, across {n} purchases.",
        "I have logged {amt} at {merchant} for {cat}.",
        "Your remaining budget for {cat} this month is {amt}.",
        "The largest payment {period} was {amt} at {merchant}.",
        "Your {cat} bill of {amt} is due on the fifteenth.",
        "Compared with the month before, {cat} went down to {amt}.",
        "You have {n} subscriptions, and together they cost {amt} a month.",
        "Since your last salary you have spent {amt}, mostly on {cat}.",
    ]
    out = []
    for _ in range(n):
        parts = [r.choice(templates).format(cat=r.choice(CATS), period=r.choice(PERIODS), amt=r.choice(AMOUNTS),
                                            merchant=r.choice(MERCHANTS), n=r.choice(["three", "five", "twelve"]))
                 for _ in range(r.choice([1, 2, 2, 3]))]
        out.append(" ".join(parts))
    return out


def sha(path, n=16):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


def git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def human_segments(split):
    """(id, wav path, start, end) for one contributor split of the private corpus. Names are never read."""
    m = json.loads((AUDIO / "manifest.json").read_text(encoding="utf-8"))
    out = []
    for rec in m["recordings"]:
        if rec["split"] != split:
            continue
        for s in rec["segments"]:
            if s.get("wav"):  # a pre-cut clip file: read it whole
                out.append((s["id"], AUDIO / s["wav"], 0, int(s["end"]) - int(s["start"])))
            else:
                out.append((s["id"], AUDIO / rec["wav"], int(s["start"]), int(s["end"])))
    return out
