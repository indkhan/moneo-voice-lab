"""Frozen fixture and expected amounts for a synthetic software replay."""

LEDGER = {
    (0, "May", "groceries"): (12531, 650),
    (0, "May", "dining"): (7820, 1150),
    (0, "May", "fuel"): (4612, 850),
    (0, "May", "transport"): (3580, 780),
    (0, "May", "rent"): (92000, 900),
    (0, "June", "groceries"): (11219, 750),
    (0, "June", "dining"): (6590, 1230),
    (1, "May", "groceries"): (13201, 650),
    (1, "May", "dining"): (7999, 1150),
}


def request(label, *members, period="May"):
    return {"kind": "request", "label": label, "slots": {
        "members": members, "category": label, "period": period}}


def correct(label, *members):
    return {"kind": "correct", "ref": label, "changes": {"members": members}}


DEV = {
    "single": ([(0, request("rent", "rent"))], {"rent": (1, "May", 92000, 0)}),
}


# Each expected tuple is (revision, period, integer cents, effective endpoint ms).
# Fixtures deliberately put all revisions before any amount can have played.
EVAL = {
    "stable_join": (
        [(0, request("food", "groceries", "dining")), (410, request("rent", "rent"))],
        {"food": (1, "May", 20351, 0), "rent": (1, "May", 92000, 410)},
    ),
    "same_input_in_flight": (
        [(0, request("food", "groceries", "dining")), (200, request("rent", "rent")),
         (450, correct("food", "groceries", "fuel"))],
        {"food": (2, "May", 17143, 450), "rent": (1, "May", 92000, 200)},
    ),
    "completed_input_retained": (
        [(0, request("food", "groceries", "dining")),
         (1000, correct("food", "groceries", "transport", "fuel"))],
        {"food": (2, "May", 20723, 1000)},
    ),
    "ledger_invalidates_both": (
        [(0, request("food", "groceries", "dining")), (500, {"kind": "ledger"})],
        {"food": (1, "May", 21200, 0)},
    ),
    "no_shared_inputs": (
        [(0, request("food", "groceries", "dining", period="June")),
         (450, correct("food", "fuel", "transport"))],
        {"food": (2, "June", 7792, 450)},
    ),
    "cancellation_during_join": (
        [(0, request("food", "groceries", "dining")), (200, request("rent", "rent")),
         (550, {"kind": "cancel", "ref": "food"})],
        {"rent": (1, "May", 92000, 200)},
    ),
    "floor_take_during_delivery": (
        [(0, request("food", "groceries", "dining")), (150, request("rent", "rent")),
         (2100, {"kind": "barge", "duration": 650})],
        {"food": (1, "May", 20351, 0), "rent": (1, "May", 92000, 150)},
    ),
}

LEDGER.update({(0, "June", "fuel"): (4101, 880), (0, "June", "transport"): (3691, 930)})

SPEEDS = (0.8, 1.0, 1.5)
