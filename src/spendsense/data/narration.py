"""Render realistic, noisy bank-statement narrations.

Narration formats mimic what Indian banks print for each payment rail (UPI, card POS,
e-commerce, net-banking bill-pay, NACH autopay, NEFT/IMPS, ATM). On top of the template,
the merchant token is corrupted the way real statements corrupt it: truncation to a
fixed field width, dropped vowels, typos, glued words, legal-entity suffixes, store codes.
"""

from __future__ import annotations

import random
import string

from spendsense.data.catalog import (
    BANKS,
    CITY_ALIASES,
    P2P_NOTES,
    RENT_NOTES,
    UPI_NOTES,
    VPA_HANDLES,
)

LEGAL_SUFFIXES = ("PVT LTD", "PRIVATE LIMITED", "PRIVATE LIMI", "LTD", "LIMITED", "INDIA",
                  "IN", "PVT", "P LTD", "INDIA PVT LTD", "RETAIL", "SERVICES")
VOWELS = set("AEIOU")


# ---------------------------------------------------------------------------------------
# token-level noise
# ---------------------------------------------------------------------------------------
def _typo(s: str, rng: random.Random) -> str:
    if len(s) < 4:
        return s
    i = rng.randrange(1, len(s) - 1)
    op = rng.random()
    if op < 0.3:  # deletion
        return s[:i] + s[i + 1 :]
    if op < 0.6:  # transposition
        return s[: i - 1] + s[i] + s[i - 1] + s[i + 1 :]
    if op < 0.85:  # substitution (keyboard-ish)
        return s[:i] + rng.choice(string.ascii_uppercase) + s[i + 1 :]
    return s[:i] + s[i] + s[i:]  # duplication


def _drop_vowels(s: str, rng: random.Random) -> str:
    words = s.split()
    j = rng.randrange(len(words))
    w = words[j]
    if len(w) > 4:
        words[j] = w[0] + "".join(c for c in w[1:] if c not in VOWELS)
    return " ".join(words)


def noisify_merchant(name: str, rng: random.Random, city: str | None = None) -> str:
    s = name.upper()
    if rng.random() < 0.20:
        s = f"{s} {rng.choice(LEGAL_SUFFIXES)}"
    if rng.random() < 0.15 and city:
        s = f"{s} {rng.choice(CITY_ALIASES.get(city, (city,)))}"
    if rng.random() < 0.12:
        s = f"{s} {rng.choice(('#', 'STORE ', 'BR ', ''))}{rng.randint(1, 9999)}"
    if rng.random() < 0.10:
        s = _drop_vowels(s, rng)
    if rng.random() < 0.12:
        s = _typo(s, rng)
    if rng.random() < 0.10:
        s = s.replace(" ", "", rng.randint(1, 3))
    if rng.random() < 0.25:  # fixed-width field truncation
        s = s[: rng.randint(8, 22)].rstrip()
    r = rng.random()
    if r < 0.08:
        s = s.lower()
    elif r < 0.12:
        s = s.title()
    return s


# ---------------------------------------------------------------------------------------
# rail templates
# ---------------------------------------------------------------------------------------
def _ref(rng: random.Random, n: int = 12) -> str:
    return str(rng.randrange(10 ** (n - 1), 10**n))


def _vpa(name: str, rng: random.Random) -> str:
    base = "".join(c for c in name.lower() if c.isalnum())[: rng.randint(5, 12)] or "merchant"
    if rng.random() < 0.4:
        base += str(rng.randint(1, 999))
    return f"{base}@{rng.choice(VPA_HANDLES)}"


def _card(rng: random.Random) -> str:
    return f"{rng.choice(('4', '5', '6'))}{rng.randint(100, 999)}XXXXXXXX{rng.randint(1000, 9999)}"


def render(
    channel: str,
    display: str,
    rng: random.Random,
    *,
    style: int,
    city: str,
    kind: str = "merchant",  # merchant | person | rent_person | atm
) -> str:
    """Render one narration. ``style`` picks the user's bank format family (0-2)."""
    bank = rng.choice(BANKS)
    city_s = rng.choice(CITY_ALIASES.get(city, (city,)))

    if channel == "ATM":
        area = f"{city_s} {rng.choice(('MAIN RD', 'STN RD', 'MKT', 'SEC ' + str(rng.randint(1, 60)), ''))}"
        return rng.choice((
            f"ATM WDL/{_ref(rng, 6)}/{bank} ATM {area}",
            f"NWD-{_card(rng)}-{bank}{rng.randint(1000, 9999)}-{area}",
            f"ATW-{_card(rng)}-{rng.choice(('S1', 'P3', 'E1'))}ANM{rng.randint(1000, 9999)}-{city_s}",
            f"CASH WDL {bank} {area} {_ref(rng, 6)}",
            "CASH WITHDRAWAL SELF",
        )).strip()

    if kind in ("person", "rent_person"):
        note = rng.choice(RENT_NOTES if kind == "rent_person" else P2P_NOTES)
        if channel == "NEFT_IMPS":
            return rng.choice((
                f"NEFT DR-{bank}0{rng.randint(100000, 999999)}-{display}-NETBANK, MUM-{_ref(rng, 16)}-{note}",
                f"IMPS/P2A/{_ref(rng)}/{display}/{bank}/{note}",
                f"MMT/IMPS/{_ref(rng)}/{note or 'IMPS'}/{display}/{bank}",
                f"TO TRANSFER-INB {display} {note}",
            )).strip()
        handle = _vpa(display, rng)
        return (
            f"UPI/DR/{_ref(rng)}/{display}/{bank}/{handle}/{note}",
            f"UPI-{display}-{handle}-{bank}0{rng.randint(100000, 999999)}-{_ref(rng)}-{note}",
            f"UPI/{_ref(rng)}/{note or 'UPI'}/{handle}/{bank}",  # name absent, only VPA
        )[style % 3]

    # merchant
    if channel == "UPI":
        handle = _vpa(display, rng)
        note = rng.choice(UPI_NOTES)
        return (
            f"UPI/DR/{_ref(rng)}/{display}/{bank}/{handle}/{note}",
            f"UPI-{display}-{handle}-{bank}0{rng.randint(100000, 999999)}-{_ref(rng)}-{note}",
            f"UPI/{_ref(rng)}/{note or 'UPI'}/{handle}/{bank}",
        )[style % 3]
    if channel == "POS":
        return rng.choice((
            f"POS {_card(rng)} {display}",
            f"POS {_card(rng)} {display} {city_s}",
            f"PCD/{_card(rng)[-4:]}/{display}/{city_s}",
            f"{display} {city_s} IN",
            f"ME DC SI {_card(rng)[-4:]} {display}",
        ))
    if channel == "CARD_ONLINE":
        return rng.choice((
            f"ECOM PUR/{display}/{_ref(rng, 10)}",
            f"{display}*{''.join(rng.choices(string.ascii_uppercase + string.digits, k=6))}",
            f"PG {display} {_ref(rng, 10)}",
            f"VPS/{display}/{city_s}/{_ref(rng, 8)}",
            f"IPAY/{display}/{_ref(rng, 9)}",
        ))
    if channel == "NETBANKING":
        return rng.choice((
            f"IB BILLPAY DR-{display}-{_ref(rng, 9)}",
            f"NB/{display}/{_ref(rng, 10)}",
            f"BIL/ONL/{_ref(rng, 9)}/{display}/{bank}",
            f"INB/{display}/{_ref(rng, 8)}",
        ))
    if channel == "AUTOPAY":
        return rng.choice((
            f"ACH D- {display}-{_ref(rng, 9)}",
            f"NACH DR {display} {_ref(rng, 10)}",
            f"SI {display} {_ref(rng, 6)}",
            f"ACH/{display}/{_ref(rng, 12)}",
            f"AUTOPAY {display} MANDATE {_ref(rng, 8)}",
        ))
    if channel == "NEFT_IMPS":
        return f"NEFT DR-{bank}0{rng.randint(100000, 999999)}-{display}-{_ref(rng, 16)}"
    raise ValueError(f"unknown channel {channel}")


def maybe_space_noise(s: str, rng: random.Random) -> str:
    if rng.random() < 0.05:
        s = s.replace("/", " / ", 1)
    if rng.random() < 0.05:
        s = "  ".join(s.split(" ", 1))
    return s
