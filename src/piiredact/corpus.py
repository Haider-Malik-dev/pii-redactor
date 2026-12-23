"""Seeded generator for a labelled synthetic corpus of insurance text.

Three kinds of document: customer emails, claim handler notes and quote
requests, for customers in Pakistan, the UK and the US. Gold spans are
recorded while the text is assembled, so their offsets are exact.

Everything is made up:

- people are random pairs from first-name and surname lists;
- UK phone numbers use Ofcom's ranges for drama (07700 900xxx, 020 7946 0xxx,
  0113 496 0xxx, 0161 496 0xxx), US numbers use 555-01xx;
- Pakistan has no published fictional range, so PK numbers use a 000 block
  (0301 000xxxx, 042 3000xxxx); they are random, not anyone's on purpose;
- card numbers are the networks' published test numbers;
- IBANs are the ISO 13616 registry examples or use the made-up bank code
  ZZZZ with correct check digits;
- SSNs and CNICs are random numbers that pass the structure checks;
- street names are invented (Quillwood Avenue, Brackenfold Close...);
  towns and Pakistani sectors are real, house numbers random.

Hard cases are mixed in on purpose and tagged per document: names that are
also English words (Will, Rose, Mark, Baker...), the same words used as
ordinary words, numbers shaped like phone numbers that aren't, dates near
birth-related words that aren't dates of birth, and card-like references
that fail the Luhn check.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from piiredact.checksums import luhn_valid
from piiredact.spans import Span

DEFAULT_SEED = 7
DEFAULT_DOCS = 300

# --- people -------------------------------------------------------------------

COMMON_WORD_FIRST = {
    "f": ["Rose", "Grace", "Hope", "Faith", "Joy", "Summer", "Dawn", "Amber", "Iris", "May"],
    "m": ["Will", "Mark", "Bill", "Miles", "Hunter", "Frank", "Guy", "Sonny"],
}
COMMON_WORD_LAST = [
    "Baker", "Mason", "Price", "Bell", "Hill", "Green", "Young", "Long",
    "Cook", "Wood", "Rich", "Hunter", "Fisher", "Moon", "Little", "Best",
]  # fmt: skip
COMMON_WORD_NAMES = {
    *COMMON_WORD_FIRST["f"],
    *COMMON_WORD_FIRST["m"],
    *COMMON_WORD_LAST,
}

FIRST = {
    "PK": {
        "f": ["Ayesha", "Fatima", "Hira", "Zainab", "Sana", "Noor", "Saba", "Mehwish", "Iqra",
              "Rabia", "Amna", "Maryam", "Kiran", "Sadia"],
        "m": ["Bilal", "Usman", "Hamza", "Imran", "Kamran", "Faisal", "Adnan", "Tariq", "Asad",
              "Junaid", "Omer", "Shahid", "Waqas", "Zeeshan"],
    },
    "UK": {
        "f": ["Charlotte", "Amelia", "Emily", "Sophie", "Lucy", "Olivia", "Hannah", "Chloe"],
        "m": ["Oliver", "George", "Harry", "Jack", "Thomas", "James", "Callum", "Rhys"],
    },
    "US": {
        "f": ["Jennifer", "Ashley", "Megan", "Kayla", "Brittany", "Lauren", "Tiffany", "Madison"],
        "m": ["Michael", "David", "Daniel", "Brandon", "Tyler", "Kevin", "Justin", "Marcus"],
    },
}  # fmt: skip
LAST = {
    "PK": ["Khan", "Ahmed", "Siddiqui", "Qureshi", "Malik", "Chaudhry", "Butt", "Sheikh", "Raza",
           "Hussain", "Javed", "Mirza", "Abbasi", "Rana", "Akhtar", "Baig", "Ansari", "Lodhi"],
    "UK": ["Thompson", "Walker", "Wright", "Robinson", "Hughes", "Edwards", "Clarke", "Turner",
           "Phillips", "Davies", "Evans", "Holloway"],
    "US": ["Johnson", "Martinez", "Garcia", "Anderson", "Taylor", "Lopez", "Nguyen", "Patel",
           "Rivera", "Ramirez", "Brooks", "Sullivan"],
}  # fmt: skip

# --- places -----------------------------------------------------------------------

STREETS = ["Hazelmere", "Quillwood", "Larkspur", "Brackenfold", "Fernleigh", "Thistledown",
           "Ashcombe", "Willowbank", "Kestrelmoor", "Marlpit", "Copperbeech", "Saxonbury",
           "Tamarind", "Orchardine", "Wrenfield", "Gorsedale"]  # fmt: skip
UK_SUFFIX = ["Road", "Lane", "Close", "Avenue", "Grove", "Crescent", "Drive", "Street", "Way",
             "Gardens"]  # fmt: skip
US_SUFFIX = ["Street", "Avenue", "Drive", "Boulevard", "Lane", "Court", "Road"]
UK_TOWNS = {"Leeds": "LS", "Manchester": "M", "Bristol": "BS", "Sheffield": "S",
            "Reading": "RG", "Leicester": "LE", "York": "YO"}  # fmt: skip
US_CITIES = [("Springfield", "IL"), ("Columbus", "OH"), ("Austin", "TX"), ("Portland", "OR"),
             ("Denver", "CO"), ("Raleigh", "NC"), ("Madison", "WI")]  # fmt: skip
CITIES = {
    "PK": ["Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad", "Multan"],
    "UK": list(UK_TOWNS),
    "US": [city for city, _ in US_CITIES],
}
GARAGES = [
    "Khan Motors", "Baker & Sons Bodyshop", "Crescent Auto Works", "Hill Street Garage",
    "Mason Panel Repairs", "Malik Autos", "Green Lane Motors", "Price Brothers Garage",
]  # fmt: skip
VEHICLES = ["Toyota Corolla", "Honda Civic", "Suzuki Alto", "Ford Focus", "Vauxhall Corsa",
            "Kia Sportage", "Hyundai Tucson", "Volkswagen Golf"]  # fmt: skip
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]  # fmt: skip

# --- numbers ------------------------------------------------------------------------

TEST_CARDS = [
    "4111111111111111", "4242424242424242", "4012888888881881", "4000056655665556",
    "5555555555554444", "5105105105105100", "2223003122003222", "6011111111111117",
    "6011000990139424", "3530111333300000", "3566002020360505", "378282246310005",
    "371449635398431",
]  # fmt: skip
REGISTRY_IBANS = ["GB82WEST12345698765432", "PK36SCBL0000001123456702", "DE89370400440532013000"]
US_AREAS = ["202", "312", "415", "617", "713", "305", "206", "512"]
PK_MOBILE = ["0300", "0301", "0312", "0321", "0333", "0345"]
PRODUCTS = {"MTR": "motor", "HOM": "home", "TRV": "travel", "HLT": "health", "LIF": "life"}


@dataclass
class Document:
    id: str
    kind: str
    region: str
    text: str
    entities: list[Span]
    # Text that looks like PII but isn't, labelled with a TRAP_KINDS key.
    # Redacting any of it counts against the redactor in the hard-case report.
    traps: list[Span] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "region": self.region,
            "text": self.text,
            "entities": [_span_json(s) for s in self.entities],
            "traps": [_span_json(s) for s in self.traps],
        }

    @classmethod
    def from_json(cls, data: dict) -> Document:
        return cls(
            id=str(data["id"]),
            kind=data.get("kind", ""),
            region=data.get("region", ""),
            text=data["text"],
            entities=[_span(e, "gold") for e in data["entities"]],
            traps=[_span(e, "trap") for e in data.get("traps", [])],
        )


def _span_json(span: Span) -> dict:
    return {"start": span.start, "end": span.end, "label": span.label}


def _span(data: dict, source: str) -> Span:
    return Span(data["start"], data["end"], data["label"], source=source)


# --- template rendering ------------------------------------------------------------------
# Templates use three kinds of slot:
#   {key}           plain value from the persona, not labelled
#   {LABEL:key}     a gold entity, e.g. {EMAIL:email}
#   {~KIND:key}     a trap, e.g. {~NUMBER:txn}; {~KIND=text} uses the literal text

_SLOT = re.compile(r"\{(?:(?P<trap>~)?(?P<label>[A-Z]+)(?P<op>[:=]))?(?P<key>[^{}]+)\}")

TRAP_KINDS = {
    "WORD": "first name used as a word (Will, Hope, Bill)",
    "ORG": "business name containing a surname",
    "NUMBER": "phone-shaped number that isn't a phone",
    "CARDLIKE": "16-digit reference that fails Luhn",
    "DATE": "date near a birth word that isn't a DOB",
    "REF": "reference outside the policy/claim formats",
}


class _Builder:
    """Appends template text, recording gold spans and trap spans as it goes."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.spans: list[Span] = []
        self.traps: list[Span] = []
        self.length = 0

    def _append(self, text: str) -> None:
        self.parts.append(text)
        self.length += len(text)

    def add(self, template: str, slots: dict[str, str]) -> None:
        pos = 0
        for m in _SLOT.finditer(template):
            self._append(template[pos : m.start()])
            key, label = m.group("key"), m.group("label")
            value = key if m.group("op") == "=" else slots[key]
            if label:
                span = Span(self.length, self.length + len(value), label, "gold")
                (self.traps if m.group("trap") else self.spans).append(span)
            self._append(value)
            pos = m.end()
        self._append(template[pos:])

    def text(self) -> str:
        return "".join(self.parts)


def _keys(template: str) -> set[str]:
    return {m.group("key") for m in _SLOT.finditer(template) if m.group("op") != "="}


def _is_hard(template: str) -> bool:
    return any(m.group("trap") for m in _SLOT.finditer(template))


def _pick(rng: random.Random, pool: list[str], slots: dict[str, str], plain: int, hard: int):
    """`plain` ordinary sentences and `hard` sentences with traps, shuffled together.

    Only templates whose slots are all available for this persona are used
    (a CNIC sentence needs a Pakistani customer, for example).
    """
    usable = [t for t in pool if _keys(t) <= slots.keys()]
    ordinary = [t for t in usable if not _is_hard(t)]
    tricky = [t for t in usable if _is_hard(t)]
    picked = rng.sample(ordinary, min(plain, len(ordinary)))
    picked += rng.sample(tricky, min(hard, len(tricky)))
    rng.shuffle(picked)
    return picked


# --- value generators ---------------------------------------------------------------------


def _format_date(rng: random.Random, year: int, month: int, day: int) -> str:
    style = rng.randrange(7)
    if style == 0:
        return f"{day:02d}/{month:02d}/{year}"
    if style == 1:
        return f"{day}/{month}/{year}"
    if style == 2:
        return f"{day:02d}-{month:02d}-{year}"
    if style == 3:
        return f"{year}-{month:02d}-{day:02d}"
    if style == 4:
        return f"{day} {MONTHS[month - 1]} {year}"
    if style == 5:
        return f"{MONTHS[month - 1]} {day}, {year}"
    return f"{day:02d}.{month:02d}.{year}"


def _date(rng: random.Random, first_year: int, last_year: int) -> str:
    return _format_date(
        rng, rng.randint(first_year, last_year), rng.randint(1, 12), rng.randint(1, 28)
    )


def _phone(rng: random.Random, region: str) -> str:
    if region == "UK":
        n = rng.randrange(1000)
        return rng.choice(
            [
                f"07700 900{n:03d}",
                f"+44 7700 900{n:03d}",
                f"07700900{n:03d}",
                f"020 7946 0{n:03d}",
                f"0113 496 0{n:03d}",
                f"+44 (0)161 496 0{n:03d}",
            ]
        )
    if region == "US":
        area, n = rng.choice(US_AREAS), rng.randrange(100)
        return rng.choice(
            [
                f"({area}) 555-01{n:02d}",
                f"{area}-555-01{n:02d}",
                f"+1 {area} 555 01{n:02d}",
                f"{area}.555.01{n:02d}",
            ]
        )
    prefix, n = rng.choice(PK_MOBILE), rng.randrange(10000)
    return rng.choice(
        [
            f"{prefix}-000{n:04d}",
            f"{prefix} 000{n:04d}",
            f"+92 {prefix[1:]} 000{n:04d}",
            f"{prefix}000{n:04d}",
            f"042-3000{n:04d}",
            f"051-300{n:04d}",
        ]
    )


def _email(rng: random.Random, first: str, last: str) -> str:
    n = rng.randint(1, 99)
    local = rng.choice(
        [f"{first}.{last}", f"{first[0]}{last}{n}", f"{last}.{first}", f"{first}{n}"]
    ).lower()
    domain = rng.choice(["example.com", "example.org", "example.net", "mail.example.com"])
    return f"{local}@{domain}"


def _group(compact: str, sizes: Iterable[int], sep: str) -> str:
    """Split `compact` into groups of the given sizes; any remainder is one last group."""
    out, i = [], 0
    for size in sizes:
        if i >= len(compact):
            break
        out.append(compact[i : i + size])
        i += size
    if i < len(compact):
        out.append(compact[i:])
    return sep.join(out)


def _card(rng: random.Random) -> str:
    number = rng.choice(TEST_CARDS)
    if len(number) == 15:  # Amex is grouped 4-6-5
        return rng.choice([_group(number, (4, 6), " "), number])
    return rng.choice([_group(number, (4, 4, 4), " "), _group(number, (4, 4, 4), "-"), number])


def _luhn_fail_reference(rng: random.Random) -> str:
    number = rng.choice([c for c in TEST_CARDS if len(c) == 16])
    last = int(number[-1])
    bad = number[:-1] + str((last + rng.randint(1, 9)) % 10)
    return _group(bad, (4, 4, 4), " ")


def _imei(rng: random.Random) -> str:
    """15 digits with a Luhn check digit, like a real IMEI."""
    body = "35" + "".join(rng.choice("0123456789") for _ in range(12))
    return next(body + d for d in "0123456789" if luhn_valid(body + d))


def _iban_check(country: str, bban: str) -> str:
    numeric = "".join(str(int(ch, 36)) for ch in bban + country + "00")
    return f"{98 - int(numeric) % 97:02d}"


def _iban(rng: random.Random, region: str) -> str:
    if rng.random() < 0.25:
        compact = rng.choice(REGISTRY_IBANS)
    elif region == "PK":
        bban = "ZZZZ" + "".join(rng.choice("0123456789") for _ in range(16))
        compact = "PK" + _iban_check("PK", bban) + bban
    else:
        bban = "ZZZZ" + "".join(rng.choice("0123456789") for _ in range(14))
        compact = "GB" + _iban_check("GB", bban) + bban
    return _group(compact, [4] * 8, " ") if rng.random() < 0.7 else compact


def _ssn(rng: random.Random) -> str:
    return f"{rng.randint(1, 665):03d}-{rng.randint(1, 99):02d}-{rng.randint(1, 9999):04d}"


def _cnic(rng: random.Random) -> str:
    digits = str(rng.randint(1, 7)) + "".join(rng.choice("0123456789") for _ in range(12))
    if rng.random() < 0.8:
        return f"{digits[:5]}-{digits[5:12]}-{digits[12]}"
    return digits


def _address(rng: random.Random, region: str) -> str:
    if region == "UK":
        town = rng.choice(list(UK_TOWNS))
        letters = "ABDEFGHJLNPQRSTUWXYZ"
        postcode = (
            f"{UK_TOWNS[town]}{rng.randint(1, 29)} "
            f"{rng.randint(1, 9)}{rng.choice(letters)}{rng.choice(letters)}"
        )
        street = f"{rng.randint(1, 180)} {rng.choice(STREETS)} {rng.choice(UK_SUFFIX)}"
        if rng.random() < 0.2:
            street = f"Flat {rng.randint(1, 30)}, {street}"
        return f"{street}, {town} {postcode}"
    if region == "US":
        city, state = rng.choice(US_CITIES)
        street = f"{rng.randint(100, 9899)} {rng.choice(STREETS)} {rng.choice(US_SUFFIX)}"
        return f"{street}, {city}, {state} {rng.randint(10000, 99899)}"
    n, m = rng.randint(1, 450), rng.randint(1, 60)
    return rng.choice(
        [
            f"House {n}, Street {m}, {rng.choice(['F-7/2', 'G-9/3', 'I-8/4', 'E-11/1'])}, "
            "Islamabad",
            f"House No. {n}-{rng.choice('ABCDEFG')}, Block {rng.choice('ABCDEFGHJ')}, "
            f"{rng.choice(['Gulberg III', 'Johar Town', 'Model Town', 'DHA Phase 5'])}, Lahore",
            f"Flat {n}, Block {rng.randint(1, 19)}, Gulshan-e-Iqbal, Karachi",
            f"House {n}, Lane {m}, Satellite Town, Rawalpindi",
        ]
    )


def _name(rng: random.Random, region: str, common_word_rate: float) -> tuple[str, str, str]:
    """(first, last, gender). Some names are also ordinary English words."""
    gender = rng.choice("fm")
    first = rng.choice(FIRST[region][gender])
    last = rng.choice(LAST[region])
    if region != "PK" and rng.random() < common_word_rate:
        if rng.random() < 0.5:
            first = rng.choice(COMMON_WORD_FIRST[gender])
        else:
            last = rng.choice(COMMON_WORD_LAST)
    return first, last, gender


def _slots(rng: random.Random, region: str) -> dict[str, str]:
    first, last, gender = _name(rng, region, common_word_rate=0.45)
    other_first, other_last, _ = _name(rng, region, common_word_rate=0.45)
    witness_first, witness_last, _ = _name(rng, region, common_word_rate=0.45)
    handler_region = rng.choice(["PK", "UK", "US"])
    handler_first, handler_last, _ = _name(rng, handler_region, common_word_rate=0.3)
    product = rng.choice(list(PRODUCTS))
    year = rng.randint(2023, 2026)
    slots = {
        "name": f"{first} {last}",
        "first": first,
        "last": last,
        "title": "Ms" if gender == "f" else "Mr",
        "pronoun": "she" if gender == "f" else "he",
        "email": _email(rng, first, last),
        "email2": _email(rng, other_first, other_last),
        "phone": _phone(rng, region),
        "phone2": _phone(rng, region),
        "dob": _date(rng, 1952, 2004),
        "dob2": _date(rng, 1952, 2004),
        "address": _address(rng, region),
        "other_person": f"{other_first} {other_last}",
        "witness": f"{witness_first} {witness_last}",
        "handler": f"{handler_first} {handler_last}",
        "handler_first": handler_first,
        "relation": rng.choice(["wife", "husband", "son", "daughter", "brother", "sister"]),
        "card": _card(rng),
        "product": PRODUCTS[product],
        "policy": (
            f"{product}-{year - rng.randint(0, 2)}-{rng.randint(0, 9_999_999):07d}"
            if rng.random() < 0.8
            else f"POL{rng.randint(10_000_000, 99_999_999)}"
        ),
        "claim": (
            f"CLM-{year % 100:02d}-{rng.randint(0, 999_999):06d}"
            if rng.random() < 0.8
            else f"CL/{year}/{rng.randint(0, 99_999):05d}"
        ),
        "date": _date(rng, year - 1, year),
        "date2": _date(rng, year - 1, year + 1),
        "year": str(rng.randint(2008, 2024)),
        "city": rng.choice(CITIES[region]),
        "garage": rng.choice(GARAGES),
        "vehicle": rng.choice(VEHICLES),
        "amount": (
            f"PKR {rng.randint(15, 900) * 1000:,}"
            if region == "PK"
            else f"£{rng.randint(150, 9000):,}.00"
            if region == "UK"
            else f"${rng.randint(150, 9000):,}"
        ),
        "miles": f"{rng.randint(8, 140) * 1000:,}",
        "pct": str(rng.randint(4, 30)),
        "years": str(rng.randint(1, 9)),
        "txn": " ".join(f"{rng.randint(1000, 9999)}" for _ in range(3)),
        "imei": _imei(rng),
        "acct": "0" + "".join(rng.choice("0123456789") for _ in range(rng.choice([9, 10, 13]))),
        "order_ref": str(rng.randint(2_000_000_000, 9_999_999_999)),
        "bad_card": _luhn_fail_reference(rng),
        "broker_ref": f"BRK-{rng.randint(10000, 99999)}",
    }  # fmt: skip
    # One part per line, except a US "City, ST ZIP", which stays on one line.
    lines = slots["address"].replace(", ", "\n")
    slots["address_lines"] = re.sub(r"\n(?=[A-Z]{2} \d{5}$)", ", ", lines)
    if region == "PK":
        slots["cnic"] = _cnic(rng)
    if region == "US":
        slots["ssn"] = _ssn(rng)
    if region != "US":
        slots["iban"] = _iban(rng, region)
    if region == "UK":
        slots["sort"] = f"{rng.randint(10, 99)}-{rng.randint(10, 99)}-{rng.randint(10, 99)}"
    return slots


# --- sentence pools -------------------------------------------------------------------------

EMAIL_BODY = [
    "I am writing about claim {CLAIM:claim} under policy {POLICY:policy}.",
    "My policy number is {POLICY:policy} and the claim reference is {CLAIM:claim}.",
    "My car was hit while it was parked outside {ADDRESS:address} on {date}.",
    "I moved to {ADDRESS:address} last month, so please update my details.",
    "You can reach me on {PHONE:phone} after 5pm.",
    "Please call me on {PHONE:phone} if you need anything else.",
    "Please pay the settlement into my account, IBAN {IBAN:iban}.",
    "I paid the excess with my card {CARD:card} but I was charged twice.",
    "My CNIC number is {CNIC:cnic}.",
    "My CNIC is {CNIC:cnic} if you need it for verification.",
    "For verification, my social security number is {SSN:ssn}.",
    "My SSN is {SSN:ssn}, as requested.",
    "My IBAN is {IBAN:iban}.",
    "My date of birth is {DOB:dob}.",
    "For your records, I was born on {DOB:dob}.",
    "My {relation} {PERSON:other_person} was driving at the time.",
    "The other driver, {PERSON:other_person}, gave me their number, {PHONE:phone2}.",
    "Please copy {EMAIL:email2} on any letters about this.",
    "{PERSON:handler} told me the claim would be settled within ten working days.",
    "The accident happened on {date} near {city}.",
    "I took out the policy on {date2}.",
    # hard cases
    "The repair estimate from {~ORG:garage} came to {amount}.",
    "{~WORD=Will} you let me know when the assessor can visit?",
    "I {~WORD=will} send the photos tomorrow.",
    "I {~WORD=hope} the claim can be settled quickly.",
    "The final {~WORD=bill} from {~ORG:garage} came to {amount}.",
    "My premium {~WORD=rose} by {pct}% at renewal, which seems high.",
    "I am still within the {~WORD=grace} period for the payment.",
    "Please {~WORD=mark} the claim as urgent.",
    "The {~WORD=amber} warning light came on just before the crash.",
    "I have always paid my premiums in good {~WORD=faith}.",
    "{~WORD=Summer} cover on my travel policy starts on {date2}.",
    "The transaction reference was {~NUMBER:txn}.",
    "My bank account number is {~NUMBER:acct}.",
    "My account number is {~NUMBER:acct} and the sort code is {~NUMBER:sort}.",
    "The stolen phone's IMEI is {~NUMBER:imei}.",
    "My order number for the new windscreen is {~NUMBER:order_ref}.",
    "Payment reference {~CARDLIKE:bad_card} appears twice on my statement.",
    "My broker's reference is {~REF:broker_ref}.",
    "I was born and raised in {city}. On {~DATE:date} my car was broken into.",
    "Costs borne by me on {~DATE:date} should be refunded.",
    "My son was born last year and on {~DATE:date} he was in the car with me.",
]

NOTE_BODY = [
    "Spoke to {title} {PERSON:last} on {date}; {pronoun} confirmed the vehicle was parked "
    "at {ADDRESS:address} overnight.",
    "Insured says the third party, {PERSON:other_person}, admitted fault at the scene.",
    "Third party contact number: {PHONE:phone2}.",
    "Witness {PERSON:witness} left a voicemail; call back on {PHONE:phone2}.",
    "Settlement to be paid to IBAN {IBAN:iban} once the engineer's report is in.",
    "Excess of {amount} taken from card {CARD:card}.",
    "Premium refund to go back to card {CARD:card}.",
    "Refund of the excess to IBAN {IBAN:iban}.",
    "ID checked against CNIC {CNIC:cnic}.",
    "SSN {SSN:ssn} verified with the insured.",
    "{PERSON:handler_first} to chase the garage for photos.",
    "Insured's {relation} {PERSON:other_person} is a named driver.",
    "Copy of the police report sent to {EMAIL:email2}.",
    "Policy incepted {date2}.",
    "Loss date {date}.",
    # hard cases
    "Engineer's report from {~ORG:garage} received; repair bill {amount}.",
    "{~WORD=Will} call the insured again on {date2}.",
    "{~WORD=Mark} as total loss if the engineer agrees.",
    "{~WORD=Grace} period for the premium applies until {date2}.",
    "{~WORD=Bill} for the hire car sent to the insured on {date2}.",
    "{~WORD=Hope} to close this week.",
    "Transaction ref {~NUMBER:txn} for the excess refund.",
    "Handset IMEI {~NUMBER:imei} reported stolen.",
    "Insured quoted order number {~NUMBER:order_ref} for the parts.",
    "Card reference {~CARDLIKE:bad_card} on the bank letter does not match.",
    "Born and raised in {city}. On {~DATE:date} the vehicle was stolen from outside work.",
]

QUOTE_NOTES = [
    "My {relation} {PERSON:other_person} will be a named driver, born {DOB:dob2}.",
    "I would like cover to start on {date2}.",
    "No claims in the last five years.",
    "Premiums will be paid from IBAN {IBAN:iban}.",
    "I will pay the deposit by card, {CARD:card}.",
    "Please call me on {PHONE:phone2} rather than email.",
    "The car is kept on the drive at night.",
    "I have {years} years of no claims bonus.",
    "I was quoted {amount} last year by another insurer.",
    "My current policy is {POLICY:policy} and it ends on {date2}.",
    # hard cases
    "{~WORD=Will} a dashcam reduce the premium?",
    "{~WORD=Hope} to hear from you soon.",
    "The car has done {miles} {~WORD=miles}.",
    "My account number for the direct debit is {~NUMBER:acct}.",
]

SUBJECTS = [
    "Claim {CLAIM:claim} - update",
    "Question about policy {POLICY:policy}",
    "Windscreen damage",
    "Accident on {date}",
    "Refund request",
    "Change of address",
]
GREETINGS = ["Dear Claims Team,", "Hello {PERSON:handler_first},", "Hi,", "Dear Sir or Madam,"]
SIGNOFFS = ["Regards,", "Kind regards,", "Thanks,", "Best wishes,"]


def _sentences(b: _Builder, picked: list[str], slots: dict[str, str]) -> None:
    for i, template in enumerate(picked):
        if i:
            b.add(" ", slots)
        b.add(template, slots)


def _customer_email(rng: random.Random, slots: dict[str, str]) -> _Builder:
    b = _Builder()
    b.add(f"Subject: {rng.choice(SUBJECTS)}\n\n{rng.choice(GREETINGS)}\n\n", slots)
    picked = _pick(rng, EMAIL_BODY, slots, plain=rng.randint(3, 5), hard=rng.randint(1, 2))
    split = rng.randint(2, len(picked) - 1)
    _sentences(b, picked[:split], slots)
    b.add("\n\n", slots)
    _sentences(b, picked[split:], slots)
    b.add(f"\n\n{rng.choice(SIGNOFFS)}\n{{PERSON:name}}", slots)
    if rng.random() < 0.2:
        # Letter-style signature with the address over several lines.
        b.add("\n{ADDRESS:address_lines}", slots)
    if rng.random() < 0.6:
        b.add(f"\n{rng.choice(['Mobile', 'Tel', 'Phone'])}: {{PHONE:phone}}", slots)
    if rng.random() < 0.4:
        b.add("\n{EMAIL:email}", slots)
    return b


def _claim_note(rng: random.Random, slots: dict[str, str]) -> _Builder:
    b = _Builder()
    b.add("Claim note {CLAIM:claim}\nPolicyholder: {PERSON:name}\nPolicy: {POLICY:policy}\n", slots)
    style = rng.random()
    if style < 0.25:
        b.add("DOB {DOB:dob}, date of loss {~DATE:date}\n", slots)
    elif style < 0.5:
        b.add("D.O.B.: {DOB:dob}\n", slots)
    elif style < 0.75:
        b.add("Date of birth: {DOB:dob}\n", slots)
    if "cnic" in slots and rng.random() < 0.5:
        b.add("CNIC: {CNIC:cnic}\n", slots)
    if "ssn" in slots and rng.random() < 0.4:
        b.add("SSN: {SSN:ssn}\n", slots)
    b.add("Contact: {PHONE:phone} / {EMAIL:email}\n\n", slots)
    picked = _pick(rng, NOTE_BODY, slots, plain=rng.randint(2, 4), hard=rng.randint(1, 2))
    _sentences(b, picked, slots)
    b.add("\n\nHandler: {PERSON:handler}", slots)
    return b


def _quote_request(rng: random.Random, slots: dict[str, str]) -> _Builder:
    b = _Builder()
    b.add("Quote request - {product} insurance\n", slots)
    b.add(f"{rng.choice(['Name', 'Full name', 'Applicant'])}: {{PERSON:name}}\n", slots)
    b.add(f"{rng.choice(['Date of birth', 'DOB', 'D.O.B'])}: {{DOB:dob}}\n", slots)
    if "cnic" in slots and rng.random() < 0.7:
        b.add("CNIC: {CNIC:cnic}\n", slots)
    # US life and health quotes usually ask for an SSN; others sometimes do.
    if "ssn" in slots and (slots["product"] in ("life", "health") or rng.random() < 0.3):
        b.add("Social Security number: {SSN:ssn}\n", slots)
    b.add("Address: {ADDRESS:address}\n", slots)
    b.add(f"{rng.choice(['Phone', 'Mobile', 'Contact number'])}: {{PHONE:phone}}\n", slots)
    b.add("Email: {EMAIL:email}\n", slots)
    if slots["product"] == "motor":
        b.add("Vehicle: {vehicle} ({year})\n", slots)
    b.add("Notes: ", slots)
    picked = _pick(rng, QUOTE_NOTES, slots, plain=rng.randint(1, 2), hard=rng.randint(0, 1))
    _sentences(b, picked, slots)
    return b


KINDS = {"email": _customer_email, "claim_note": _claim_note, "quote": _quote_request}


def generate(n_docs: int = DEFAULT_DOCS, seed: int = DEFAULT_SEED) -> list[Document]:
    rng = random.Random(seed)
    docs = []
    for i in range(n_docs):
        region = rng.choices(["PK", "UK", "US"], weights=[4, 3.5, 2.5])[0]
        kind = rng.choice(list(KINDS))
        slots = _slots(rng, region)
        b = KINDS[kind](rng, slots)
        docs.append(Document(f"doc-{i:04d}", kind, region, b.text(), b.spans, b.traps))
    return docs


def is_common_word_name(name: str) -> bool:
    """True if any part of `name` is also an ordinary English word (Will Baker, Rose Khan)."""
    return any(part in COMMON_WORD_NAMES for part in name.split())


def save_jsonl(docs: Iterable[Document], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        for doc in docs:
            f.write(json.dumps(doc.to_json(), ensure_ascii=False) + "\n")


def load_jsonl(path: str | Path) -> list[Document]:
    with Path(path).open(encoding="utf-8") as f:
        return [Document.from_json(json.loads(line)) for line in f if line.strip()]
