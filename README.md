# pii-redactor

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Strip personal data out of insurance text (claim notes, customer emails, quote
requests) before it goes to an LLM, then put the original values back into the
model's reply.

## What it does

Every detected value is replaced with a typed placeholder such as `[EMAIL_1]` or
`[PERSON_2]`. The same value gets the same placeholder everywhere in one request,
so the model can still tell that the address in the first message and the one in
the signature belong to the same person. A per-request vault maps placeholders
back to values, and `restore()` swaps them back into the model's reply. It also
reports placeholders the model made up and ones it dropped.

It detects:

| Type | How |
| --- | --- |
| `EMAIL` | Regex, with letters of any alphabet, apostrophes and accents |
| `PHONE` | Pakistani, UK and North American formats, with and without country code; bare 10-digit numbers only next to a word like "phone" or "call"; numbers of other countries when they start with a plus sign and a country code; `923001234567`, as WhatsApp writes it |
| `CARD` | 13 to 19 digits, unbroken or grouped with spaces, hyphens or dots, Luhn check, and a known network prefix and length |
| `IBAN` | Compact, or grouped with spaces or hyphens, in upper or lower case; country length table, ISO 7064 mod-97 check |
| `SSN` | `AAA-GG-SSSS`, or spaced, dotted or unbroken next to "SSN"; rejects area 000, 666 and 900-999, group 00 and serial 0000 |
| `CNIC` | Pakistani `#####-#######-#`, or spaced or unbroken next to "CNIC"; first digit must be a province code (1-7) |
| `POLICY`, `CLAIM` | Patterns from a TOML file; defaults in `examples/piiredact.toml` |
| `DOB` | A date (`14/03/1986`, `14/03/86`, `1986.03.14`, `14-Mar-1986`, `March 14, 1986`) only counts if "DOB", "date of birth", "born" or similar sits shortly before it, in the same sentence or at the end of the line above |
| `PERSON` | spaCy `en_core_web_sm` named entities, cleaned up with a few rules (optional) |
| `ADDRESS` | A spaCy `Matcher` for the house number and street, extended over the town, postcode or sector that follows (optional) |

Words such as "phone", "SSN", "CNIC" and "date of birth" count inside field names too
(`mobileNumber`, `customer_cnic`, `dateOfBirth`), so exported records can be redacted as well
as letters. The Urdu labels for a phone, an identity card and a date of birth (`فون`,
`شناختی کارڈ`, `تاریخ پیدائش`) and the Urdu names of the months work as well.

Non-breaking spaces and typographic hyphens and dashes, which web pages and word
processors put into numbers, are read as plain ones. So are the digits of other
alphabets, such as a phone number typed in Urdu as `۰۳۰۱-۰۰۰۱۲۳۴`. Characters that nobody sees,
such as the zero-width space some web pages put into an address, don't hide a value.

A phone, SSN or CNIC number that was found once is redacted wherever it stands, also without
the word that gave it away and with other signs in it: after "SSN 219-09-9999" also
"219099999". With a vault from an earlier text that includes the numbers in the vault: after
"SSN 219099999" in one email, "219099999" in the next one is replaced too.

spaCy is an extra. Without it, the regex types still work and names and
addresses are left as they are.

There is a thin wrapper around the Anthropic Python SDK that redacts every text
block of a request, calls `client.messages.create`, and restores the reply. There
is also a CLI and a stateless HTTP service.

## How it works

```mermaid
flowchart LR
    T[text] --> R[regex layer<br/>checksums, context cues]
    T --> S[spaCy layer<br/>PERSON, ADDRESS]
    R --> O[resolve overlaps<br/>by type priority]
    S --> O
    O --> V[vault<br/>value to placeholder]
    V --> X["redacted text<br/>[EMAIL_1], [PERSON_1]"]
    X --> M[Claude<br/>messages.create]
    M --> Y[reply with placeholders]
    Y --> U[restore<br/>+ unknown, missing]
    V -.-> U
```

| Module | Responsibility |
| --- | --- |
| `checksums.py` | Luhn, card network prefixes and lengths, IBAN mod-97 and lengths, SSN and CNIC structure |
| `detectors.py` | One function per regex type, and `RegexLayer` that runs them all |
| `config.py` | Policy and claim patterns and the DOB window from TOML; environment settings |
| `spans.py` | `Span`, type priorities, and overlap resolution |
| `ner.py` | Optional spaCy layer: names from NER, addresses from a matcher plus extension rules |
| `vault.py` | Placeholder numbering, value normalisation, tolerant placeholder parsing |
| `redactor.py` | `Redactor.redact()` and `restore()` |
| `llm.py` | The Anthropic wrapper; the only module that imports the SDK |
| `corpus.py` | Seeded generator for the labelled synthetic corpus |
| `evaluate.py` | Precision, recall and F1 per type, hard-case counts, round-trip check |
| `cli.py`, `api.py` | Typer CLI and FastAPI service |

## Quickstart

Requires Python 3.12+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,ner]"        # leave out ner for the regex layer only
python -m spacy download en_core_web_sm
```

Redact the sample claim note in `examples/` (all of it is made up):

```bash
piiredact redact examples/claim_note.txt --vault note.vault.json
```

```
Claim [CLAIM_1] on policy [POLICY_1].
Spoke to Mr [PERSON_1] (DOB [DOB_1], CNIC [CNIC_1]) about the
collision on 02/11/2025. He lives at [ADDRESS_1].
Call him on [PHONE_1] or email [EMAIL_1]. The excess was paid
with card [CARD_1]; refund to IBAN [IBAN_1].
Workshop job card 0300 4471 2290 is not a phone number.
```

A summary goes to stderr (`Redacted: CLAIM 1, POLICY 1, PERSON 1, ...`). The
collision date and the 12-digit job card number are left alone: the date has no
birth cue in front of it, and the number is too long for a Pakistani mobile. The
vault file maps each placeholder to its original:

```json
{
  "[CLAIM_1]": "CLM-25-004512",
  "[POLICY_1]": "MTR-2025-0048213",
  "[PERSON_1]": "Bilal Ahmed",
  "[DOB_1]": "14/03/1986",
  "[CNIC_1]": "35202-0001234-5",
  "[ADDRESS_1]": "House 12, Street 7, F-7/2, Islamabad",
  "[PHONE_1]": "0301-0001234",
  "[EMAIL_1]": "bilal.ahmed@example.com",
  "[CARD_1]": "4111 1111 1111 1111",
  "[IBAN_1]": "GB82 WEST 1234 5698 7654 32"
}
```

`piiredact restore reply.txt --vault note.vault.json` puts the values back.
`python -m piiredact` works the same as the `piiredact` command.

When several texts belong together, such as a note and the emails about it, add `--append`.
It continues the mapping in the vault file instead of replacing it, so the same value keeps
its placeholder and one vault restores every reply:

```bash
echo "Please copy sara@example.com and bilal.ahmed@example.com on the reply." |
    piiredact redact - --vault note.vault.json --append
```

```
Please copy [EMAIL_2] and [EMAIL_1] on the reply.
```

## Usage

### CLI

```
piiredact redact FILE   [--vault OUT.json] [--append] [--ner auto|on|off] [--config FILE] [--json]
piiredact restore FILE  --vault VAULT.json [--on-unknown keep|remove|raise]
piiredact eval          [--docs 300] [--seed 7] [--corpus FILE.jsonl] [--match exact|overlap] [--ner auto|on|off]
piiredact corpus OUT.jsonl [--docs 300] [--seed 7]
piiredact serve         [--host 127.0.0.1] [--port 8000]
```

`FILE` can be `-` for standard input. Text is read and written as UTF-8, also through
pipes and redirects on Windows, and keeps its line ends. `--json` prints the redacted text, the vault and every
entity with its offsets in the original text. `--ner auto` (the default) uses spaCy if it
and the model are installed, and logs a warning if they aren't; `--ner on` fails instead.

### Python and the Anthropic wrapper

```python
from piiredact.config import Settings
from piiredact.llm import RedactingClient
from piiredact.redactor import Redactor

# Same settings as the CLI. The client defaults to anthropic.Anthropic().
redactor = Redactor.from_settings(Settings.from_env())
client = RedactingClient(redactor=redactor)

reply = client.create(
    system="You help the claims team at a motor insurer reply to customers.",
    messages=[{"role": "user", "content": f"Draft a reply to this note:\n\n{note}"}],
)
print(reply.text)  # the reply with the original values put back
print(reply.model_text)  # what the model wrote, with placeholders
print(reply.unknown)  # placeholders in the reply that this request never issued
print(reply.missing)  # placeholders that were sent but didn't come back
print(reply.request)  # exactly what was passed to messages.create
```

This is the shape of the API, not captured output: there is no API key on the
machine this was built on, so the wrapper has only been run against a fake client
in the tests.

`RedactingClient()` without a `redactor` uses the regex layer only. One vault is
shared by the system prompt, string content, text blocks and `tool_result`
content, so a value keeps its placeholder across the whole request. Placeholders
are reserved across all texts before any is issued, so a literal `[EMAIL_1]`
already in the input can never be restored to someone's address. Image, document
and tool-call blocks raise `UnsupportedContentError` before any request is made,
since they can't be redacted as text. When something was redacted, one paragraph
is added to the system prompt asking the model to copy placeholders exactly and
not invent new ones. Extra keyword arguments go to `messages.create` unchanged.
A `refusal` stop reason raises `RefusalError`; SDK errors become `LLMError`.

`restore()` accepts the variants models tend to produce: `[email_1]`,
`[EMAIL 1]`, `[ EMAIL_1 ]`, Markdown-escaped `\[EMAIL\_1\]`, and a bare `EMAIL_1`
when the vault knows it. An unknown bracketed placeholder is kept (default),
removed, or raises `UnknownPlaceholderError`.

### HTTP API

```bash
piiredact serve        # or: uvicorn piiredact.api:create_app --factory
```

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| GET | `/health` | | `{"status": "ok", "ner": "en_core_web_sm"}` (`null` without spaCy) |
| POST | `/redact` | `{"text": "...", "vault": {...}}` | `{"text", "vault", "entities"}`; `vault` is optional and continues an earlier call's numbering |
| POST | `/restore` | `{"text": "...", "vault": {...}, "on_unknown": "keep"}` | `{"text", "unknown", "missing"}` |

The service keeps nothing between requests: the caller holds the vault. Output
from a local run with spaCy installed:

```bash
curl -s localhost:8765/redact -H 'content-type: application/json' \
     -d '{"text": "Write to Ms Ayesha Khan at ayesha.k@example.com about CLM-25-001234. Card 5555 5555 5555 4444."}'
```

```
{"text":"Write to Ms [PERSON_1] at [EMAIL_1] about [CLAIM_1]. Card [CARD_1].","vault":{"[PERSON_1]":"Ayesha Khan","[EMAIL_1]":"ayesha.k@example.com","[CLAIM_1]":"CLM-25-001234","[CARD_1]":"5555 5555 5555 4444"},"entities":[{"label":"PERSON","start":12,"end":23,"placeholder":"[PERSON_1]"},{"label":"EMAIL","start":27,"end":47,"placeholder":"[EMAIL_1]"},{"label":"CLAIM","start":54,"end":67,"placeholder":"[CLAIM_1]"},{"label":"CARD","start":74,"end":93,"placeholder":"[CARD_1]"}]}
```

Sending a reply back with that vault, where the model has made up `[EMAIL_3]`:

```bash
curl -s localhost:8765/restore -H 'content-type: application/json' \
     -d '{"text": "Dear [PERSON_1], claim [CLAIM_1] is settled. See [EMAIL_3].", "vault": {"[PERSON_1]": "Ayesha Khan", "[EMAIL_1]": "ayesha.k@example.com", "[CLAIM_1]": "CLM-25-001234", "[CARD_1]": "5555 5555 5555 4444"}}'
```

```
{"text":"Dear Ayesha Khan, claim CLM-25-001234 is settled. See [EMAIL_3].","unknown":["[EMAIL_3]"],"missing":["[EMAIL_1]","[CARD_1]"]}
```

In an earlier version, the small spaCy model didn't tag "Ayesha Khan" in that
sentence and the name went through unredacted. That is why the layer also treats
a capitalised name after Mr, Mrs, Ms, Miss, Mx or Dr as a person.

### Docker

```bash
docker build -t pii-redactor .
docker run -p 8000:8000 pii-redactor
```

The image installs the `ner` extra and downloads `en_core_web_sm` at build time,
and sets `PIIREDACT_NER=on`, so the service fails at startup rather than silently
running without names and addresses.

### Configuration

| Variable | Default | |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | | Only for the wrapper in `piiredact.llm` |
| `LLM_MODEL` | `claude-opus-5-5` | Model the wrapper calls |
| `PIIREDACT_NER` | `auto` | `auto`, `on` or `off` |
| `PIIREDACT_SPACY_MODEL` | `en_core_web_sm` | Any spaCy pipeline with an `ner` component |
| `PIIREDACT_CONFIG` | | TOML file with policy and claim patterns and the DOB window |

The default policy and claim patterns match the synthetic corpus. Real insurers
have their own formats; copy `examples/piiredact.toml` and edit it. A misspelt section or
setting is an error, because ignoring it would leave your policy numbers in the text.

## Evaluation

There is no public labelled dataset of insurance correspondence with personal
data in it, so `corpus.py` generates one. It is seeded, so the same seed gives
the same documents. It writes three kinds of document (customer emails, claim
handler notes and quote requests) for customers in Pakistan, the UK and the US,
and records each gold span while assembling the text, so the offsets are exact.

Everything in it is made up. Names are random pairs from first-name and surname
lists. UK phone numbers come from Ofcom's ranges reserved for drama, and US
numbers use 555-01xx. Card numbers are the networks' published test numbers.
IBANs are the ISO 13616 registry examples, or use the invented bank code `ZZZZ`
with correct check digits. Street names are invented. There is no published
fictional range for Pakistani phone numbers, SSNs or CNICs that also passes the
format checks, so those are random numbers in a `000` block (phones) or random
numbers with a valid structure (SSNs, CNICs). Any match with a real one is
chance.

Hard cases are mixed in and tagged in each document as traps that should not be
redacted:

- first names that are also words, used as words: "Will you let me know when the
  assessor can visit?", "The final bill from...", "Please mark the claim as
  urgent", "Hope to close this week";
- business names that contain a surname: "Malik Autos";
- numbers shaped like phone numbers that aren't: account numbers, sort codes,
  transaction and order references, IMEIs;
- 16-digit references that fail the Luhn check;
- dates near a birth word that aren't dates of birth: "My son was born last year
  and on 14/05/2025 he was in the car";
- references outside the configured policy and claim formats.

People whose names are also words ("Will Baker", "Rose Khan") are gold `PERSON`
entities, and their recall is reported on its own line.

`piiredact eval` scores both layers on the same documents. A prediction is a true
positive only if its start, end and type all match a gold span (`--match overlap`
relaxes the boundaries). The round-trip line checks that `restore(redact(text))`
gives back the exact original for every document.

Output from `python -m piiredact eval` on my machine (Intel Core i5-4300M laptop,
CPU only, Windows 10, Python 3.13.7, spaCy 3.8.21, `en_core_web_sm` 3.8.0; the
whole run took 8.6 s):

```
corpus: synthetic, seed 7
300 documents (95 claim_note, 107 email, 98 quote; 111 PK, 111 UK, 78 US)
2341 gold entities, 398 hard-case traps
matching: exact

regex only  (0.3 ms per document)
type       gold  pred    tp  precision recall     f1
PERSON      637     0     0          -  0.000      -
ADDRESS     191     0     0          -  0.000      -
EMAIL       278   278   278      1.000  1.000  1.000
PHONE       400   403   400      0.993  1.000  0.996
CARD         94    94    94      1.000  1.000  1.000
IBAN         74    74    74      1.000  1.000  1.000
SSN          45    45    45      1.000  1.000  1.000
CNIC         69    69    69      1.000  1.000  1.000
POLICY      168   168   168      1.000  1.000  1.000
CLAIM       153   153   153      1.000  1.000  1.000
DOB         232   237   232      0.979  1.000  0.989
overall    2341  1521  1513      0.995  0.646  0.784
hard cases
  names that are also words (Will Baker), found         0 / 157
  should be left alone, but redacted:
    first name used as a word (Will, Hope, Bill)        0 / 169
    business name containing a surname                  0 / 24
    phone-shaped number that isn't a phone              3 / 114
    16-digit reference that fails Luhn                  0 / 23
    date near a birth word that isn't a DOB             5 / 58
    reference outside the policy/claim formats          0 / 10
round trip: 300 / 300 documents restored exactly

regex + spaCy en_core_web_sm 3.8.0  (11.6 ms per document)
type       gold  pred    tp  precision recall     f1
PERSON      637   617   583      0.945  0.915  0.930
ADDRESS     191   191   190      0.995  0.995  0.995
EMAIL       278   278   278      1.000  1.000  1.000
PHONE       400   403   400      0.993  1.000  0.996
CARD         94    94    94      1.000  1.000  1.000
IBAN         74    74    74      1.000  1.000  1.000
SSN          45    45    45      1.000  1.000  1.000
CNIC         69    69    69      1.000  1.000  1.000
POLICY      168   168   168      1.000  1.000  1.000
CLAIM       153   153   153      1.000  1.000  1.000
DOB         232   237   232      0.979  1.000  0.989
overall    2341  2329  2286      0.982  0.977  0.979
hard cases
  names that are also words (Will Baker), found       141 / 157
  should be left alone, but redacted:
    first name used as a word (Will, Hope, Bill)       27 / 169
    business name containing a surname                  5 / 24
    phone-shaped number that isn't a phone              3 / 114
    16-digit reference that fails Luhn                  0 / 23
    date near a birth word that isn't a DOB             5 / 58
    reference outside the policy/claim formats          0 / 10
round trip: 300 / 300 documents restored exactly
```

An earlier run of the same command gave identical counts with timings of 0.7 and
18.4 ms per document, so treat the timings as rough.

### Reading the numbers

**These scores are not an estimate of real-world accuracy.** I wrote the
detectors and the generator, and I adjusted the detectors while looking at errors
on this corpus. The structured types score 1.000 because the corpus only contains
formats the regexes were written for. What the table does show is that the
checksums and context rules hold up on a few hundred documents, and where they
break.

The structured-type errors are all traps:

- `PHONE`, 3 false positives: an 11-digit account number starting with 0 after
  "My account number for the direct debit is". "account" is a cue for "not a
  phone", but the cue check only looks 30 characters back, and this one is 39.
- `DOB`, 5 false positives: all "My son was born last year and on DATE he was in
  the car". "born" is in the window and in the same sentence, so the rule accepts
  the date.

`PERSON` is the number that depends on a model. The 34 false positives are
"Mark" (13) and "Bill" (12) used as words, "Malik Autos" (5), "Grace" (2), and
two surnames tagged without their first name ("Johnson" for "May Johnson",
"Holloway" for "May Holloway"), which count as one false positive and one miss
each under exact matching. The 54 misses are mostly first names on their own
("Emily", "Lauren", "Justin") and some full names (Chloe Davies, Amna Javed) that
the small model skips.

`ADDRESS` scores 190 out of 191, and I'd read it as "covers the address formats I
generated", not as recall on real addresses. The extension rules (postcodes, US
state and ZIP, Pakistani sector codes, "Block", "Phase", one town name after a
street part) were written for exactly these formats. The one miss is a four-line
Karachi address cut short after "Block 3", because "Gulshan-e-Iqbal" is neither
tagged as a place nor matched by the town rule.

With exact matching, a span that is off by a character counts as both a false
positive and a miss. For redaction a slightly long span is usually harmless and a
slightly short one leaks part of the value; the exact score treats them the same.

## Design notes

**Placeholders typed and numbered per request.** `[EMAIL_1]` tells the model what
kind of value was there, which it needs to write a sensible reply ("we'll email
you at [EMAIL_1]"). One placeholder per distinct value lets it see that two
mentions are the same person or card. Values are normalised before comparison:
digits and letters only for phones, cards, IBANs, SSNs and CNICs, so
`0301-0001234`, `03010001234` and `۰۳۰۱-۰۰۰۱۲۳۴` share a placeholder; case and spaces are folded
for names and addresses. Numbering restarts with every request, so placeholders
mean nothing outside it and can't be linked across requests.

**Checksums and context before accepting a match.** A 16-digit run is a card only
if it passes Luhn and has a real network prefix and length; that rejects most
order and transaction numbers and some IMEIs. An IBAN has to pass mod-97 and
match its country's length. A date is a date of birth only after a cue word in the
same sentence. Phone numbers are the weakest type: they have no checksum, so the
rules lean on country formats and on cue words nearby ("call", "mobile" against
"ref", "invoice", "account").

**Overlaps resolved by type priority.** Layers run independently and can claim
the same characters. Each type has a priority (email over IBAN over card and so
on, structured types over NER), and the longest span wins within a priority. A
card number can't end up half inside a "phone" span. An address that runs over a
phone number is split around it, so both are redacted.

**spaCy optional, and small.** The regex types need nothing beyond the standard
library. `en_core_web_sm` loads without the parser, tagger and lemmatizer, which
the layer doesn't use; on this laptop the spaCy run averaged 11.6 to 18.4 ms per
document against well under 1 ms for regex only. A larger spaCy model or a
transformer would likely find more names. The `Detector` protocol is one method,
so swapping the layer is one class.

**Addresses as rules on top of NER.** `en_core_web_sm` has no address label, and
its GPE/LOC/FAC tags cover town names, not "14 Quillwood Avenue". So the layer
looks for a house number and street word, or "House No. 69-B", and then extends
over the following parts while they look like address parts. That's why it is
good on the generated formats and why I don't trust its score elsewhere.

**Restore is forgiving about form, strict about content.** Models rewrite
placeholders (`[Email_1]`, `EMAIL_1`, Markdown escapes), so `restore()` accepts
common variants, in one pass so a restored value is never itself scanned for
placeholders. It only restores placeholders that this request's vault issued. A
placeholder the model invented is reported in `unknown` and kept, removed, or
raised as an error. One the model dropped is reported in `missing`, which is
often fine but worth checking for templated replies.

**The wrapper calls `client.messages.create` and nothing else.** That keeps it a
thin layer that is easy to test: the tests check the exact request that would
have been sent and that no original value appears anywhere in it. Claude's
server-side refusal fallback needs the beta messages endpoint, so it isn't used
here; a `refusal` stop reason raises `RefusalError` and the caller decides what
to do. The wrapper doesn't set `temperature`, thinking or `tool_choice`, which
some current models reject; anything passed as a keyword argument goes through
unchanged.

**Stateless service.** `/redact` returns the vault and `/restore` takes it back,
so the server holds no personal data between requests and needs no storage. The
cost is that the caller has to keep the vault safe, since it contains every
original value.

## Development

```bash
pytest                 # no API key, no network
ruff check . && ruff format --check .
```

The Anthropic tests use a fake client that records the request arguments, and the
test fixtures remove `ANTHROPIC_*` variables from the environment so no test can
reach the real API. The spaCy tests skip when spaCy or the model can't be loaded.
CI runs the regex-only suite on Python 3.12 and 3.13, and a second job installs
spaCy and the model, runs the full suite and `piiredact eval --ner on`.

## Limitations

- The evaluation corpus is synthetic and was written by the same person as the
  detectors, with the detectors tuned against it. Treat the scores as a check
  that the rules do what they claim on known formats, not as accuracy on real
  correspondence.
- Names depend on `en_core_web_sm`: on the corpus it misses about 1 in 12 names,
  and it redacted first names used as ordinary words ("Mark", "Bill", "Grace") in
  27 of 169 cases. First names on their own are the most common miss.
- Phone detection knows the formats of Pakistan, the UK and North America. Other
  countries' numbers are found only with a plus sign, or with `00` next to a word
  like "phone", and by their length. For less common countries the length is a
  range, so a separate figure right after the number can be redacted with it.
  Unusual spacing within the supported formats is not detected. A number after a word like "account" or "order" is taken for a
  reference unless it starts with a plus sign. That check only looks 30 characters
  back on the same line.
- Dates of birth are found only after a cue word. "Born last year and on DATE"
  is wrongly accepted, and a date of birth with no cue ("Ahmed, 14/03/1986") is
  missed by design.
- Addresses are found only when they start with a house number and street word,
  or "House", "Flat" or "Plot" and a number. An address given as a town alone, or
  a rural address with no number, is left in the text.
- Only text is redacted. Images, PDFs and tool calls in a request are refused,
  not scanned.
- A placeholder still tells the model what kind of value was there and how many
  distinct ones there were. If that is sensitive in itself, this approach doesn't
  hide it.
- The wrapper has only been run against a fake client. No request has been sent
  to the Anthropic API from this code.
- The Docker image hasn't been built on this machine (Docker wasn't running), and
  the CI workflow hasn't run yet.
- On Windows, if the project sits in a very deeply nested folder, spaCy can fail
  to import with "DLL load failed ... The filename or extension is too long".
  With `PIIREDACT_NER=auto` this falls back to regex only with a warning. Enable
  long path support in Windows or use a shorter path. The evaluation above was
  run through a short directory junction for this reason.
