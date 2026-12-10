#!/usr/bin/env python3
"""
Build a fine-tuning dataset (chat-format JSONL) from your own public corpus.

The idea: if you publish a catalog, a store, and a blog, the questions your
users will actually ask a fine-tuned model are mostly *about that corpus* —
what an endpoint does and what it costs, what a tool checks, what a post
argued. So the mix is weighted roughly 2/3 user-perspective Q&A generated
from the corpus itself, and roughly 1/3 "voice" examples (write in my
style) so the model still sounds like you. The exact target is
configurable (`mix.qa_share`).

Source adapters (all optional, all driven by the config file):
  catalogs         One or more machine-readable catalogs (JSON, or an
                   HTML/JS file containing a `var ENDPOINTS = [...]`
                   array). Generates per-item Q&A (what it does, what it
                   costs, which item does X, how to call it) plus
                   catalog-level Q&A computed from the data (counts, price
                   totals, groups, premium tier). Prices and descriptions
                   are taken from the catalog, never invented.
  listing_drafts   A folder of markdown listing drafts (store listings).
                   Generates "what does it do / what does it cost / does
                   it work offline" Q&A, listing-copy voice examples, and
                   troubleshooting Q&A matched from an optional
                   troubleshooting JSON file.
  blog_dir         A folder of markdown blog posts. Generates
                   "short version: <title>?" Q&A answered with the post's
                   lead, plus write-a-post voice examples.
  docs_dir         A folder of markdown docs. Each section becomes a
                   "according to the docs, explain: <heading>" example.
  posts_dir        A folder of short plain-text posts. Voice examples.
  curated_qa_file  A JSON list of {"question": ..., "answer": ...} pairs
                   you wrote by hand. These are protected during mix
                   trimming — generated examples are cut first.

Privacy filter (drop, never redact): every example — generated or
hand-written — is checked before it is kept. Anything matching the
built-in identifier patterns (email addresses, EVM wallet addresses,
seed-phrase / private-key language) or any term you list in
`privacy.block_terms` (your name, your town, your postcode, your
handles) is dropped entirely. Redact-and-keep teaches the model that
near-miss personal text is normal training material; dropping is the
safer default. The filter is a heuristic tripwire, not a guarantee —
review your corpus before you train on it.

Output: train.jsonl + eval.jsonl in {"messages": [...]} chat format,
plus a per-category count report printed to stdout.

Usage:
    python3 build_dataset.py --config config.json [--out DIR]
                             [--max-examples N] [--eval-frac F] [--seed S]

Config paths are resolved relative to the config file's directory.
See config.example.json for the full schema with placeholder values.
"""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import sys
import zlib

SYSTEM_PROMPT = ""  # set from config in main()
MIN_CHARS, MAX_CHARS = 200, 6000  # defaults; overridable via config "limits"

# --- privacy / quality filters -------------------------------------------------
# Built-in identifier patterns. Anything matching is dropped entirely.
# Personal terms (your name, places, handles) do NOT belong in this list —
# they belong in your config's privacy.block_terms, so this file stays
# free of anyone's real personal data.
GENERIC_BLOCK_PATTERNS = [
    r"[\w.+-]+@[\w-]+\.[\w.]+",        # any email address
    r"\b0x[a-fA-F0-9]{40}\b",          # EVM wallet / contract address
    r"\bseed phrase\b", r"\bprivate key\b", r"\bmnemonic\b",
    r"\bwallet balance\b",
]
BLOCK_RE = [re.compile(p, re.IGNORECASE) for p in GENERIC_BLOCK_PATTERNS]

# Lines carrying boilerplate identifiers (sign-off blocks with emails or
# handles) are stripped line-wise BEFORE the privacy filter runs; the
# filter then still drops any example with personal content in its prose.
BOILERPLATE_RES = [re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+", re.IGNORECASE)]


def blocked(text: str) -> bool:
    return any(rx.search(text) for rx in BLOCK_RE)


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    # strip html leftovers and markdown image embeds (no vision training here)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"<[^>]{1,80}>", "", text)
    lines = [ln for ln in text.split("\n")
             if not any(rx.search(ln) for rx in BOILERPLATE_RES)]
    return "\n".join(lines).strip()


def make_example(user: str, assistant: str):
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user.strip()},
        {"role": "assistant", "content": assistant.strip()},
    ]}


def rot(key: str, n: int) -> int:
    """Deterministic template rotation from a string key."""
    return zlib.crc32(key.encode()) % n


def first_sentences(text: str, n: int = 1) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:n]).strip()


def split_markdown_sections(text: str):
    """Split a markdown doc into (heading, body) sections on # / ## / ### lines."""
    parts = re.split(r"\n(?=#{1,3}\s)", text)
    secs = []
    for part in parts:
        m = re.match(r"#{1,3}\s+([^\n]+)\n(.*)", part, re.S)
        if m:
            secs.append((m.group(1).strip(), clean(m.group(2))))
        elif part.strip():
            secs.append((None, clean(part)))
    return secs


def read_markdown_posts(folder):
    """Yield (title, cleaned_body) for each markdown file in a folder."""
    for path in sorted(glob.glob(os.path.join(folder, "**", "*.md"),
                                 recursive=True)):
        raw = open(path, encoding="utf-8", errors="ignore").read()
        m = re.match(r"#\s+([^\n]+)\n(.*)", raw, re.S)
        if not m:
            continue
        yield m.group(1).strip(), clean(m.group(2))


# =============================================================================
# VOICE generators (corpus conversions, capped in main)
# =============================================================================
def voice_from_blog(cfg):
    out = []
    folder = cfg.source("blog_dir")
    if not folder:
        return out
    brand = cfg.brand
    for title, body in read_markdown_posts(folder):
        if MIN_CHARS <= len(body) <= MAX_CHARS:
            out.append(make_example(
                f"Write a {brand} blog post titled \"{title}\".", body))
    return out


def voice_from_posts(cfg):
    out = []
    folder = cfg.source("posts_dir")
    if not folder:
        return out
    brand = cfg.brand
    for pat in ("*.txt", "*.md"):
        for path in sorted(glob.glob(os.path.join(folder, pat))):
            if "DRAFT" in os.path.basename(path):
                continue
            body = clean(open(path, encoding="utf-8", errors="ignore").read())
            if MIN_CHARS <= len(body) <= 4000:
                out.append(make_example(
                    f"Write a short-form social post in the {brand} style: "
                    f"one concrete fact, one number, no hype.", body))
    return out


def voice_from_docs(cfg):
    out = []
    folder = cfg.source("docs_dir")
    if not folder:
        return out
    brand = cfg.brand
    for path in sorted(glob.glob(os.path.join(folder, "**", "*.md"),
                                 recursive=True)):
        text = open(path, encoding="utf-8", errors="ignore").read()
        fname = os.path.basename(path)
        for heading, body in split_markdown_sections(text):
            if len(body) > MAX_CHARS:
                body = body[:MAX_CHARS].rsplit("\n\n", 1)[0]
            if not (MIN_CHARS <= len(body) <= MAX_CHARS):
                continue
            q = (f"According to the {brand} documentation ({fname}), "
                 f"explain: {heading}" if heading else
                 f"Summarise this part of the {brand} documentation "
                 f"({fname}).")
            out.append(make_example(q, body))
    return out


def voice_from_listings(cfg):
    out = []
    folder = cfg.source("listing_drafts_dir")
    if not folder:
        return out
    brand = cfg.brand
    for path in sorted(glob.glob(os.path.join(folder, "**", "*.md"),
                                 recursive=True)):
        parsed = parse_listing(path)
        if not parsed:
            continue
        title, _price, body = parsed
        if MIN_CHARS <= len(body) <= MAX_CHARS:
            out.append(make_example(
                f"Write the store listing description for the {brand} "
                f"tool \"{title}\".", body))
    return out


# =============================================================================
# Catalog adapter — per-item and catalog-level Q&A from catalog data.
# A catalog entry is a JSON object:
#   {"name": ..., "path": ..., "price": "0.01", "desc": ..., "group": ...}
# ("group" is optional; entries in the catalog's premium_group get the
# premium treatment. Entries with price 0 are treated as free.)
# =============================================================================
def load_catalog(path):
    """Load a catalog from a .json file, or from an HTML/JS file that
    embeds a `var ENDPOINTS = [...]` array."""
    text = open(path, encoding="utf-8", errors="ignore").read()
    if path.endswith(".json"):
        data = json.loads(text)
        return data if isinstance(data, list) else data.get("endpoints", [])
    m = re.search(r"var ENDPOINTS = (\[.*?\n\]);", text, re.S)
    return json.loads(m.group(1)) if m else []


def fmt_price(e) -> str:
    return f"${float(e['price']):.2f}"


def desc_sentence(e) -> str:
    """The catalog description as an embeddable sentence fragment."""
    d = e["desc"].strip().rstrip(".")
    return d[0].lower() + d[1:] if d else ""


# Generic glosses for common URL path placeholders, used by the
# "what do I put in the path?" template.
PARAM_MEANINGS = {
    "address": "the wallet address you're querying",
    "token_address": "the token's contract address",
    "token": "the token's mint address",
    "mint": "the token's mint address",
    "token_a": "the first token's address",
    "token_b": "the second token's address",
    "pair": "the DEX pair address",
    "owner": "the address that granted the allowance",
    "spender": "the spender address from the allowance",
}


def catalog_qa(cfg):
    out = []
    catalogs = []
    for cat in cfg.data.get("catalogs", []):
        path = cfg.resolve(cat["file"])
        if not path or not os.path.exists(path):
            print(f"  [catalog] skipping missing file: {cat['file']}",
                  file=sys.stderr)
            continue
        entries = load_catalog(path)
        catalogs.append((cat, entries))
        out.extend(per_item_qa(cat, entries))
    if catalogs:
        out.extend(catalog_level_qa(catalogs))
    return out


def per_item_qa(cat, entries):
    out = []
    name = cat.get("name", "the catalog")
    base_url = cat.get("base_url", "")
    network = cat.get("network", "")
    scheme = cat.get("payment_scheme", "x402")
    currency = cat.get("currency", "USDC")
    premium_group = cat.get("premium_group", "Premium")
    call_tpl = cat.get("call_instructions")  # may contain {base_url} {path} {price}
    paid = [e for e in entries if float(e["price"]) > 0]
    # Per-item set: all premium, all at the second price tier, plus a
    # spread of the base tier (up to 3 per group) so every family is
    # represented without the dataset drowning in near-duplicates.
    prices = sorted({float(e["price"]) for e in paid})
    second_tier = prices[1] if len(prices) > 1 else None
    chosen, per_group = [], {}
    for e in sorted(paid, key=lambda x: (x.get("group", ""), x["path"])):
        if e.get("group") == premium_group or float(e["price"]) == second_tier:
            chosen.append(e)
        elif per_group.get(e.get("group", ""), 0) < 3:
            per_group[e.get("group", "")] = per_group.get(e.get("group", ""), 0) + 1
            chosen.append(e)
    for e in chosen:
        ename, path, price = e["name"], e["path"], fmt_price(e)
        frag = desc_sentence(e)
        facts = (f"It's a GET endpoint at {path} on the {name} service "
                 f"({base_url}), priced at {price} {currency} per call, "
                 f"paid via {scheme} — no API key, no account.")
        style = rot(name + path, 4)
        if style == 0:
            q = f"What does the {ename} endpoint do?"
            a = f"It returns {frag}. {facts}"
        elif style == 1:
            q = f"how much is {path}?" if rot(path, 2) else \
                f"How much does {path} cost per call?"
            a = (f"{price} {currency} per call. {ename}: it returns "
                 f"{frag}. Payment is {scheme} on {network} — you get a "
                 f"402, sign the payment, retry, and the data comes back "
                 f"as JSON.")
        elif style == 2:
            q = f"I need {frag}. Which of your endpoints does that?"
            a = (f"{ename} — GET {path} on the {name} service "
                 f"({base_url}), {price} {currency} per call via {scheme}.")
        else:
            q = f"Tell me about {path} on the {name} catalog."
            a = f"{ename}. It returns {frag}. {facts}"
        out.append(make_example(q, a))
        # Parameterised endpoints: what goes in the path?
        params = re.findall(r"\{(\w+)\}", path)
        if params and rot(path + "p", 2) == 0:
            fills = "; ".join(
                f"{{{p}}} is {PARAM_MEANINGS.get(p, 'the value named in the placeholder')}"
                for p in params)
            out.append(make_example(
                f"What do I put in the path for {path}?",
                f"The values go straight in the URL path: {fills}. "
                f"Full form: GET {base_url}{path} — {price} {currency} "
                f"per call via {scheme}."))
        # How-to-call for a deterministic subset, when the catalog
        # config supplies an instruction template.
        if call_tpl and rot(path + "c", 5) == 0:
            out.append(make_example(
                f"How do I call {path}?",
                call_tpl.format(base_url=base_url, path=path, price=price,
                                currency=currency, network=network,
                                scheme=scheme)))
    free = [e for e in entries if float(e["price"]) == 0]
    if free:
        names = ", ".join(f"GET {base_url}{e['path']}" for e in free)
        paid_prices = sorted({fmt_price(e) for e in paid})
        out.append(make_example(
            f"Is there a free endpoint I can test the {name} service with?",
            f"Yes — {names} {'is' if len(free) == 1 else 'are'} free, no "
            f"payment. Every other endpoint is paid: prices run "
            f"{' / '.join(paid_prices)} {currency} per call."))
    return out


def catalog_level_qa(catalogs):
    """Whole-catalog questions, computed from the loaded catalog data."""
    out = []
    stats = {}
    for cat, entries in catalogs:
        name = cat.get("name", "the catalog")
        premium_group = cat.get("premium_group", "Premium")
        paid = [e for e in entries if float(e["price"]) > 0]
        stats[name] = {
            "cat": cat,
            "n": len(paid),
            "total": round(sum(float(e["price"]) for e in paid), 2),
            "groups": sorted({e.get("group", "") for e in paid} - {""}),
            "premium": [e for e in paid
                        if e.get("group") == premium_group],
            "prices": sorted({float(e["price"]) for e in paid}),
        }
    for name, s in stats.items():
        cat = s["cat"]
        base_url = cat.get("base_url", "")
        currency = cat.get("currency", "USDC")
        lo = f"${min(s['prices']):.2f}" if s["prices"] else "$0.00"
        hi = f"${max(s['prices']):.2f}" if s["prices"] else "$0.00"
        out.append(make_example(
            f"How many endpoints does the {name} catalog have?",
            f"{s['n']} paid endpoints at {base_url}, plus any free ones "
            f"listed in the catalog. Prices run {lo}–{hi} {currency} per "
            f"call — no API keys and no subscriptions; every call is "
            f"paid per request."))
        out.append(make_example(
            f"What does it cost to call every {name} endpoint once?",
            f"${s['total']:.2f} {currency} — the sum of every paid "
            f"endpoint's per-call price in the catalog. Most of that is "
            f"the premium tier; the standard endpoints are the cheap "
            f"end of the {lo}–{hi} range."))
        if s["groups"]:
            out.append(make_example(
                f"What kinds of data does the {name} catalog cover?",
                "Endpoint families: " + ", ".join(s["groups"]) +
                f". {s['n']} paid endpoints, priced {lo}–{hi} {currency} "
                f"per call."))
        if s["premium"]:
            prem = ", ".join(f"{e['name']} ({fmt_price(e)})"
                             for e in s["premium"])
            out.append(make_example(
                f"What are the premium endpoints in the {name} catalog?",
                f"Premium endpoints are composite reports that "
                f"aggregate several data sources in one call, priced "
                f"above the standard tier. In this catalog: {prem}."))
    if len(stats) > 1:
        total_n = sum(s["n"] for s in stats.values())
        parts = "; ".join(
            f"{s['n']} on {name} ({s['cat'].get('base_url', '')})"
            for name, s in stats.items())
        out.append(make_example(
            "How many endpoints do your catalogs have in total?",
            f"{total_n} paid endpoints in total: {parts}."))
    return out


# =============================================================================
# Listing Q&A — from markdown listing drafts
# =============================================================================
def parse_listing(path):
    """Handle three common listing-draft formats:
    A) '# Title' + 'Price: $X' / 'Category:' lines + paragraph body
    B) '# Listing Draft — Title' + **Title:** / **Price:** /
       **Description:** blocks
    C) '# Title — $X' + paragraph body (price rides in the H1)"""
    raw = open(path, encoding="utf-8", errors="ignore").read()
    m = re.match(r"#\s+([^\n]+)\n(.*)", raw, re.S)
    if not m:
        return None
    title, rest = m.group(1).strip(), m.group(2)
    price = None
    tm = re.search(r"\*\*Title:\*\*\s*(.+)", rest)
    if tm:  # format B
        title = tm.group(1).strip()
        pm = re.search(r"\*\*Price:\*\*\s*\$([0-9]+(?:\.[0-9]+)?)", rest)
        if pm:
            price = pm.group(1)
        dm = re.search(r"\*\*Description:\*\*\s*\n?(.*)", rest, re.S)
        body = clean(dm.group(1)) if dm else ""
        return title, price, body
    pm = re.search(r"Price:\s*\$([0-9]+(?:\.[0-9]+)?)", rest)
    if pm:
        price = pm.group(1)
    sm = re.match(r"(.*?)\s+—\s+\$([0-9]+(?:\.[0-9]+)?)\s*$", title)
    if sm:  # format C (or an A draft whose H1 also carries the price)
        title = sm.group(1).strip()
        if price is None:
            price = sm.group(2)
    body = clean(re.sub(r"^(Price|Category):.*$", "", rest, flags=re.M))
    return title, price, body


def load_troubleshooting(cfg):
    """Optional JSON: [{"match": "<substring of a listing title>",
    "question": ..., "answer": ...}, ...]. Answers should be grounded
    in the listing's own description of what the tool checks."""
    path = cfg.source("troubleshooting_file")
    if not path or not os.path.exists(path):
        return []
    return json.load(open(path, encoding="utf-8"))


def listing_qa(cfg):
    out = []
    folder = cfg.source("listing_drafts_dir")
    if not folder:
        return out
    brand = cfg.brand
    store = cfg.data.get("store_name", "the store")
    troubleshoot = load_troubleshooting(cfg)
    for path in sorted(glob.glob(os.path.join(folder, "**", "*.md"),
                                 recursive=True)):
        parsed = parse_listing(path)
        if not parsed:
            continue
        title, price, body = parsed
        if not (120 <= len(body) <= MAX_CHARS):
            continue
        # Primary: what the tool does / checks.
        style = rot(title, 3)
        if style == 0:
            q = f"What does the {title} do?"
        elif style == 1:
            q = f"What does the {title} check?"
        else:
            q = f"I'm looking at the {title} in your store — what is it?"
        out.append(make_example(q, body))
        # Secondary for a deterministic subset: price or offline behaviour.
        second = rot(title + "s", 3)
        if second == 0 and price:
            out.append(make_example(
                f"How much is the {title}?",
                f"${price} in the {brand} store on {store}. "
                f"{first_sentences(body, 1)}"))
        elif second == 1 and "offline" in body.lower():
            sent = next((s for s in re.split(r"(?<=[.!?])\s+", body)
                         if "offline" in s.lower() or "stdlib" in s.lower()),
                        None)
            if sent:
                out.append(make_example(
                    f"Does the {title} need an internet connection or an "
                    f"API key?",
                    f"No — {sent[0].lower() + sent[1:]} It runs locally "
                    f"on your own machine."))
        # Troubleshooting entries matched against this listing's title.
        for entry in troubleshoot:
            if entry.get("match", "").lower() in title.lower():
                out.append(make_example(entry["question"], entry["answer"]))
    return out


# =============================================================================
# Blog Q&A — user asks, the post's lead answers
# =============================================================================
def blog_qa(cfg):
    out = []
    folder = cfg.source("blog_dir")
    if not folder:
        return out
    for title, body in read_markdown_posts(folder):
        paras = [p for p in body.split("\n\n") if len(p) >= 120]
        if not paras:
            continue
        lead = paras[0] if len(paras[0]) >= 350 else "\n\n".join(paras[:2])
        if not (150 <= len(lead) <= 2200):
            continue
        style = rot(title, 3)
        if style == 0:
            q = f"Short version: {title}?"
        elif style == 1:
            q = f"You wrote about \"{title}\" — what's the gist?"
        else:
            q = f"Explain this, briefly: {title}."
        out.append(make_example(q, lead))
    return out


# =============================================================================
# Curated Q&A — hand-written pairs from a JSON file
# =============================================================================
def curated_qa(cfg):
    path = cfg.source("curated_qa_file")
    if not path or not os.path.exists(path):
        return []
    pairs = json.load(open(path, encoding="utf-8"))
    out = []
    for pair in pairs:
        q = pair.get("question") or pair.get("q")
        a = pair.get("answer") or pair.get("a")
        if q and a:
            out.append(make_example(q, a))
    return out


def protected_questions(cfg):
    """Questions that must survive mix trimming: the hand-written ones."""
    qs = set()
    path = cfg.source("curated_qa_file")
    if path and os.path.exists(path):
        for pair in json.load(open(path, encoding="utf-8")):
            q = pair.get("question") or pair.get("q")
            if q:
                qs.add(q.strip())
    for entry in load_troubleshooting(cfg):
        if entry.get("question"):
            qs.add(entry["question"].strip())
    return qs


# =============================================================================
# Config
# =============================================================================
class Config:
    def __init__(self, path):
        self.dir = os.path.dirname(os.path.abspath(path))
        self.data = json.load(open(path, encoding="utf-8"))
        self.brand = self.data.get("brand", "the project")
        self.sources = self.data.get("sources", {})

    def resolve(self, rel):
        if not rel:
            return None
        return rel if os.path.isabs(rel) else os.path.join(self.dir, rel)

    def source(self, key):
        return self.resolve(self.sources.get(key))


# =============================================================================
# Main — assemble, filter, dedupe, balance the mix, split, write
# =============================================================================
QA_CATEGORIES = ("catalog_qa", "listing_qa", "blog_qa", "curated_qa")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True,
                    help="JSON config (see config.example.json)")
    ap.add_argument("--out", default=None,
                    help="output dir (default: the config file's dir)")
    ap.add_argument("--max-examples", type=int, default=4000)
    ap.add_argument("--eval-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    global SYSTEM_PROMPT, MIN_CHARS, MAX_CHARS, BLOCK_RE, BOILERPLATE_RES
    cfg = Config(args.config)
    SYSTEM_PROMPT = cfg.data.get("system_prompt", "")
    limits = cfg.data.get("limits", {})
    MIN_CHARS = int(limits.get("min_chars", MIN_CHARS))
    MAX_CHARS = int(limits.get("max_chars", MAX_CHARS))
    privacy = cfg.data.get("privacy", {})
    for term in privacy.get("block_terms", []):
        BLOCK_RE.append(re.compile(re.escape(term), re.IGNORECASE))
    for term in privacy.get("boilerplate_terms", []):
        BOILERPLATE_RES.append(re.compile(re.escape(term), re.IGNORECASE))
    out_dir = args.out or cfg.dir

    mix = cfg.data.get("mix", {})
    qa_share = float(mix.get("qa_share", 0.67))
    voice_caps = mix.get("voice_caps", {})

    rng = random.Random(args.seed)
    raw = {
        "catalog_qa": catalog_qa(cfg),
        "listing_qa": listing_qa(cfg),
        "blog_qa": blog_qa(cfg),
        "curated_qa": curated_qa(cfg),
        "blog": voice_from_blog(cfg),
        "docs": voice_from_docs(cfg),
        "listings": voice_from_listings(cfg),
        "posts": voice_from_posts(cfg),
    }
    # Cap the voice generators so Q&A stays the majority.
    for name, cap in voice_caps.items():
        if name in raw:
            rows = raw[name][:]
            rng.shuffle(rows)
            raw[name] = rows[: int(cap)]

    seen, kept_by_cat, dropped_pii = set(), {}, 0
    for name, examples in raw.items():
        kept = []
        for ex in examples:
            text = "\n".join(m["content"] for m in ex["messages"])
            if blocked(text):
                dropped_pii += 1
                continue
            key = hashlib.sha256(
                re.sub(r"\s+", " ", text.lower()).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            kept.append(ex)
        kept_by_cat[name] = kept

    # Balance: target Q&A at qa_share of the total. Trim the larger side
    # (shuffled first, so trims are random rather than positional).
    for rows in kept_by_cat.values():
        rng.shuffle(rows)
    qa_total = sum(len(kept_by_cat[c]) for c in QA_CATEGORIES)
    voice_total = sum(len(v) for c, v in kept_by_cat.items()
                      if c not in QA_CATEGORIES)
    total = qa_total + voice_total
    if total and qa_total and voice_total:
        share = qa_total / total
        lo, hi = qa_share - 0.05, qa_share + 0.05
        if share > hi:  # trim Q&A proportionally, protecting the
            # hand-written examples (curated Q&A + troubleshooting)
            protected_qs = protected_questions(cfg)
            target_qa = int(voice_total * qa_share / (1 - qa_share))
            cut = qa_total - target_qa
            for c in QA_CATEGORIES:
                rows = kept_by_cat[c]
                keep = [e for e in rows
                        if e["messages"][1]["content"] in protected_qs]
                pool = [e for e in rows
                        if e["messages"][1]["content"] not in protected_qs]
                n_cut = min(len(pool), round(cut * len(rows) / qa_total))
                kept_by_cat[c] = keep + pool[: len(pool) - n_cut]
                cut -= n_cut
                if cut <= 0:
                    break
        elif share < lo:  # trim voice proportionally
            target_voice = int(qa_total * (1 - qa_share) / qa_share)
            cut = voice_total - target_voice
            for c in kept_by_cat:
                if c in QA_CATEGORIES:
                    continue
                rows = kept_by_cat[c]
                n_cut = min(len(rows), round(cut * len(rows) / voice_total))
                kept_by_cat[c] = rows[: len(rows) - n_cut]
                cut -= n_cut
                if cut <= 0:
                    break

    # Stratified split: eval takes its fraction from every category.
    train_set, eval_set = [], []
    counts = {}
    for name, rows in kept_by_cat.items():
        rows = rows[:]
        rng.shuffle(rows)
        n_eval = max(1, int(len(rows) * args.eval_frac)) if rows else 0
        eval_set.extend(rows[:n_eval])
        train_set.extend(rows[n_eval:])
        counts[name] = len(rows)
    rng.shuffle(train_set)
    rng.shuffle(eval_set)
    train_set = train_set[: args.max_examples]

    os.makedirs(out_dir, exist_ok=True)
    for fname, rows in (("train.jsonl", train_set), ("eval.jsonl", eval_set)):
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    kept_all = train_set + eval_set
    total_chars = sum(len(m["content"]) for ex in kept_all
                      for m in ex["messages"])
    qa_kept = sum(counts[c] for c in QA_CATEGORIES)
    print("Per-category example counts (after clean/dedupe/privacy filter):")
    for name in list(QA_CATEGORIES) + [c for c in counts
                                       if c not in QA_CATEGORIES]:
        tag = "Q&A  " if name in QA_CATEGORIES else "voice"
        print(f"  [{tag}] {name:15s} {counts[name]}")
    print(f"  {'TOTAL kept':21s} {len(kept_all)}  "
          f"(Q&A share: {qa_kept / max(1, len(kept_all)):.0%}; "
          f"dropped on privacy filter: {dropped_pii})")
    print(f"  train: {len(train_set)}   eval: {len(eval_set)}")
    print(f"  total chars: {total_chars:,}  (~{total_chars // 4:,} tokens)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
