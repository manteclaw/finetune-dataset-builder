# finetune-dataset-builder

Build a chat-format fine-tuning dataset from your own public corpus — a
service catalog, a folder of store listing drafts, a blog export, your
docs — with the two parts most dataset scripts skip:

1. **An audience-weighted category mix.** The dataset is weighted roughly
   **2/3 user-perspective Q&A** (questions your users will actually ask
   the fine-tuned model, generated from the corpus itself) to roughly
   **1/3 voice examples** (write-like-me examples, so the model keeps
   your style). The target share is configurable.
2. **A privacy filter that drops, never redacts.** Every example that
   mentions a personal identifier is removed from the dataset entirely
   before training. See below for why.

This builder was used to build the dataset for a real published
fine-tune: [manteclaw/manteclaw-32b](https://huggingface.co/manteclaw/manteclaw-32b)
on Hugging Face (a QLoRA fine-tune of Qwen3-32B).

## What it does

`build_dataset.py` reads a JSON config describing your corpus, generates
examples through a set of source adapters, cleans and dedupes them, runs
the privacy filter over every one, trims the categories to hit the
target Q&A/voice mix, and writes a stratified train/eval split as
`train.jsonl` / `eval.jsonl` in `{"messages": [...]}` chat format. It
prints a per-category report so you can see exactly what went in and how
much the privacy filter dropped.

### Source adapters

All adapters are optional; a missing or empty source is skipped.

| Adapter | Config key | Input | Generates |
|---|---|---|---|
| Catalog | `catalogs[]` | JSON list of `{name, path, price, desc, group}` items (or an HTML/JS file embedding a `var ENDPOINTS = [...]` array) | Per-item Q&A (what it does, what it costs, which item does X, what goes in the path, how to call it) + catalog-level Q&A computed from the data (counts, call-everything-once total, families, premium tier) |
| Listing drafts | `sources.listing_drafts_dir` | Folder of markdown listing drafts | "What does it do / check?", price and offline-behaviour Q&A, listing-copy voice examples, troubleshooting Q&A matched per listing |
| Blog export | `sources.blog_dir` | Folder of markdown posts (`# Title` + body) | "Short version: \<title\>?" Q&A answered with the post's lead + write-a-post voice examples |
| Docs | `sources.docs_dir` | Folder of markdown docs | Per-section "according to the docs, explain: \<heading\>" examples |
| Short posts | `sources.posts_dir` | Folder of `.txt`/`.md` posts | Short-form voice examples |
| Curated Q&A | `sources.curated_qa_file` | JSON list of `{"question", "answer"}` pairs you wrote by hand | Included as-is (after the privacy filter) and **protected during mix trimming** — generated examples are cut first |
| Troubleshooting | `sources.troubleshooting_file` | JSON list of `{"match", "question", "answer"}` | Attached to the listing whose title contains `match` |

Facts in generated answers — prices, paths, descriptions, counts — are
taken from your source data, never invented by the builder.

## The category mix

Users of a fine-tune built on a working corpus mostly ask it questions:
what does this endpoint cost, what does this tool check, what did that
post say. A dataset of pure voice examples produces a model that sounds
like you but can't answer anything; a dataset of pure Q&A produces a
competent stranger. The default target is ~67% Q&A / ~33% voice:

- Per-category **voice caps** (`mix.voice_caps`) stop a prolific blog or
  listing back-catalogue from swamping the mix before balancing starts.
- After filtering and dedupe, if the Q&A share lands outside a ±5-point
  band around the target, the larger side is trimmed proportionally
  (shuffled first, so trims are random, not positional).
- Hand-written examples (curated Q&A and troubleshooting pairs) are
  protected: generated examples are always trimmed before yours.

Set `mix.qa_share` in the config to move the target.

## The privacy filter — drop, don't redact

Every example, generated or hand-written, is checked against:

- **Built-in identifier patterns**: email addresses, EVM wallet
  addresses, and seed-phrase / private-key / mnemonic language.
- **Your terms** (`privacy.block_terms`): your name, your town, your
  postcode, your handles — whatever identifies you. These live in your
  config, not in the code, so the builder itself contains nobody's
  personal data.
- **Boilerplate stripping** runs first: sign-off lines carrying emails
  or your `privacy.boilerplate_terms` are removed line-wise, so a
  listing's prose can survive while its contact block doesn't. If
  personal content remains in the prose, the example is dropped.

Why drop instead of redact-and-keep? A redacted example still teaches
the model that text *shaped like* your personal details is normal
training material, and redaction is exactly as fallible as the regex
doing it — one missed variant and the real value is in the dataset.
Dropping costs you a few percent of examples and removes the whole
failure class.

**Honest limit:** the filter is a heuristic tripwire, not a guarantee.
It catches the shapes and terms it knows about. It will miss obfuscated,
misspelled, or unusually formatted identifiers, and it will occasionally
drop innocent text (a 12-word sentence is not a seed phrase, but "seed
phrase" the *phrase* will trip it). Read your generated dataset before
you train on it.

## Configure

Copy `config.example.json` to `config.json` and edit it. All values in
the example are placeholders. Paths are resolved relative to the config
file's directory. Key fields:

- `brand` — the name used in generated prompts ("Write a \<brand\> blog
  post…").
- `system_prompt` — attached to every example.
- `catalogs[]` — one object per catalog: `name`, `file`, `base_url`,
  `network`, `currency`, `payment_scheme`, `premium_group`, and an
  optional `call_instructions` template (placeholders `{base_url}`,
  `{path}`, `{price}`, `{currency}`, `{network}`, `{scheme}`) used for
  "how do I call this?" examples.
- `sources` — folders/files for the adapters above.
- `mix.qa_share`, `mix.voice_caps` — the mix controls.
- `privacy.block_terms`, `privacy.boilerplate_terms` — your identifiers.
- `limits.min_chars` / `limits.max_chars` — example length window.

`catalog.example.json`, `curated_qa.example.json`, and
`troubleshooting.example.json` show the input formats with fictional
placeholder content.

## Run

```bash
python3 build_dataset.py --config config.json [--out DIR] \
    [--max-examples N] [--eval-frac 0.05] [--seed 42]
```

Outputs `train.jsonl` and `eval.jsonl` (default location: the config
file's directory) and prints the per-category report, the kept Q&A
share, and how many examples the privacy filter dropped.

No dataset files are shipped in this repo — the builder and the filter
are the product. Generate your own from your own corpus.

## Train (companion script)

`train.py` is the QLoRA training entry point the generated dataset was
built for: Unsloth, 4-bit base load, LoRA r=16 on all linear layers,
checkpointing with automatic resume, merged 16-bit output ready for
upload.

```bash
pip install -r requirements.txt
python train.py --data train.jsonl --out ./out [--base Qwen/Qwen3-32B]
```

`--data`, `--out`, and `--base` can also come from the `TRAIN_DATA`,
`TRAIN_OUT`, and `BASE_MODEL` environment variables. Developed on a
single A100 80GB; a 32B base in 4-bit needs roughly that class of card.

## Honest limits

- Output quality is bounded by your corpus. The builder structures and
  balances what you already published; it cannot add knowledge that
  isn't in the sources, and facts are frozen at build time — rebuild
  the dataset when your catalog changes.
- This is a light-touch recipe: generated template Q&A plus your own
  writing teaches style, your facts, and your Q&A patterns. It is not a
  substitute for a large instruction-tuning corpus.
- The privacy filter is a tripwire (see above). Verify the output
  yourself before training, and never train on a corpus you haven't
  reviewed.

## License

MIT — see `LICENSE`.
