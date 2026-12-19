# Suhaanify

**A 2B-parameter model, fine-tuned on my own pre-ChatGPT writing, that rewrites any draft so it sounds like me.**

My AI agents write my messages and emails in the same polished assistant voice as everyone else's.
Suhaanify is the last step before anything goes out in my name: it takes a draft (or a one-line brief)
and returns what I would actually have typed. It is a small open model, fine-tuned on my sent messages,
emails and school writing from before December 2022, and it runs entirely on my Mac. Data preparation,
training, the run-time checks and the evaluation all run locally, with no API calls at any stage.

It ships as a CLI my agents call, an OpenAI-compatible local endpoint and a small desktop app.

```
$ suhaanify "Hey! Just wanted to let you know that I'm running about 15 minutes late — the tube is
  delayed. Sorry about that! Feel free to grab a table and I'll be there as soon as I can."

Ohh I'm running 15 mins late
Tube delayed
Sorry
Grab a table and I'll come as soon as possible
```

The short version: for short messages, open-source detectors flag the output as AI about as rarely as
my real texts, the meaning survives, and an authorship classifier rates it almost as likely to be mine
as my real texts. Emails and essays improve a lot but are still flagged about twice as often as my real
prose.

## What I found

All numbers are on writing the model never saw: held-out pieces of my real writing (130), AI-written
drafts of them, and 36 fresh drafts I made up in typical assistant style. Full tables and every fresh
example are in [eval/REPORT.md](eval/REPORT.md).

| Share flagged as AI-written | my real writing | AI drafts (input) | Suhaanify output |
|---|---|---|---|
| fakespot RoBERTa | 7% | 60% | 11% |
| Hello-SimpleAI RoBERTa | 0% | 29% | 1% |
| Binoculars-style zero-shot test | 5% | 30% | 9% |
| fakespot, emails and essays only | 20% | 81% | 42% |
| Binoculars, emails and essays only | 10% | 50% | 15% |

1. **Texts come out close to human.** The rewrite cuts fakespot detection from 60% to 11% (7% for my
   real texts) and the Binoculars-style test from 30% to 9% (5% for mine; its threshold is set so 5%
   of my real writing is flagged). The style moves the same way: 11 words per line instead of 17, and
   0.8 commas per 100 words instead of 5.8 (mine: 8.6 and 0.6).
2. **It keeps the meaning.** Outputs average 0.91 cosine similarity to the input. When a real version
   exists, they are *closer* to what I actually wrote (0.90) than the AI draft was (0.86). An NLI model
   rates the input as supporting the rewrite with mean probability 0.93.
3. **It sounds like me, not just "human".** A character n-gram classifier trained to tell my texts from
   my friends' (AUC 0.86) gives the outputs P(me) = 0.69, against 0.71 for my real texts and 0.29 for
   my friends'.
4. **Emails and essays are the hard part.** They start far more AI-like (81% flagged by fakespot) and
   end at 42%, against 20% for my real prose. Long polished AI essays keep some of their structure;
   short plain drafts work best.
5. **One detector can't judge casual text at all.** desklib's DeBERTa detector flags 75% of my genuine
   pre-2022 texts as AI, so its verdicts on short messages say nothing. I report it in the full tables
   but don't rely on it.
6. **Smaller wasn't better.** I trained Qwen3.5-0.8B on identical data. It evades the detectors very
   slightly better (fakespot 10.8% vs 12.0%) but makes clearly more mistakes when you read the
   outputs: doubled greetings, garbled sentences, an email written to me instead of from me. The 2B
   is the default.

These are three open detectors and one zero-shot test; commercial detectors differ and change over
time, so none of this is a guarantee.

## How it works

**Data.** My sent iMessages and WhatsApp messages (only from my own handles), sent emails from before
Dec 2022, and essays, letters and stories from before Dec 2022. Anything someone else wrote is
excluded: handouts, statements drafted by others, other people's messages on shared devices, and
pasted or forwarded text. So are later messages that might be AI-assisted and any line with a phone
number, email address or ID. That leaves 5,442 pieces: 5,328 message bursts (45k words), 52 emails and
62 essay passages (17k words).

**"Clean but casual."** I wanted my voice, not my typos. [`normalize.py`](suhaanify/normalize.py)
rewrites texting spellings (u → you, ur → your/you're by context, idk → I don't know, nooo → no,
dont → don't, i → I, one-key slips like "stuoid") but keeps my words, order and line breaks. It runs
on the training targets, so the model learns clean output natively, and again on its output as a
safety net.

**Training pairs, generated backwards.** There is no dataset of "AI draft → what I'd have written",
so I made one. For every real piece, a larger local model (Gemma 4 26B-A4B for prose, Qwen3.5-4B for
texts) writes what a typical assistant would have produced with the same content, a more formal version,
and a one-line brief ("Tell them you're running late"). Drafts are thrown out if they invent numbers
or names, balloon in length, bring in content my text never mentions, or drift in meaning (MiniLM
similarity below a per-kind threshold). The student learns *AI draft → my real text* and
*brief → my real text*.

**Fine-tuning.** LoRA (rank 16, all layers) on Qwen3.5-2B with MLX on an M2 Max: 4,258 training
examples, about 45 minutes. The first run overfit the scarce emails and essays: their validation loss
rose (emails 2.24 → 2.50, essays 2.14 → 2.56) while texts kept improving. So v2 shows each email or
essay at most twice per epoch, and I pick the checkpoint by per-kind validation loss
([`val_breakdown.py`](eval/val_breakdown.py)). The base model is quantised to 6 bits and the adapter
stays separate: validation loss is 1.387 in bf16, 1.388 at 8 bits, 1.390 at 6 bits and 1.419 at 4 bits.

**Best-of-6 with local checks.** At run time it samples six candidates and picks one using only
small on-device models:

* hard rules: every number and name in the input must survive, and none may be invented (number
  words count, so "five" matches "5");
* meaning: MiniLM embedding similarity (22M parameters) and an NLI entailment check (13M) that the
  input supports everything the output says, which catches flipped or invented points;
* style: a character n-gram classifier ("sounds like me vs sounds like an assistant"), plus penalties
  for AI tells (em dashes, "delve", "I hope this email finds you well");
* coverage and copying: candidates that leave out part of a brief, or copy prose drafts verbatim,
  lose points.

Both checking models run in MLX through a small [BERT reimplementation](suhaanify/meaning.py) that
matches the reference outputs to within 3e-7, so the runtime needs no PyTorch.

**Writing from a brief.** With `--write`, the stock model (adapter switched off) drafts from the brief
first, since it handles "you" vs "me" and long-form content better. Then the adapter rewrites that
draft in my voice.

## Engineering notes

* **Keeping macOS responsive while training.** Training Qwen3.5 kept dying with a Metal
  "Impacting Interactivity" error: macOS kills GPU work that runs too long, even with memory to spare.
  I traced it to two long kernels: the Python loop for Qwen3.5's gated-delta linear attention, and the
  LM-head backward pass over its 248k-token vocabulary. [`train_patches.py`](suhaanify/train_patches.py)
  swaps in MLX's fused `gated_delta_update` kernel and computes the loss in 256-row chunks; both are
  checked to give the same loss.
* **Not crashing the Mac.** An earlier ML job had crashed this machine, so every heavy step runs
  under [`guard.py`](scripts/guard.py). It is a watchdog that pauses a job when free memory gets
  low, kills it if things get worse, and refuses to start a second heavy job. MLX memory is capped too
  ([`mlxsafe.py`](suhaanify/mlxsafe.py)). Over the whole project it paused training once, for two
  seconds, and the Mac never swapped.
* **The server** pins all MLX work to one worker thread, since MLX streams are thread-local.
* **Footprint:** 1.6 GB on disk and about 2.7 GB of memory. With the server warm, a text takes about
  1 s, an email or essay paragraph 2–3 s, and a paragraph written from a brief about 10 s.

## Use it

```bash
suhaanify "Thank you so much for your help today! I really appreciate it."
pbpaste | suhaanify -r email               # rewrite the email on the clipboard
suhaanify --write "tell mom I landed safely and will call from halls"
suhaanify --json -r essay < para.txt       # for agents: output, warnings, scores, alternatives
suhaanify serve &                          # keep the model warm
open ~/Applications/Suhaanify.app          # desktop app
```

Kinds of writing (`-r`): `text`, `email`, `essay`; the default guesses. While the server or the app is
running, there is also an OpenAI-compatible endpoint at `http://127.0.0.1:8765/v1/chat/completions`
(models `suhaanify-text`, `suhaanify-email`, `suhaanify-essay`).
[`skill/SKILL.md`](skill/SKILL.md) tells coding agents when and how to call it.

## Train it on your own writing

This repo has the code only. My messages, the trained adapter and the style classifier are not
included: they were trained on private conversations and can contain fragments of them. To build
your own on an Apple Silicon Mac (32 GB recommended):

1. `uv venv && uv pip install -e ".[train]"`
2. Copy `config.example.json` to `data/config.json` and fill in your own handles, addresses and
   cutoff date. Optionally list names you type in lower case in `data/names.txt` so they get
   capitalised. Everything in `data/` stays private and is ignored by git.
3. Give your terminal Full Disk Access so it can read Messages, Mail and Notes.
4. Documents go in `data/raw/docs_*.jsonl`, one JSON object per file: `path`, `verdict`
   (`own`, `partial`, `not_own`, ...), `kind`, `pieces`, `approx_date`. In my case, two agents read the
   old files and classified each one with a reason; only `own` and `partial` are used.
5. Put your own name in [`prompts.py`](suhaanify/prompts.py) and in `OWNER_NAMES` in
   [`engine.py`](suhaanify/engine.py).

```bash
G=".venv/bin/python scripts/guard.py --"     # memory watchdog for heavy steps; run them one at a time
.venv/bin/python scripts/extract_messages.py && .venv/bin/python scripts/extract_mail.py
.venv/bin/python scripts/extract_notes.py data/raw/notes_pre2023.json
.venv/bin/python scripts/build_dataset.py
$G .venv/bin/python scripts/gen_pairs.py                  # teacher drafts, ~75 min on an M2 Max
.venv/bin/python scripts/make_sft.py && .venv/bin/python scripts/train_scorer.py
$G .venv/bin/python scripts/train.py --model Qwen/Qwen3.5-2B --name qwen35-2b-v2 --epochs 1.2
$G .venv/bin/python eval/val_breakdown.py --model Qwen/Qwen3.5-2B --adapters adapters/qwen35-2b-v2
#   copy the best checkpoint to adapters/qwen35-2b-v2-best/adapters.safetensors (+ adapter_config.json)
$G .venv/bin/python scripts/export.py --model Qwen/Qwen3.5-2B --adapter adapters/qwen35-2b-v2-best --bits 6
./install.sh                                               # CLI, app and runtime in ~/.local
$G .venv/bin/python eval/generate.py --model artifacts/model --adapter artifacts/adapter --name mine
$G .venv/bin/python eval/score.py eval/out/mine.jsonl
.venv/bin/python eval/report.py eval/out/report_mine.json --best mine
```

## Limits

* Dates and times can slip: in one test, "Friday at 2pm" became "the Thursday meeting at 2pm".
  The checks catch dropped or invented numbers and names, not a time that moves to another day.
* Writing from a brief fills in generic details when the brief is thin, so put every fact in it.
* It writes the way I wrote at school, including my old email habits, like opening with
  "Respected Professor".
* It is for plain prose. Keep links, code and exact quotes out of the input.

## License

MIT for the code. The models it builds on keep their own licences: Qwen3.5 (Apache-2.0),
all-MiniLM-L6-v2 (Apache-2.0) and xtremedistil-l6-h256 NLI (MIT).
