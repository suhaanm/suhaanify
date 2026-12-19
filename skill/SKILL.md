---
name: suhaanify
description: Rewrite or write plain text (texts/DMs, emails, essays, applications) in Suhaan's own personal writing voice using the local `suhaanify` CLI (an on-device fine-tuned model). Use whenever Suhaan asks to "humanize", "make it sound like me", "write it in my voice/style", or when drafting any message, email or prose that will be sent or submitted as Suhaan. Not for code.
---

# suhaanify: write in Suhaan's voice

`suhaanify` is a local CLI backed by a small fine-tuned model trained on Suhaan's real writing.
It runs fully on this Mac: no network calls, no API keys.

## When to use
- Anything Suhaan will send or submit in their own name: text messages, DMs, emails, essays, statements, cover letters.
- After you draft something, pass the draft through `suhaanify` so it reads like Suhaan and not like an AI.
- Do NOT use it for code, commands, data, or text that is meant to be formal machine output.

## How
```bash
# rewrite a draft (kind of writing is auto-detected; force it with -r text|email|essay)
suhaanify "Hey! Just wanted to let you know I'm running about 15 minutes late. Sorry!"
suhaanify -r email < draft.txt

# write from a brief instead of rewriting
suhaanify --write -r text "tell mom I landed and will call after I reach halls"

# machine-readable result for agents (recommended)
suhaanify --json -r email < draft.txt
# -> {"output": "...", "register": "email", "warnings": [], "style_score": 0.93,
#     "meaning_score": 0.88, "entailment": 0.97, "candidates": [...]}
```

Rules for agents:
1. Put all the facts in your draft first (names, numbers, dates). Every candidate is checked locally: numbers and
   names from the input must survive, no new numbers or names may appear, and a small NLI model checks that the
   input supports everything the output says. Anything missing from the draft will be missing from the output.
2. If `warnings` is non-empty ("missing numbers", "added names", "meaning may have changed", "may be off-brief"),
   re-run once (sampling is random) or fix by hand, then re-check. `meaning_score` (0-1, similarity to the input)
   and `entailment` (0-1, input supports the output; null for long text and briefs) are there for your own checks.
3. Double-check dates, times and who-does-what in anything important: the local checks catch dropped or invented
   numbers and names, but not a time that moved to the wrong day.
4. `--write` drafts from the brief with the stock model first, then rewrites that draft in Suhaan's voice. Put every
   fact in the brief; anything the brief does not say may be filled in generically.
5. Text messages may come back as several short lines (separate bubbles). Use `--join` for a single line.
6. Links, code, and exact quotes: keep them out of the input and add them back afterwards.
7. Long documents: rewrite paragraph by paragraph (`-r essay`), not all at once (best under ~350 words per call).
8. For speed with many calls, start the warm server once: `suhaanify serve &` (the CLI uses it automatically).
   An OpenAI-compatible endpoint is also available at `http://127.0.0.1:8765/v1/chat/completions`
   (model `suhaanify-text`, `suhaanify-email` or `suhaanify-essay`; prefix the user message with `WRITE:` to write from a brief).
