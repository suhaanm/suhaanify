"""Generate "AI draft -> owner's real text" training pairs with a local teacher model.

For every real sample (the target), the teacher writes what a typical AI assistant
would have produced for the same content (two intensities) plus a one-line brief.
The student model is then trained to map those AI-style inputs back to the real text.

Resumable: already-processed ids in the output file are skipped.
Usage: python scripts/gen_pairs.py [--limit N] [--batch 24]
"""
import argparse
import json
import os
import re
import sys
import time

import mlx.core as mx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from suhaanify.mlxsafe import apply as mlx_safe  # noqa: E402
from mlx_lm import batch_generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler

ROOT = os.path.join(os.path.dirname(__file__), "..")
SAMPLES = os.path.join(ROOT, "data", "processed", "samples.jsonl")
OUT = os.path.join(ROOT, "data", "processed", "teacher_raw.jsonl")
TEACHER = "mlx-community/Qwen3.5-4B-4bit"   # prose was done with gemma-4-26b-a4b-it-4bit

KIND = {
    "text": ("a short casual text message (each line is a separate message bubble)", "text message"),
    "email": ("an email", "email"),
    "essay": ("a piece of essay / school writing", "piece of writing"),
}

PROMPT = """You are helping build a dataset for a writing-style model. Below is {what}, written by a real person.

Write three alternative versions of the SAME content and return them as a JSON object:

"ai": how a typical AI assistant (like ChatGPT or Claude) would write this {short} if a user asked it to draft it. Use the assistant's usual polished, upbeat, complete-sentence style and typical AI phrasing and punctuation. Keep every point and the exact same meaning, including who is doing what (never swap "I" and "you"). Do NOT add new facts, names, numbers, places, reasons or details that are not in the original.
"formal": a more formal, more verbose AI-written version of the same content, again with no new facts and the same meaning.
"brief": one short request that the writer would type to an assistant to get this {short} written for them, in the second person, starting with a verb such as "Tell them", "Ask them", "Say", "Let them know" or "Write". Cover every point with the exact same meaning, add nothing, and do not copy the wording.

Original:
<<<
{text}
>>>

Return only the JSON object with keys "ai", "formal", "brief"."""


def build_prompt(tok, s):
    """Token ids for the teacher prompt (Gemma 4 thinking disabled)."""
    what, short = KIND[s["register"]]
    msgs = [{"role": "user", "content": PROMPT.format(what=what, short=short, text=s["text"])}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)


def parse(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not all(isinstance(d.get(k), str) and d[k].strip() for k in ("ai", "formal", "brief")):
        return None
    return {k: d[k].strip() for k in ("ai", "formal", "brief")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16, help="batch size for texts; prose uses 4")
    ap.add_argument("--teacher", default=TEACHER)
    ap.add_argument("--mem-gb", type=float, default=8.0, help="MLX memory cap")
    args = ap.parse_args()

    samples = [json.loads(l) for l in open(SAMPLES)]
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            try:
                done.add(json.loads(l)["id"])
            except Exception:
                pass
    todo = [s for s in samples if s["id"] not in done]
    # prose first (scarce, most valuable), then texts; similar lengths batched together
    todo.sort(key=lambda s: ({"essay": 0, "email": 1, "text": 2}[s["register"]], len(s["text"])))
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return

    print("mlx limits:", mlx_safe(mem_gb=args.mem_gb, wired_gb=min(4.0, args.mem_gb / 2)), flush=True)
    model, tok = load(args.teacher)
    sampler = make_sampler(temp=0.7, top_p=0.95)
    t0, n_ok, n_tok = time.time(), 0, 0
    with open(OUT, "a") as f:
        i = 0
        while i < len(todo):
            bs = args.batch if todo[i]["register"] == "text" else 4
            chunk = [s for s in todo[i: i + bs] if s["register"] == todo[i]["register"]] or todo[i: i + 1]
            prompts = [build_prompt(tok, s) for s in chunk]
            max_toks = [int(min(2000, 150 + 7 * len(s["text"].split()))) for s in chunk]
            res = batch_generate(model, tok, prompts, max_tokens=max_toks, sampler=sampler,
                                 prefill_batch_size=min(16, len(chunk)), completion_batch_size=len(chunk))
            for s, text in zip(chunk, res.texts):
                d = parse(text)
                n_tok += len(tok.encode(text))
                rec = {"id": s["id"], "ok": d is not None, "out": d, "raw_out": None if d else text[:2000],
                       "teacher": args.teacher}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_ok += d is not None
            f.flush()
            el = time.time() - t0
            i += len(chunk)
            print(f"[{i}/{len(todo)}] ok={n_ok} {n_tok / el:.0f} tok/s, {el / 60:.1f} min", flush=True)
            mx.clear_cache()


if __name__ == "__main__":
    main()
