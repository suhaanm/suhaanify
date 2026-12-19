"""Generate outputs for the held-out test set and the fresh (unseen, AI-written) inputs.

Usage: python eval/generate.py --model Qwen/Qwen3.5-2B --adapter adapters/qwen35-2b --name qwen35-2b [--n 4]
Writes eval/out/<name>.jsonl with raw (n=1) and best-of-N outputs.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from suhaanify.engine import Voice  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-test", type=int, default=120)
    ap.add_argument("--scorer", default=os.path.join(ROOT, "artifacts", "style_scorer.joblib"))
    a = ap.parse_args()

    v = Voice(a.model, adapter_path=a.adapter, scorer_path=a.scorer)
    items = []
    test = [json.loads(l) for l in open(os.path.join(ROOT, "data/sft/test_meta.jsonl"))]
    texts = [t for t in test if t["register"] == "text"][: a.max_test]
    prose = [t for t in test if t["register"] != "text"]
    for t in texts + prose:
        if "ai" in t["variants"]:
            items.append(dict(set="heldout", id=t["id"], register=t["register"], mode="rewrite",
                              input=t["variants"]["ai"], target=t["target"]))
        if "brief" in t["variants"] and t["register"] != "text":
            items.append(dict(set="heldout", id=t["id"] + "-b", register=t["register"], mode="write",
                              input=t["variants"]["brief"], target=t["target"]))
    for l in open(os.path.join(ROOT, "eval/fresh_inputs.jsonl")):
        f = json.loads(l)
        items.append(dict(set="fresh", id=f["id"], register=f["register"], mode=f["mode"], input=f["input"], target=None))

    os.makedirs(os.path.join(ROOT, "eval/out"), exist_ok=True)
    out_path = os.path.join(ROOT, "eval/out", f"{a.name}.jsonl")
    t0 = time.time()
    with open(out_path, "w") as fh:
        for k, it in enumerate(items):
            res = v.humanize(it["input"], it["register"], it["mode"], n=a.n)
            it["raw"] = res["candidates"][-1]["text"] if a.n == 1 else v.raw_generate(it["input"], it["register"], it["mode"], n=1)[0]
            it["output"] = res["output"]
            it["drafts"] = res.get("drafts", [])
            it["warnings"] = res["warnings"]
            it["style_score"] = res["style_score"]
            it["meaning_score"] = res.get("meaning_score")
            it["entailment"] = res.get("entailment")
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
            if k % 20 == 0:
                print(f"{k}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    print("wrote", out_path, f"{time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()
