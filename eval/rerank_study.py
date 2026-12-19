"""Does preferring less predictable candidates (higher perplexity under the stock model) help?

Phase "gen" (MLX): for each eval input, sample candidates with the deployed engine and record the engine's
features plus the candidate's mean log-loss under the stock model (adapter off).
Phase "judge" (PyTorch + MLX): score every candidate with the eval detectors (fakespot, hcroberta and the
Binoculars-style test, which uses a different model pair than the stock 2B), then compare selection rules.

Usage: python eval/rerank_study.py gen --model <base> --adapter <dir>
       python eval/rerank_study.py judge
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "eval", "out", "rerank_study.jsonl")


def items():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "eval", "out", "final-2b-q6.jsonl"))]
    return [r for r in rows if r["mode"] == "rewrite"]


def gen(model, adapter):
    import mlx.core as mx
    import mlx.nn as nn
    from suhaanify.engine import Voice
    v = Voice(model, adapter_path=adapter, scorer_path=os.path.join(ROOT, "artifacts", "style_scorer.joblib"))

    def logloss(texts):
        out = []
        with v._adapter_off():
            for t in texts:
                ids = v.tok.encode(t)[:512]
                if len(ids) < 3:
                    out.append(float("nan")); continue
                x = mx.array(ids)[None]
                lo = v.model(x[:, :-1])[0].astype(mx.float32)
                out.append(float(nn.losses.cross_entropy(lo, x[0, 1:], reduction="mean")))
        return out

    with open(OUT, "w") as fh:
        for k, it in enumerate(items()):
            cands, _ = v._round(it["input"], it["register"], "rewrite", 6, 0.75, 0.92)
            ll = logloss([c.text for c in cands])
            fh.write(json.dumps({"id": it["id"], "set": it["set"], "register": it["register"], "input": it["input"],
                                 "cands": [{"text": c.text, "score": c.score, "style": c.style, "sim": c.similarity,
                                            "ent": c.entailment, "viol": c.violations, "ll": l}
                                           for c, l in zip(cands, ll)]}, ensure_ascii=False) + "\n")
            if k % 20 == 0:
                print(k, flush=True)


def judge():
    sys.argv = sys.argv[:1]
    import score as S
    rows = [json.loads(l) for l in open(OUT)]
    texts = sorted({c["text"] for r in rows for c in r["cands"]})
    det = {d: dict(zip(texts, S.cached_scores(d, texts))) for d in ("fakespot", "hcroberta", "binoc")}
    rep = json.load(open(os.path.join(ROOT, "eval", "out", "report_final-2b-q6_final-08b-q6.json")))
    thr = rep["binoc_threshold_5pct_fpr"]

    def pick(r, w):
        ok = [c for c in r["cands"] if c["ll"] == c["ll"]]
        return max(ok, key=lambda c: c["score"] + w * np.clip(c["ll"] - 2.5, -1.5, 1.5))

    for reg in ("text", "prose"):
        sub = [r for r in rows if (r["register"] == "text") == (reg == "text")]
        print(f"\n{reg}: {len(sub)} inputs")
        for w in (0.0, 0.05, 0.1, 0.2, 0.3):
            ch = [pick(r, w) for r in sub]
            f = np.mean([det["fakespot"][c["text"]] > 0.5 for c in ch]) * 100
            h = np.mean([det["hcroberta"][c["text"]] > 0.5 for c in ch]) * 100
            b = np.mean([det["binoc"][c["text"]] < thr for c in ch if det["binoc"][c["text"]] == det["binoc"][c["text"]]]) * 100
            ent = np.mean([c["ent"] for c in ch if c["ent"] is not None])
            viol = np.mean([bool(c["viol"]) for c in ch]) * 100
            print(f"  w={w:<4} fakespot {f:5.1f}%  hcroberta {h:5.1f}%  binoculars {b:5.1f}%  | entail {ent:.3f}  "
                  f"violations {viol:4.1f}%  mean log-loss {np.mean([c['ll'] for c in ch]):.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("phase")
        ap.add_argument("--model", required=True)
        ap.add_argument("--adapter", required=True)
        a = ap.parse_args()
        gen(a.model, a.adapter)
    else:
        sys.path.insert(0, os.path.dirname(__file__))
        judge()
