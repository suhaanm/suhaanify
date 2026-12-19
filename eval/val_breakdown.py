"""Validation loss per checkpoint, broken down by register (text / email / essay) and mode (rewrite / write).

mlx-lm reports one token-weighted validation loss, which long essays dominate. This splits it so a
checkpoint can be picked for the thing that matters (mostly texts, plus emails and essays).

Usage: python eval/val_breakdown.py --model Qwen/Qwen3.5-2B --adapters adapters/qwen35-2b
"""
import argparse
import glob
import json
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def category(user_msg: str) -> str:
    mode = "write" if user_msg.startswith("Write") else "rewrite"
    reg = "email" if "email" in user_msg[:40] else "essay" if "piece of writing" in user_msg[:40] else "text"
    return f"{reg}/{mode}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data/sft/valid.jsonl"))
    a = ap.parse_args()

    from suhaanify.mlxsafe import apply
    apply(mem_gb=8.0, wired_gb=3.0)
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm import load

    model, tok = load(a.model, adapter_path=a.adapters)
    model.eval()
    rows = [json.loads(l)["messages"] for l in open(a.data)]
    enc = []
    for m in rows:   # tokenised exactly like mlx_lm.tuner.datasets.ChatDataset with mask_prompt
        toks = tok.apply_chat_template(m, return_dict=False)
        off = len(tok.apply_chat_template(m[:-1], add_generation_prompt=True, return_dict=False))
        enc.append((category(m[1]["content"]), toks, off))

    ckpts = sorted(glob.glob(os.path.join(a.adapters, "0*_adapters.safetensors")))
    ckpts.append(os.path.join(a.adapters, "adapters.safetensors"))
    results = {}
    for ck in ckpts:
        model.load_weights(ck, strict=False)
        tot, cnt = defaultdict(float), defaultdict(int)
        for cat, toks, off in enc:
            x = mx.array(toks)[None]
            logits = model(x[:, :-1])[0, off - 1:]
            ce = nn.losses.cross_entropy(logits.astype(mx.float32), x[0, off:], reduction="sum")
            n = len(toks) - off
            v = ce.item()
            for key in (cat, cat.split("/")[0], "all"):
                tot[key] += v
                cnt[key] += n
        name = re.sub(r"_adapters.safetensors|.safetensors", "", os.path.basename(ck))
        results[name] = {k: round(tot[k] / cnt[k], 3) for k in sorted(tot)}
        results[name]["_tokens"] = dict(cnt)
        print(name, {k: v for k, v in results[name].items() if k != "_tokens"}, flush=True)
    json.dump(results, open(os.path.join(a.adapters, "val_breakdown.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
