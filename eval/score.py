"""Score generated outputs: AI-detector verdicts, authorship, meaning preservation, style stats.

Usage: python eval/score.py eval/out/<name>.jsonl [more.jsonl ...]
Everything runs locally (PyTorch on MPS/CPU + MLX); no text leaves the machine.

Detectors (P(AI), threshold 0.5 unless noted):
  desklib   desklib/ai-text-detector-v1.01 (DeBERTa-v3-large; top of the RAID leaderboard when released)
  fakespot  fakespot-ai/roberta-base-ai-text-detection-v1
  hcroberta Hello-SimpleAI/chatgpt-detector-roberta
  binoc     Binoculars-style zero-shot score with Qwen3.5-0.8B base/instruct as observer/performer,
            threshold calibrated to a 5% false-positive rate on the owner's real held-out text
Authorship: char n-gram classifier "owner vs the owner's friends" (texts only), trained on train-split data.
"""
import json
import os
import re
import sqlite3
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from suhaanify.normalize import normalize_text  # noqa: E402

import torch  # noqa: E402
from torch import nn  # noqa: E402
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel  # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
if DEV == "mps":
    torch.mps.set_per_process_memory_fraction(0.3)   # keep the detectors to a small slice of memory
CACHE = os.path.join(ROOT, "eval", "cache")
os.makedirs(CACHE, exist_ok=True)


# ----------------------------------------------------------------- detectors
class DesklibAIDetectionModel(PreTrainedModel):
    config_class = AutoConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()   # transformers >= 5 needs this for weight loading bookkeeping

    def forward(self, input_ids, attention_mask=None):
        h = self.model(input_ids, attention_mask=attention_mask)[0]
        m = attention_mask.unsqueeze(-1).expand(h.size()).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return self.classifier(pooled)


def _batched(texts, fn, bs=16):
    out = []
    for i in range(0, len(texts), bs):
        out.extend(fn(texts[i:i + bs]))
    return out


def detector_desklib():
    name = "desklib/ai-text-detector-v1.01"
    tok = AutoTokenizer.from_pretrained(name)
    model = DesklibAIDetectionModel.from_pretrained(name).to(DEV).eval()

    def run(texts):
        enc = tok(texts, truncation=True, max_length=768, padding=True, return_tensors="pt").to(DEV)
        with torch.no_grad():
            return torch.sigmoid(model(enc["input_ids"], enc["attention_mask"])).squeeze(-1).float().cpu().tolist()
    return lambda texts: _batched(texts, run, 8)


def detector_hf(name, ai_label_words=("ai", "fake", "chatgpt", "machine", "generated")):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(DEV).eval()
    labels = {i: l.lower() for i, l in model.config.id2label.items()}
    ai_idx = [i for i, l in labels.items() if any(w in l for w in ai_label_words)]
    ai_idx = ai_idx[0] if ai_idx else 1

    def run(texts):
        enc = tok(texts, truncation=True, max_length=512, padding=True, return_tensors="pt").to(DEV)
        with torch.no_grad():
            p = torch.softmax(model(**enc).logits.float(), -1)[:, ai_idx]
        return p.cpu().tolist()
    return lambda texts: _batched(texts, run, 16)


def detector_binoculars():
    import mlx.core as mx
    from suhaanify.mlxsafe import apply as mlx_safe
    mlx_safe(mem_gb=6.0, wired_gb=2.0)
    from mlx_lm import load
    obs, tok = load("Qwen/Qwen3.5-0.8B-Base")
    perf, _ = load("Qwen/Qwen3.5-0.8B")

    def one(text):
        ids = tok.encode(text)[:512]
        if len(ids) < 4:
            return float("nan")
        x = mx.array(ids)[None]
        lo = obs(x)[0, :-1].astype(mx.float32)
        lp = perf(x)[0, :-1].astype(mx.float32)
        tgt = mx.array(ids[1:])
        lso = lo - mx.logsumexp(lo, -1, keepdims=True)
        lsp = lp - mx.logsumexp(lp, -1, keepdims=True)
        ppl = -mx.take_along_axis(lso, tgt[:, None], -1).mean()
        xppl = -(mx.exp(lsp) * lso).sum(-1).mean()
        return float(ppl / xppl)
    return lambda texts: [one(t) for t in texts]


DETECTORS = {
    "desklib": detector_desklib,
    "fakespot": lambda: detector_hf("fakespot-ai/roberta-base-ai-text-detection-v1"),
    "hcroberta": lambda: detector_hf("Hello-SimpleAI/chatgpt-detector-roberta"),
    "binoc": detector_binoculars,
}


def cached_scores(det_name, texts):
    path = os.path.join(CACHE, f"{det_name}.json")
    cache = json.load(open(path)) if os.path.exists(path) else {}
    todo = sorted({t for t in texts if t not in cache})
    if todo:
        fn = DETECTORS[det_name]()
        for t, s in zip(todo, fn(todo)):
            cache[t] = s
        json.dump(cache, open(path, "w"))
    return [cache[t] for t in texts]


# ----------------------------------------------------------------- authorship
def friends_texts(limit=6000):
    """Incoming messages from the owner's chats (other people), grouped into bursts and normalised."""
    db = os.path.expanduser("~/Library/Messages/chat.db")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from extract_messages import decode_attributed_body
    rows = con.execute("""select m.date, m.text, m.attributedBody, coalesce(cmj.chat_id, 0) from message m
        left join chat_message_join cmj on cmj.message_id=m.ROWID
        where m.is_from_me=0 and m.associated_message_type=0 and m.date > 694224000000000000 order by m.date""").fetchall()
    bursts, cur, last = [], defaultdict(list), {}
    for d, t, b, c in rows:
        t = (t or decode_attributed_body(b) or "").replace("￼", "").strip()
        if not t or t.startswith(("Reacted", "Loved", "Liked", "Laughed")) or "http" in t:
            continue
        if c in last and d - last[c] > 180e9 and cur[c]:
            bursts.append("\n".join(cur[c])); cur[c] = []
        cur[c].append(t); last[c] = d
    out = [normalize_text(b) for b in bursts]
    out = [o for o in out if len(o.split()) >= 4]
    rng = np.random.default_rng(0)
    rng.shuffle(out)
    return out[:limit]


def authorship_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import Pipeline
    test_ids = {json.loads(l)["id"] for l in open(os.path.join(ROOT, "data/sft/test_meta.jsonl"))}
    mine_tr, mine_te = [], []
    for l in open(os.path.join(ROOT, "data/processed/samples.jsonl")):
        s = json.loads(l)
        if s["register"] == "text":   # same (current) normaliser as the friends' side and the model outputs
            (mine_te if s["id"] in test_ids else mine_tr).append(normalize_text(s["raw"]))
    fr = friends_texts()
    fr_te, fr_tr = fr[:400], fr[400:]
    pipe = Pipeline([("v", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=3, sublinear_tf=True)),
                     ("lr", LogisticRegression(C=2.0, max_iter=3000, class_weight="balanced"))])
    pipe.fit(mine_tr + fr_tr, [1] * len(mine_tr) + [0] * len(fr_tr))
    p = pipe.predict_proba(mine_te + fr_te)[:, 1]
    auc = roc_auc_score([1] * len(mine_te) + [0] * len(fr_te), p)
    return pipe, auc, float(np.mean(p[: len(mine_te)])), float(np.mean(p[len(mine_te):]))


# ----------------------------------------------------------------- meaning & style
def embedder():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEV)
    return lambda a, b: [float(x) for x in (m.encode(a, normalize_embeddings=True) * m.encode(b, normalize_embeddings=True)).sum(1)]


def style_stats(texts):
    def f(t):
        w = t.split()
        lines = [l for l in t.split("\n") if l.strip()]
        sents = [s for s in re.split(r"[.!?]+\s|\n", t) if s.strip()]
        return dict(words=len(w), words_per_line=len(w) / max(1, len(lines)),
                    words_per_sent=len(w) / max(1, len(sents)),
                    commas=t.count(",") / max(1, len(w)) * 100, excl=t.count("!") / max(1, len(w)) * 100,
                    dashes=(t.count("—") + t.count("–")) / max(1, len(w)) * 100)
    rows = [f(t) for t in texts]
    return {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0]} if rows else {}


def main(paths):
    from sklearn.metrics import roc_auc_score
    runs = {os.path.basename(p).replace(".jsonl", ""): [json.loads(l) for l in open(p)] for p in paths}
    first = next(iter(runs.values()))
    held = [r for r in first if r["set"] == "heldout" and r["mode"] == "rewrite"]
    human = [r["target"] for r in held]
    ai_in = [r["input"] for r in held] + [r["input"] for r in first if r["set"] == "fresh" and r["mode"] == "rewrite"]

    report = {"n_heldout": len(held)}
    auth, auth_auc, auth_me, auth_fr = authorship_model()
    report["authorship_auc_real_vs_friends"] = round(auth_auc, 3)
    report["authorship_p_owner_real_heldout"] = round(auth_me, 3)
    report["authorship_p_owner_friends_heldout"] = round(auth_fr, 3)
    sim = embedder()

    groups = {"human_real": human, "ai_input": ai_in}
    for name, rows in runs.items():
        for key in ("raw", "output"):
            groups[f"{name}:{key}"] = [r[key] for r in rows if r["mode"] == "rewrite"]
    # emails + essays on their own: detectors are built for longer prose, and that is where they matter most
    groups["human_real|prose"] = [r["target"] for r in held if r["register"] != "text"]
    groups["ai_input|prose"] = [r["input"] for r in first if r["mode"] == "rewrite" and r["register"] != "text"]
    for name, rows in runs.items():
        groups[f"{name}:output|prose"] = [r["output"] for r in rows if r["mode"] == "rewrite" and r["register"] != "text"]
        groups[f"{name}:output|write-prose"] = [r["output"] for r in rows if r["mode"] == "write" and r["register"] != "text"]
    det = {}
    for d in DETECTORS:
        try:
            det[d] = {g: cached_scores(d, ts) for g, ts in groups.items()}
        except Exception as e:  # keep going if one detector cannot load
            print("detector failed", d, e)
    # Binoculars: lower = more AI-like; calibrate threshold at 5% FPR on real text
    if "binoc" in det:
        hb = np.array([x for x in det["binoc"]["human_real"] if x == x])
        thr = float(np.quantile(hb, 0.05))
        report["binoc_threshold_5pct_fpr"] = round(thr, 4)
        aib = np.array([x for x in det["binoc"]["ai_input"] if x == x])
        report["binoc_auc_human_vs_ai"] = round(float(roc_auc_score([1] * len(hb) + [0] * len(aib), list(hb) + list(aib))), 3)

    table = {}
    for g, ts in groups.items():
        row = {"n": len(ts)}
        for d, scores in det.items():
            s = np.array(scores[g], dtype=float)
            s = s[~np.isnan(s)]
            if d == "binoc":
                row["binoc_flag%"] = round(float((s < report["binoc_threshold_5pct_fpr"]).mean() * 100), 1)
            else:
                row[f"{d}_flag%"] = round(float((s > 0.5).mean() * 100), 1)
                row[f"{d}_meanP"] = round(float(s.mean()), 3)
        row.update(style_stats(ts))
        table[g] = row
    report["groups"] = table

    for name, rows in runs.items():
        for key in ("raw", "output"):
            rw = [r for r in rows if r["mode"] == "rewrite"]
            hs = [r for r in rw if r["set"] == "heldout"]
            texts_only = [r for r in rw if r["register"] == "text"]
            m = {
                "meaning_sim_to_input": round(float(np.mean(sim([r["input"] for r in rw], [r[key] for r in rw]))), 3),
                "meaning_sim_to_real": round(float(np.mean(sim([r["target"] for r in hs], [r[key] for r in hs]))), 3),
                "authorship_p_owner_texts": round(float(np.mean(auth.predict_proba([r[key] for r in texts_only])[:, 1])), 3),
                "warnings%": round(100 * float(np.mean([bool(r.get("warnings")) for r in rw])), 1) if key == "output" else None,
            }
            report[f"{name}:{key}"] = m
        report["real_meaning_sim_to_ai_input"] = round(float(np.mean(sim([r["input"] for r in held], human))), 3)
    out = os.path.join(ROOT, "eval", "out", "report_" + "_".join(runs) + ".json")
    json.dump(report, open(out, "w"), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
