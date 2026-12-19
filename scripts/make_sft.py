"""Turn (real sample, teacher variants) into chat-format SFT data with clean splits.

Quality gates on every teacher variant:
  * numbers in the AI draft must all appear in the real text (no invented specifics)
  * capitalised words in the AI draft (not sentence-initial) must appear in the real text
  * length ratio limits (AI drafts that balloon are usually hallucinating)
  * few content words the real text never mentions
  * meaning similarity (MiniLM cosine) between draft and real text: drops pairs where the teacher misread
    the text, which would otherwise teach the student to change or invent meaning
Name casing: lower-case names in the real text ("sam") are capitalised when the
teacher capitalised them mid-sentence ("Sam"), so the model never learns to
lower-case names it is given.

Splits: whole documents are held out for essays (no paragraph leakage); emails and texts are assigned by a
hash of the sample id, so the split stays stable when filters change. Output: data/sft/{train,valid,test}.jsonl, data/sft/test_meta.jsonl
"""
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from suhaanify.normalize import normalize_prose, normalize_text  # noqa: E402
from suhaanify.prompts import chat  # noqa: E402
from owner_config import load as load_config  # noqa: E402

try:
    from wordfreq import zipf_frequency
except ImportError:
    zipf_frequency = lambda w, l: 3.0  # noqa: E731

ROOT = os.path.join(os.path.dirname(__file__), "..")
P = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "data", "sft")
random.seed(7)
CFG = load_config()

TEST_DOCS = set(CFG["test_docs"])       # essays held out entirely
EXCLUDE = re.compile(CFG["exclude_text"]) if CFG["exclude_text"] else None   # text written by someone else
N_TEST = {"text": 220, "email": 6}
N_VALID = {"text": 150, "email": 3, "essay": 4}
PROSE_REPEAT = 1            # v1 used 2 x 3 variants = 6 exposures/epoch and overfit emails/essays
PROSE_MAX_VARIANTS = 2      # at most 2 drafts per email/essay per epoch (prefer the AI draft and the brief)
TEXT_MIX = [("ai", 0.65), ("formal", 0.15), ("brief", 0.2)]
MIN_COS = {"ai": 0.62, "formal": 0.60, "brief": 0.50}   # MiniLM cosine(draft, real text)

NUM = re.compile(r"\d+(?:[.,:]\d+)?")
WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")
STARTERS = {"i", "i'm", "i've", "i'll", "i'd", "hey", "hi", "hello", "dear", "thanks", "thank", "please", "best",
            "regards", "sincerely", "warm", "kind", "cheers", "ok", "okay", "yes", "no", "oh", "wow", "haha"}


def sentence_initial_positions(text):
    pos = set()
    for m in re.finditer(r"(^|[.!?…:\n]\s*|[\"“(]\s*)([A-Za-z])", text):
        pos.add(m.start(2))
    return pos


def caps_words(text):
    """Capitalised words that are not at a sentence start."""
    init = sentence_initial_positions(text)
    return {m.group(0) for m in WORD.finditer(text) if m.group(0)[0].isupper() and m.start() not in init}


AI_FILLER = set("""currently just wanted know let actually really definitely absolutely please thanks thank kindly
inform informing regarding would like happy hope sure quick update note touch reach glad great wonderful amazing
appreciate appreciated apologize apologies sorry certainly indeed simply truly quite rather moment soon later
message letting assistance assist help helpful matter regard request requesting confirm confirming
mention mentioning wish wishing feel free anything something everything someone""".split())


def stem(w):
    w = w.lower().strip("'’")
    for suf in ("ingly", "edly", "ing", "ed", "es", "ly", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def novel_words(variant, target):
    """Content words the draft introduces that the real text never mentions."""
    tw = {stem(w) for w in WORD.findall(target)}
    tw |= {w[:5] for w in tw if len(w) >= 5}
    out = []
    for w in WORD.findall(variant):
        lw = w.lower().strip("'’")
        if len(lw) < 3 or lw in AI_FILLER or zipf_frequency(lw, "en") >= 5.2:
            continue
        st = stem(lw)
        if st in tw or st[:5] in tw:
            continue
        out.append(lw)
    return out


LEN_LIMITS = {  # max draft words = a * real words + b (drafts that balloon are padding or inventing)
    "text": {"ai": (2.2, 4), "formal": (3.0, 6), "brief": (2.0, 10)},
    "prose": {"ai": (3.0, 20), "formal": (4.0, 30), "brief": (2.0, 40)},
}


def faithful(variant, target, kind, register="text"):
    if not variant or not variant.strip():
        return False
    tw, vw = len(target.split()), len(variant.split())
    a, b = LEN_LIMITS["text" if register == "text" else "prose"][kind]
    if vw > a * tw + b:
        return False
    allowed = {"ai": 0.2, "formal": 0.4, "brief": 0.35}[kind]
    if len(set(novel_words(variant, target))) > max(2, allowed * tw):
        return False
    tnums = set(NUM.findall(target))
    if any(n not in tnums for n in NUM.findall(variant)):
        return False
    tlow = {w.lower().strip("'’") for w in WORD.findall(target)}
    for w in caps_words(variant):
        lw = w.lower().strip("'’")
        base = re.sub(r"'s$|’s$", "", lw)
        if lw in STARTERS or base in tlow or lw in tlow:
            continue
        if zipf_frequency(lw, "en") >= 4.5:   # ordinary word capitalised for style (e.g. "Thank")
            continue
        return False
    return True


def fix_name_case(target, variant):
    """Capitalise names the teacher capitalised mid-sentence but the real text had lower-case."""
    caps = {}
    for w in caps_words(variant):
        caps.setdefault(w.lower(), w)
    def rep(m):
        w = m.group(0)
        lw = w.lower()
        if w.islower() and lw in caps and len(lw) >= 3 and zipf_frequency(lw, "en") < 4.0:
            return caps[lw]
        return w
    return WORD.sub(rep, target)


def pick_kind(d):
    r, acc = random.random(), 0.0
    for k, p in TEXT_MIX:
        acc += p
        if r <= acc:
            return k
    return "ai"


def main():
    samples = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(P, "samples.jsonl"))}
    teacher = {}
    for l in open(os.path.join(P, "teacher_raw.jsonl")):
        r = json.loads(l)
        if r["ok"]:
            teacher[r["id"]] = r["out"]
    stats = Counter()
    items = []
    for sid, s in samples.items():
        if EXCLUDE and EXCLUDE.search(s["text"]):      # e.g. a section of a shared note written by someone else
            stats["not owner's writing"] += 1
            continue
        d = teacher.get(sid)
        if not d:
            stats["no teacher output"] += 1
            continue
        # re-clean from the raw text with the current normaliser (latest typo/slang fixes)
        clean = normalize_text(s["raw"]) if s["register"] == "text" else normalize_prose(s["raw"])
        if len(clean.split()) < 3:
            continue
        target = fix_name_case(clean, d["ai"] + " " + d["formal"])
        good = {k: d[k] for k in ("ai", "formal", "brief") if faithful(d[k], target, k, s["register"])}
        items.append((s, target, good))

    # ---- meaning similarity gate (MiniLM, CPU)
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    flat = lambda t: re.sub(r"\s*\n+\s*", ". ", t.strip())
    pairs = [(i, k) for i, (_, _, good) in enumerate(items) for k in good]
    if pairs:
        tv = emb.encode([flat(items[i][1]) for i, _ in pairs], batch_size=128, normalize_embeddings=True,
                        show_progress_bar=False)
        dv = emb.encode([flat(items[i][2][k]) for i, k in pairs], batch_size=128, normalize_embeddings=True,
                        show_progress_bar=False)
        for (i, k), c in zip(pairs, (tv * dv).sum(1)):
            if c < MIN_COS[k]:
                del items[i][2][k]
                stats[f"{k} rejected (meaning)"] += 1
    kept = []
    for s, target, good in items:
        for k in ("ai", "formal", "brief"):
            stats[f"{k} {'kept' if k in good else 'rejected'}"] += 1
        if good:
            kept.append((s, target, good))
    items = kept

    # ---- splits (stable: ordered by a hash of the sample id, not by a shuffle)
    items.sort(key=lambda it: hashlib.md5(it[0]["id"].encode()).hexdigest())
    test, valid, train = [], [], []
    count = Counter()
    for s, target, good in items:
        reg = s["register"]
        if reg == "essay" and s.get("doc") in TEST_DOCS:
            test.append((s, target, good)); continue
        if count[("test", reg)] < N_TEST.get(reg, 0) and "ai" in good:
            count[("test", reg)] += 1; test.append((s, target, good)); continue
        if count[("valid", reg)] < N_VALID.get(reg, 0):
            count[("valid", reg)] += 1; valid.append((s, target, good)); continue
        train.append((s, target, good))

    def to_examples(rows, all_variants):
        ex = []
        for s, target, good in rows:
            reg = s["register"]
            if reg == "text" and not all_variants:
                kinds = [pick_kind(good)]
                kinds = [k for k in kinds if k in good] or [next(iter(good))]
            elif not all_variants:
                pref = [k for k in ("ai", "brief", "formal") if k in good]
                kinds = pref[:PROSE_MAX_VARIANTS]
            else:
                kinds = list(good)
            reps = PROSE_REPEAT if (reg != "text" and not all_variants) else 1
            for k in kinds:
                mode = "write" if k == "brief" else "rewrite"
                for _ in range(reps):
                    ex.append({"messages": chat(mode, reg, good[k], target)})
        random.shuffle(ex)
        return ex

    os.makedirs(OUT, exist_ok=True)
    tr, va = to_examples(train, False), to_examples(valid, True)
    for name, ex in (("train", tr), ("valid", va)):
        with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
            for e in ex:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "test_meta.jsonl"), "w") as f:
        for s, target, good in test:
            f.write(json.dumps({"id": s["id"], "register": s["register"], "target": target, "variants": good,
                                "doc": s.get("doc"), "chat": s.get("chat")}, ensure_ascii=False) + "\n")
    # mlx-lm wants a test.jsonl too; use the held-out AI-draft pairs
    with open(os.path.join(OUT, "test.jsonl"), "w") as f:
        for s, target, good in test:
            k = "ai" if "ai" in good else next(iter(good))
            f.write(json.dumps({"messages": chat("write" if k == "brief" else "rewrite", s["register"], good[k], target)},
                               ensure_ascii=False) + "\n")
    print(dict(stats))
    print("train", len(tr), Counter(json.loads(json.dumps(e))["messages"][1]["content"].split(" in my voice")[0] for e in tr))
    print("valid", len(va), "test", len(test), Counter(s["register"] for s, _, _ in test))


if __name__ == "__main__":
    main()
