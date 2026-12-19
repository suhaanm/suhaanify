"""Merge every source of the owner's writing into clean, labelled target samples.

Inputs (all local, produced by the extract_* scripts and the document review):
  data/raw/messages.jsonl        iMessage + WhatsApp bursts (owner's handles only)
  data/raw/emails_pre2023.jsonl  sent emails before the prose cutoff
  data/raw/docs_*.jsonl          own text extracted from pre-cutoff documents (see README)
  data/raw/notes_pre2023.json    Apple Notes (only a reviewed allow-list is used)
Output:
  data/processed/samples.jsonl   {id, register, source, date, text, raw}
"""
import glob
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from suhaanify.normalize import normalize_prose, normalize_text  # noqa: E402
from owner_config import load as load_config  # noqa: E402

try:
    from wordfreq import zipf_frequency
except ImportError:
    zipf_frequency = None

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed", "samples.jsonl")
random.seed(1234)
CFG = load_config()

PER_CHAT_CAP = 1600          # stop one conversation from dominating the voice
MIN_TEXT_WORDS = 4
SHARED_DEVICE_BEFORE = CFG["shared_device_before"]   # earlier iMessages may be someone else on a shared device

PHONE = re.compile(r"(\+?\d[\d\s\-()]{8,}\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
URL = re.compile(r"https?://\S+|www\.\S+")
ID_LIKE = re.compile(r"\b(live:\.cid\.\w+|[A-Z]{2,}-[A-Z0-9]{6,}|\d{6,})\b")
SYSTEM_TEXT = re.compile(
    r"recovery contact|Sorry, I can't talk right now|Click this link|Source: |^\s*\*.+\*\s*$|Forwarded|"
    r"Kindly collect|Certificate of Completion|Join Zoom|Meeting ID|pdf_attachment|\(sent with \w+\)|"
    r"^Reacted |^Edited to |^Unsent |^Loved |^Liked |^Laughed at |^Emphasi[sz]ed |^Questioned |^Disliked ",
    re.I,
)
AI_SMELL = re.compile(
    r"\b(delve|furthermore|moreover|additionally,|in conclusion|it's important to|it is important to|"
    r"strive for excellence|hindrance|objective:|research focus:|in this research)\b|•|—",
    re.I,
)

# Apple Notes reviewed by hand: only the allow-listed titles are the owner's own writing; the rest
# are lists, copied material, or were written by someone else on a shared device.
NOTES_ALLOW = tuple(CFG["notes_allow"])

# Sent emails that are not the owner's own prose (quotes copied from the internet, a copied poem,
# form dumps, link lists), matched by subject.
EMAIL_SKIP_SUBJECT = re.compile(CFG["email_skip_subject"] or r"(?!)", re.I)


def english_ratio(text):
    ws = re.findall(r"[A-Za-z']+", text)
    if not ws:
        return 0.0
    if zipf_frequency is None:
        return 1.0
    return sum(zipf_frequency(w.lower(), "en") >= 2.0 for w in ws) / len(ws)


def has_pii(text):
    return bool(PHONE.search(text) or EMAIL.search(text) or ID_LIKE.search(text))


def sid(*parts):
    return hashlib.md5("|".join(parts).encode()).hexdigest()[:12]


# ------------------------------------------------------------------ messages
def message_samples():
    rows = [json.loads(l) for l in open(os.path.join(RAW, "messages.jsonl"))]
    by_chat = defaultdict(list)
    dropped = Counter()
    for b in rows:
        if b["src"] == "imessage" and b["date"] < SHARED_DEVICE_BEFORE:
            dropped["shared-device period"] += 1
            continue
        keep = []
        for line in b["lines"]:
            line = URL.sub("", line).strip()
            if not line:
                continue
            nw = len(line.split())
            if nw > 60:
                dropped["long pasted line"] += 1; continue
            if SYSTEM_TEXT.search(line) or "\t" in line:
                dropped["system/forwarded"] += 1; continue
            if AI_SMELL.search(line) and nw > 15:
                dropped["ai-smell"] += 1; continue
            if re.fullmatch(r"\s*[\"“].*[\"”]\s*", line) and nw > 6:
                dropped["quoted someone"] += 1; continue
            if nw >= 3 and english_ratio(line) < 0.6:
                dropped["non-english"] += 1; continue
            if has_pii(line):
                dropped["pii"] += 1; continue
            keep.append(line)
        if not keep:
            continue
        raw = "\n".join(keep)
        clean = normalize_text(raw)
        if len(clean.split()) < MIN_TEXT_WORDS:
            dropped["too short"] += 1
            continue
        by_chat[(b["src"], b["chat"])].append(dict(
            id=sid("m", b["src"], b["chat"], str(b["ts"])), register="text", source=b["src"],
            date=b["date"][:10], text=clean, raw=raw, chat=sid(b["chat"])))
    out = []
    for k, items in by_chat.items():
        if len(items) > PER_CHAT_CAP:
            dropped["per-chat cap"] += len(items) - PER_CHAT_CAP
            items = random.sample(items, PER_CHAT_CAP)
        out.extend(items)
    print("messages kept:", len(out), "| dropped:", dict(dropped))
    return out


# ------------------------------------------------------------------ emails
def email_samples():
    out = []
    for l in open(os.path.join(RAW, "emails_pre2023.jsonl")):
        r = json.loads(l)
        if EMAIL_SKIP_SUBJECT.search(r["subject"]):
            continue
        t = r["text"]
        # cut a quoted-reply header that wrapped over two lines
        t = re.split(r"\n\s*On [^\n]{5,200}\n?[^\n]{0,120}wrote:", t)[0]
        t = re.split(r"\n\s*On (Mon|Tue|Wed|Thu|Fri|Sat|Sun),", t)[0]
        lines = [x for x in t.split("\n") if not has_pii(x) and not URL.search(x)]
        t = "\n".join(lines).strip()
        t = t.replace("*", "")
        t = re.sub(r"[ \t]+\n", "\n", t)
        t = re.sub(r"\n{3,}", "\n\n", t)
        if len(re.findall(r"[A-Za-z']+", t)) < 8:
            continue
        out.append(dict(id=sid("e", r["date"], t[:50]), register="email", source="email",
                        date=r["date"], text=normalize_prose(t), raw=t, subject=r["subject"]))
    # same text sent twice (re-sends) -> keep one
    seen, uniq = set(), []
    for s in out:
        key = re.sub(r"\W+", "", s["text"].lower())[:120]
        if key not in seen:
            seen.add(key); uniq.append(s)
    print("emails kept:", len(uniq))
    return uniq


# ------------------------------------------------------------------ documents & notes
KIND_TO_REGISTER = {"letter": "email", "chat": "text"}


def doc_samples():
    out = []
    for f in sorted(glob.glob(os.path.join(RAW, "docs_*.jsonl"))):
        for l in open(f):
            r = json.loads(l)
            if r["verdict"] not in ("own", "partial"):
                continue
            reg = KIND_TO_REGISTER.get(r.get("kind"), "essay")
            for i, p in enumerate(r.get("pieces") or []):
                p = p.strip()
                if len(p.split()) < 25 or has_pii(p) or english_ratio(p) < 0.7 or alpha_ratio(p) < 0.75:
                    continue
                out.append(dict(id=sid("d", r["path"], str(i)), register=reg, source="doc:" + r.get("kind", "?"),
                                date=str(r.get("approx_date") or ""), text=normalize_prose(p), raw=p,
                                doc=os.path.basename(r["path"])))
    notes = json.load(open(os.path.join(RAW, "notes_pre2023.json")))
    for n in notes:
        if any((n["title"] or "").startswith(a) for a in NOTES_ALLOW):
            for j, para in enumerate(split_long(n["text"], 260)):
                out.append(dict(id=sid("n", n["title"], str(j)), register="essay", source="note",
                                date=n["date"][:10], text=normalize_prose(para), raw=para, doc=n["title"][:40]))
    print("doc/note pieces kept:", len(out))
    return out


def split_long(text, max_words, min_words=60):
    """Split at paragraph boundaries into chunks of ~max_words; never emit a tiny chunk."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], []
    for p in paras:
        cur_n = len(" ".join(cur).split())
        if cur and cur_n >= min_words and cur_n + len(p.split()) > max_words:
            chunks.append("\n\n".join(cur)); cur = []
        cur.append(p)
    if cur:
        if chunks and len(" ".join(cur).split()) < min_words:
            chunks[-1] += "\n\n" + "\n\n".join(cur)
        else:
            chunks.append("\n\n".join(cur))
    return chunks


def alpha_ratio(text):
    toks = text.split()
    return sum(bool(re.fullmatch(r"[A-Za-z'’,.;:!?()\"-]+", t)) for t in toks) / max(1, len(toks))


def main():
    samples = message_samples() + email_samples()
    docs = doc_samples()
    # long document pieces are split so each target fits comfortably in training context
    for d in docs:
        parts = split_long(d["text"], 320)
        raws = split_long(d["raw"], 320)
        for k, part in enumerate(parts):
            s = dict(d); s["text"] = part; s["raw"] = raws[k] if k < len(raws) else part
            s["id"] = d["id"] + (f"-{k}" if len(parts) > 1 else "")
            samples.append(s)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    c = Counter(s["register"] for s in samples)
    w = Counter()
    for s in samples:
        w[s["register"]] += len(s["text"].split())
    print("TOTAL", len(samples), dict(c), "words:", dict(w))


if __name__ == "__main__":
    main()
