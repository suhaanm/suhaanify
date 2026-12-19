"""Extract the owner's own sent emails (before the prose cutoff, default Dec 2022) from the local Apple Mail store.

Only the owner's newly written text is kept: quoted replies, forwarded bodies,
auto-generated mails and form dumps are removed. Output: data/raw/emails_pre2023.jsonl
"""
import email
import email.policy
import glob
import json
import os
import re
from email.utils import parsedate_to_datetime

from owner_config import load as load_config

ROOT = os.path.expanduser("~/Library/Mail/V10")
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "emails_pre2023.jsonl")
_CFG = load_config()
ME = tuple(a.lower() for a in _CFG["email_addresses"])   # the owner's sending addresses
CUTOFF = _CFG["prose_cutoff"]

QUOTE_START = re.compile(
    r"^(On .{5,200}(wrote|написал)|-{2,} ?Forwarded message|Begin forwarded message|From: .+|Sent from my |Get Outlook|_{5,}|-----Original Message)",
    re.I,
)
AUTO = re.compile(r"Take a look at this video on YouTube|Apple Mail sent this email to unsubscribe|^unsubscribe$", re.I)


def own_text(body):
    lines = []
    for line in body.replace("\r\n", "\n").split("\n"):
        if line.lstrip().startswith(">"):
            continue
        if QUOTE_START.match(line.strip()):
            break
        lines.append(line.rstrip())
    text = "\n".join(lines)
    # Re-join lines hard-wrapped at ~72-78 chars by the mail client.
    paras = [re.sub(r"\s*\n\s*", " ", p).strip() if _looks_wrapped(p) else p.strip()
             for p in re.split(r"\n\s*\n", text)]
    return "\n\n".join(p for p in paras if p).strip()


def _looks_wrapped(p):
    ls = p.split("\n")
    return len(ls) > 1 and sum(60 <= len(l) <= 80 for l in ls[:-1]) >= max(1, (len(ls) - 1) // 2)


def main():
    seen, rows = set(), []
    for f in glob.glob(ROOT + "/**/*.emlx", recursive=True):
        try:
            b = open(f, "rb").read()
            nl = b.find(b"\n")
            m = email.message_from_bytes(b[nl + 1: nl + 1 + int(b[:nl])], policy=email.policy.default)
        except Exception:
            continue
        frm = (m.get("From") or "").lower()
        if not any(x in frm for x in ME):
            continue
        mid = m.get("Message-ID") or f
        if mid in seen:
            continue
        seen.add(mid)
        try:
            d = parsedate_to_datetime(m.get("Date")).strftime("%Y-%m-%d")
        except Exception:
            continue
        if d >= CUTOFF:
            continue
        part = m.get_body(preferencelist=("plain",))
        if part is None:
            continue
        try:
            body = part.get_content()
        except Exception:
            continue
        if AUTO.search(body or ""):
            continue
        t = own_text(body or "")
        words = re.findall(r"[A-Za-z']+", t)
        urls = re.findall(r"https?://\S+", t)
        if len(words) < 8 or len(urls) * 6 > len(words):
            continue
        rows.append(dict(date=d, subject=str(m.get("Subject") or ""), text=t))
    rows.sort(key=lambda r: r["date"])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "emails ->", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
