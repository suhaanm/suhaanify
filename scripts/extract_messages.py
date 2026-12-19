"""Extract the owner's own sent messages (iMessage + WhatsApp) into time-ordered bursts.

A "burst" is a run of consecutive messages sent by the owner in one chat, with no
reply from the other side in between and no gap longer than BURST_GAP seconds.
Bursts are what a person "writes" in one go, so they are the unit we learn from.

Everything stays on this machine. Output: data/raw/messages.jsonl
"""
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone

from owner_config import load as load_config

HOME = os.path.expanduser("~")
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "messages.jsonl")
APPLE_EPOCH = 978307200
BURST_GAP = 180  # seconds

# Handles that belong to the owner (data/config.json). Messages sent from other handles on a
# shared Apple ID (e.g. a family member's address) are not the owner's writing.
OWNER_IMESSAGE_HANDLES = set(load_config()["imessage_handles"])

TAPBACK = re.compile(
    r'^(Reacted .{1,8} to |Loved “|Liked “|Disliked “|Laughed at “|Emphasized “|Questioned “|Removed a .* from “|Loved an image|Liked an image|Laughed at an image|Emphasized an image)'
)
GAME = re.compile(r"GamePigeon|^\$\(kIMTranscriptPluginBreadcrumbTextReceiverIdentifier\)")


def decode_attributed_body(blob):
    """Pull the plain string out of an NSAttributedString typedstream blob."""
    if not blob:
        return None
    i = blob.find(b"NSString")
    if i < 0:
        return None
    j = blob.find(b"\x2b", i)
    if j < 0 or j + 1 >= len(blob):
        return None
    n = blob[j + 1]
    k = j + 2
    if n == 0x81:
        n = int.from_bytes(blob[k:k + 2], "little"); k += 2
    elif n == 0x82:
        n = int.from_bytes(blob[k:k + 4], "little"); k += 4
    elif n == 0x83:
        n = int.from_bytes(blob[k:k + 8], "little"); k += 8
    return blob[k:k + n].decode("utf-8", "ignore")


def clean_text(t):
    if t is None:
        return ""
    t = t.replace("￼", "").replace("�", "").replace("‍", "‍")
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    return t.strip()


def imessages():
    path = os.path.join(HOME, "Library/Messages/chat.db")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    q = """
    select m.ROWID, m.date, m.is_from_me, m.text, m.attributedBody, m.associated_message_type,
           coalesce(m.destination_caller_id,''), coalesce(c.chat_identifier, 'h'||m.handle_id), m.service
    from message m
    left join chat_message_join cmj on cmj.message_id = m.ROWID
    left join chat c on c.ROWID = cmj.chat_id
    order by m.date
    """
    for rid, date, mine, text, body, assoc, caller, chat, service in con.execute(q):
        if assoc:  # tapbacks / reactions
            continue
        ts = date / 1e9 + APPLE_EPOCH if date and date > 1e12 else (date or 0) + APPLE_EPOCH
        t = clean_text(text if text else decode_attributed_body(body))
        yield dict(src="imessage", chat=chat, ts=ts, mine=bool(mine), text=t,
                   handle_ok=(not mine) or caller in OWNER_IMESSAGE_HANDLES)


def whatsapp():
    path = os.path.join(HOME, "Library/Group Containers/group.net.whatsapp.WhatsApp.shared/ChatStorage.sqlite")
    if not os.path.exists(path):
        return
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    q = """
    select m.Z_PK, m.ZMESSAGEDATE, m.ZISFROMME, m.ZTEXT, coalesce(s.ZCONTACTJID, 'c'||m.ZCHATSESSION), m.ZMESSAGETYPE
    from ZWAMESSAGE m left join ZWACHATSESSION s on s.Z_PK = m.ZCHATSESSION
    order by m.ZMESSAGEDATE
    """
    for pk, date, mine, text, chat, mtype in con.execute(q):
        if date is None:
            continue
        yield dict(src="whatsapp", chat=chat, ts=date + APPLE_EPOCH, mine=bool(mine),
                   text=clean_text(text), handle_ok=True, mtype=mtype)


def usable(m):
    t = m["text"]
    if not t:
        return False
    if TAPBACK.search(t) or GAME.search(t):
        return False
    return True


def bursts(stream):
    """Group owner messages into bursts per chat; keep the last incoming message as context."""
    by_chat = {}
    for m in stream:
        by_chat.setdefault((m["src"], m["chat"]), []).append(m)
    out = []
    for (src, chat), msgs in by_chat.items():
        msgs.sort(key=lambda x: x["ts"])
        cur, last_in = None, None
        for m in msgs:
            if not m["mine"]:
                if cur:
                    out.append(cur); cur = None
                if m["text"]:
                    last_in = m["text"]
                continue
            if not m["handle_ok"]:
                # Sent from someone else's handle on a shared account: drop and break the burst.
                if cur:
                    out.append(cur); cur = None
                continue
            if not usable(m):
                continue
            if cur and m["ts"] - cur["ts_end"] <= BURST_GAP:
                cur["lines"].append(m["text"]); cur["ts_end"] = m["ts"]
            else:
                if cur:
                    out.append(cur)
                cur = dict(src=src, chat=chat, ts=m["ts"], ts_end=m["ts"], lines=[m["text"]], context=last_in)
        if cur:
            out.append(cur)
    out.sort(key=lambda b: b["ts"])
    return out


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    stream = list(imessages()) + list(whatsapp())
    bs = bursts(stream)
    with open(OUT, "w") as f:
        for b in bs:
            b["date"] = datetime.fromtimestamp(b["ts"], timezone.utc).strftime("%Y-%m-%d %H:%M")
            f.write(json.dumps(b, ensure_ascii=False) + "\n")
    n_msgs = sum(len(b["lines"]) for b in bs)
    print(f"{len(bs)} bursts, {n_msgs} owner messages -> {os.path.abspath(OUT)}")


if __name__ == "__main__":
    sys.exit(main())
