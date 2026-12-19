"""Extract plain text of selected Apple Notes (pre-2023) using a minimal protobuf reader."""
import sqlite3, os, zlib, json, sys

def varint(b, i):
    r = s = 0
    while True:
        x = b[i]; i += 1; r |= (x & 0x7f) << s; s += 7
        if x < 0x80: return r, i

def fields(b):
    i = 0; out = []
    while i < len(b):
        key, i = varint(b, i); f, t = key >> 3, key & 7
        if t == 0: v, i = varint(b, i)
        elif t == 2:
            n, i = varint(b, i); v = b[i:i+n]; i += n
        elif t == 1: v = b[i:i+8]; i += 8
        elif t == 5: v = b[i:i+4]; i += 4
        else: break
        out.append((f, t, v))
    return out

def note_text(blob):
    raw = zlib.decompress(blob, 16 + zlib.MAX_WBITS)
    doc = [v for f, t, v in fields(raw) if f == 2 and t == 2][0]
    note = [v for f, t, v in fields(doc) if f == 3 and t == 2][0]
    txt = [v for f, t, v in fields(note) if f == 2 and t == 2][0]
    return txt.decode('utf-8', 'ignore').replace('￼', '').strip()

p = os.path.expanduser('~/Library/Group Containers/group.com.apple.notes/NoteStore.sqlite')
con = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
q = """select o.ZTITLE1, datetime(coalesce(o.ZCREATIONDATE3,o.ZCREATIONDATE2,o.ZCREATIONDATE1)+978307200,'unixepoch') d, n.ZDATA
from ZICCLOUDSYNCINGOBJECT o join ZICNOTEDATA n on n.ZNOTE=o.Z_PK where o.ZTITLE1 is not null and d < '2023-01-01' order by d"""
out = []
for title, d, blob in con.execute(q):
    try: t = note_text(blob)
    except Exception: continue
    out.append(dict(title=title, date=d, text=t))
json.dump(out, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
print(len(out), 'notes')
