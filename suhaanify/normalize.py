""""Clean but casual" normaliser.

Keeps the writer's words, order, rhythm and line breaks, but replaces texting
spellings with proper ones: u -> you, ur -> your/you're, idk -> I don't know,
nooo -> no, dont -> don't, i -> I, sentence-initial capitals, names capitalised.

Used twice: on the training targets (so the model learns clean output natively)
and as a safety net on generated output.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

try:
    from wordfreq import zipf_frequency
except ImportError:  # the runtime can work without it; the safety net is then lighter
    zipf_frequency = None

# ---------------------------------------------------------------- dictionaries
EXPAND = {
    # pronoun / verb shorthands
    "u": "you", "uu": "you", "youu": "you", "youuu": "you", "ya'll": "y'all", "yall": "y'all",
    "urs": "yours", "urself": "yourself", "urselves": "yourselves", "ure": "you're",
    "im": "I'm", "ive": "I've", "ill": None,  # "ill" is a real word; left alone
    "id": None, "dont": "don't", "cant": "can't", "wont": None, "didnt": "didn't", "doesnt": "doesn't",
    "isnt": "isn't", "arent": "aren't", "wasnt": "wasn't", "werent": "weren't", "hasnt": "hasn't",
    "havent": "haven't", "hadnt": "hadn't", "wouldnt": "wouldn't", "couldnt": "couldn't",
    "shouldnt": "shouldn't", "thats": "that's", "whats": "what's", "theres": "there's",
    "heres": "here's", "wheres": "where's", "whos": "who's", "hows": "how's", "youre": "you're",
    "theyre": "they're", "theyll": "they'll", "theyve": "they've", "youve": "you've", "youll": "you'll",
    "itll": "it'll", "thatll": "that'll", "wouldve": "would've", "couldve": "could've",
    "shouldve": "should've", "whatre": "what are", "whyre": "why are", "howd": "how'd", "whatd": "what'd",
    "lets": None, "aint": "isn't", "woulda": "would have", "coulda": "could have", "shoulda": "should have",
    # abbreviations
    "idk": "I don't know", "idkk": "I don't know", "idkkk": "I don't know", "ik": "I know", "ikk": "I know",
    "ikkk": "I know", "ikr": "I know right", "idts": "I don't think so", "idc": "I don't care",
    "idr": "I don't remember", "idm": "I don't mind", "idek": "I don't even know", "iirc": "if I remember right",
    "tbh": "honestly", "tbf": "to be fair", "ngl": "not gonna lie", "btw": "by the way", "rn": "right now",
    "imho": "I think", "fr": "for real", "frfr": "for real", "istg": "I swear",
    "smh": None,  # dropped entirely, see DROP
    "omg": "oh my god", "omgg": "oh my god", "omggg": "oh my god", "wtf": "what the hell", "wth": "what the hell",
    "stfu": "shut up", "lmk": "let me know", "wyd": "what are you doing", "wya": "where are you",
    "wbu": "what about you", "hbu": "how about you", "wdym": "what do you mean", "wym": "what do you mean",
    "yk": "you know", "ig": "I guess", "imma": "I'm gonna", "tryna": "trying to", "obv": "obviously",
    "obvs": "obviously", "prolly": "probably", "probs": "probably", "rlly": "really", "rly": "really",
    "acc": "actually", "abt": "about", "bc": "because", "coz": "because", "cuz": "because", "bcoz": "because",
    "tho": "though", "thoo": "though", "thooo": "though", "thru": "through", "pls": "please", "plz": "please",
    "plss": "please", "plsss": "please", "plssss": "please", "thx": "thanks", "ty": "thank you",
    "tysm": "thank you so much", "sm": "so much", "ily": "love you", "gn": "good night", "gm": "good morning",
    "np": "no problem", "nvm": "never mind", "ofc": "of course", "ofcc": "of course", "ofccc": "of course",
    "def": "definitely", "defo": "definitely", "msg": "message", "msgs": "messages", "ppl": "people",
    "esp": "especially", "bw": "between", "atl": "at least", "atp": "at this point", "smth": "something",
    "sth": "something", "tmr": "tomorrow", "tmrw": "tomorrow", "tmrow": "tomorrow", "tomo": "tomorrow",
    "bday": "birthday", "notifs": "notifications", "perf": "perfect", "jic": "just in case", "cya": "see you",
    "wtv": "whatever", "asf": "as hell", "shld": "should", "lemme": "let me", "gimme": "give me",
    "dunno": "don't know", "okie": "okay", "oki": "okay", "okk": "okay", "kk": "okay", "k": "okay",
    "ok": "okay", "yessir": "yes sir", "bruh": "bro", "blud": "bro", "bhai": "bro", "hii": "hi", "hiii": "hi",
    "yea": "yeah", "ye": "yeah", "yeaa": "yeah", "yeaaa": "yeah", "yupp": "yup", "yepp": "yep",
    "nahh": "nah", "nahhh": "nah", "duhh": "duh", "huhh": "huh", "ughh": "ugh", "ughhh": "ugh",
    "eww": "ew", "ewww": "ew", "issok": "it's okay", "icecream": "ice cream", "tshirt": "t-shirt",
    "lol": "haha", "lmao": "haha", "lmaoo": "haha", "lmaooo": "haha", "lmfao": "haha", "lmaoooo": "haha",
    "hahah": "haha", "hahahaha": "hahaha", "hehe": "haha", "hehehe": "haha", "ihy": "I hate you",
    "gbye": "goodbye", "maam": "ma'am", "pracs": "practicals", "ttyl": "talk to you later", "bfast": "breakfast",
    "chp": "chapter", "degs": "degrees", "deets": "details", "yaay": "yay", "yaaay": "yay", "rsn": "right now",
    "lowkey": "kind of", "dokie": "okay", "timepass": "time pass",
    "ez": "easy", "ezz": "easy", "gib": "give", "rch": "reach", "hes": "he's", "shes": "she's",
    "u'll": "you'll", "u'd": "you'd", "u've": "you've", "u're": "you're", "ur'e": "you're",
    # obvious typos seen in the corpus
    "tje": "the", "tjat": "that", "hiw": "how", "thr": "there", "shoukd": "should",
    "embarassing": "embarrassing", "recieve": "receive", "definately": "definitely", "alot": "a lot",
}
TYPOS = {"teh": "the", "recieve": "receive", "recieved": "received", "definately": "definitely", "alot": "a lot",
         "embarassing": "embarrassing", "seperate": "separate", "occured": "occurred", "untill": "until",
         "begining": "beginning", "beleive": "believe", "wich": "which", "thier": "their", "acheive": "achieve",
         "goverment": "government", "tommorow": "tomorrow", "tomorow": "tomorrow", "occassion": "occasion",
         "accomodation": "accommodation", "wierd": "weird", "freind": "friend", "frolicing": "frolicking",
         "recepted": "received", "truely": "truly", "arguement": "argument", "basicly": "basically"}
EXPAND.update(TYPOS)

# Hinglish particles / fillers that "clean" output should not contain.
DROP = {"smh", "arre", "yaar", "na", "haww", "oye", "oyy", "kts", "abbe"}

CAPS = {
    # the owner's name; other names from their writing come from a private names.txt (see load_names)
    "suhaan": "Suhaan", "mobhani": "Mobhani",
    # places
    "mumbai": "Mumbai", "india": "India", "london": "London", "dubai": "Dubai", "delhi": "Delhi",
    "cambridge": "Cambridge", "oxford": "Oxford", "imperial": "Imperial", "waterloo": "Waterloo",
    "stanford": "Stanford", "harvard": "Harvard", "england": "England", "america": "America",
    "american": "American", "americans": "Americans", "indian": "Indian", "british": "British",
    # acronyms & brands
    "ib": "IB", "igcse": "IGCSE", "mit": "MIT", "cmu": "CMU", "iit": "IIT", "ucas": "UCAS", "tmua": "TMUA",
    "usamo": "USAMO", "amc": "AMC", "aime": "AIME", "imo": "IMO", "uk": "UK", "usa": "USA", "cs": "CS", "ai": "AI",
    "mcq": "MCQ", "mcqs": "MCQs", "gpa": "GPA", "sat": None, "ia": "IA", "ias": "IAs", "hl": "HL", "sl": "SL",
    "ee": "EE", "tok": "TOK", "cv": "CV", "pdf": "PDF", "srk": "SRK", "ipl": "IPL", "fifa": "FIFA", "nba": "NBA",
    "chatgpt": "ChatGPT", "gpt": "GPT", "claude": "Claude", "facetime": "FaceTime", "airpods": "AirPods",
    "imessage": "iMessage", "iphone": "iPhone", "ipad": "iPad", "macbook": "MacBook", "mac": "Mac",
    "youtube": "YouTube", "instagram": "Instagram", "insta": "Insta", "whatsapp": "WhatsApp", "google": "Google",
    "netflix": "Netflix", "spotify": "Spotify", "discord": "Discord", "minecraft": "Minecraft", "zomato": "Zomato",
    "lichess": "Lichess", "coursera": "Coursera", "linkedin": "LinkedIn", "english": "English",
    "spanish": "Spanish", "french": "French", "hindi": "Hindi", "diwali": "Diwali", "eid": "Eid",
    "christmas": "Christmas", "monday": "Monday", "tuesday": "Tuesday", "wednesday": "Wednesday",
    "thursday": "Thursday", "friday": "Friday", "saturday": "Saturday", "sunday": "Sunday", "january": "January",
    "february": "February", "april": "April", "june": "June", "july": "July", "august": "August",
    "september": "September", "october": "October", "november": "November", "december": "December",
    "moana": "Moana", "haaland": "Haaland",
}


def load_names() -> int:
    """Add the names and places from the owner's writing (friends, family, schools) to CAPS.

    They are personal, so they live in a private names.txt instead of the code: one per line,
    either "Name" (matches its lower-case form) or "spelling = Replacement". Looked for in
    $SUHAANIFY_HOME (the installed runtime) and in the project's data/ folder (training).
    """
    home = os.environ.get("SUHAANIFY_HOME", os.path.expanduser("~/.local/share/suhaanify"))
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    n = 0
    for path in (os.path.join(home, "names.txt"), os.path.join(here, "data", "names.txt")):
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if not line:
                    continue
                key, _, rep = (x.strip() for x in line.partition("="))
                rep = rep or key
                if CAPS.setdefault(key.lower(), rep) == rep:
                    n += 1
    return n


load_names()

YOURE_NEXT = set("""so a an the not just gonna going literally actually being doing always never still too very
really such kidding joking welcome right wrong crazy mad insane dumb stupid smart cute bad good better worse
sick late early done here there back in on at like getting making saying telling talking trying all also
already probably mean rude annoying lying cooked finished free busy home lucky funny weird the only one
sure obsessed allowed supposed gonna asking acting overthinking overreacting dead alive cooked missing
making playing reading winning losing coming leaving sleeping awake up out over off fine ok okay""".split())
# "your" -> "you're" only before words that cannot follow a possessive ("your free" but not "your best")
YOUR_TO_YOURE = set("""so not just gonna going literally actually being doing always never still too very really such
kidding joking welcome right wrong crazy mad insane dumb stupid smart cute sick late early done here there getting
saying telling talking trying already probably rude annoying lying finished free busy lucky funny weird sure obsessed
allowed supposed asking acting overthinking overreacting dead alive missing coming leaving sleeping awake ruining""".split())
ITS_NEXT = set("""so a an the not just gonna going literally actually been being okay ok fine fun like
too very really such time true over done my your our their his her alright cool good bad hard easy fine
literally kinda pretty super worth what always never still only all""".split())

WILL_NEXT = set("""try do be send call see tell get go ask text check come make let give take have bring pick buy
show talk just probably never always definitely def prob also still sleep eat play watch wait sort think
start finish write read join leave keep need meet look figure""".split())
WOULD_NEXT = set("""rather like love say be have need never prefer go do want hate think""".split())

TOKEN = re.compile(r"[A-Za-z][A-Za-z']*|[^\sA-Za-z]+|\s+")
APOS = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


def _z(w: str) -> float:
    if zipf_frequency is None:
        return 3.0
    return zipf_frequency(w, "en")


@lru_cache(maxsize=50000)
def deelongate(w: str) -> str:
    """nooo -> no, yesss -> yes, whattt -> what, girll -> girl, insanee -> insane.

    Runs of 3+ letters are always candidates for collapsing; a doubled letter is only
    collapsed at the end of a rare word (keeps 'too', 'see', 'good', 'rood').
    """
    lw = w.lower()
    if not re.search(r"(.)\1", lw):
        return w
    base_z = _z(lw)
    cands = {lw}
    parts = re.findall(r"((.)\2*)", lw)
    if any(len(run) >= 3 for run, _ in parts):
        variants = [""]
        for run, ch in parts:
            opts = {run} if len(run) < 3 else {ch, ch * 2}
            variants = [v + o for v in variants for o in opts]
        cands.update(variants)
    # word-final double letter on a rare word: noo -> no, yess -> yes, girll -> girl
    expanded = set()
    for c in cands:
        if re.search(r"(.)\1$", c) and _z(c) < 3.2:
            expanded.add(c[:-1])
    cands |= expanded
    best = max(cands, key=lambda c: (_z(c), -len(c)))
    if best != lw and _z(best) >= base_z + 1.0 and _z(best) >= 3.0:
        if lw.startswith("tooo"):
            best = "too"
        return _match_case(w, best)
    return w


_ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
_POS = {c: (r, i) for r, row in enumerate(_ROWS) for i, c in enumerate(row)}


def _adjacent(a: str, b: str) -> bool:
    if a not in _POS or b not in _POS:
        return False
    (r1, c1), (r2, c2) = _POS[a], _POS[b]
    return abs(r1 - r2) <= 1 and abs(c1 - c2) <= 1


@lru_cache(maxsize=50000)
def fix_typo(w: str) -> str:
    """Correct an unknown word that is one keyboard slip from a common word (stuoid->stupid, ckass->class).

    Conservative: only completely unknown words of 4+ letters, only common targets (zipf >= 4),
    substitutions must be adjacent keys, and the best candidate must clearly beat the runner-up.
    """
    lw = w.lower()
    if len(lw) < 4 or not lw.isalpha() or _z(lw) > 0.0 or zipf_frequency is None:
        return w
    cands = set()
    for i in range(len(lw)):
        cands.add(lw[:i] + lw[i + 1:])                                   # extra letter
        for c in "abcdefghijklmnopqrstuvwxyz":
            if c != lw[i] and _adjacent(c, lw[i]):
                cands.add(lw[:i] + c + lw[i + 1:])                       # neighbouring key
        if i + 1 < len(lw):
            cands.add(lw[:i] + lw[i + 1] + lw[i] + lw[i + 2:])           # swapped letters
    scored = sorted(((_z(c), c) for c in cands if len(c) >= 3), reverse=True)
    if not scored or scored[0][0] < 4.0:
        return w
    if len(scored) > 1 and scored[0][0] - scored[1][0] < 0.8:
        return w
    return _match_case(w, scored[0][1])


def _match_case(src: str, dst: str) -> str:
    if src[:1].isupper():
        return dst[:1].upper() + dst[1:]
    return dst


def _words(tokens):
    return [i for i, t in enumerate(tokens) if t[:1].isalpha()]


def normalize_line(line: str, keep_case_lines: bool = False) -> str:
    line = line.translate(APOS)
    line = re.sub(r"https?://\S+", "", line)
    # sentence-case shouted lines (ALL CAPS) before anything else
    letters = [c for c in line if c.isalpha()]
    if len(letters) >= 4 and sum(c.isupper() for c in letters) / len(letters) > 0.8:
        line = line.lower()
    toks = TOKEN.findall(line)
    widx = _words(toks)
    out = list(toks)
    for n, i in enumerate(widx):
        t = toks[i]
        lw = t.lower()
        nxt = toks[widx[n + 1]].lower() if n + 1 < len(widx) else ""
        prv = toks[widx[n - 1]].lower() if n > 0 else ""
        if lw in DROP:
            out[i] = ""
            continue
        if not (t.isupper() and len(t) > 1):   # leave acronyms / roman numerals alone
            lw = deelongate(lw).lower()
        rep = None
        if lw == "ur":
            rep = "you're" if (nxt in YOURE_NEXT or nxt.endswith("ing") or nxt.endswith("ed") or not nxt) else "your"
        elif lw == "your" and nxt in YOUR_TO_YOURE:
            rep = "you're"
        elif lw == "r" and (prv in {"u", "you", "we", "they", "how", "what", "where", "who", "why", "when"} or nxt in {"u", "you"}):
            rep = "are"
        elif lw == "n" and prv and nxt:
            rep = "and"
        elif lw == "w" and nxt and nxt not in {"w"}:
            rep = "with"
        elif lw == "alr":
            rep = "alright" if n == 0 and len(widx) <= 2 else "already"
        elif lw == "ya":
            rep = "yeah" if n == 0 else "you"
        elif lw == "its" and (nxt in ITS_NEXT or nxt.endswith("ing")):
            rep = "it's"
        elif lw == "ill" and nxt in WILL_NEXT:
            rep = "I'll"
        elif lw == "id" and nxt in WOULD_NEXT:
            rep = "I'd"
        elif lw == "wont":
            rep = "won't"
        elif lw == "lets" and n == 0:
            rep = "let's"
        elif lw == "i":
            rep = "I"
        elif re.fullmatch(r"i'(m|ll|ve|d)", lw):
            rep = "I" + lw[1:]
        elif lw in EXPAND and EXPAND[lw] is not None:
            rep = EXPAND[lw]
        elif lw in CAPS and CAPS[lw] is not None:
            rep = CAPS[lw]
        elif lw != t.lower():
            rep = lw
        elif fix_typo(lw) != lw:
            rep = fix_typo(lw)
        if rep is not None:
            out[i] = rep if (rep[:1].isupper() or rep[:2] == "I ") else _match_case(t, rep)
    s = "".join(out)
    s = re.sub(r"[ \t]{2,}", " ", s).strip()
    s = re.sub(r"\s+([,.!?])", r"\1", s)
    s = re.sub(r"([!?]){3,}", r"\1\1", s)          # "!!!!" -> "!!"
    s = re.sub(r"\.{4,}", "...", s)
    s = re.sub(r"([\U0001F300-\U0001FAFF☀-➿])\1{2,}", r"\1\1", s)  # emoji runs max 2
    if not keep_case_lines:
        s = _sentence_case(s)
    return s


def _sentence_case(s: str) -> str:
    def up(m):
        return m.group(1) + m.group(2).upper()
    s = re.sub(r"^(\W*)([a-z])", up, s)
    s = re.sub(r"([.!?]\s+)([a-z])", up, s)
    return s


def normalize_text(text: str) -> str:
    """Normalise a multi-line message/burst. Each line is treated as one message."""
    lines = [normalize_line(l) for l in text.split("\n")]
    lines = [l for l in lines if l.strip()]
    return "\n".join(lines)


def normalize_prose(text: str) -> str:
    """Lighter pass for emails/essays: fix texting spellings and 'i', keep their punctuation and casing."""
    text = text.translate(APOS)
    def fix(m):
        w = m.group(0)
        lw = w.lower()
        if lw == "i":
            return "I"
        if lw in {"u", "ur", "coz", "pls", "plz", "abt", "rlly", "smth", "tmrw", "idk"}:
            return _match_case(w, {"u": "you", "ur": "your", "coz": "because", "pls": "please", "plz": "please",
                                   "abt": "about", "rlly": "really", "smth": "something", "tmrw": "tomorrow",
                                   "idk": "I don't know"}[lw])
        if lw in TYPOS:
            return _match_case(w, TYPOS[lw])
        if w.islower():
            return fix_typo(w)
        return w
    return re.sub(r"\b[A-Za-z]+\b", fix, text)


if __name__ == "__main__":
    import sys
    for l in sys.stdin:
        print(normalize_text(l.rstrip("\n")))
