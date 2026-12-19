"""suhaanify — rewrite text in Suhaan's own voice, fully on-device.

  suhaanify "Hey! Just wanted to let you know I'm running late."     rewrite (register auto-detected)
  pbpaste | suhaanify -r email                                        rewrite an email from stdin
  suhaanify --write "tell mom I'll call after the lecture"            write from a brief
  suhaanify --json -n 6 "..."                                          JSON with candidates and warnings
  suhaanify serve                                                      keep the model warm on localhost:8765
  suhaanify app                                                        open the desktop app
  suhaanify status                                                     show install / server status

If `suhaanify serve` (or the app) is running, requests go to it (instant); otherwise the
model is loaded in-process (a few seconds).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request

PORT = int(os.environ.get("SUHAANIFY_PORT", "8765"))
URL = f"http://127.0.0.1:{PORT}"


ESSAY_BRIEF = re.compile(r"\b(essay|personal statement|statement of purpose|sop|cover letter|application|"
                         r"paragraph|article|blog|bio|speech|report|reflection|story)\b", re.I)
EMAIL_BRIEF = re.compile(r"\b(e-?mail|mail (to|my|the))\b", re.I)


def detect_register(text: str, mode: str = "rewrite") -> str:
    t = text.strip()
    if mode == "write":   # a brief: go by what it asks for, not by its own length
        if EMAIL_BRIEF.search(t):
            return "email"
        if ESSAY_BRIEF.search(t):
            return "essay"
        return "text"
    first = t.split("\n", 1)[0].strip()
    if re.match(r"^(dear|hi|hello|hey|respected|good (morning|afternoon|evening))\b[^\n]{0,40},\s*$", first, re.I) \
            or re.search(r"\n\s*(best|kind|warm)?\s*(regards|wishes|thanks|sincerely|cheers),?\s*\n", t, re.I):
        return "email"
    words = len(t.split())
    sentences = len(re.findall(r"[.!?](\s|$)", t))
    if (words >= 55 and sentences >= 3) or words >= 90 or "\n\n" in t and words >= 40:
        return "essay"
    return "text"


def _post(path: str, payload: dict, timeout: float = 300):
    req = urllib.request.Request(URL + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def server_up() -> bool:
    try:
        with urllib.request.urlopen(URL + "/health", timeout=0.5) as r:
            return r.status == 200
    except Exception:
        return False


def run_local(text, register, mode, n, temp):
    from .engine import Voice
    v = Voice()
    return v.humanize(text, register, mode, n=n, temp=temp)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "serve":
        from .server import serve
        p = argparse.ArgumentParser(prog="suhaanify serve")
        p.add_argument("--port", type=int, default=PORT)
        a = p.parse_args(argv[1:])
        return serve(a.port)
    if argv and argv[0] == "app":
        from .app import launch
        return launch()
    if argv and argv[0] == "status":
        from .engine import DEFAULT_ADAPTER, DEFAULT_MODEL, DEFAULT_SCORER
        print(f"model:   {DEFAULT_MODEL} ({'ok' if os.path.isdir(DEFAULT_MODEL) else 'MISSING'})")
        print(f"adapter: {DEFAULT_ADAPTER} ({'ok' if os.path.isdir(DEFAULT_ADAPTER) else 'MISSING'})")
        print(f"scorer:  {DEFAULT_SCORER} ({'ok' if os.path.exists(DEFAULT_SCORER) else 'missing'})")
        print(f"server:  {URL} ({'running' if server_up() else 'not running'})")
        return 0

    p = argparse.ArgumentParser(prog="suhaanify", description="Rewrite text in Suhaan's voice (local model).")
    p.add_argument("text", nargs="*", help="text to rewrite (or the brief with --write). Reads stdin if omitted.")
    p.add_argument("-r", "--register", choices=["auto", "text", "email", "essay"], default="auto",
                   help="what kind of writing: text message, email, or essay/long-form (default: auto)")
    p.add_argument("-w", "--write", action="store_true", help="treat the input as a brief and write from scratch")
    p.add_argument("-n", "--candidates", type=int, default=6, help="candidates to sample before picking the best (default 6)")
    p.add_argument("-t", "--temperature", type=float, default=0.75)
    p.add_argument("--json", action="store_true", help="print JSON {output, register, warnings, candidates}")
    p.add_argument("--join", action="store_true", help="join multi-line text messages into one line")
    p.add_argument("--local", action="store_true", help="never use the background server")
    a = p.parse_args(argv)

    text = " ".join(a.text) if a.text else sys.stdin.read()
    if not text.strip():
        p.error("no input text")
    mode = "write" if a.write else "rewrite"
    register = detect_register(text, mode) if a.register == "auto" else a.register
    payload = {"text": text, "register": register, "mode": mode, "n": a.candidates, "temperature": a.temperature}

    res = None
    if not a.local and server_up():
        try:
            res = _post("/v1/humanize", payload)
        except (urllib.error.URLError, TimeoutError):
            res = None
    if res is None:
        res = run_local(text, register, mode, a.candidates, a.temperature)
    out = res["output"]
    if a.join and register == "text":
        out = " ".join(l.strip() for l in out.split("\n") if l.strip())
    if a.json:
        print(json.dumps({"output": out, "register": register, "mode": mode, "style_score": res.get("style_score"),
                          "meaning_score": res.get("meaning_score"), "entailment": res.get("entailment"),
                          "warnings": res.get("warnings", []), "candidates": res.get("candidates", [])},
                         ensure_ascii=False, indent=1))
    else:
        print(out)
        if res.get("warnings"):
            print("warning: " + "; ".join(res["warnings"]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
