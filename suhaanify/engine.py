"""Inference engine: load the fine-tuned model, generate candidates, keep the best.

Rewrite mode: the fine-tuned model rewrites the draft directly.
Write mode (from a brief): the same model with its personal adapter switched off first writes a plain draft
(it handles "you" vs "me" and long-form content well), then the adapter rewrites that draft in Suhaan's voice,
which is the task it was trained on most. Falls back to direct brief -> text if no adapter is loaded.

Best-of-N selection uses small local checks only (no network):
  * hard: every number and proper name in the input must survive; no invented numbers or names
  * meaning: MiniLM embedding similarity to the input, plus a 13M-param NLI model that checks the input
    supports everything the candidate says (catches flipped or invented points); see meaning.py
  * style: a character-n-gram classifier scoring "sounds like Suhaan vs sounds like an AI"
  * penalty for classic AI tells (em dashes, "I hope this finds you well", "delve", ...)
  * a small preference, within each candidate set, for wording the stock model finds less predictable
    (machine text is unusually predictable); weight chosen in eval/rerank_study.py
"""
from __future__ import annotations

import math
import os
import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .normalize import normalize_prose, normalize_text
from .prompts import chat

HOME = os.environ.get("SUHAANIFY_HOME", os.path.expanduser("~/.local/share/suhaanify"))
DEFAULT_MODEL = os.environ.get("SUHAANIFY_MODEL", os.path.join(HOME, "model"))
DEFAULT_SCORER = os.path.join(HOME, "style_scorer.joblib")
DEFAULT_ADAPTER = os.environ.get("SUHAANIFY_ADAPTER", os.path.join(HOME, "adapter"))
OWNER_NAMES = {"suhaan", "mobhani"}          # a sign-off with the owner's own name is never "invented"
MIN_ENTAIL = 0.35                            # rewrite: input must support the candidate
MIN_SIM_REWRITE = 0.55                       # rewrite: MiniLM cosine to the input
MIN_SIM_WRITE = 0.30                         # write: MiniLM cosine to the brief
W_PREDICTABILITY = 0.03                      # weight of the relative log-loss term (eval/rerank_study.py)
W_COVERAGE = 0.3                             # weight of content-word coverage of the input / draft
STOPWORDS = set("""the a an and or but if so to of in on at for with from by as is are was were be been being am do does
did have has had i you he she it we they me him her us them my your his its our their this that these those there
here what which who whom when where why how not no yes just really very quite also too then than about into over
after before again more most some any all can could would should will shall may might must let get got go going
gonna wanna like hey hi hello ok okay please thanks thank sorry wanted want know think""".split())

NUM = re.compile(r"\d+(?:[.,:]\d+)?")
UNITS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if i >= 2}
LOOSE = {"a": 1, "an": 1, "couple": 2, "dozen": 12, "hundred": 100, "thousand": 1000}
HUNDREDS_RE = re.compile(r"\b(one|two|three|four|five|six|seven|eight|nine) (hundred|thousand)\b")
TENS_RE = re.compile(r"\b(" + "|".join(TENS) + r")(?:[\s-](one|two|three|four|five|six|seven|eight|nine))?\b")


def _numbers(text: str, loose: bool = False) -> set[str]:
    """Numbers as digit strings, counting number words ("five" == "5"). Strict mode skips "one"/"a",
    which are usually not numbers ("the one from class"); loose mode counts them, for the "allowed" side."""
    out = set(NUM.findall(text))
    low = text.lower()
    for m in HUNDREDS_RE.finditer(low):
        out.add(str(UNITS[m.group(1)] * (100 if m.group(2) == "hundred" else 1000)))
    low = HUNDREDS_RE.sub(" ", low)
    for m in TENS_RE.finditer(low):
        out.add(str(TENS[m.group(1)] + (UNITS[m.group(2)] if m.group(2) else 0)))
    low = TENS_RE.sub(" ", low)          # "twenty-five" is 25, not also 5
    for w in re.findall(r"[a-z]+", low):
        if w in UNITS and (loose or w != "one"):
            out.add(str(UNITS[w]))
        elif loose and w in LOOSE:
            out.add(str(LOOSE[w]))
        elif w in ("hundred", "thousand"):
            out.add(str(LOOSE[w]))
    return out
WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")
AI_TELLS = [
    r"—", r"–", r"\bdelve\b", r"\bfurthermore\b", r"\bmoreover\b", r"\badditionally\b", r"\bin conclusion\b",
    r"I hope (this|you|all)[^.]*well", r"\bI'd be happy to\b", r"\bdon't hesitate\b", r"\bplease feel free\b",
    r"\bat your earliest convenience\b", r"\bpivotal\b", r"\btapestry\b", r"\bnavigat(e|ing) the\b",
    r"\bit'?s important to note\b", r"\bin today'?s\b", r"\bfoster(ing)?\b", r"\bseamless(ly)?\b",
    r"\bleverag(e|ing)\b", r"\bgame[- ]changer\b", r"\bunderscore[sd]?\b", r"\bmultifaceted\b",
    r"\bheartfelt\b", r"\bjourney\b", r"\brealm\b", r"\btestament\b", r"!\s*😊", r"\bI genuinely\b",
]
AI_TELLS_RE = [re.compile(p, re.I) for p in AI_TELLS]


TITLES = {"sir", "madam", "ma'am", "professor", "prof", "dr", "mr", "mrs", "ms", "miss", "team", "all", "everyone",
          "regards", "dear", "hi", "hello", "hey", "thanks", "thank", "best", "cheers", "sincerely", "warm", "kind",
          "respected", "yours", "faithfully", "truly", "god", "okay", "ok"}


def _names(text: str, max_zipf: float = 4.3) -> set[str]:
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        zipf_frequency = lambda w, l: 3.0  # noqa: E731
    init = {m.start(2) for m in re.finditer(r"(^|[.!?\n:]\s*|[\"“(]\s*)([A-Za-z])", text)}
    out = set()
    for m in WORD.finditer(text):
        w = m.group(0)
        if w[0].isupper() and m.start() not in init and w not in {"I", "I'm", "I'll", "I've", "I'd"}:
            lw = re.sub(r"['’]s$", "", w.lower())
            if zipf_frequency(lw, "en") < max_zipf and lw not in TITLES:
                out.add(lw)
    return out


def ai_tell_count(text: str) -> int:
    return sum(len(r.findall(text)) for r in AI_TELLS_RE)


def fragmented(text: str) -> bool:
    """Prose chopped into text-message lines: several multi-word lines with no closing punctuation."""
    lines = [l.strip() for l in text.split("\n") if len(l.split()) >= 3]
    return sum(1 for l in lines if not re.search(r"[.!?,:;…)\"]$", l)) >= 3


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "ly", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def coverage(source: str, out: str) -> float | None:
    """Share of the source's content words (stemmed) that the output still mentions; None for tiny sources."""
    words = lambda t: {_stem(w) for w in re.findall(r"[a-z][a-z']+", t.lower()) if w not in STOPWORDS and len(w) >= 3}
    src, o = words(source), words(out)
    if len(src) < 2:
        return None
    o5 = {w[:5] for w in o}
    return sum(1 for w in src if w in o or w[:5] in o5) / len(src)


def restore_case(source: str, out: str) -> str:
    """Names/brands the source capitalised mid-sentence ("Tesco", "IMC") keep that casing in the output."""
    init = {m.start(2) for m in re.finditer(r"(^|[.!?\n:]\s*|[\"“(]\s*)([A-Za-z])", source)}
    caps = {}
    for m in WORD.finditer(source):
        w = m.group(0)
        if m.start() not in init and w[0].isupper() and w.lower() not in TITLES and len(w) > 1:
            caps.setdefault(w.lower(), w)
    if not caps:
        return out
    return WORD.sub(lambda m: caps.get(m.group(0).lower(), m.group(0)) if m.group(0).islower() else m.group(0), out)


def copy_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower(), autojunk=False).ratio()


# ---- drafting prompts (write mode, adapter off): the stock model writes an ordinary draft from the brief
DRAFT_SYSTEM = ("You write messages for the user, in the first person, as the user. Write plainly and simply, "
                "the way a student would, not flowery. Use only the facts in the brief: never add details, names, "
                "numbers or grades it does not give. Output only the message.")
DRAFT_USER = {
    "text": "Write the text message I should send. In the brief, \"you\"/\"your\" means me, the sender.\n\n"
            "Brief: {brief}\n\nKeep it short. No quotation marks.",
    "email": "Write the email I should send. In the brief, \"you\"/\"your\" means me, the sender.\n\n"
             "Brief: {brief}\n\nStart with a greeting (just \"Hi,\" if the brief gives no name) and sign off as "
             "Suhaan. No subject line and no [placeholders].",
    "essay": "Write the paragraph I should write. In the brief, \"you\"/\"your\" means me, the writer.\n\n"
             "Brief: {brief}\n\nFirst person, around 120-200 words, one or two paragraphs. No title and no "
             "[placeholders].",
}
GREETING = re.compile(r"^\s*(dear|hi|hello|hey|respected|good (morning|afternoon|evening))\b", re.I)
PLACEHOLDER = re.compile(r"\[(your name|name|your full name|sender'?s? name)\]", re.I)
OTHER_PLACEHOLDER = re.compile(r"[ \t]*\[[^\]\n]{1,40}\]")


@dataclass
class Candidate:
    text: str
    score: float = 0.0
    style: float = 0.0
    violations: list = field(default_factory=list)
    similarity: float | None = None
    entailment: float | None = None


class Voice:
    """Thread-safe wrapper around the fine-tuned model."""

    def __init__(self, model_path: str = DEFAULT_MODEL, adapter_path: str | None = "default",
                 scorer_path: str | None = DEFAULT_SCORER):
        from .mlxsafe import apply as mlx_safe
        mlx_safe(mem_gb=float(os.environ.get("SUHAANIFY_MLX_MEM_GB", 6.0)), wired_gb=3.0, cache_gb=0.5)
        from mlx_lm import load
        if adapter_path == "default":
            adapter_path = DEFAULT_ADAPTER if os.path.isdir(DEFAULT_ADAPTER) else None
        self.model, self.tok = load(model_path, adapter_path=adapter_path)
        from mlx_lm.tuner.lora import LoRALinear
        self._loras = [m for _, m in self.model.named_modules() if isinstance(m, LoRALinear)]
        self._lora_scales = [m.scale for m in self._loras]
        self.lock = threading.Lock()
        self.scorer = None
        if scorer_path and os.path.exists(scorer_path):
            import joblib
            self.scorer = joblib.load(scorer_path)
        self.embedder = self.nli = None
        if os.environ.get("SUHAANIFY_MEANING", "1") != "0":
            try:
                from .meaning import Embedder, Entailment
                self.embedder, self.nli = Embedder(), Entailment()
            except Exception as e:   # degrade to style-only selection rather than fail
                print(f"suhaanify: meaning check unavailable ({e!r})")

    # ------------------------------------------------------------ generation
    @contextmanager
    def _adapter_off(self):
        for m in self._loras:
            m.scale = 0.0
        try:
            yield
        finally:
            for m, sc in zip(self._loras, self._lora_scales):
                m.scale = sc

    def draft(self, brief: str, register: str, n: int = 2, temp: float = 0.7) -> list[str]:
        """Plain drafts from a brief, written by the stock model (personal adapter off)."""
        from mlx_lm import batch_generate
        from mlx_lm.sample_utils import make_sampler
        msgs = [{"role": "system", "content": DRAFT_SYSTEM},
                {"role": "user", "content": DRAFT_USER[register].format(brief=brief.strip())}]
        prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
        max_tokens = {"text": 120, "email": 450, "essay": 600}[register]
        with self.lock, self._adapter_off():
            res = batch_generate(self.model, self.tok, [prompt] * n, max_tokens=max_tokens,
                                 sampler=make_sampler(temp=temp, top_p=0.9))
        out = []
        for t in res.texts:
            t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).replace("<|im_end|>", "").strip()
            t = re.sub(r"(?im)^\s*subject:.*\n+", "", t)
            t = PLACEHOLDER.sub("Suhaan", t)
            t = OTHER_PLACEHOLDER.sub("", t)                     # "Hi [Tutor's Name]," -> "Hi,"
            t = re.sub(r"[ \t]+([,.!?])", r"\1", t).strip().strip('"“”').strip()
            if t:
                out.append(t)
        return out or [brief]

    def logloss(self, texts: list[str]) -> list[float] | None:
        """Mean per-token log-loss of each text under the stock model (adapter off); None without an adapter."""
        if not self._loras:
            return None
        import mlx.core as mx
        import mlx.nn as nn
        out = []
        with self.lock, self._adapter_off():
            for t in texts:
                ids = self.tok.encode(t)[:512]
                if len(ids) < 3:
                    out.append(float("nan"))
                    continue
                x = mx.array(ids)[None]
                lo = self.model(x[:, :-1])[0].astype(mx.float32)
                out.append(float(nn.losses.cross_entropy(lo, x[0, 1:], reduction="mean")))
        return out

    def _prompt(self, text, register, mode):
        msgs = chat(mode, register, text)
        return self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)

    def raw_generate(self, text: str, register: str = "text", mode: str = "rewrite", n: int = 1,
                     temp: float = 0.7, top_p: float = 0.9, max_tokens: int | None = None) -> list[str]:
        from mlx_lm import batch_generate
        from mlx_lm.sample_utils import make_sampler, make_logits_processors
        if max_tokens is None:
            max_tokens = int(min(1500, 80 + 2.5 * len(text.split()) * (1.3 if register != "text" else 1.0)))
            if mode == "write":
                max_tokens = 120 if register == "text" else 700
        prompt = self._prompt(text, register, mode)
        sampler = make_sampler(temp=temp, top_p=top_p, min_p=0.02)
        procs = make_logits_processors(repetition_penalty=1.05, repetition_context_size=64)
        with self.lock:
            res = batch_generate(self.model, self.tok, [prompt] * n, max_tokens=max_tokens, sampler=sampler,
                                 logits_processors=procs)
        return [self._clean(t, register) for t in res.texts]

    @staticmethod
    def _clean(t: str, register: str) -> str:
        t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).replace("<|im_end|>", "").strip()
        if register == "text":
            return normalize_text(t)
        if register == "essay":   # essays are paragraphs: re-join lines the model broke like text bubbles
            def join(m):
                prev = m.group(1)
                return prev + (" " if re.search(r"[.!?,:;…\"')]$", prev) else ". ")
            t = re.sub(r"([^\n])\n(?!\n)", join, t)
            t = re.sub(r"([.!?] )([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
        return normalize_prose(t).strip()

    # ------------------------------------------------------------ selection
    def style_prob(self, texts: list[str]) -> list[float]:
        if not self.scorer:
            return [0.5] * len(texts)
        return [float(p) for p in self.scorer.predict_proba(texts)[:, 1]]

    def meaning(self, source: str, outs: list[str], premises: list[str] | None = None):
        """sims: cosine(source, candidate). ents: P(premise entails candidate); the premise is the input for a
        rewrite and the draft for write mode (a brief is an instruction, not a statement NLI can check)."""
        sims = ents = [None] * len(outs)
        if self.embedder is not None and outs:
            sims = self.embedder.similarity(source, outs)
        if self.nli is not None and premises and outs:
            ents = [None] * len(outs)
            for prem in dict.fromkeys(premises):
                idx = [i for i, p in enumerate(premises) if p == prem]
                for i, e in zip(idx, self.nli.entail(prem, [outs[i] for i in idx])):
                    ents[i] = e
        return sims, ents

    def score(self, source: str, outs: list[str], mode: str, register: str = "text",
              premises: list[str] | None = None) -> list[Candidate]:
        styles = self.style_prob(outs)
        if mode == "rewrite":
            premises = [source] * len(outs)
        sims, ents = self.meaning(source, outs, premises)
        src_req, src_ok = _numbers(source), _numbers(source, loose=True)
        src_low = source.lower()
        src_names = _names(source)            # names in the input, or in the brief for write mode
        lls = self.logloss(outs) if W_PREDICTABILITY else None
        valid = [l for l in (lls or []) if l == l]
        med = sorted(valid)[len(valid) // 2] if valid else None
        cands = []
        for i, (o, st, sim, ent) in enumerate(zip(outs, styles, sims, ents)):
            v = []
            low = o.lower()
            missing_n = sorted(src_req - _numbers(o, loose=True))
            if missing_n:
                v.append(f"missing numbers {missing_n}")
            missing_names = [n for n in src_names if n not in low]
            if missing_names:
                v.append(f"missing names {missing_names}")
            added_n = sorted(_numbers(o) - src_ok)
            if added_n:
                v.append(f"added numbers {added_n}")
            added_names = sorted(n for n in _names(o, 5.0) if n not in src_low and n not in OWNER_NAMES)
            if added_names:
                v.append(f"added names {added_names}")
            if not o.strip():
                v.append("empty")
            ref = source if mode == "rewrite" else (premises[i] if premises else "")
            sw, ow = len(ref.split()), len(o.split())
            if ref and sw >= 8 and (ow < 0.25 * sw or ow > 2.2 * sw + 10):
                v.append("length off")
            if ent is not None and ent < MIN_ENTAIL:
                v.append("meaning may have changed")
            elif sim is not None and sim < (MIN_SIM_REWRITE if mode == "rewrite" else MIN_SIM_WRITE):
                v.append("meaning may have changed" if mode == "rewrite" else "may be off-brief")
            m = None
            if sim is not None:
                m = sim if ent is None else 0.6 * sim + 0.4 * ent
            s = (st if m is None else 0.45 * st + 0.55 * m) - 0.6 * len(v) - 0.15 * ai_tell_count(o)
            if med is not None and lls[i] == lls[i]:
                s += W_PREDICTABILITY * max(-1.0, min(1.0, lls[i] - med))
            cov = coverage(source if mode == "rewrite" else (premises[i] if premises else source), o)
            if cov is not None:
                s += W_COVERAGE * cov
            ref_text = source if mode == "rewrite" else (premises[i] if premises else source)
            if register == "email" and GREETING.match(ref_text) and not GREETING.match(o):
                s -= 0.3                          # emails keep their greeting
            if register != "text":
                # near-copies of the input (or of the draft, in write mode) keep the AI's wording
                base = source if mode == "rewrite" else (premises[i] if premises else "")
                if base:
                    s -= max(0.0, copy_ratio(base, o) - 0.8) * 1.5
                if fragmented(o):
                    s -= 0.3
            cands.append(Candidate(o, s, st, v, sim, ent))
        return cands

    def _round(self, text, register, mode, n, temp, top_p):
        if register != "text":
            temp = min(1.0, temp + 0.1)   # more varied prose candidates for the near-copy penalty to choose from
        if mode == "write" and self._loras:
            drafts = self.draft(text, register, n=2 if n > 2 else 1)
            per = max(1, math.ceil(n / len(drafts)))
            outs, prem = [], []
            for d in drafts:
                o = [restore_case(text + "\n" + d, x)
                     for x in self.raw_generate(d, register, "rewrite", n=per, temp=temp, top_p=top_p)]
                outs += o
                prem += [d] * len(o)
            return self.score(text, outs, "write", register, premises=prem), drafts
        outs = [restore_case(text, x) for x in self.raw_generate(text, register, mode, n=n, temp=temp, top_p=top_p)]
        return self.score(text, outs, mode, register), []

    def humanize(self, text: str, register: str = "text", mode: str = "rewrite", n: int = 6,
                 temp: float = 0.75, top_p: float = 0.92) -> dict:
        cands, drafts = self._round(text, register, mode, n, temp, top_p)
        best = max(cands, key=lambda c: c.score)
        if best.violations and n > 1:
            # one retry round at a slightly lower temperature before giving up
            more, d2 = self._round(text, register, mode, n, max(0.4, temp - 0.25), top_p)
            cands += more
            drafts += d2
            best = max(cands, key=lambda c: c.score)
        return {
            "output": best.text,
            "drafts": drafts,
            "style_score": round(best.style, 3),
            "meaning_score": None if best.similarity is None else round(best.similarity, 3),
            "entailment": None if best.entailment is None else round(best.entailment, 3),
            "warnings": best.violations,
            "candidates": [{"text": c.text, "score": round(c.score, 3)} for c in sorted(cands, key=lambda c: -c.score)],
        }
