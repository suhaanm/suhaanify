"""Render eval/REPORT.md from a score report and its generation files.

Usage: python eval/report.py eval/out/report_<names>.json --best <name>

REPORT.md only quotes the fresh, made-up drafts. Held-out examples quote real private writing,
so they go to eval/out/heldout_examples.md (private, like the rest of eval/out/).
"""
import argparse
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def pct(x):
    return "n/a" if x is None else f"{x:.0f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--best", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "REPORT.md"))
    a = ap.parse_args()
    R = json.load(open(a.report))
    G = R["groups"]
    dets = [d for d in ("desklib", "fakespot", "hcroberta") if f"{d}_flag%" in next(iter(G.values()))]
    has_b = "binoc_flag%" in next(iter(G.values()))

    L = ["# Suhaanify evaluation", ""]
    L += ["All scoring ran locally. **Flagged** = share of texts an AI detector labels as AI-written "
          "(lower is better; real human text is the reference). Detectors: "
          + ", ".join(dets) + (", plus a Binoculars-style perplexity test (threshold set so 5% of my real writing is flagged)" if has_b else "") + ".", ""]
    hdr = "| Group | n | " + " | ".join(f"{d} flagged" for d in dets) + (" | Binoculars flagged" if has_b else "") + " | words/line | commas/100w | ! per 100w | dashes/100w |"
    L += [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    names = {"human_real": "My real writing (held out)", "ai_input": "AI drafts (inputs)",
             "human_real|prose": "My real emails/essays (held out)", "ai_input|prose": "AI-drafted emails/essays (inputs)"}
    for g, row in G.items():
        label = names.get(g, g.replace(":raw", " (single sample)").replace(":output|prose", " emails/essays (best of 6)")
                         .replace(":output|write-prose", " emails/essays written from a brief").replace(":output", " (best of 6)"))
        cells = [label, str(row["n"])] + [pct(row.get(f"{d}_flag%")) for d in dets]
        if has_b:
            cells.append(pct(row.get("binoc_flag%")))
        cells += [str(row.get("words_per_line")), str(row.get("commas")), str(row.get("excl")), str(row.get("dashes"))]
        L.append("| " + " | ".join(cells) + " |")
    L += [""]
    L += ["## Does it sound like me, and does it keep the meaning?", "",
          f"Authorship test (my texts vs my friends' texts, char n-grams): AUC {R['authorship_auc_real_vs_friends']} on held-out data; "
          f"mean P(me) is {R['authorship_p_owner_real_heldout']} for my real texts and {R['authorship_p_owner_friends_heldout']} for my friends'.", "",
          "| Model output | P(me) on texts | Meaning kept vs input (cosine) | Similarity to my real version | Outputs with warnings |",
          "|---|---|---|---|---|"]
    for k, m in R.items():
        if isinstance(m, dict) and "meaning_sim_to_input" in m:
            L.append(f"| {k} | {m['authorship_p_owner_texts']} | {m['meaning_sim_to_input']} | {m['meaning_sim_to_real']} | "
                     f"{'' if m.get('warnings%') is None else str(m['warnings%']) + '%'} |")
    L += ["", f"For reference, my real text vs the AI draft of it has cosine {R.get('real_meaning_sim_to_ai_input')}.", ""]
    L += ["## How to read this", "",
          "* **Texts** score close to my real texts on every detector except desklib, which flags 3 in 4 of my "
          "genuine pre-AI texts too, so it cannot tell short casual messages apart at all.",
          "* **Emails and essays** start out far more AI-like and stay harder: the rewrite cuts detection a lot, but "
          "some detectors still flag them about twice as often as my real prose. Short, plain drafts in, short "
          "outputs out work best; long polished AI essays keep some of their structure.",
          "* Held-out = my real writing the model never saw, with an AI-written draft of it as input. Fresh = 36 "
          "drafts written from scratch in typical assistant style (no real version exists).",
          "* Detection numbers are a snapshot of three open detectors and one zero-shot test; commercial detectors "
          "differ and change over time, so none of this is a guarantee.", ""]

    rows = [json.loads(l) for l in open(os.path.join(ROOT, "eval", "out", f"{a.best}.jsonl"))]
    L += [f"## Unseen AI-written drafts → {a.best}", "",
          "Made-up drafts in typical assistant style, never seen in training. All people and situations in "
          "them are invented for testing. Outputs are shown as picked by best-of-6, mistakes included.", ""]
    for r in rows:
        if r["set"] != "fresh":
            continue
        L += [f"**{r['id']} · {r['register']} · {r['mode']}**", "", "> " + r["input"].replace("\n", "\n> "), "",
              "```", r["output"], "```", ""]
    open(a.out, "w").write("\n".join(L))
    print("wrote", a.out)

    H = [f"# Held-out examples (AI draft of your real writing → {a.best} → your actual words)", "",
         "Private: these quote real messages. Never publish this file.", ""]
    for r in [r for r in rows if r["set"] == "heldout" and r["mode"] == "rewrite"][:14]:
        H += [f"**{r['register']}**", "", "AI draft: " + r["input"].replace("\n", " / "), "",
              "Model: " + r["output"].replace("\n", " / "), "", "You (real): " + r["target"].replace("\n", " / "), ""]
    private = os.path.join(ROOT, "eval", "out", "heldout_examples.md")
    open(private, "w").write("\n".join(H))
    print("wrote", private, "(private)")


if __name__ == "__main__":
    main()
