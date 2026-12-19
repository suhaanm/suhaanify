"""Owner-specific settings for the data scripts, kept out of the code.

They live in data/config.json, which is private like the rest of data/ and is never committed.
Start from config.example.json in the project root.
"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PATH = os.path.join(ROOT, "data", "config.json")

DEFAULTS = {
    "imessage_handles": [],        # phone numbers / Apple IDs you send iMessages from
    "email_addresses": [],         # addresses you send email from
    "prose_cutoff": "2022-12-01",  # only prose written before this date (before AI writing tools)
    "shared_device_before": "",    # iMessages before this date are dropped (someone else used the device)
    "notes_allow": [],             # titles (prefixes) of Apple Notes that are your own writing
    "email_skip_subject": "",      # regex: sent emails whose subject marks them as not your own prose
    "exclude_text": "",            # regex: samples matching this were written by someone else
    "test_docs": [],               # essay documents held out entirely for testing
}


def load():
    if not os.path.exists(PATH):
        raise SystemExit("data/config.json is missing: copy config.example.json there and fill in your own details.")
    with open(PATH, encoding="utf-8") as f:
        cfg = json.load(f)
    unknown = set(cfg) - set(DEFAULTS) - {"_comment"}
    if unknown:
        raise SystemExit(f"data/config.json: unknown keys {sorted(unknown)}")
    return {**DEFAULTS, **cfg}
