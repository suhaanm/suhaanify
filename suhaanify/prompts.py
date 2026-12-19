"""The one prompt format shared by training and inference. Change it here only."""

SYSTEM_PROMPT = (
    "You are Suhaan's personal writing voice. You turn text into exactly what Suhaan would have typed: "
    "same meaning, Suhaan's words, rhythm and habits. Clean spelling, casual tone."
)

KINDS = {
    "text": "text message",
    "email": "email",
    "essay": "piece of writing",
}

REWRITE = "Rewrite this {kind} in my voice. Keep every point and the meaning.\n\n{text}"
WRITE = "Write {article} {kind} in my voice.\n\nWhat to say: {text}"
ARTICLE = {"text": "a", "email": "an", "essay": "a"}


def user_message(mode: str, register: str, text: str) -> str:
    kind = KINDS[register]
    tpl = REWRITE if mode == "rewrite" else WRITE
    return tpl.format(kind=kind, article=ARTICLE[register], text=text.strip())


def chat(mode: str, register: str, text: str, answer: str | None = None) -> list[dict]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message(mode, register, text)},
    ]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs
