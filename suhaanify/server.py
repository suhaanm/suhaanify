"""Local HTTP API (127.0.0.1 only). Keeps the model loaded so every request is fast.

  GET  /health                  -> {"ok": true, "ready": bool}
  POST /v1/humanize             {text, register?, mode?, n?, temperature?} -> {output, register, warnings, candidates}
  POST /v1/chat/completions     OpenAI-style; model "suhaanify" | "suhaanify-text" | "-email" | "-essay";
                                the last user message is rewritten (prefix "WRITE:" to write from a brief)
  GET  /                        the desktop app UI
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from importlib import resources

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .cli import detect_register

app = FastAPI(title="suhaanify", docs_url=None, redoc_url=None)
_state = {"voice": None, "error": None}
# MLX streams belong to the thread that created them, so the model is loaded and used on one worker thread.
_mlx = ThreadPoolExecutor(max_workers=1, thread_name_prefix="suhaanify-mlx")


def _voice():   # runs on the MLX thread only
    if _state["voice"] is None:
        from .engine import Voice
        _state["voice"] = Voice()
    return _state["voice"]


def on_mlx_thread(fn):
    return _mlx.submit(lambda: fn(_voice())).result()


def warm_up_async():
    def run():
        try:
            _voice()
        except Exception as e:  # surfaced through /health
            _state["error"] = repr(e)
    _mlx.submit(run)


class HumanizeIn(BaseModel):
    text: str
    register: str = "auto"
    mode: str = "rewrite"
    n: int = 6
    temperature: float = 0.75


@app.get("/health")
def health():
    return {"ok": True, "ready": _state["voice"] is not None, "error": _state["error"]}


@app.post("/v1/humanize")
def humanize(req: HumanizeIn):
    if not req.text.strip():
        raise HTTPException(400, "empty text")
    reg = detect_register(req.text, req.mode) if req.register == "auto" else req.register
    if reg not in ("text", "email", "essay") or req.mode not in ("rewrite", "write"):
        raise HTTPException(400, "register must be text|email|essay|auto and mode rewrite|write")
    t0 = time.time()
    res = on_mlx_thread(lambda v: v.humanize(req.text, reg, req.mode, n=max(1, min(8, req.n)), temp=req.temperature))
    res.update({"register": reg, "mode": req.mode, "seconds": round(time.time() - t0, 2)})
    return res


@app.post("/v1/chat/completions")
def chat_completions(body: dict):
    msgs = body.get("messages") or []
    user = next((m.get("content") for m in reversed(msgs) if m.get("role") == "user"), "")
    if isinstance(user, list):
        user = " ".join(p.get("text", "") for p in user if isinstance(p, dict))
    model = body.get("model", "suhaanify")
    reg = model.split("-", 1)[1] if "-" in model else "auto"
    mode = "rewrite"
    if user.strip().upper().startswith("WRITE:"):
        mode, user = "write", user.strip()[6:]
    res = humanize(HumanizeIn(text=user, register=reg, mode=mode, n=body.get("n", 6) if isinstance(body.get("n"), int) else 6,
                              temperature=body.get("temperature", 0.75) or 0.75))
    return {
        "id": f"suhaanify-{int(time.time() * 1000)}", "object": "chat.completion", "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": res["output"]}}],
        "suhaanify": {k: res.get(k) for k in ("register", "warnings", "style_score", "meaning_score", "entailment")},
    }


@app.get("/", response_class=HTMLResponse)
def ui():
    return resources.files("suhaanify").joinpath("ui.html").read_text()


def serve(port: int = 8765):
    import uvicorn
    warm_up_async()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    return 0
