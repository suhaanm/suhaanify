"""Tiny on-device meaning check: a BERT encoder written in MLX (no PyTorch needed at runtime).

Used by the best-of-N picker to prefer candidates that keep the input's meaning:
  * Embedder: sentence-transformers/all-MiniLM-L6-v2 (22M params), mean-pooled, L2-normalised; cosine
    similarity between input and candidate catches dropped or invented content.
  * Entailment (optional): a small BERT NLI cross-encoder; catches meaning flips that embeddings miss
    ("I would have been embarrassed" vs "how would you be embarrassed").
Outputs were checked against the reference PyTorch implementations (see eval/check_meaning.py).
"""
from __future__ import annotations

import json
import os
import re

import mlx.core as mx

HOME = os.environ.get("SUHAANIFY_HOME", os.path.expanduser("~/.local/share/suhaanify"))
EMBEDDER_ID = "sentence-transformers/all-MiniLM-L6-v2"


def _resolve(path_or_id: str) -> str:
    if os.path.isdir(path_or_id):
        return path_or_id
    local = os.path.join(HOME, os.path.basename(path_or_id))
    if os.path.isdir(local):
        return local
    from huggingface_hub import snapshot_download
    return snapshot_download(path_or_id, allow_patterns=["*.json", "*.txt", "model.safetensors"])


class _Bert:
    def __init__(self, path: str, stream=None):
        from tokenizers import Tokenizer
        self.cfg = json.load(open(os.path.join(path, "config.json")))
        self.tok = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        w = mx.load(os.path.join(path, "model.safetensors"))
        # classification checkpoints prefix the encoder with "bert."; sentence-transformers ones do not
        self.w = {re.sub(r"^bert\.", "", k): v.astype(mx.float32) for k, v in w.items()}
        self.stream = stream
        self.h = self.cfg["hidden_size"]
        self.nh = self.cfg["num_attention_heads"]
        self.eps = self.cfg.get("layer_norm_eps", 1e-12)
        self.max_len = min(512, self.cfg.get("max_position_embeddings", 512))

    def _ln(self, x, p):
        return mx.fast.layer_norm(x, self.w[p + ".weight"], self.w[p + ".bias"], self.eps)

    def _lin(self, x, p):
        return x @ self.w[p + ".weight"].T + self.w[p + ".bias"]

    def encode_ids(self, batch_ids, batch_types=None):
        B = len(batch_ids)
        L = max(len(i) for i in batch_ids)
        ids = mx.array([i + [0] * (L - len(i)) for i in batch_ids])
        types = mx.array([(t + [0] * (L - len(t))) for t in batch_types]) if batch_types else mx.zeros((B, L), mx.int32)
        valid = mx.array([[1] * len(i) + [0] * (L - len(i)) for i in batch_ids]).astype(mx.float32)
        w = self.w
        x = w["embeddings.word_embeddings.weight"][ids] + w["embeddings.position_embeddings.weight"][mx.arange(L)][None] \
            + w["embeddings.token_type_embeddings.weight"][types]
        x = self._ln(x, "embeddings.LayerNorm")
        bias = ((1.0 - valid) * -1e9)[:, None, None, :]
        hd = self.h // self.nh
        for i in range(self.cfg["num_hidden_layers"]):
            p = f"encoder.layer.{i}."
            q = self._lin(x, p + "attention.self.query").reshape(B, L, self.nh, hd).transpose(0, 2, 1, 3)
            k = self._lin(x, p + "attention.self.key").reshape(B, L, self.nh, hd).transpose(0, 2, 1, 3)
            v = self._lin(x, p + "attention.self.value").reshape(B, L, self.nh, hd).transpose(0, 2, 1, 3)
            a = mx.softmax((q @ k.transpose(0, 1, 3, 2)) / (hd ** 0.5) + bias, axis=-1) @ v
            a = a.transpose(0, 2, 1, 3).reshape(B, L, self.h)
            x = self._ln(x + self._lin(a, p + "attention.output.dense"), p + "attention.output.LayerNorm")
            f = self._lin(x, p + "intermediate.dense")
            f = 0.5 * f * (1.0 + mx.erf(f / (2 ** 0.5)))          # exact GELU, as in BERT
            x = self._ln(x + self._lin(f, p + "output.dense"), p + "output.LayerNorm")
        return x, valid


class Embedder(_Bert):
    def __init__(self, path_or_id: str = EMBEDDER_ID, stream=None):
        super().__init__(_resolve(path_or_id), stream)
        self.max_len = 256   # sentence-transformers max_seq_length for this model

    def embed(self, texts: list[str]) -> mx.array:
        ids = [e.ids if len(e.ids) <= self.max_len else e.ids[: self.max_len - 1] + e.ids[-1:]   # keep [SEP]
               for e in self.tok.encode_batch(texts)]
        with mx.stream(self.stream or mx.default_stream(mx.default_device())):
            x, valid = self.encode_ids(ids)
            m = valid[..., None]
            e = (x * m).sum(1) / mx.maximum(m.sum(1), 1e-9)
            e = e / mx.maximum(mx.linalg.norm(e, axis=-1, keepdims=True), 1e-12)
            mx.eval(e)
        return e

    def similarity(self, a: str, others: list[str]) -> list[float]:
        e = self.embed([flatten(a)] + [flatten(o) for o in others])
        return [float(s) for s in (e[1:] @ e[0])]


def flatten(t: str) -> str:
    """Multi-line text messages read as one passage for the encoders."""
    return re.sub(r"\s*\n+\s*", ". ", t.strip())


NLI_ID = "MoritzLaurer/xtremedistil-l6-h256-mnli-fever-anli-ling-binary"   # 13M params, MIT licence


class Entailment(_Bert):
    """P(premise entails hypothesis). For a rewrite, premise = input and hypothesis = candidate: a low value
    means the candidate says something the input does not support (a flipped or invented point)."""

    def __init__(self, path_or_id: str = NLI_ID, stream=None):
        super().__init__(_resolve(path_or_id), stream)
        lab = {v.lower(): int(k) for k, v in self.cfg["id2label"].items()}
        self.ent = lab["entailment"]

    def entail(self, premise: str, hypotheses: list[str]) -> list[float | None]:
        """None where the pair is too long for the encoder (512 tokens)."""
        encs = [self.tok.encode(flatten(premise), flatten(h)) for h in hypotheses]
        keep = [i for i, e in enumerate(encs) if len(e.ids) <= self.max_len]
        out: list[float | None] = [None] * len(hypotheses)
        if not keep:
            return out
        with mx.stream(self.stream or mx.default_stream(mx.default_device())):
            x, _ = self.encode_ids([encs[i].ids for i in keep], [encs[i].type_ids for i in keep])
            pooled = mx.tanh(self._lin(x[:, 0], "pooler.dense"))
            logits = pooled @ self.w["classifier.weight"].T + self.w["classifier.bias"]
            p = mx.softmax(logits, axis=-1)[:, self.ent]
            mx.eval(p)
        for j, i in enumerate(keep):
            out[i] = float(p[j])
        return out
