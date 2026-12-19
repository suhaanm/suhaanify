"""Package the model for deployment: a quantised base model plus the LoRA adapter, kept separate.

The adapter is not fused into the weights because write mode switches it off to draft from a brief with the
stock model, then switches it on to rewrite the draft in Suhaan's voice (see suhaanify/engine.py).

Usage: python scripts/export.py --model Qwen/Qwen3.5-2B --adapter adapters/qwen35-2b-v2-best --bits 8
Writes artifacts/model (quantised MLX base model) and artifacts/adapter (adapters.safetensors + config).
"""
import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def run(*args):
    print("+", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", "mlx_lm", *args], check=True)


def size_gb(path):
    return sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(path) for f in fs) / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--bits", type=int, default=8, choices=[4, 5, 6, 8, 16])
    ap.add_argument("--out", default=os.path.join(ROOT, "artifacts"))
    a = ap.parse_args()
    model_out, adapter_out = os.path.join(a.out, "model"), os.path.join(a.out, "adapter")
    shutil.rmtree(model_out, ignore_errors=True)
    args = ["convert", "--hf-path", a.model, "--mlx-path", model_out]
    if a.bits != 16:
        args += ["-q", "--q-bits", str(a.bits), "--q-group-size", "64"]
    else:
        args += ["--dtype", "bfloat16"]
    run(*args)
    shutil.rmtree(adapter_out, ignore_errors=True)
    os.makedirs(adapter_out)
    for f in ("adapters.safetensors", "adapter_config.json"):
        shutil.copyfile(os.path.join(a.adapter, f), os.path.join(adapter_out, f))
    print(f"exported {model_out} ({size_gb(model_out):.2f} GB) + {adapter_out} ({size_gb(adapter_out):.2f} GB)")


if __name__ == "__main__":
    main()
