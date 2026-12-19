"""Write an mlx-lm LoRA config for a base model and run training.

Usage: python scripts/train.py --model Qwen/Qwen3.5-2B --name qwen35-2b [--epochs 1.6] [--lr 1.5e-4]
"""
import argparse
import json
import math
import os
import subprocess
import sys

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=float, default=1.6)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2, help="gradient accumulation (effective batch = batch*accum)")
    ap.add_argument("--max-seq", type=int, default=1280)
    ap.add_argument("--mem-gb", type=float, default=16.0, help="MLX memory cap for training")
    ap.add_argument("--data", default=os.path.join(ROOT, "data/sft"))
    ap.add_argument("--iters", type=int, default=None, help="override the iteration count (probe runs)")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    n_train = sum(1 for _ in open(os.path.join(a.data, "train.jsonl")))
    iters = a.iters or int(math.ceil(n_train * a.epochs / a.batch))   # mlx-lm counts micro-batches as iterations
    opt_steps = max(1, iters // a.accum)   # the LR schedule advances once per optimizer update
    warm = min(max(10, opt_steps // 25), max(1, opt_steps // 2))
    cfg = {
        "model": a.model,
        "train": True,
        "data": os.path.relpath(a.data, ROOT),     # relative to the project root (trainer runs there)
        "fine_tune_type": "lora",
        "optimizer": "adamw",
        "optimizer_config": {"adamw": {"weight_decay": 0.01}},
        "mask_prompt": True,
        "num_layers": -1,
        "batch_size": a.batch,
        "grad_accumulation_steps": a.accum,
        "iters": iters,
        "learning_rate": a.lr,
        "lr_schedule": {"name": "cosine_decay", "warmup": warm, "warmup_init": 1e-6,
                        "arguments": [a.lr, opt_steps - warm, a.lr * 0.05]},
        "lora_parameters": {"rank": a.rank, "dropout": 0.05, "scale": a.scale},
        "max_seq_length": a.max_seq,
        "grad_checkpoint": True,
        "steps_per_report": 20,
        "steps_per_eval": max(100, iters // 8),
        "val_batches": -1,
        "save_every": max(100, iters // 8),
        "adapter_path": os.path.join("adapters", a.name),
        "seed": 0,
    }
    os.makedirs(os.path.join(ROOT, cfg["adapter_path"]), exist_ok=True)
    path = os.path.join(ROOT, "configs", f"{a.name}.yaml")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"{n_train} train examples -> {iters} iters ({a.epochs} epochs); config {path}", flush=True)
    if a.dry:
        return
    log = open(os.path.join(ROOT, cfg["adapter_path"], "train.log"), "w")
    # run mlx-lm's trainer with memory caps applied (see suhaanify/mlxsafe.py)
    code = ("import sys; sys.path.insert(0, %r); from suhaanify.mlxsafe import apply; "
            "print('mlx limits:', apply(mem_gb=%s, wired_gb=6.0), flush=True); "
            "from suhaanify.train_patches import apply_fused_gated_delta; "
            "print('fused gated-delta for training:', apply_fused_gated_delta(), flush=True); "
            "from suhaanify.train_patches import apply_chunked_loss; apply_chunked_loss(); "
            "print('chunked LM-head loss: on', flush=True); "
            "sys.argv=['mlx_lm.lora','-c',%r]; from mlx_lm.lora import main; main()") % (ROOT, a.mem_gb, path)
    p = subprocess.run([sys.executable, "-c", code], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    sys.exit(p.returncode)


if __name__ == "__main__":
    main()
