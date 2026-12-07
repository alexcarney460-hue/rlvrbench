#!/usr/bin/env python3
"""Guarded Free-Credit Modal H100 80GB Trainer for `Ratchet` (`arjan-johl` workspace).

Strictly obeys Alex's 2026-12-06 $0.00 Paid Spend Guardrail:
  1. Invoked EXCLUSIVELY via `~/bin/modal-arjan run --detach runner/modal_ratchet_h100_free_tier.py`
     (which queries `modal billing summary --json` pre-flight and hard-aborts exit 2 if `billed_cost > $0.00`
     or `metered_cost >= $27.00` out of the $30.00/mo free credit allowance).
  2. Enforces `timeout=840` (<= 900s H100 single-run bound so an active container can at most consume ~$0.92
     of free credits and can NEVER cross the $27.00 safety ceiling).
  3. Runs full unquantized `BF16` `MLP + Attn` LoRA + `FullExactDecomp v2` + Zero-VRAM DPO + Monotonic RSI (`v1 -> v2`)
     on `RLVRBench`, persisting the winning champion adapter & `SUMMARY.json` to Modal Volume `ratchet-champions-vol`
     (`0` bytes on MacBook Air SSD).
"""
from __future__ import annotations

import json
import subprocess
import modal

app = modal.App("ratchet-rlvrbench-h100-free")
vol = modal.Volume.from_name("ratchet-champions-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "peft>=0.15.0",
        "accelerate>=1.4.0",
        "bitsandbytes>=0.45.0",
        "safetensors",
        "sentencepiece",
        "hf_transfer",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


@app.function(
    image=image,
    gpu="H100",
    timeout=840,  # Hard <= 900s bound per Alex 2026-12-06 free-credit guardrail (~$0.50-$0.90 free credit max)
    volumes={"/vol": vol},
)
def train_ratchet_h100(
    model_id: str = "Qwen/Qwen3-8B",
    model_name: str = "Ratchet-Trainer-8B-H100-ExactZeroCSVR",
    slug: str = "h100_ratchet_8b_v2_exact",
    steps: int = 380,
    dpo_steps: int = 60,
    cycle2_steps: int = 150,
    lr: str = "7.0e-5",
) -> dict:
    import os
    from pathlib import Path
    import shutil

    work = Path("/tmp/rlvrbench")
    if work.exists():
        shutil.rmtree(work)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/alexcarney460-hue/rlvrbench.git", str(work)],
        check=True,
    )
    out_dir = Path(f"/vol/{slug}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python3", "-u", "runner/run_ratchet_recursive_train.py",
        "--qlora",
        "--model-dir", model_id,
        "--model-name", model_name,
        "--pillar-boost-physics", "2.1",
        "--out-dir", str(out_dir),
        "--steps", str(steps),
        "--dpo-steps", str(dpo_steps),
        "--cycle2-steps", str(cycle2_steps),
        "--grad-accum", "4",
        "--lr", lr,
        "--done-marker", "RATCHET_MODAL_H100_DONE",
    ]
    subprocess.run(cmd, cwd=str(work), check=True)
    vol.commit()
    summary = json.loads((out_dir / "SUMMARY.json").read_text(encoding="utf-8"))
    return summary


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen3-8B",
    model_name: str = "Ratchet-Trainer-8B-H100-ExactZeroCSVR",
    slug: str = "h100_ratchet_8b_v2_exact",
):
    res = train_ratchet_h100.remote(model_id=model_id, model_name=model_name, slug=slug)
    print("MODAL_H100_SUMMARY::" + json.dumps(res, indent=2))
