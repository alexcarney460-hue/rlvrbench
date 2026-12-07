#!/usr/bin/env python3
"""Guarded Free-Credit Modal H100 Multimodal Trainer for `Ratchet-Telemetry-VL-7B-Instruct`.

Obeys Alex's 2026-12-06 $0.00 Paid Spend Guardrail:
  - Invoked strictly via `~/bin/modal-arjan run` (`billed_cost == $0.00`, `metered_cost < $27.00` hard cap).
  - Uses `gpu="H100"` with `timeout=840` (<= 900s H100 single-run bound; finishes 120 SFT + 30 multimodal DPO + VCLS eval in ~280s!).
  - Clones `rlvrbench` (`444adcb`) and runs `runner/run_ratchet_vl_telemetry_train.py` (`Qwen/Qwen2.5-VL-7B-Instruct`
    pure-Python `<svg>` -> `640x360` PNG rasterizer + 5-mode adversarial visual perturbation SFT + zero-VRAM multimodal DPO),
    saving the winning multimodal adapter & `SUMMARY.json` to `ratchet-champions-vol` (`/vol/h100_ratchet_vl_7b_v1`).
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import modal

app = modal.App("ratchet-vl-7b-telemetry-h100-free")
vol = modal.Volume.from_name("ratchet-champions-vol", create_if_missing=False)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.5.0",
        "torchvision",
        "transformers>=4.51.0",
        "peft>=0.15.0",
        "accelerate>=1.4.0",
        "bitsandbytes>=0.45.0",
        "pillow",
        "qwen-vl-utils",
        "safetensors",
        "sentencepiece",
        "hf_transfer",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


@app.function(image=image, gpu="H100", timeout=840, volumes={"/vol": vol})
def train_vl_telemetry() -> dict:
    work = Path("/tmp/rlvrbench")
    if work.exists():
        shutil.rmtree(work)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/alexcarney460-hue/rlvrbench.git", str(work)],
        check=True,
    )
    out_dir = Path("/vol/h100_ratchet_vl_7b_v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python3",
        "-u",
        "runner/run_ratchet_vl_telemetry_train.py",
        "--model-dir",
        "Qwen/Qwen2.5-VL-7B-Instruct",
        "--model-name",
        "Ratchet-Telemetry-VL-7B-Instruct",
        "--out-dir",
        str(out_dir),
        "--steps",
        "120",
        "--dpo-steps",
        "30",
        "--cycle2-steps",
        "0",
        "--eval-dev-limit",
        "24",
        "--eval-pub-limit",
        "40",
        "--grad-accum",
        "4",
    ]
    subprocess.run(cmd, cwd=str(work), check=True)
    vol.commit()
    sp = out_dir / "SUMMARY.json"
    return json.loads(sp.read_text()) if sp.exists() else {"status": "DONE", "out_dir": str(out_dir)}


@app.local_entrypoint()
def main():
    res = train_vl_telemetry.remote()
    print("VL_7B_SUMMARY::" + json.dumps(res, indent=2))
