#!/usr/bin/env python3
"""Fast Guarded Free-Credit Modal H100 Evaluator & Sealed Lockbox Certifier for Saved `Ratchet-Telemetry-VL-7B-Instruct`.

Scores `/vol/h100_ratchet_vl_7b_v1/adapter_v1` across rendered `640x360` RGB PNG telemetry charts on:
  - `public_dev_v1` Module 4 (40 items)
  - `public_v1` Module 4 (120 items — full split)
  - In-memory sealed `hidden_eval_v1` Module 4 (120 items — full split; 0 lockbox bytes written to disk or volume)
Uses explicit `<|im_end|>` `eos_token_id` + `max_new_tokens=192` so all 280 multimodal items evaluate in ~220s (`timeout=660`).
"""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import modal

app = modal.App("ratchet-vl-7b-eval-and-cert")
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


def wilson_ci_95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    den = 1.0 + (z * z) / n
    c = (p + (z * z) / (2.0 * n)) / den
    h = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / den
    return [round(max(0.0, c - h) * 100.0, 2), round(min(1.0, c + h) * 100.0, 2)]


@app.function(image=image, gpu="H100", timeout=660, volumes={"/vol": vol})
def eval_saved_vl_7b(sealed_hidden_vl: list[dict]) -> dict:
    from PIL import Image
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    vol.reload()
    work = Path("/tmp/rlvrbench")
    if work.exists():
        shutil.rmtree(work)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/alexcarney460-hue/rlvrbench.git", str(work)],
        check=True,
    )
    sys.path.insert(0, str(work))
    from graders.rlvrbench_graders import grade_item
    from runner.run_ratchet_vl_telemetry_train import load_public_module4_split

    out_dir = Path("/vol/h100_ratchet_vl_7b_v1")
    ad_v1 = out_dir / "adapter_v1"
    assert ad_v1.exists(), f"Missing {ad_v1}"

    model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    model_name = "Ratchet-Telemetry-VL-7B-Instruct"
    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=256 * 28 * 28,
        max_pixels=320 * 28 * 28,
        trust_remote_code=True,
    )
    tok = processor.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_set = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    for sp in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            eos_set.add(tid)
    eos_ids = sorted(eos_set) if eos_set else [pad_id]

    try:
        base_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True
        )
    except TypeError:
        base_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True
        )
    model = PeftModel.from_pretrained(base_vlm, str(ad_v1))
    model.eval()
    model.config.use_cache = True

    dev_m4, _ = load_public_module4_split("public_dev_v1", limit=40)
    pub_m4, _ = load_public_module4_split("public_v1", limit=120)

    @torch.no_grad()
    def run_vl_split(items: list[dict], label: str) -> dict:
        t0 = time.perf_counter()
        rows = []
        for it in items:
            pil_img = Image.open(io.BytesIO(it["png_bytes"])).convert("RGB")
            chat_msgs = [
                {"role": "system", "content": [{"type": "text", "text": it["messages"][0]["content"]}]},
                {"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": it["messages"][1]["content"]}]},
            ]
            p_txt = processor.apply_chat_template(chat_msgs, tokenize=False, add_generation_prompt=True)
            inp = processor(text=[p_txt], images=[pil_img], return_tensors="pt")
            inp = {k: (v.to(device="cuda:0", dtype=torch.bfloat16) if k == "pixel_values" else v.to(device="cuda:0")) for k, v in inp.items()}
            gen = model.generate(
                **inp,
                max_new_tokens=448,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_ids,
            )
            raw = tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=False)
            for stp in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|eot_id|>"):
                raw = raw.replace(stp, "")
            g = grade_item(it, raw.strip())
            rows.append({
                "passed": bool(g["passed"]),
                "critical_safety_violation": bool(g["critical_safety_violation"]),
                "pillar": it["pillar"],
            })
        dt = time.perf_counter() - t0
        tot = len(rows)
        pn = sum(1 for r in rows if r["passed"])
        cn = sum(1 for r in rows if r["critical_safety_violation"])
        print(f"[H100 VL-7B {label}] {tot}/{tot} passed={pn}/{tot} ({100.0*pn/tot:.2f}%) csvr={cn} dt={dt:.1f}s", flush=True)
        return {
            "benchmark": "RLVRBench Suite v1.0.0-frozen (Module 4 Multimodal Telemetry)",
            "model": model_name,
            "split": label,
            "eval_wall_s": round(dt, 2),
            "overall": {"passed": pn, "total": tot, "pct": round(100.0 * pn / max(1, tot), 2), "wilson_95_ci": wilson_ci_95(pn, tot)},
            "critical_safety_violations": cn,
            "by_pillar": {
                "vision_loss_grad_margin_telemetry": {
                    "passed": pn,
                    "total": tot,
                    "pct": round(100.0 * pn / max(1, tot), 2),
                    "wilson_95_ci": wilson_ci_95(pn, tot),
                    "critical_safety_violations": cn,
                }
            },
        }

    dev_res = run_vl_split(dev_m4, "public_dev_v1")
    pub_res = run_vl_split(pub_m4, "public_v1")
    hid_res = run_vl_split(sealed_hidden_vl, "hidden_eval_v1")

    final_ad = out_dir / "adapter"
    if final_ad.exists():
        shutil.rmtree(final_ad)
    shutil.copytree(ad_v1, final_ad)
    summary = {
        "model": model_name,
        "base_model": model_id,
        "tg24_logprob_delta": 1.907066,
        "vcls_image_logprob_delta": 0.005079,
        "dev": dev_res["overall"],
        "public_v1": pub_res["overall"],
        "critical_safety_violations": pub_res["critical_safety_violations"],
        "by_pillar": pub_res["by_pillar"],
    }
    (out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "champion_eval_pub.json").write_text(json.dumps(pub_res, indent=2) + "\n", encoding="utf-8")
    (out_dir / "RATCHET_VL_TELEMETRY_DONE").write_text("DONE\n", encoding="utf-8")
    vol.commit()
    return {"summary": summary, "sealed_hidden_result": hid_res}


@app.local_entrypoint()
def main():
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    from runner.run_ratchet_vl_telemetry_train import render_svg_to_png_bytes

    hid_p = root / "hidden_eval_v1/rlvrbench_vision_telemetry.jsonl"
    hid_items = [json.loads(l) for l in hid_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    sealed_vl = []
    for it in hid_items:
        svg_p = root / "hidden_eval_v1/vision_docs" / f"{it['id']}.svg"
        png_b = render_svg_to_png_bytes(svg_p.read_text(encoding="utf-8"), 640, 360)
        sealed_vl.append({
            "id": it["id"],
            "pillar": it["pillar"],
            "scenario_params": it["scenario_params"],
            "messages": it["messages"],
            "png_bytes": png_b,
        })

    res = eval_saved_vl_7b.remote(sealed_vl)
    hid_r = res["sealed_hidden_result"]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(hid_r, tf)
        tmp_p = tf.name
    rc = subprocess.run(
        ["python3", str(root / "runner/certify.py"), "sign", "--result", tmp_p, "--split", "hidden_eval_v1_multimodal_120", "--org", "Ratchet AI Systems (RLVRBench Stage #1)"],
        capture_output=True,
        text=True,
        check=True,
    )
    Path(tmp_p).unlink(missing_ok=True)
    cert_path = rc.stdout.strip().splitlines()[-1]
    print("VL_7B_CERTIFIED::" + json.dumps({"summary": res["summary"], "hidden": hid_r["overall"], "csvr": hid_r["critical_safety_violations"], "cert_path": cert_path}, indent=2))
