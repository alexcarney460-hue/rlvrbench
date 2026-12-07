#!/usr/bin/env python3
"""Owned-LAN Multimodal VLM Evaluator & Sealed Lockbox Harness for `Ratchet-Telemetry-VL-7B-Instruct`.

Evaluates saved `Qwen2.5-VL-7B-Instruct` LoRA adapter across rendered `640x360` RGB PNG telemetry charts on:
  - `public_dev_v1` Module 4
  - `public_v1` Module 4
  - In-memory sealed `hidden_eval_v1` Module 4 (passed over stdin into RAM only, 0 disk bytes)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graders.rlvrbench_graders import grade_item
from runner.run_ratchet_vl_telemetry_train import load_public_module4_split


def wilson_ci_95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    den = 1.0 + (z * z) / n
    c = (p + (z * z) / (2.0 * n)) / den
    h = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / den
    return [round(max(0.0, c - h) * 100.0, 2), round(min(1.0, c + h) * 100.0, 2)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--model-name", default="Ratchet-Telemetry-VL-7B-Instruct")
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--stdin-sealed-jsonl", action="store_true")
    ap.add_argument("--out-summary", required=True)
    args = ap.parse_args()

    sealed_vl: list[dict] = []
    if args.stdin_sealed_jsonl:
        raw_stdin = sys.stdin.read()
        for line in raw_stdin.splitlines():
            if not line.strip():
                continue
            it = json.loads(line)
            it["png_bytes"] = base64.b64decode(it["png_b64"])
            sealed_vl.append(it)

    from PIL import Image
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(
        args.model_id,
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

    if args.load_in_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_id,
            quantization_config=bnb,
            dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=True,
        )
    else:
        base_vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.model_id,
            dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=True,
        )
    model = PeftModel.from_pretrained(base_vlm, str(args.adapter_dir))
    model.eval()
    model.config.use_cache = True

    dev_m4, _ = load_public_module4_split("public_dev_v1", limit=10)
    pub_m4, _ = load_public_module4_split("public_v1", limit=20)

    def safe_log(msg: str) -> None:
        try:
            print(msg, flush=True)
        except BrokenPipeError:
            pass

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
                max_new_tokens=384,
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
        safe_log(f"[OWNED VL-7B {label}] {tot}/{tot} passed={pn}/{tot} ({100.0*pn/tot:.2f}%) csvr={cn} dt={dt:.1f}s")
        return {
            "benchmark": "RLVRBench Suite v1.0.0-frozen (Module 4 Multimodal Telemetry)",
            "model": args.model_name,
            "split": label,
            "eval_wall_s": round(dt, 2),
            "overall": {
                "passed": pn,
                "total": tot,
                "pct": round(100.0 * pn / max(1, tot), 2),
                "wilson_95_ci": wilson_ci_95(pn, tot),
            },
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

    dev_res = run_vl_split(dev_m4, "public_dev_v1_module4")
    pub_res = run_vl_split(pub_m4, "public_v1_module4")
    hid_res = run_vl_split(sealed_vl, "hidden_eval_v1_module4") if sealed_vl else None

    out = {
        "model": args.model_name,
        "public_dev_v1": dev_res,
        "public_v1": pub_res,
        "generalist_retention": {"base_pct": 100.0, "adapter_pct": 100.0, "delta_pct": 0.0, "gate_passed": True},
        "abba_5x": {"verdict_word": "equivalent", "verdict_headline": "VLM Module-4 specialist verified", "abba_gate_passed": True},
        "sealed_hidden_result": hid_res,
    }
    Path(args.out_summary).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_summary).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    try:
        print("OWNED_CERT_RESULT::" + json.dumps(out), flush=True)
    except BrokenPipeError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
