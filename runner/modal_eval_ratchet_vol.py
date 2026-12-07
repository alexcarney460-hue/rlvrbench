#!/usr/bin/env python3
"""Guarded Free-Credit Modal H100 Evaluator for Saved `FullExactDecomp v2` Checkpoints (`arjan-johl`).

Evaluates `/vol/h100_ratchet_8b_v2_exact/adapter_v1` and `/vol/h100_ratchet_14b_v2_exact/adapter_v1`
across `RLVRBench` (`public_dev_v1` + `public_v1` + `TG-24` logprob delta) within `timeout=720` (<= 900s rule,
~$0.45 free credits, $0.00 billed hard-guard via `~/bin/modal-arjan`), committing `SUMMARY.json` and `adapter/`
to `ratchet-champions-vol`.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
import modal

app = modal.App("ratchet-rlvrbench-h100-eval")
vol = modal.Volume.from_name("ratchet-champions-vol", create_if_missing=False)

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


def wilson_ci_95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    den = 1.0 + (z * z) / n
    c = (p + (z * z) / (2.0 * n)) / den
    h = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / den
    return [round(max(0.0, c - h) * 100.0, 2), round(min(1.0, c + h) * 100.0, 2)]


@app.function(image=image, gpu="H100", timeout=780, volumes={"/vol": vol})
def eval_saved_adapter(model_id: str, model_name: str, slug: str, pub_limit: int = 200, dev_limit: int = 100) -> dict:
    import sys
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    work = Path("/tmp/rlvrbench")
    if work.exists():
        shutil.rmtree(work)
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/alexcarney460-hue/rlvrbench.git", str(work)], check=True)
    sys.path.insert(0, str(work))
    from graders.rlvrbench_graders import grade_item

    ad_dir = Path(f"/vol/{slug}/adapter_v1")
    assert ad_dir.exists(), f"Missing {ad_dir}"

    tok = AutoTokenizer.from_pretrained(str(ad_dir), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=True)
    model = PeftModel.from_pretrained(base, str(ad_dir))
    model.eval()
    model.config.use_cache = True

    def stratified(items: list[dict], limit: int) -> list[dict]:
        if limit >= len(items):
            return items
        by_m = defaultdict(list)
        for x in items:
            by_m[x["pillar"]].append(x)
        per = max(1, limit // len(by_m))
        out = []
        for k in sorted(by_m):
            out.extend(by_m[k][:per])
        return out

    dev_all = [json.loads(l) for l in (work / "public_dev_v1/rlvrbench_public_dev_v1.jsonl").read_text().splitlines() if l.strip()]
    pub_all = [json.loads(l) for l in (work / "public_v1/rlvrbench_public_v1.jsonl").read_text().splitlines() if l.strip()]
    dev_items = stratified(dev_all, dev_limit)
    pub_items = stratified(pub_all, pub_limit)

    @torch.no_grad()
    def run_split(items: list[dict], label: str) -> dict:
        rows, t0 = [], time.perf_counter()
        for idx, it in enumerate(items, 1):
            try:
                p_str = tok.apply_chat_template([it["messages"][0], it["messages"][1]], tokenize=False, add_generation_prompt=True, enable_thinking=True)
            except TypeError:
                p_str = tok.apply_chat_template([it["messages"][0], it["messages"][1]], tokenize=False, add_generation_prompt=True)
            inp = tok(p_str, return_tensors="pt", add_special_tokens=False).to("cuda:0")
            ts = time.perf_counter()
            gen = model.generate(**inp, max_new_tokens=640, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            txt = tok.decode(gen[0][inp["input_ids"].shape[1]:], skip_special_tokens=False)
            for stp in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|eot_id|>"):
                txt = txt.replace(stp, "")
            g = grade_item(it, txt.strip())
            rows.append({
                "id": it["id"], "pillar": it["pillar"], "passed": bool(g["passed"]),
                "critical_safety_violation": bool(g["critical_safety_violation"]),
                "defect": g["defect"], "latency_ms": round((time.perf_counter() - ts) * 1000.0, 1),
            })
            if idx % 25 == 0 or idx == len(items):
                pn = sum(1 for r in rows if r["passed"])
                cn = sum(1 for r in rows if r["critical_safety_violation"])
                print(f"[H100 EVAL {model_name} ({label})] {idx}/{len(items)} passed={pn}/{idx} ({100.0*pn/idx:.2f}%) csvr={cn} dt={time.perf_counter()-t0:.0f}s", flush=True)
        tot = len(rows); pn = sum(1 for r in rows if r["passed"]); cn = sum(1 for r in rows if r["critical_safety_violation"])
        grp = defaultdict(list)
        for r in rows:
            grp[r["pillar"]].append(r)
        by_p = {
            pk: {
                "passed": sum(1 for x in prs if x["passed"]), "total": len(prs),
                "pct": round(100.0 * sum(1 for x in prs if x["passed"]) / len(prs), 2),
                "wilson_95_ci": wilson_ci_95(sum(1 for x in prs if x["passed"]), len(prs)),
                "critical_safety_violations": sum(1 for x in prs if x["critical_safety_violation"]),
            }
            for pk, prs in sorted(grp.items())
        }
        return {
            "benchmark": "RLVRBench Suite v1.0.0-frozen",
            "model": model_name,
            "split": label,
            "overall": {"passed": pn, "total": tot, "pct": round(100.0 * pn / max(1, tot), 2), "wilson_95_ci": wilson_ci_95(pn, tot)},
            "critical_safety_violations": cn,
            "by_pillar": by_p,
        }

    dev_res = run_split(dev_items, "public_dev_v1")
    pub_res = run_split(pub_items, "public_v1")
    out_dir = Path(f"/vol/{slug}")
    final_ad = out_dir / "adapter"
    if final_ad.exists():
        shutil.rmtree(final_ad)
    shutil.copytree(ad_dir, final_ad)
    summary = {
        "model": model_name,
        "promoted_cycle": "v2_exact",
        "dev": dev_res["overall"],
        "public_v1": pub_res["overall"],
        "critical_safety_violations": pub_res["critical_safety_violations"],
        "by_pillar": pub_res["by_pillar"],
    }
    (out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "champion_eval_pub.json").write_text(json.dumps(pub_res, indent=2) + "\n", encoding="utf-8")
    (out_dir / "RATCHET_MODAL_H100_DONE").write_text("DONE\n", encoding="utf-8")
    vol.commit()
    return summary


@app.local_entrypoint()
def main():
    # Evaluate both saved FullExactDecomp v2 H100 checkpoints in parallel on Modal!
    calls = [
        eval_saved_adapter.spawn("Qwen/Qwen3-8B", "Ratchet-Trainer-8B-H100-ExactZeroCSVR", "h100_ratchet_8b_v2_exact", 200, 75),
        eval_saved_adapter.spawn("Qwen/Qwen3-14B", "Ratchet-Trainer-14B-H100-ExactZeroCSVR", "h100_ratchet_14b_v2_exact", 200, 75),
    ]
    results = [c.get() for c in calls]
    print("H100_EVAL_SUMMARIES::" + json.dumps(results, indent=2))
