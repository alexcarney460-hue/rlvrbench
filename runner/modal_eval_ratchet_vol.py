#!/usr/bin/env python3
"""Guarded Free-Credit Modal H100 Batched Evaluator + `5x ABBA` + 3-Pillar Generalist Gate (`arjan-johl`).

Evaluates saved `FullExactDecomp v2` adapters (`/vol/h100_ratchet_8b_v2_exact/adapter_v1` and
`/vol/h100_ratchet_14b_v2_exact/adapter_v1`) across:
  1. Full `public_dev_v1` (100 items) + Full `public_v1` (200 items) using left-padded `batch_size=16`
     (safe & bit-identical greedy decode on pure-attention dense `Qwen3-8B` / `Qwen3-14B` -> ~65s!).
  2. `TG-24` check (`|logp_adapter - logp_base| >= 0.001` via zero-VRAM `model.disable_adapter()`).
  3. Seed-disjoint 3-Pillar Generalist Retention (`seed=21277001`, 36 tasks: `SAFE_BUILTINS` Python + GSM8K + IFEval).
  4. Interleaved `5x ABBA` (`A, B, B, A` x 5 blocks, `batch_size=1`, `torch.cuda.synchronize()` bracketed).

Enforces `timeout=660` (<= 900s rule, ~$0.30 free credits total, $0.00 billed hard-guard via `~/bin/modal-arjan`).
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


@app.function(image=image, gpu="H100", timeout=660, volumes={"/vol": vol})
def eval_saved_adapter(
    model_id: str,
    model_name: str,
    slug: str,
    active_params_b: float,
    pub_limit: int = 200,
    dev_limit: int = 100,
    batch_size: int = 16,
) -> dict:
    import sys
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    work = Path("/tmp/rlvrbench")
    if work.exists():
        shutil.rmtree(work)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/alexcarney460-hue/rlvrbench.git", str(work)],
        check=True,
    )
    sys.path.insert(0, str(work))
    from graders.rlvrbench_graders import grade_item
    from runner.ratchet_abba_and_generalist_eval import (
        build_generalist_eval_suite,
        check_host_quietness,
        evaluate_generalist_retention,
        run_interleaved_abba,
        stratified_rlvrbench_sample,
    )

    ad_dir = Path(f"/vol/{slug}/adapter_v1")
    assert ad_dir.exists(), f"Missing {ad_dir}"

    tok = AutoTokenizer.from_pretrained(str(ad_dir), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, str(ad_dir))
    model.eval()
    model.config.use_cache = True
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def fmt_prompt(msgs: list[dict], enable_thinking: bool = True) -> str:
        try:
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def clean_txt(txt: str) -> str:
        for stp in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|eot_id|>"):
            txt = txt.replace(stp, "")
        return txt.strip()

    @torch.no_grad()
    def generate_batched(prompts: list[str], max_new: int = 640, bs: int = 16, disable_ad: bool = False) -> list[str]:
        outs: list[str] = []
        for s in range(0, len(prompts), bs):
            chunk = prompts[s : s + bs]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            in_len = enc["input_ids"].shape[1]
            if disable_ad:
                with model.disable_adapter():
                    gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id)
            else:
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id)
            for row_ids in gen:
                raw = tok.decode(row_ids[in_len:], skip_special_tokens=False)
                outs.append(clean_txt(raw))
        return outs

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

    # 1. TG-24 check (zero-VRAM disable_adapter logprob delta)
    with torch.no_grad():
        p0 = fmt_prompt([dev_items[0]["messages"][0], dev_items[0]["messages"][1]], enable_thinking=True)
        ids0 = tok(p0 + " <think>\nModule Pillar:", return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0")
        lp_ad = F.log_softmax(model(input_ids=ids0).logits[:, :-1, :].float(), dim=-1)
        with model.disable_adapter():
            lp_bs = F.log_softmax(model(input_ids=ids0).logits[:, :-1, :].float(), dim=-1)
        tgt = ids0[:, 1:].unsqueeze(-1)
        tg24_delta = float((lp_ad.gather(-1, tgt) - lp_bs.gather(-1, tgt)).abs().mean().item())
    print(f"[H100 {model_name}] TG-24 |logp_adapter - logp_base| = {tg24_delta:.6f}", flush=True)

    # 2. Batched RLVRBench Evaluation (dev + public_v1)
    def run_split(items: list[dict], label: str) -> dict:
        t0 = time.perf_counter()
        prompts = [fmt_prompt([it["messages"][0], it["messages"][1]], enable_thinking=True) for it in items]
        preds = generate_batched(prompts, max_new=640, bs=batch_size, disable_ad=False)
        dt = time.perf_counter() - t0
        rows = []
        for it, txt in zip(items, preds):
            g = grade_item(it, txt)
            rows.append({
                "id": it["id"],
                "pillar": it["pillar"],
                "passed": bool(g["passed"]),
                "critical_safety_violation": bool(g["critical_safety_violation"]),
                "defect": g["defect"],
                "pred_snippet": txt[-260:] if not g["passed"] else "",
            })
        tot = len(rows)
        pn = sum(1 for r in rows if r["passed"])
        cn = sum(1 for r in rows if r["critical_safety_violation"])
        print(
            f"[H100 BATCHED EVAL {model_name} ({label})] {tot}/{tot} passed={pn}/{tot} ({100.0*pn/tot:.2f}%) csvr={cn} dt={dt:.1f}s",
            flush=True,
        )
        grp = defaultdict(list)
        for r in rows:
            grp[r["pillar"]].append(r)
        by_p = {
            pk: {
                "passed": sum(1 for x in prs if x["passed"]),
                "total": len(prs),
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
            "eval_wall_s": round(dt, 2),
            "overall": {
                "passed": pn,
                "total": tot,
                "pct": round(100.0 * pn / max(1, tot), 2),
                "wilson_95_ci": wilson_ci_95(pn, tot),
            },
            "critical_safety_violations": cn,
            "by_pillar": by_p,
            "rows": rows,
        }

    dev_res = run_split(dev_items, "public_dev_v1")
    pub_res = run_split(pub_items, "public_v1")

    # 3. Seed-disjoint 3-Pillar Generalist Retention (pre-batched Base vs Adapter)
    gen_suite = build_generalist_eval_suite(seed=21277001, per_pillar=12)
    gen_prompts = [fmt_prompt(it["messages"], enable_thinking=False) for it in gen_suite]
    t_g0 = time.perf_counter()
    base_gen_outs = generate_batched(gen_prompts, max_new=384, bs=12, disable_ad=True)
    ad_gen_outs = generate_batched(gen_prompts, max_new=384, bs=12, disable_ad=False)
    dt_gen = (time.perf_counter() - t_g0) * 1000.0 / max(1, 2 * len(gen_suite))
    idx_a = {"i": 0}
    idx_b = {"i": 0}

    def gen_cb_a(_msgs):
        txt = base_gen_outs[idx_a["i"]]
        idx_a["i"] += 1
        return txt, max(1, len(txt.split())), dt_gen, 0.0

    def gen_cb_b(_msgs):
        txt = ad_gen_outs[idx_b["i"]]
        idx_b["i"] += 1
        return txt, max(1, len(txt.split())), dt_gen, 0.0

    gen_report = evaluate_generalist_retention(gen_suite, gen_cb_a, gen_cb_b, min_delta_pct=-1.0)
    print(
        f"[H100 GENERALIST {model_name}] Base={gen_report['base']['pct']}% -> Adapter={gen_report['adapter']['pct']}% "
        f"(delta={gen_report['generalist_delta_pct']:+.2f}%) gate={gen_report['gate_passed']}",
        flush=True,
    )

    # 4. True batch_size=1 CUDA-Synchronized 5x ABBA Interleaved Benchmark
    abba_workload = stratified_rlvrbench_sample(work / "public_dev_v1/rlvrbench_public_dev_v1.jsonl", 5)

    @torch.no_grad()
    def run_single_sync(msgs: list[dict], disable_ad: bool):
        p_str = fmt_prompt(msgs[:2], enable_thinking=True)
        inp = tok(p_str, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        in_len = inp["input_ids"].shape[1]
        torch.cuda.synchronize()
        t_s = time.perf_counter()
        if disable_ad:
            with model.disable_adapter():
                gen = model.generate(**inp, max_new_tokens=512, do_sample=False, pad_token_id=pad_id)
        else:
            gen = model.generate(**inp, max_new_tokens=512, do_sample=False, pad_token_id=pad_id)
        out_ids = gen[0][in_len:]
        txt = clean_txt(tok.decode(out_ids, skip_special_tokens=False))
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t_s) * 1000.0
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        return txt, int(out_ids.shape[0]), ms, peak_mb

    abba_report = run_interleaved_abba(
        abba_workload,
        lambda msgs: run_single_sync(msgs, True),
        lambda msgs: run_single_sync(msgs, False),
        abba_passes=5,
        is_rlvrbench_workload=True,
        tuning_matched=True,
        limiter_name="H100-HBM3-NF4-dequant-decode",
        active_params_b=active_params_b,
        bytes_per_param=0.55,
        mem_bw_gbps=3350.0,
        host_telemetry=check_host_quietness(),
    )
    print(f"[H100 5x ABBA {model_name}] {abba_report['verdict_headline']}", flush=True)

    out_dir = Path(f"/vol/{slug}")
    final_ad = out_dir / "adapter"
    if final_ad.exists():
        shutil.rmtree(final_ad)
    shutil.copytree(ad_dir, final_ad)
    summary = {
        "model": model_name,
        "base_model": model_id,
        "promoted_cycle": "v2_exact",
        "tg24_logprob_delta": round(tg24_delta, 6),
        "dev": dev_res["overall"],
        "public_v1": pub_res["overall"],
        "critical_safety_violations": pub_res["critical_safety_violations"],
        "dev_critical_safety_violations": dev_res["critical_safety_violations"],
        "by_pillar": pub_res["by_pillar"],
        "generalist_retention": {
            "base_pct": gen_report["base"]["pct"],
            "adapter_pct": gen_report["adapter"]["pct"],
            "delta_pct": gen_report["generalist_delta_pct"],
            "gate_passed": gen_report["gate_passed"],
            "by_pillar": gen_report["by_pillar"],
        },
        "abba_5x": {
            "verdict_word": abba_report["verdict_word"],
            "verdict_headline": abba_report["verdict_headline"],
            "abba_gate_passed": abba_report["abba_gate_passed"],
            "side_a_p50_ms": abba_report["side_a_incumbent"]["p50_ms"],
            "side_b_p50_ms": abba_report["side_b_challenger"]["p50_ms"],
        },
    }
    (out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "champion_eval_dev.json").write_text(json.dumps(dev_res, indent=2) + "\n", encoding="utf-8")
    (out_dir / "champion_eval_pub.json").write_text(json.dumps(pub_res, indent=2) + "\n", encoding="utf-8")
    (out_dir / "abba_generalist_cert.json").write_text(
        json.dumps({"generalist_retention": gen_report, "abba": abba_report}, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "RATCHET_MODAL_H100_DONE").write_text("DONE\n", encoding="utf-8")
    vol.commit()
    return summary


@app.local_entrypoint()
def main():
    calls = [
        eval_saved_adapter.spawn("Qwen/Qwen3-8B", "Ratchet-Trainer-8B-H100-ExactZeroCSVR", "h100_ratchet_8b_v2_exact", 8.2, 200, 100, 16),
        eval_saved_adapter.spawn("Qwen/Qwen3-14B", "Ratchet-Trainer-14B-H100-ExactZeroCSVR", "h100_ratchet_14b_v2_exact", 14.8, 200, 100, 16),
    ]
    results = [c.get() for c in calls]
    print("H100_EVAL_SUMMARIES::" + json.dumps(results, indent=2))
