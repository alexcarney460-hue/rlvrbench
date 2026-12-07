#!/usr/bin/env python3
"""Owned-LAN Matched-NF4 Evaluator (`public_v1` + `5x ABBA` + 3-Pillar Generalist + Sealed Lockbox `hidden_eval_v1`).

Runs on an owned Tailscale GPU node (e.g. `alfred` RTX 5070 12GB or `gx10-6163` GB10 128GB) at `$0.00` cloud cost
with zero function timeouts, matching the exact `4-bit NF4` quantization and `max_new_tokens=768` budget used during
QLoRA training (`run_ratchet_recursive_train.py`).

Sealed lockbox items are passed over stdin into memory (never persisted to disk) and only aggregate metrics are emitted.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graders.rlvrbench_graders import grade_item
from runner.ratchet_abba_and_generalist_eval import (
    build_generalist_eval_suite,
    check_host_quietness,
    evaluate_generalist_retention,
    run_interleaved_abba,
    stratified_rlvrbench_sample,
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--active-params-b", type=float, required=True)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--pub-limit", type=int, default=200)
    ap.add_argument("--mem-bw-gbps", type=float, default=672.0)
    ap.add_argument("--limiter-name", default="RTX5070-GDDR7-NF4-decode")
    ap.add_argument("--no-4bit", action="store_true", help="Load native FP8/BF16 model weights without NF4 BitsAndBytes")
    ap.add_argument("--max-gpu-mem", default=None, help="Optional max_memory GPU cap (e.g. 84GiB)")
    ap.add_argument("--max-cpu-mem", default="24GiB", help="Optional max_memory CPU cap")
    ap.add_argument("--stdin-sealed-jsonl", action="store_true", help="Read sealed hidden_eval_v1 items from stdin into RAM only")
    ap.add_argument("--out-summary", required=True)
    args = ap.parse_args()

    sealed_items: list[dict] = []
    if args.stdin_sealed_jsonl:
        raw_stdin = sys.stdin.read()
        sealed_items = [json.loads(l) for l in raw_stdin.splitlines() if l.strip()]

    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    try:
        from transformers import Qwen4MoeForConditionalGeneration
    except Exception:
        Qwen4MoeForConditionalGeneration = None

    ad_dir = Path(args.adapter_dir)
    assert ad_dir.exists(), f"Missing adapter_dir: {ad_dir}"

    tok_src = args.model_id if args.no_4bit else (str(ad_dir) if (ad_dir / "tokenizer_config.json").exists() else args.model_id)
    tok = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_set = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    for sp_tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(sp_tok)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            eos_set.add(tid)
    eos_ids = sorted(eos_set) if eos_set else [pad_id]

    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 8
    cdtype = torch.float16 if cc_major < 8 else torch.bfloat16
    if args.no_4bit:
        mm = {0: args.max_gpu_mem, "cpu": args.max_cpu_mem} if args.max_gpu_mem else None
        cls_loader = Qwen4MoeForConditionalGeneration if (Qwen4MoeForConditionalGeneration is not None and "qwen4" in args.model_id.lower()) else AutoModelForCausalLM
        base = cls_loader.from_pretrained(
            args.model_id,
            dtype="auto",
            device_map="auto" if mm else {"": 0},
            max_memory=mm,
            trust_remote_code=True,
        )
        bpp_est = 1.05
    else:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=cdtype,
        )
        base = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            quantization_config=bnb,
            dtype=cdtype,
            device_map={"": 0},
            trust_remote_code=True,
        )
        bpp_est = 0.55
    model = PeftModel.from_pretrained(base, str(ad_dir))
    model.eval()
    model.config.use_cache = True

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
    def generate_batched(prompts: list[str], max_new: int, bs: int, disable_ad: bool = False) -> list[str]:
        outs: list[str] = []
        for s in range(0, len(prompts), bs):
            chunk = prompts[s : s + bs]
            if len(chunk) == 1:
                enc = tok(chunk[0], return_tensors="pt", add_special_tokens=False).to("cuda:0")
            else:
                enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            in_len = enc["input_ids"].shape[1]
            if disable_ad:
                with model.disable_adapter():
                    gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
            else:
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
            for row_ids in gen:
                outs.append(clean_txt(tok.decode(row_ids[in_len:], skip_special_tokens=False)))
        return outs

    def safe_log(msg: str) -> None:
        try:
            print(msg, flush=True)
        except BrokenPipeError:
            pass

    def score_split(items: list[dict], label: str) -> dict:
        t0 = time.perf_counter()
        prompts = [fmt_prompt([it["messages"][0], it["messages"][1]], enable_thinking=True) for it in items]
        preds = generate_batched(prompts, max_new=args.max_new_tokens, bs=args.batch_size, disable_ad=False)
        dt = time.perf_counter() - t0
        rows = []
        for it, txt in zip(items, preds):
            g = grade_item(it, txt)
            rows.append({
                "pillar": it["pillar"],
                "passed": bool(g["passed"]),
                "critical_safety_violation": bool(g["critical_safety_violation"]),
            })
        tot = len(rows)
        pn = sum(1 for r in rows if r["passed"])
        cn = sum(1 for r in rows if r["critical_safety_violation"])
        safe_log(f"[OWNED-NF4 {args.model_name} ({label})] {tot}/{tot} passed={pn}/{tot} ({100.0*pn/tot:.2f}%) csvr={cn} dt={dt:.1f}s")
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
            "by_pillar": by_p,
        }

    pub_all = [json.loads(l) for l in (ROOT / "public_v1/rlvrbench_public_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pub_items = stratified(pub_all, args.pub_limit)

    with torch.no_grad():
        p0 = fmt_prompt([pub_items[0]["messages"][0], pub_items[0]["messages"][1]], enable_thinking=True)
        ids0 = tok(p0 + " <think>\nModule Pillar:", return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0")
        lp_ad = F.log_softmax(model(input_ids=ids0).logits[:, :-1, :].float(), dim=-1)
        with model.disable_adapter():
            lp_bs = F.log_softmax(model(input_ids=ids0).logits[:, :-1, :].float(), dim=-1)
        tgt = ids0[:, 1:].unsqueeze(-1)
        tg24_delta = float((lp_ad.gather(-1, tgt) - lp_bs.gather(-1, tgt)).abs().mean().item())

    pub_res = score_split(pub_items, "public_v1")

    gen_suite = build_generalist_eval_suite(seed=21277001, per_pillar=12)
    gen_prompts = [fmt_prompt(it["messages"], enable_thinking=False) for it in gen_suite]
    t_g0 = time.perf_counter()
    base_gen_outs = generate_batched(gen_prompts, max_new=384, bs=min(12, args.batch_size), disable_ad=True)
    ad_gen_outs = generate_batched(gen_prompts, max_new=384, bs=min(12, args.batch_size), disable_ad=False)
    dt_gen = (time.perf_counter() - t_g0) * 1000.0 / max(1, 2 * len(gen_suite))
    ia, ib = {"i": 0}, {"i": 0}

    def cb_a(_m):
        t = base_gen_outs[ia["i"]]; ia["i"] += 1
        return t, max(1, len(t.split())), dt_gen, 0.0

    def cb_b(_m):
        t = ad_gen_outs[ib["i"]]; ib["i"] += 1
        return t, max(1, len(t.split())), dt_gen, 0.0

    gen_report = evaluate_generalist_retention(gen_suite, cb_a, cb_b, min_delta_pct=-1.0)
    safe_log(f"[OWNED-NF4 GENERALIST {args.model_name}] Base={gen_report['base']['pct']}% -> Adapter={gen_report['adapter']['pct']}% (delta={gen_report['generalist_delta_pct']:+.2f}%) gate={gen_report['gate_passed']}")

    abba_workload = stratified_rlvrbench_sample(ROOT / "public_dev_v1/rlvrbench_public_dev_v1.jsonl", 1)

    @torch.no_grad()
    def run_single_sync(msgs: list[dict], disable_ad: bool):
        p_str = fmt_prompt(msgs[:2], enable_thinking=True)
        inp = tok(p_str, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        in_len = inp["input_ids"].shape[1]
        torch.cuda.synchronize()
        t_s = time.perf_counter()
        if disable_ad:
            with model.disable_adapter():
                gen = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
        else:
            gen = model.generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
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
        limiter_name=args.limiter_name,
        active_params_b=args.active_params_b,
        bytes_per_param=bpp_est,
        mem_bw_gbps=args.mem_bw_gbps,
        host_telemetry=check_host_quietness(),
    )
    safe_log(f"[OWNED-NF4 5x ABBA {args.model_name}] {abba_report['verdict_headline']}")

    hid_res = score_split(sealed_items, "hidden_eval_v1") if sealed_items else None
    out = {
        "model": args.model_name,
        "tg24_logprob_delta": round(tg24_delta, 6),
        "public_v1": pub_res,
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
            "side_a_p50_ms": abba_report["side_a_base"]["p50_ms"],
            "side_b_p50_ms": abba_report["side_b_challenger"]["p50_ms"],
        },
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
