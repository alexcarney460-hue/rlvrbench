#!/usr/bin/env python3
"""Owned-LAN Apple Silicon MLX Evaluator (`public_v1` + `5x ABBA` + 3-Pillar Generalist + Sealed Lockbox `hidden_eval_v1`).

Runs natively on owned Apple Silicon (`mac-mini` 64GB MLX) at `$0.00` cloud cost.
Sealed lockbox items are passed over stdin into RAM only (never persisted to disk) and only aggregate metrics are emitted.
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
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--pub-limit", type=int, default=50)
    ap.add_argument("--mem-bw-gbps", type=float, default=273.0)
    ap.add_argument("--stdin-sealed-jsonl", action="store_true")
    ap.add_argument("--out-summary", required=True)
    args = ap.parse_args()

    sealed_items: list[dict] = []
    if args.stdin_sealed_jsonl:
        raw_stdin = sys.stdin.read()
        sealed_items = [json.loads(l) for l in raw_stdin.splitlines() if l.strip()]

    import mlx.core as mx
    from mlx_lm import generate, load

    ad_dir = Path(args.adapter_dir)
    assert ad_dir.exists(), f"Missing adapter_dir: {ad_dir}"

    print(f"[MLX-CERT] Loading base {args.model_id} and adapter {ad_dir}...", flush=True)
    base_model, tok = load(args.model_id)
    ad_model, _ = load(args.model_id, adapter_path=str(ad_dir))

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

    def gen_one(mdl, prompt_str: str, max_toks: int) -> tuple[str, int, float, float]:
        mx.eval(mdl.parameters())
        t0 = time.perf_counter()
        raw = generate(mdl, tok, prompt=prompt_str, max_tokens=max_toks, verbose=False)
        mx.eval()
        ms = (time.perf_counter() - t0) * 1000.0
        txt = clean_txt(raw)
        n_tok = max(1, len(tok.encode(raw)))
        peak_mb = getattr(mx, "get_peak_memory", lambda: 0)() / (1024.0 * 1024.0)
        return txt, n_tok, ms, peak_mb

    def score_split(items: list[dict], label: str) -> dict:
        t0 = time.perf_counter()
        rows = []
        for idx, it in enumerate(items, 1):
            p_str = fmt_prompt([it["messages"][0], it["messages"][1]], enable_thinking=True)
            txt, _, _, _ = gen_one(ad_model, p_str, args.max_new_tokens)
            g = grade_item(it, txt)
            rows.append({
                "pillar": it["pillar"],
                "passed": bool(g["passed"]),
                "critical_safety_violation": bool(g["critical_safety_violation"]),
            })
            if idx % 25 == 0 or idx == len(items):
                pn_i = sum(1 for r in rows if r["passed"])
                cn_i = sum(1 for r in rows if r["critical_safety_violation"])
                print(f"[MLX-CERT {args.model_name} ({label})] {idx}/{len(items)} passed={pn_i}/{idx} ({100.0*pn_i/idx:.2f}%) csvr={cn_i} dt={time.perf_counter()-t0:.1f}s", flush=True)
        dt = time.perf_counter() - t0
        tot = len(rows)
        pn = sum(1 for r in rows if r["passed"])
        cn = sum(1 for r in rows if r["critical_safety_violation"])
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

    # TG-24 logprob delta check
    p0 = fmt_prompt([pub_items[0]["messages"][0], pub_items[0]["messages"][1]], enable_thinking=True)
    ids_list = tok.encode(p0 + " <think>\nModule Pillar:")
    ids_mx = mx.array([ids_list])
    logits_ad = ad_model(ids_mx)[:, :-1, :].astype(mx.float32)
    logits_bs = base_model(ids_mx)[:, :-1, :].astype(mx.float32)
    lp_ad = logits_ad - mx.logsumexp(logits_ad, axis=-1, keepdims=True)
    lp_bs = logits_bs - mx.logsumexp(logits_bs, axis=-1, keepdims=True)
    tgt = mx.array(ids_list[1:])[None, :, None]
    tg24_delta = float(mx.abs(mx.take_along_axis(lp_ad, tgt, axis=-1) - mx.take_along_axis(lp_bs, tgt, axis=-1)).mean().item())

    pub_res = score_split(pub_items, "public_v1")

    gen_suite = build_generalist_eval_suite(seed=21277001, per_pillar=12)
    gen_report = evaluate_generalist_retention(
        gen_suite,
        lambda msgs: gen_one(base_model, fmt_prompt(msgs, enable_thinking=True), 512),
        lambda msgs: gen_one(ad_model, fmt_prompt(msgs, enable_thinking=True), 512),
        min_delta_pct=-1.0,
    )
    print(f"[MLX-CERT GENERALIST {args.model_name}] Base={gen_report['base']['pct']}% -> Adapter={gen_report['adapter']['pct']}% (delta={gen_report['generalist_delta_pct']:+.2f}%) gate={gen_report['gate_passed']}", flush=True)

    abba_workload = stratified_rlvrbench_sample(ROOT / "public_dev_v1/rlvrbench_public_dev_v1.jsonl", 1)
    abba_report = run_interleaved_abba(
        abba_workload,
        lambda msgs: gen_one(base_model, fmt_prompt(msgs[:2], enable_thinking=True), args.max_new_tokens),
        lambda msgs: gen_one(ad_model, fmt_prompt(msgs[:2], enable_thinking=True), args.max_new_tokens),
        abba_passes=5,
        is_rlvrbench_workload=True,
        tuning_matched=True,
        limiter_name="AppleSilicon-MLX-4bit-UnifiedMem-decode",
        active_params_b=args.active_params_b,
        bytes_per_param=0.55,
        mem_bw_gbps=args.mem_bw_gbps,
        host_telemetry=check_host_quietness(),
    )
    print(f"[MLX-CERT 5x ABBA {args.model_name}] {abba_report['verdict_headline']}", flush=True)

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
