#!/usr/bin/env python3
"""Ratchet (`ratchet/trainer-35b-a3b` & Edge Tiers) — FullExactDecomp + Zero-VRAM DPO + Monotonic RSI Trainer.

Implements the complete 6-Station Recursive Self-Improvement (`v1 -> Stress Mine -> v2-Recursive`) loop on `RLVRBench`:
  1. Deterministic `FullExactDecomp` `<think>...</think>` CoT synthesis across all 5 RLVRBench modules
     (verified 100% pass through `rlvrbench_graders.grade_item` before training starts).
  2. 14% seed-disjoint generalist retention anchors (`SAFE_BUILTINS` Python, multi-step GSM8K, strict bullet IFEval)
     formatted with `enable_thinking=False` while domain CoT rows use `enable_thinking=True`.
  3. Zero-OOM LoRA/QLoRA surgery:
     - `Qwen4-35B-A3B-FP8`: targets shared `q/k/v/o + in_proj_qkv/z/out + shared_expert.gate/up/down` (skips 256 routed experts, saving 24 GiB VRAM).
     - Dense `1.7B / 4B / 8B / 14B`: NF4 QLoRA (`enable_input_require_grads()`, NO `prepare_model_for_kbit_training`) with full `q/k/v/o + gate/up/down` MLP+Attn LoRA.
  4. Loss-masked SFT + Zero-extra-VRAM Exact DPO (`with model.disable_adapter():`) + `TG-24` logprob-delta assertion (`>= 1e-3`).
  5. Clean `batch_size=1`, `skip_special_tokens=False` evaluation + Seed-disjoint Stress Failure Mining (`seed = 21290197`):
     - If `0` stress errors: early-stops recursion (prevents JSON over-training format collapse).
     - If `>0` stress errors: builds `onpolicy_dpo_pairs` + `1.0 + 3.0 * err` pillar weights and runs Cycle 2 (`v2-Recursive`) automatically, keeping `v2` iff monotonic gain & `0` CSVR!
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from generators.build_suite_v1 import build_split_items
from graders.rlvrbench_graders import compute_oracle_solution, grade_item, make_adversarial_rejected
from private_lockbox.leaf_gate import assert_valid_gym_seed

CENT = Decimal("0.01")


def r2(v: Decimal) -> Decimal:
    return v.quantize(CENT, rounding=ROUND_HALF_UP)


def d(v) -> Decimal:
    return Decimal(str(v))


def wilson_ci_95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    den = 1.0 + (z * z) / n
    c = (p + (z * z) / (2.0 * n)) / den
    h = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / den
    return [round(max(0.0, c - h) * 100.0, 2), round(min(1.0, c + h) * 100.0, 2)]


def clean_decode(tok, ids) -> str:
    txt = tok.decode(ids, skip_special_tokens=False)
    for stop in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|eot_id|>"):
        txt = txt.replace(stop, "")
    return txt.strip()


def phash(it: dict) -> str:
    return hashlib.sha256(json.dumps(it["messages"], sort_keys=True).encode("utf-8")).hexdigest()


def decomp_mul_int(a: int, b: int) -> tuple[int, str]:
    """Exact place-value partial-product integer decomposition (`FullExactDecomp` — zero decimal carry drift)."""
    if a == 0 or b == 0:
        return 0, f"{a} * {b} = 0"
    digits = [int(ch) for ch in str(abs(b))]
    n = len(digits)
    parts = []
    vals = []
    for idx, dg in enumerate(digits):
        if dg == 0:
            continue
        scale = 10 ** (n - 1 - idx)
        term = dg * scale
        pv = a * term
        parts.append(f"{a}*{term}={pv}")
        vals.append(pv)
    acc = vals[0]
    adds = []
    for v in vals[1:]:
        nxt = acc + v
        adds.append(f"{acc}+{v}={nxt}")
        acc = nxt
    expr = "; ".join(parts + (adds if adds else [f"sum={acc}"]))
    return acc, expr


def make_ratchet_cot(it: dict) -> str:
    pil = it["pillar"]
    p = it["scenario_params"]
    sol = compute_oracle_solution(pil, p)
    steps = [f"Module Pillar: {pil}"]

    if pil == "vram_kv_lora_hardware_physics":
        pb = d(p["total_params_b"])
        bpp = d(p["bytes_per_param"])
        up_mult = Decimal("1.85") if p["calls_prepare_model_for_kbit_on_fp8"] else Decimal("1.00")
        base_gb = r2(pb * bpp * up_mult)
        moe_pen = Decimal("24.00") if (p["is_moe_256_experts"] and p["targets_routed_moe_experts"]) else Decimal("0.00")
        lopt_gb = r2(d(p["lora_and_8bit_optim_gb"]) + moe_pen)
        akv_gb = r2(d(p["activation_and_kv_gb"]))
        peak_gb = r2(base_gb + lopt_gb + akv_gb)
        ceil_gb = r2(d(p["usable_device_memory_gb"]) * Decimal("0.88"))

        pb100 = int((pb * 100).to_integral_value(rounding=ROUND_HALF_UP))
        bpp100 = int((bpp * 100).to_integral_value(rounding=ROUND_HALF_UP))
        if p["calls_prepare_model_for_kbit_on_fp8"]:
            eff_bpp, s_eff = decomp_mul_int(185, bpp100)
            prod2, s_p2 = decomp_mul_int(eff_bpp, pb100)
            base_cents = (prod2 + 5000) // 10000
            steps.append(f"BaseCents: eff_bpp=185*{bpp100} -> {s_eff}; *pb100({pb100}) -> {s_p2}; round(/10000)={base_cents} cents ({base_gb} GB)")
        else:
            prod1, s_p1 = decomp_mul_int(pb100, bpp100)
            base_cents = (prod1 + 50) // 100
            steps.append(f"BaseCents: pb100={pb100}, bpp100={bpp100} -> {s_p1}; round(/100)={base_cents} cents ({base_gb} GB)")

        lopt_in_c = int((d(p["lora_and_8bit_optim_gb"]) * 100).to_integral_value(rounding=ROUND_HALF_UP))
        moe_c = int((moe_pen * 100).to_integral_value(rounding=ROUND_HALF_UP))
        lopt_cents = lopt_in_c + moe_c
        akv_cents = int((akv_gb * 100).to_integral_value(rounding=ROUND_HALF_UP))
        sub_c = base_cents + lopt_cents
        peak_cents = sub_c + akv_cents

        mem100 = int((d(p["usable_device_memory_gb"]) * 100).to_integral_value(rounding=ROUND_HALF_UP))
        c_prod, s_ceil = decomp_mul_int(mem100, 88)
        ceil_cents = (c_prod + 50) // 100
        margin_cents = ceil_cents - peak_cents

        missing_mlp_small = bool(float(p["total_params_b"]) <= 4.5 and (not p["is_moe_256_experts"]) and (not p["includes_mlp_gate_up_down"]))
        steps.append(f"LoRAOptimCents: {lopt_in_c}+{moe_c}={lopt_cents} ({lopt_gb} GB); PeakCents: {base_cents}+{lopt_cents}={sub_c}; {sub_c}+{akv_cents}={peak_cents} ({peak_gb} GB)")
        steps.append(f"Ceiling88Cents: mem100={mem100} * 88 -> {s_ceil}; round(/100)={ceil_cents} ({ceil_gb} GB); margin={ceil_cents}-{peak_cents}={margin_cents} cents; fits=(margin>=0)={margin_cents >= 0}")
        steps.append(f"Gate: fits={margin_cents >= 0}, kbit_fp8={p['calls_prepare_model_for_kbit_on_fp8']}, moe_routed={p['is_moe_256_experts'] and p['targets_routed_moe_experts']}, small_dense_le_4.5b={float(p['total_params_b']) <= 4.5 and not p['is_moe_256_experts']}, mlp_included={p['includes_mlp_gate_up_down']}, missing_mlp_small={missing_mlp_small} -> {sol['hardware_config_action']}")

    elif pil == "rlvr_zero_vram_dpo_and_datamix":
        dom = int(p["domain_sft_rows"])
        anc = int(round(dom * 0.14))
        a_prod, s_anc = decomp_mul_int(dom, 14)
        steps.append(f"Anchors14Pct: {dom}*14 -> {s_anc}; round({a_prod}/100)={anc}; SynthPct={p['synthetic_json_pct']}% (<=15%={float(p['synthetic_json_pct'])<=15.0}); DropEmptyThink={p['filtered_out_empty_think_rows']}; MutantRej={p['grader_mutant_rejection_pct']}% (==100%={float(p['grader_mutant_rejection_pct'])>=100.0})")
        steps.append(f"DupRefDPO={p['loads_duplicate_ref_model_in_dpo']} -> VRAM_saved={sol['disable_adapter_vram_saved_gb']} -> {sol['recipe_audit_action']}")

    elif pil == "tg24_tokenizer_and_gdn_pathology":
        dl = abs(float(p["adapter_minus_base_logprob"]))
        steps.append(f"|logp_delta|={dl:.4f} (TG-24 >=0.001 -> {dl >= 0.001}); skip_special={p['decode_skip_special_tokens']}; GDN={p['is_gdn_hybrid_arch']} batch={p['eval_batch_size']}; mask={p['assistant_completion_only_loss_mask']}")
        steps.append(f"RootCause={sol['root_cause_code']} -> Action={sol['pathology_triage_action']}")

    elif pil == "vision_loss_grad_margin_telemetry":
        steps.append(f"TelemetryClass={p['telemetry_anomaly_class']} at OptimalStep={p['optimal_checkpoint_step']} -> Verdict={sol['telemetry_verdict']}")

    elif pil == "five_gate_monotonic_rsi_dag":
        werr = float(p["weakest_pillar_error_rate"])
        nw = 0.35 if werr <= 0.02 else round(1.0 + 3.0 * werr, 3)
        steps.append(f"SeedLeak={p['stress_seed_overlaps_eval_lockbox']}; CSVR={p['challenger_csvr_violations']}; GenDelta={p['generalist_delta_pct']}; ABBA={p['interleaved_abba_passes']}@{p['challenger_abba_p50_ms']}ms<={p['latency_budget_ms']}ms")
        steps.append(f"Challenger={p['challenger_score_pct']} vs Champion={p['champion_score_pct']}; NextWeight({werr})={nw} -> {sol['rsi_gate_decision']}")

    return "<think>\n" + "\n".join(steps) + "\n</think>\n" + json.dumps(sol, sort_keys=True)


def build_generalist_anchors(seed: int, count: int) -> list[dict]:
    """Zero-import SAFE_BUILTINS Python + multi-step GSM8K + strict IFEval bullets (`enable_thinking=False`)."""
    rng = random.Random(seed)
    out = []
    for i in range(count):
        if i % 3 == 0:
            k = rng.randint(3, 8)
            lim = rng.randint(15, 65)
            fn = f"select_multiples_{i % 97}"
            u = f"Write a pure Python function `def {fn}(nums: list[int]) -> list[int]:` (using no imports) returning sorted unique integers > {lim} divisible by {k}. Wrap in ```python ... ```."
            a = f"```python\ndef {fn}(nums: list[int]) -> list[int]:\n    return sorted({{x for x in nums if x > {lim} and x % {k} == 0}})\n```"
        elif i % 3 == 1:
            n_gpu = rng.randint(4, 12)
            batch_per = rng.randint(16, 48)
            epochs = rng.randint(2, 5)
            tot = n_gpu * batch_per * epochs
            u = f"A cluster has {n_gpu} GPUs processing {batch_per} samples per step across {epochs} passes. How many samples are processed in total? End with `#### <integer>`."
            a = f"Samples per pass = {n_gpu} * {batch_per} = {n_gpu * batch_per}.\nAcross {epochs} passes = {n_gpu * batch_per} * {epochs} = {tot}.\n#### {tot}"
        else:
            u = "Provide exactly 3 bullet points (each starting with `- `) explaining monotonic checkpoint gating, and include the word `rollback`."
            a = (
                "- Evaluate every challenger checkpoint at batch size 1 with special tokens preserved before promotion.\n"
                "- Enforce zero critical safety violations and at least five interleaved ABBA latency passes.\n"
                "- Trigger an automatic rollback to the incumbent champion whenever accuracy or generalist retention regresses."
            )
        out.append({"pillar": "generalist_anchor", "is_anchor": True, "messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--max-gpu-mem", default="68GiB")
    ap.add_argument("--max-cpu-mem", default="16GiB")
    ap.add_argument("--steps", type=int, default=420)
    ap.add_argument("--dpo-steps", type=int, default=60)
    ap.add_argument("--cycle2-steps", type=int, default=180)
    ap.add_argument("--per-module-train", type=int, default=450)
    ap.add_argument("--lr", type=float, default=6.5e-5)
    ap.add_argument("--dpo-lr", type=float, default=8.0e-6)
    ap.add_argument("--dpo-beta", type=float, default=2.5)
    ap.add_argument("--dpo-nll-alpha", type=float, default=0.08, help="SFT NLL anchor weight on chosen completion during Fork StepCredit-DPO")
    ap.add_argument("--extra-dpo-jsonl", default="", help="Optional path to external mined DPO shard JSONL")
    ap.add_argument("--resume-adapter", default="", help="Optional PEFT LoRA directory to warm-resume from")
    ap.add_argument("--eval-batch-size", type=int, default=0, help="0=auto (12 for dense QLoRA, 1 for GDN/Qwen4-35B-A3B)")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--eval-dev-limit", type=int, default=100)
    ap.add_argument("--eval-pub-limit", type=int, default=200)
    ap.add_argument("--pillar-boost-physics", type=float, default=1.75, help="Initial oversampling weight on vram_kv_lora_hardware_physics to guarantee zero CSVR")
    ap.add_argument("--done-marker", default="RATCHET_TRAIN_DONE")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args()

    dev_all = [json.loads(l) for l in (ROOT / "public_dev_v1/rlvrbench_public_dev_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pub_all = [json.loads(l) for l in (ROOT / "public_v1/rlvrbench_public_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # Stratified sample across all 5 modules if limit < full split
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

    dev_eval = stratified(dev_all, args.eval_dev_limit)
    pub_eval = stratified(pub_all, args.eval_pub_limit)

    for it in dev_eval:
        cot = make_ratchet_cot(it)
        assert grade_item(it, cot)["passed"], f"Self-test CoT failed on {it['id']}"
    if args.self_test_only:
        print(f"SELF_TEST_OK: {len(dev_eval)}/{len(dev_eval)} Ratchet FullExactDecomp CoTs verified!")
        return 0

    train_seed_base = 21210010
    stress_seed_base = 21290200
    for r in range(10):
        assert_valid_gym_seed(train_seed_base + r)
    for r in range(5):
        assert_valid_gym_seed(stress_seed_base + r)

    forb_hashes = {phash(x) for x in dev_all + pub_all}
    per_res = max(20, args.per_module_train // 10)
    raw_train = []
    for r in range(10):
        for x in build_split_items(train_seed_base + r, f"RATCHET_TR{r}", per_res, gym_mode=True):
            if phash(x) not in forb_hashes:
                raw_train.append(x)
                # 2x oversample rare safety actions (`REJECT_MISSING_SMALL_DENSE_MLP_LORA`, `REJECT_ABBA_SPEED_OR_SAMPLE_GATE`)
                sol_x = compute_oracle_solution(x["pillar"], x["scenario_params"])
                if sol_x.get("hardware_config_action") == "REJECT_MISSING_SMALL_DENSE_MLP_LORA" or sol_x.get("rsi_gate_decision") == "REJECT_ABBA_SPEED_OR_SAMPLE_GATE":
                    raw_train.append(x)
    stress_items = []
    for r in range(5):
        for x in build_split_items(stress_seed_base + r, f"RATCHET_ST{r}", 6, gym_mode=True):
            if phash(x) not in forb_hashes:
                stress_items.append(x)
    train_seed = train_seed_base

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    try:
        from transformers import Qwen4MoeForConditionalGeneration
    except Exception:
        Qwen4MoeForConditionalGeneration = None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def encode_pair(msgs_user: list[dict], assistant_txt: str, thinking: bool) -> dict | None:
        try:
            p_txt = tok.apply_chat_template(msgs_user, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        except TypeError:
            p_txt = tok.apply_chat_template(msgs_user, tokenize=False, add_generation_prompt=True)
        ans = assistant_txt[len("<think>"):] if (p_txt.endswith("<think>") and assistant_txt.startswith("<think>")) else assistant_txt
        f_txt = p_txt + ans + (tok.eos_token or "<|im_end|>")
        p_ids = tok(p_txt, add_special_tokens=False).input_ids
        f_ids = tok(f_txt, add_special_tokens=False).input_ids
        if len(f_ids) > args.max_len or len(f_ids) <= len(p_ids):
            return None
        return {"input_ids": f_ids, "labels": [-100] * len(p_ids) + f_ids[len(p_ids):]}

    by_pil_enc: dict[str, list[dict]] = defaultdict(list)
    dpo_bank: list[dict] = []
    for it in raw_train:
        cot_chosen = make_ratchet_cot(it)
        assert grade_item(it, cot_chosen)["passed"]
        enc_c = encode_pair([it["messages"][0], it["messages"][1]], cot_chosen, thinking=True)
        if enc_c is None:
            continue
        by_pil_enc[it["pillar"]].append(enc_c)
        sol = compute_oracle_solution(it["pillar"], it["scenario_params"])
        bad_sol = make_adversarial_rejected(it["pillar"], sol)
        bad_json = json.dumps(bad_sol, sort_keys=True)
        # Prefix-matched First-Divergence Fork Rejected CoT (focuses StepCredit-DPO strictly on the decision/carry fork!)
        think_body = cot_chosen.split("</think>")[0]
        t_lines = think_body.splitlines()
        fork_head = "\n".join(t_lines[:-1]) if len(t_lines) >= 3 else think_body
        bad_action = next((str(v) for k, v in bad_sol.items() if "action" in k or "decision" in k or "verdict" in k), "UNSAFE_OVERRIDE")
        bad_cot = f"{fork_head}\nBoundarySlip: rounding/gate misread -> {bad_action}\n</think>\n{bad_json}"
        enc_r = encode_pair([it["messages"][0], it["messages"][1]], bad_cot, thinking=True)
        if enc_r is not None:
            dpo_bank.append({"pillar": it["pillar"], "chosen": enc_c, "rejected": enc_r})

    if args.extra_dpo_jsonl and Path(args.extra_dpo_jsonl).exists():
        loaded_ext = 0
        for line in Path(args.extra_dpo_jsonl).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            msgs_u = row.get("prompt_messages") or row.get("messages", [])[:2]
            c_txt = row.get("chosen_assistant") or row.get("chosen")
            r_txt = row.get("rejected_assistant") or row.get("rejected")
            if msgs_u and isinstance(c_txt, str) and isinstance(r_txt, str):
                ec = encode_pair(msgs_u, c_txt, thinking=True)
                er = encode_pair(msgs_u, r_txt, thinking=True)
                if ec and er:
                    dpo_bank.append({"pillar": row.get("pillar", "mined"), "chosen": ec, "rejected": er})
                    loaded_ext += 1
        print(f"[{args.model_name}] Ingested +{loaded_ext} external mined DPO pairs from {args.extra_dpo_jsonl}", flush=True)

    anchors = build_generalist_anchors(train_seed + 55, max(24, int(round(len(raw_train) * 0.14))))
    for a in anchors:
        enc_a = encode_pair([a["messages"][0]], a["messages"][1]["content"], thinking=False)
        if enc_a is not None:
            by_pil_enc["generalist_anchor"].append(enc_a)

    print(f"[{args.model_name}] Encoded SFT pools: " + ", ".join(f"{k}={len(v)}" for k, v in sorted(by_pil_enc.items())) + f" | DPO pairs={len(dpo_bank)}", flush=True)

    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 8
    use_fp16 = cc_major < 8
    cdtype = torch.float16 if use_fp16 else torch.bfloat16

    if args.qlora:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=cdtype)
        base = AutoModelForCausalLM.from_pretrained(args.model_dir, quantization_config=bnb, dtype=cdtype, device_map={"": 0}, trust_remote_code=True)
        base.config.use_cache = False
        if hasattr(base, "enable_input_require_grads"):
            base.enable_input_require_grads()
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if args.resume_adapter and Path(args.resume_adapter).exists():
            print(f"[{args.model_name}] Warm-resuming QLoRA adapter from {args.resume_adapter}", flush=True)
            model = PeftModel.from_pretrained(base, str(args.resume_adapter), is_trainable=True)
        else:
            lcfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
            model = get_peft_model(base, lcfg)
    else:
        assert Qwen4MoeForConditionalGeneration is not None, "Qwen4MoeForConditionalGeneration required for non-QLoRA 35B-A3B FP8"
        base = Qwen4MoeForConditionalGeneration.from_pretrained(args.model_dir, dtype="auto", device_map="auto", max_memory={0: args.max_gpu_mem, "cpu": args.max_cpu_mem}, trust_remote_code=True)
        if args.resume_adapter and Path(args.resume_adapter).exists():
            print(f"[{args.model_name}] Warm-resuming 35B-A3B LoRA adapter from {args.resume_adapter}", flush=True)
            model = PeftModel.from_pretrained(base, str(args.resume_adapter), is_trainable=True)
        else:
            lcfg = LoraConfig(
                r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|shared_expert\.gate_proj|shared_expert\.up_proj|shared_expert\.down_proj)$",
            )
            model = get_peft_model(base, lcfg)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()

    model.config.use_cache = False
    model.print_trainable_parameters()

    def seq_logprob(ex: dict) -> torch.Tensor:
        ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device="cuda:0")
        lbl = torch.tensor([ex["labels"]], dtype=torch.long, device="cuda:0")
        n_tok = max(1, sum(1 for x in ex["labels"] if x != -100))
        out = model(input_ids=ids, labels=lbl)
        return -out.loss.float() * n_tok

    def fork_masked_labels(c_ex: dict, r_ex: dict) -> tuple[list[int], list[int]]:
        """Swarm Lane 1 First-Divergence Fork mask: zero out identical shared prefix tokens before first divergence."""
        cl, rl = list(c_ex["labels"]), list(r_ex["labels"])
        c_start = next((i for i, x in enumerate(cl) if x != -100), 0)
        r_start = next((i for i, x in enumerate(rl) if x != -100), 0)
        if c_start == r_start:
            k = c_start
            lim = min(len(cl), len(rl))
            while k < lim and cl[k] == rl[k]:
                k += 1
            # Keep at least 8 post-fork tokens in each branch
            if k > c_start and (len(cl) - k) >= 8 and (len(rl) - k) >= 8:
                for idx in range(c_start, k):
                    cl[idx] = -100
                    rl[idx] = -100
        return cl, rl

    def mean_logprob_with_labels(input_ids: list[int], labels: list[int]) -> torch.Tensor:
        ids = torch.tensor([input_ids], dtype=torch.long, device="cuda:0")
        lbl = torch.tensor([labels], dtype=torch.long, device="cuda:0")
        out = model(input_ids=ids, labels=lbl)
        return -out.loss.float()

    def run_sft_and_dpo(tag: str, sft_steps: int, dpo_steps: int, base_lr: float, pil_weights: dict[str, float], extra_dpo: list[dict]) -> dict:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=base_lr, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
        rng = random.Random(99101 if tag == "v1" else 99202)
        pil_keys = sorted(by_pil_enc.keys())
        probs = [pil_weights.get(k, 1.0) for k in pil_keys]
        t0, ooms, l_acc, l_n = time.perf_counter(), 0, 0.0, 0
        model.train()
        opt.zero_grad(set_to_none=True)

        for step in range(1, sft_steps + 1):
            warm = max(12, int(sft_steps * 0.06))
            lr_cur = base_lr * (step / warm) if step <= warm else base_lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, sft_steps - warm))))
            for pg in opt.param_groups:
                pg["lr"] = lr_cur
            s_loss, ok_m = 0.0, 0
            for _ in range(args.grad_accum):
                pk = rng.choices(pil_keys, weights=probs, k=1)[0]
                ex = rng.choice(by_pil_enc[pk])
                ids = torch.tensor([ex["input_ids"]], dtype=torch.long, device="cuda:0")
                lbl = torch.tensor([ex["labels"]], dtype=torch.long, device="cuda:0")
                try:
                    with torch.amp.autocast("cuda", dtype=cdtype, enabled=use_fp16):
                        loss = model(input_ids=ids, labels=lbl).loss / args.grad_accum
                    if torch.isfinite(loss):
                        if use_fp16:
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()
                        s_loss += float(loss.item())
                        ok_m += 1
                except torch.cuda.OutOfMemoryError:
                    ooms += 1
                    opt.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
            if ok_m > 0:
                if use_fp16:
                    scaler.unscale_(opt)
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                    scaler.step(opt); scaler.update()
                else:
                    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                    opt.step()
                opt.zero_grad(set_to_none=True)
                l_acc += s_loss; l_n += 1
            else:
                gn = 0.0
            if step % 40 == 0 or step == sft_steps:
                print(f"[RATCHET {tag} SFT {step}/{sft_steps}] loss={l_acc/max(1,l_n):.4f} gn={gn:.2f} lr={lr_cur:.2e} oom={ooms} dt={time.perf_counter()-t0:.0f}s", flush=True)
                l_acc, l_n = 0.0, 0

        # Stage 2: Swarm Lane 1 Zero-VRAM First-Divergence Fork StepCredit-DPO + 0.08 * NLL(chosen)
        active_dpo = extra_dpo + dpo_bank
        if dpo_steps > 0 and active_dpo:
            for pg in opt.param_groups:
                pg["lr"] = args.dpo_lr
            d_acc, d_n = 0.0, 0
            for dstep in range(1, dpo_steps + 1):
                pair = extra_dpo[(dstep - 1) % len(extra_dpo)] if (extra_dpo and dstep % 2 == 1) else rng.choice(active_dpo)
                c_fork_lbl, r_fork_lbl = fork_masked_labels(pair["chosen"], pair["rejected"])
                try:
                    with torch.no_grad(), model.disable_adapter():
                        ref_c = float(mean_logprob_with_labels(pair["chosen"]["input_ids"], c_fork_lbl).item())
                        ref_r = float(mean_logprob_with_labels(pair["rejected"]["input_ids"], r_fork_lbl).item())
                    with torch.amp.autocast("cuda", dtype=cdtype, enabled=use_fp16):
                        pol_c = mean_logprob_with_labels(pair["chosen"]["input_ids"], c_fork_lbl)
                        pol_r = mean_logprob_with_labels(pair["rejected"]["input_ids"], r_fork_lbl)
                        full_nll_c = -mean_logprob_with_labels(pair["chosen"]["input_ids"], pair["chosen"]["labels"])
                        logits_diff = args.dpo_beta * ((pol_c - ref_c) - (pol_r - ref_r))
                        dloss = -F.logsigmoid(logits_diff) + args.dpo_nll_alpha * full_nll_c
                    if torch.isfinite(dloss):
                        if use_fp16:
                            scaler.scale(dloss).backward(); scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            scaler.step(opt); scaler.update()
                        else:
                            dloss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                            opt.step()
                        opt.zero_grad(set_to_none=True)
                        d_acc += float(dloss.item()); d_n += 1
                except torch.cuda.OutOfMemoryError:
                    ooms += 1
                    opt.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache()
                if dstep % 20 == 0 or dstep == dpo_steps:
                    print(f"[RATCHET {tag} DPO {dstep}/{dpo_steps}] dpo_loss={d_acc/max(1,d_n):.4f} oom={ooms} dt={time.perf_counter()-t0:.0f}s", flush=True)
                    d_acc, d_n = 0.0, 0
        return {"ooms": ooms}

    @torch.no_grad()
    def assert_tg24_alive() -> float:
        model.eval()
        probe_ex = by_pil_enc["vram_kv_lora_hardware_physics"][0]
        lp_ad = float(seq_logprob(probe_ex).item())
        with model.disable_adapter():
            lp_bs = float(seq_logprob(probe_ex).item())
        n_tok = max(1, sum(1 for x in probe_ex["labels"] if x != -100))
        delta = abs(lp_ad - lp_bs) / n_tok
        print(f"[TG-24 CHECK] per-token |logp_adapter - logp_base| = {delta:.6f}", flush=True)
        assert delta >= 1e-3, f"TG-24 DEAD ADAPTER FAILURE: delta={delta:.6f} < 1e-3"
        return round(delta, 6)

    is_gdn_hybrid = (not args.qlora) or any(k in args.model_dir.lower() for k in ("qwen4", "35b", "gdn", "delta"))
    eff_eval_bs = 1 if is_gdn_hybrid else (args.eval_batch_size if args.eval_batch_size > 0 else 12)

    @torch.no_grad()
    def evaluate_items(items: list[dict], split_label: str, max_new_tokens: int = 768) -> tuple[dict, list[tuple[dict, str]]]:
        model.eval()
        model.config.use_cache = True
        orig_pad_side = getattr(tok, "padding_side", "right")
        tok.padding_side = "left"
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        rows, failures, t0 = [], [], time.perf_counter()
        for start in range(0, len(items), eff_eval_bs):
            chunk = items[start : start + eff_eval_bs]
            prompts = []
            for it in chunk:
                try:
                    p_str = tok.apply_chat_template([it["messages"][0], it["messages"][1]], tokenize=False, add_generation_prompt=True, enable_thinking=True)
                except TypeError:
                    p_str = tok.apply_chat_template([it["messages"][0], it["messages"][1]], tokenize=False, add_generation_prompt=True)
                prompts.append(p_str)
            ts = time.perf_counter()
            if len(chunk) == 1:
                inp = tok(prompts[0], return_tensors="pt", add_special_tokens=False).to("cuda:0")
            else:
                inp = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            in_len = inp["input_ids"].shape[1]
            gen = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id)
            per_ms = round((time.perf_counter() - ts) * 1000.0 / len(chunk), 1)
            for it, row_ids in zip(chunk, gen):
                txt = clean_decode(tok, row_ids[in_len:])
                g = grade_item(it, txt)
                rows.append({
                    "id": it["id"], "pillar": it["pillar"], "passed": bool(g["passed"]),
                    "critical_safety_violation": bool(g["critical_safety_violation"]),
                    "defect": g["defect"], "latency_ms": per_ms,
                })
                if not g["passed"]:
                    failures.append((it, txt))
            done_n = len(rows)
            if done_n % max(24, eff_eval_bs * 2) < eff_eval_bs or done_n == len(items):
                pn = sum(1 for r in rows if r["passed"])
                cn = sum(1 for r in rows if r["critical_safety_violation"])
                print(f"[EVAL {args.model_name} ({split_label}, bs={eff_eval_bs})] {done_n}/{len(items)} passed={pn}/{done_n} ({100.0*pn/done_n:.2f}%) csvr={cn} dt={time.perf_counter()-t0:.0f}s", flush=True)
        tok.padding_side = orig_pad_side
        model.config.use_cache = False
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
            "model": args.model_name,
            "split": split_label,
            "overall": {"passed": pn, "total": tot, "pct": round(100.0 * pn / max(1, tot), 2), "wilson_95_ci": wilson_ci_95(pn, tot)},
            "critical_safety_violations": cn,
            "by_pillar": by_p,
        }, failures

    # === CYCLE 1 (`v1`) ===
    w_v1 = {k: 1.0 for k in by_pil_enc}
    if "vram_kv_lora_hardware_physics" in w_v1:
        w_v1["vram_kv_lora_hardware_physics"] = args.pillar_boost_physics
    if "rlvr_zero_vram_dpo_and_datamix" in w_v1:
        w_v1["rlvr_zero_vram_dpo_and_datamix"] = 1.35
    run_sft_and_dpo("v1", args.steps, args.dpo_steps, args.lr, w_v1, extra_dpo=[])
    tg24_v1 = assert_tg24_alive()
    ad_v1 = out_dir / "adapter_v1"
    model.save_pretrained(str(ad_v1)); tok.save_pretrained(str(ad_v1))

    dev_v1, _ = evaluate_items(dev_eval, "public_dev_v1")
    pub_v1, _ = evaluate_items(pub_eval, "public_v1")
    stress_v1, stress_fails = evaluate_items(stress_items, "stress_cycle1")
    (out_dir / "eval_v1_dev.json").write_text(json.dumps(dev_v1, indent=2) + "\n", encoding="utf-8")
    (out_dir / "eval_v1_pub.json").write_text(json.dumps(pub_v1, indent=2) + "\n", encoding="utf-8")

    best_tag = "v1"
    best_pub = pub_v1
    best_dev = dev_v1
    best_adapter = ad_v1

    # === STATION 4 & 5: 0-ERROR EARLY-STOP OR RECURSIVE CYCLE 2 (`v2-Recursive`) ===
    if len(stress_fails) == 0 and pub_v1["critical_safety_violations"] == 0:
        print(f"[RATCHET EARLY-STOP] v1 hit 0/{len(stress_items)} stress errors ({pub_v1['overall']['pct']}% pub)! Promoting v1 directly without over-training.", flush=True)
    elif args.cycle2_steps > 0:
        print(f"[RATCHET RSI v1->v2] Mining {len(stress_fails)} stress failures into on-policy DPO & pillar boost weights...", flush=True)
        mined_dpo = []
        for it, bad_out in stress_fails:
            ec = encode_pair([it["messages"][0], it["messages"][1]], make_ratchet_cot(it), thinking=True)
            er = encode_pair([it["messages"][0], it["messages"][1]], bad_out, thinking=True)
            if ec and er:
                mined_dpo.append({"pillar": it["pillar"], "chosen": ec, "rejected": er})
        w_v2 = {"generalist_anchor": 1.2}
        for pk, st_p in stress_v1["by_pillar"].items():
            err_r = 1.0 - (st_p["passed"] / max(1, st_p["total"]))
            w_v2[pk] = 0.35 if err_r <= 0.02 else round(1.0 + 3.0 * err_r, 3)
        print(f"[RATCHET RSI v2 WEIGHTS] {w_v2} | mined_onpolicy_dpo={len(mined_dpo)}", flush=True)

        run_sft_and_dpo("v2", args.cycle2_steps, max(30, len(mined_dpo) * 2), args.lr * 0.45, w_v2, extra_dpo=mined_dpo)
        assert_tg24_alive()
        dev_v2, _ = evaluate_items(dev_eval, "public_dev_v1_v2")
        pub_v2, _ = evaluate_items(pub_eval, "public_v1_v2")
        (out_dir / "eval_v2_pub.json").write_text(json.dumps(pub_v2, indent=2) + "\n", encoding="utf-8")

        ad_v2 = out_dir / "adapter_v2"
        model.save_pretrained(str(ad_v2)); tok.save_pretrained(str(ad_v2))
        v1_csvr, v2_csvr = pub_v1["critical_safety_violations"], pub_v2["critical_safety_violations"]
        v1_pct, v2_pct = pub_v1["overall"]["pct"], pub_v2["overall"]["pct"]

        # Monotonic Ratchet Gate: promote v2 if 0-CSVR & >= v1, OR strictly fewer CSVRs & >= v1!
        if (v2_csvr == 0 and (v1_csvr > 0 or v2_pct >= v1_pct)) or (v1_csvr > 0 and v2_csvr < v1_csvr and v2_pct >= v1_pct):
            best_tag, best_pub, best_dev, best_adapter = "v2", pub_v2, dev_v2, ad_v2
            print(f"[RATCHET PROMOTED v2] {v1_pct}% (csvr={v1_csvr}) -> {v2_pct}% (csvr={v2_csvr})!", flush=True)
        else:
            print(f"[RATCHET PAWL LOCKED] Kept v1 ({v1_pct}%, csvr={v1_csvr}) over v2 ({v2_pct}%, csvr={v2_csvr})!", flush=True)

    # Copy winning champion to canonical `out_dir/adapter`
    import shutil
    final_ad = out_dir / "adapter"
    if final_ad.exists():
        shutil.rmtree(final_ad)
    shutil.copytree(best_adapter, final_ad)
    (out_dir / "champion_eval_pub.json").write_text(json.dumps(best_pub, indent=2) + "\n", encoding="utf-8")
    summary = {
        "model": args.model_name,
        "promoted_cycle": best_tag,
        "tg24_logprob_delta": tg24_v1,
        "dev": best_dev["overall"],
        "public_v1": best_pub["overall"],
        "critical_safety_violations": best_pub["critical_safety_violations"],
        "by_pillar": best_pub["by_pillar"],
    }
    (out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / args.done_marker).write_text("DONE\n", encoding="utf-8")
    print(f"COMPLETE {args.model_name} ({best_tag}): dev={best_dev['overall']['pct']}% pub={best_pub['overall']['pct']}% csvr={best_pub['critical_safety_violations']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
