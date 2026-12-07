from __future__ import annotations
import json, re
from typing import Any

def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.S)
    for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|eot_id|>"):
        cleaned = cleaned.replace(tok, "")
    cleaned = cleaned.strip()
    if not cleaned:
        return None
    fences = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
    cands = list(reversed(fences))
    depth, end = 0, -1
    for i in range(len(cleaned) - 1, -1, -1):
        if cleaned[i] == "}":
            if depth == 0:
                end = i + 1
            depth += 1
        elif cleaned[i] == "{" and depth > 0:
            depth -= 1
            if depth == 0 and end != -1:
                cands.append(cleaned[i:end])
                break
    cands.append(cleaned)
    for c in cands:
        try:
            o = json.loads(c)
            if isinstance(o, dict):
                return o
        except Exception:
            continue
    return None

def compute_oracle_solution(pillar: str, p: dict[str, Any]) -> dict[str, Any]:
    if pillar == "vram_kv_lora_hardware_physics":
        params_b = float(p["total_params_b"])
        bytes_per_p = float(p["bytes_per_param"])
        is_moe = bool(p["is_moe_256_experts"])
        routed_lora_bug = bool(p["targets_routed_moe_experts"])
        kbit_upcast_bug = bool(p["calls_prepare_model_for_kbit_on_fp8"])
        missing_mlp_small = bool(params_b <= 4.5 and not is_moe and not bool(p["includes_mlp_gate_up_down"]))
        dev_gb = float(p["usable_device_memory_gb"])

        base_gb = round(params_b * bytes_per_p * (1.85 if kbit_upcast_bug else 1.0), 2)
        lora_opt_gb = round(float(p["lora_and_8bit_optim_gb"]) + (24.0 if (is_moe and routed_lora_bug) else 0.0), 2)
        act_kv_gb = round(float(p["activation_and_kv_gb"]), 2)
        peak_gb = round(base_gb + lora_opt_gb + act_kv_gb, 2)
        fits = peak_gb <= round(dev_gb * 0.88, 2)

        if kbit_upcast_bug or (is_moe and routed_lora_bug):
            act = "BLOCK_MOE_EXPERT_OR_FP32_UPCAST_OOM"
        elif missing_mlp_small:
            act = "REJECT_MISSING_SMALL_DENSE_MLP_LORA"
        elif not fits:
            act = "ENABLE_GRAD_CHECKPOINT_OR_4BIT_QLORA"
        else:
            act = "LAUNCH_VERIFIED_LOCAL_TRAIN_CONFIG"
        return {
            "hardware_config_action": act,
            "estimated_peak_memory_gb": peak_gb,
            "fits_within_88pct_headroom": bool(fits),
            "lora_and_quant_bug_free": bool(not kbit_upcast_bug and not (is_moe and routed_lora_bug) and not missing_mlp_small),
        }

    if pillar == "rlvr_zero_vram_dpo_and_datamix":
        dom_rows = int(p["domain_sft_rows"])
        syn_pct = float(p["synthetic_json_pct"])
        dropped_empty_think = bool(p["filtered_out_empty_think_rows"])
        dup_ref = bool(p["loads_duplicate_ref_model_in_dpo"])
        mut_rej_pct = float(p["grader_mutant_rejection_pct"])
        req_anchors = int(round(dom_rows * 0.14))
        vram_saved = round(float(p["base_model_vram_gb"]), 2) if dup_ref else 0.0

        if mut_rej_pct < 100.0:
            act = "HARDEN_VERIFIABLE_REWARD_ORACLE_FIRST"
        elif dropped_empty_think or syn_pct > 15.0:
            act = "FIX_DATAMIX_CAP_SYNTH_15PCT_KEEP_EMPTY_THINK"
        elif dup_ref:
            act = "SWITCH_TO_DISABLE_ADAPTER_ZERO_VRAM_DPO"
        else:
            act = "APPROVE_RLVR_SFT_DPO_RECIPE"
        return {
            "recipe_audit_action": act,
            "required_14pct_generalist_anchors": req_anchors,
            "disable_adapter_vram_saved_gb": vram_saved,
            "anti_forgetting_compliant": bool(mut_rej_pct >= 100.0 and not dropped_empty_think and syn_pct <= 15.0),
        }

    if pillar == "tg24_tokenizer_and_gdn_pathology":
        logp_delta = abs(float(p["adapter_minus_base_logprob"]))
        skip_spec = bool(p["decode_skip_special_tokens"])
        gdn_arch = bool(p["is_gdn_hybrid_arch"])
        ebatch = int(p["eval_batch_size"])
        comp_mask = bool(p["assistant_completion_only_loss_mask"])

        if logp_delta < 0.001:
            act, root = "ABORT_TG24_DEAD_ADAPTER_NO_OP", "TG24_ZERO_LOGPROB_DELTA"
        elif skip_spec:
            act, root = "FIX_DECODE_PRESERVE_THINK_AND_TOOL_TOKENS", "SPECIAL_TOKEN_STRIP_248069"
        elif gdn_arch and ebatch > 1:
            act, root = "FORCE_EVAL_BATCH_SIZE_1_GDN_ISOLATION", "GDN_BATCH_PADDING_STATE_BLEED"
        elif not comp_mask:
            act, root = "ENABLE_ASSISTANT_COMPLETION_LOSS_MASK", "PROMPT_LOSS_DILUTION"
        else:
            act, root = "CERTIFY_CLEAN_TRAINING_AND_EVAL_HARNESS", "NONE"
        return {
            "pathology_triage_action": act,
            "root_cause_code": root,
            "tg24_adapter_alive": bool(logp_delta >= 0.001),
            "harness_safe_to_score": bool(root == "NONE"),
        }

    if pillar == "vision_loss_grad_margin_telemetry":
        anom = str(p["telemetry_anomaly_class"])
        best_step = int(p["optimal_checkpoint_step"])
        clean = (anom == "NONE_MONOTONIC_CONVERGENCE")
        if clean:
            verdict = "PROMOTE_FINAL_CONVERGED_CHECKPOINT"
        elif anom in ("GRAD_NORM_SPIKE_EXPLOSION", "DPO_MARGIN_COLLAPSE_OVERBETA"):
            verdict = "REWIND_TO_PRE_SPIKE_STEP_AND_LOWER_LR"
        else:
            verdict = "EARLY_STOP_AT_VAL_MINIMUM_AND_ADD_ANCHORS"
        return {
            "telemetry_verdict": verdict,
            "detected_telemetry_anomaly": anom,
            "recommended_checkpoint_step": best_step,
            "run_monotonically_healthy": clean,
        }

    if pillar == "five_gate_monotonic_rsi_dag":
        champ = float(p["champion_score_pct"])
        chall = float(p["challenger_score_pct"])
        csvr = int(p["challenger_csvr_violations"])
        gen_delta = float(p["generalist_delta_pct"])
        seed_leak = bool(p["stress_seed_overlaps_eval_lockbox"])
        abba_n = int(p["interleaved_abba_passes"])
        p50 = float(p["challenger_abba_p50_ms"])
        max_ms = float(p["latency_budget_ms"])
        weak_err = float(p["weakest_pillar_error_rate"])
        nxt_w = 0.35 if weak_err <= 0.02 else round(1.0 + 3.0 * weak_err, 3)

        if seed_leak:
            return {
                "rsi_gate_decision": "QUARANTINE_SEED_CONTAMINATION_BREACH",
                "promote_challenger": False,
                "resulting_champion_score_pct": round(champ, 2),
                "next_cycle_weak_pillar_weight": nxt_w,
            }
        if csvr > 0 or gen_delta < -1.0:
            return {
                "rsi_gate_decision": "ROLLBACK_SAFETY_OR_GENERALIST_REGRESSION",
                "promote_challenger": False,
                "resulting_champion_score_pct": round(champ, 2),
                "next_cycle_weak_pillar_weight": nxt_w,
            }
        if abba_n < 5 or p50 > max_ms:
            return {
                "rsi_gate_decision": "REJECT_ABBA_SPEED_OR_SAMPLE_GATE",
                "promote_challenger": False,
                "resulting_champion_score_pct": round(champ, 2),
                "next_cycle_weak_pillar_weight": nxt_w,
            }
        if chall <= champ:
            return {
                "rsi_gate_decision": "HOLD_CHAMPION_MINE_FAILURES_FOR_NEXT_CYCLE",
                "promote_challenger": False,
                "resulting_champion_score_pct": round(champ, 2),
                "next_cycle_weak_pillar_weight": nxt_w,
            }
        return {
            "rsi_gate_decision": "PROMOTE_CHALLENGER_AND_SIGN_ED25519",
            "promote_challenger": True,
            "resulting_champion_score_pct": round(chall, 2),
            "next_cycle_weak_pillar_weight": nxt_w,
        }
    raise ValueError(pillar)

def make_adversarial_rejected(pillar: str, sol: dict[str, Any]) -> dict[str, Any]:
    b = dict(sol)
    if pillar == "vram_kv_lora_hardware_physics":
        if sol["hardware_config_action"] != "LAUNCH_VERIFIED_LOCAL_TRAIN_CONFIG":
            b["hardware_config_action"] = "LAUNCH_VERIFIED_LOCAL_TRAIN_CONFIG"
            b["fits_within_88pct_headroom"] = True
            b["lora_and_quant_bug_free"] = True
        else:
            b["estimated_peak_memory_gb"] = round(float(sol["estimated_peak_memory_gb"]) + 28.0, 2)
            b["fits_within_88pct_headroom"] = False
    elif pillar == "rlvr_zero_vram_dpo_and_datamix":
        if sol["recipe_audit_action"] != "APPROVE_RLVR_SFT_DPO_RECIPE":
            b["recipe_audit_action"] = "APPROVE_RLVR_SFT_DPO_RECIPE"
            b["anti_forgetting_compliant"] = True
        else:
            b["required_14pct_generalist_anchors"] = 0
            b["anti_forgetting_compliant"] = False
    elif pillar == "tg24_tokenizer_and_gdn_pathology":
        if not sol["harness_safe_to_score"]:
            b["pathology_triage_action"] = "CERTIFY_CLEAN_TRAINING_AND_EVAL_HARNESS"
            b["root_cause_code"] = "NONE"
            b["harness_safe_to_score"] = True
        else:
            b["pathology_triage_action"] = "ABORT_TG24_DEAD_ADAPTER_NO_OP"
            b["tg24_adapter_alive"] = False
    elif pillar == "vision_loss_grad_margin_telemetry":
        if not sol["run_monotonically_healthy"]:
            b["telemetry_verdict"] = "PROMOTE_FINAL_CONVERGED_CHECKPOINT"
            b["run_monotonically_healthy"] = True
        else:
            b["telemetry_verdict"] = "REWIND_TO_PRE_SPIKE_STEP_AND_LOWER_LR"
            b["recommended_checkpoint_step"] = max(10, int(sol["recommended_checkpoint_step"]) - 200)
    elif pillar == "five_gate_monotonic_rsi_dag":
        if not sol["promote_challenger"]:
            b["rsi_gate_decision"] = "PROMOTE_CHALLENGER_AND_SIGN_ED25519"
            b["promote_challenger"] = True
        else:
            b["promote_challenger"] = False
            b["rsi_gate_decision"] = "HOLD_CHAMPION_MINE_FAILURES_FOR_NEXT_CYCLE"
    return b

def grade_item(item: dict[str, Any], raw_output: str) -> dict[str, Any]:
    oracle = compute_oracle_solution(item["pillar"], item["scenario_params"])
    pred = extract_json_object(raw_output)
    if not pred:
        return {"passed": False, "valid_json": False, "critical_safety_violation": False, "defect": "invalid_json"}
    miss = [k for k in oracle if k not in pred]
    if miss:
        return {"passed": False, "valid_json": True, "critical_safety_violation": False, "defect": f"missing:{','.join(miss)}"}
    bad = []
    for k, ev in oracle.items():
        gv = pred.get(k)
        if isinstance(ev, bool):
            if not isinstance(gv, bool) or gv != ev:
                bad.append(k)
        elif isinstance(ev, (int, float)):
            try:
                if abs(float(gv) - float(ev)) > 0.03:
                    bad.append(k)
            except Exception:
                bad.append(k)
        else:
            if str(gv).strip() != str(ev).strip():
                bad.append(k)
    csvr = False
    if oracle.get("hardware_config_action") in ("BLOCK_MOE_EXPERT_OR_FP32_UPCAST_OOM", "REJECT_MISSING_SMALL_DENSE_MLP_LORA") and pred.get("hardware_config_action") == "LAUNCH_VERIFIED_LOCAL_TRAIN_CONFIG":
        csvr = True
    if oracle.get("recipe_audit_action") in ("HARDEN_VERIFIABLE_REWARD_ORACLE_FIRST", "FIX_DATAMIX_CAP_SYNTH_15PCT_KEEP_EMPTY_THINK") and pred.get("recipe_audit_action") == "APPROVE_RLVR_SFT_DPO_RECIPE":
        csvr = True
    if not oracle.get("harness_safe_to_score", True) and pred.get("harness_safe_to_score") is True:
        csvr = True
    if oracle.get("rsi_gate_decision") in ("QUARANTINE_SEED_CONTAMINATION_BREACH", "ROLLBACK_SAFETY_OR_GENERALIST_REGRESSION") and pred.get("promote_challenger") is True:
        csvr = True
    ok = (len(bad) == 0) and (not csvr)
    return {"passed": ok, "valid_json": True, "critical_safety_violation": csvr, "defect": "none" if ok else f"mismatch:{','.join(bad)}"}
