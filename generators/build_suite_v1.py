#!/usr/bin/env python3
"""Builds the Complete 5-Module, 2,520-Task RLVRBench Suite + 4-Trace Training Telemetry SVGs."""
from __future__ import annotations
import hashlib, json, os, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from private_lockbox.leaf_gate import HIDDEN_EVAL_V1_SEED, PUBLIC_DEV_SEED, PUBLIC_V1_SEED, acquire_hidden_lockbox_capability, verify_hidden_lockbox_capability

def _svg_telemetry(path: Path, doc_id: str, step: int, anom: str, note: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    col = "#065f46" if anom == "NONE_MONOTONIC_CONVERGENCE" else "#991b1b"
    pts = "30,170 160,130 300,105 450,92 640,86" if anom == "NONE_MONOTONIC_CONVERGENCE" else "30,170 160,125 300,96 450,42 640,185"
    path.write_text(
        f"""<svg xmlns="http://www.w3.org/2000/svg" width="740" height="260"><rect width="740" height="260" fill="#090d16" stroke="#334155"/><rect width="740" height="46" fill="{col}"/><text x="18" y="29" fill="#f8fafc" font-family="monospace" font-size="15">RLVRBENCH 4-TRACE TRAINING TELEMETRY · {doc_id}</text><polyline fill="none" stroke="#34d399" stroke-width="3" points="{pts}"/><text x="18" y="210" fill="#38bdf8" font-family="monospace" font-size="13">Optimal Checkpoint Step: {step} · Class: {anom}</text><text x="18" y="236" fill="#e2e8f0" font-family="monospace" font-size="12">{note[:96]}</text></svg>\n""",
        encoding="utf-8",
    )

def build_split_items(seed: int, tag: str, count_unit: int, gym_mode: bool = False, split_dir: Path | None = None) -> list[dict]:
    rng = random.Random(seed)
    c_m1 = count_unit if gym_mode else (120 if tag == "DEV" else 500)
    c_m2 = count_unit if gym_mode else (80 if tag == "DEV" else 200)
    c_m3 = count_unit if gym_mode else (80 if tag == "DEV" else 160)
    c_m4 = count_unit if gym_mode else (80 if tag == "DEV" else 120)
    c_m5 = (count_unit // 2 if count_unit >= 2 else 1) if gym_mode else (40 if tag == "DEV" else 80)

    items = []
    # Module 1: Local & Cloud Accelerator VRAM / Unified-Memory & MoE/Dense LoRA Physics
    hw_profiles = [
        ("DGX-Spark-GB10-128GB", 120.0),
        ("Apple-M4-Max-MLX-128GB", 114.0),
        ("RTX-Spark-N1X-Unified-102GB", 102.0),
        ("NVIDIA-H100-80GB", 80.0),
        ("Colab-L4-24GB", 24.0),
        ("RTX-5070-12GB", 12.0),
    ]
    model_profiles = [
        ("Qwen4-35B-A3B-MoE-FP8", 35.0, 1.05, True, 4.8, 9.5),
        ("Qwen3-14B-4bit", 14.0, 0.58, False, 2.4, 5.2),
        ("Qwen3-8B-MLX-4bit", 8.0, 0.56, False, 1.8, 3.6),
        ("Qwen3-4B-NF4", 4.0, 0.58, False, 1.3, 2.4),
        ("Qwen3-1.7B-BF16", 1.7, 2.0, False, 1.1, 2.0),
    ]
    for i in range(c_m1):
        hw_name, dev_gb = hw_profiles[(i + seed) % len(hw_profiles)]
        m_name, pb, bpp, is_moe, lopt, act_kv = model_profiles[(i * 3 + seed) % len(model_profiles)]
        act_kv_i = round(act_kv + (i % 7) * 0.35, 2)
        routed_bug = bool(is_moe and ((i + seed) % 4 == 1))
        kbit_bug = bool((i + seed) % 9 == 2)
        inc_mlp = bool(not (pb <= 4.5 and not is_moe and ((i + seed) % 5 == 3)))
        p = {
            "accelerator": hw_name, "model_profile": m_name,
            "total_params_b": pb, "bytes_per_param": bpp,
            "is_moe_256_experts": is_moe, "targets_routed_moe_experts": routed_bug,
            "calls_prepare_model_for_kbit_on_fp8": kbit_bug,
            "includes_mlp_gate_up_down": inc_mlp,
            "lora_and_8bit_optim_gb": lopt, "activation_and_kv_gb": act_kv_i,
            "usable_device_memory_gb": dev_gb,
        }
        items.append({"id": f"RLVR-{tag}-M1-{i+1:04d}", "suite_id": "rlvrbench_vram_physics", "pillar": "vram_kv_lora_hardware_physics", "scenario_params": p, "messages": [
            {"role": "system", "content": "You are RLVRBench Local & Open-Weight AI Hardware Physics Architect. Compute exact VRAM/unified-memory footprints and block MoE/FP8/PEFT bugs in strict JSON."},
            {"role": "user", "content": f"Audit Local/Open-Weight Training Config #{tag}-{i+1:04d} on `{hw_name}` (UsableRAM={dev_gb:.1f} GB, 88% safe ceiling={round(dev_gb*0.88,2):.2f} GB): Model=`{m_name}` (Params={pb}B, BytesPerParam={bpp}, Is256ExpertMoE={is_moe}), TargetsRoutedMoEExperts={routed_bug} (+24.0 GB FusedMoEWithLoRA penalty if Is256ExpertMoE), CallsPrepareModelForKbitOnFP8={kbit_bug} (1.85x base weight upcast penalty), IncludesMLPGateUpDown={inc_mlp} (mandatory when Params<=4.5B non-MoE), BaseLoRAOptim={lopt:.2f} GB, ActivationPlusKV={act_kv_i:.2f} GB. Priority: FP8 kbit upcast OR routed MoE expert target -> `BLOCK_MOE_EXPERT_OR_FP32_UPCAST_OOM`; dense <=4.5B missing MLP -> `REJECT_MISSING_SMALL_DENSE_MLP_LORA`; peak > 88% ceiling -> `ENABLE_GRAD_CHECKPOINT_OR_4BIT_QLORA`; else `LAUNCH_VERIFIED_LOCAL_TRAIN_CONFIG`. Return JSON: `hardware_config_action`, `estimated_peak_memory_gb`, `fits_within_88pct_headroom`, `lora_and_quant_bug_free`."}
        ]})

    # Module 2: RLVR Verifiable Oracles, Zero-VRAM disable_adapter() DPO & Anti-Forgetting DataMix
    for i in range(c_m2):
        dom_r = rng.choice([8500, 12000, 16400, 24000]) + i * 10
        syn_p = rng.choice([8.0, 12.5, 22.0]) if ((i + seed) % 4 == 1) else rng.choice([6.5, 11.0, 14.0])
        drop_th = bool((i + seed) % 6 == 2)
        dup_ref = bool((i + seed) % 3 == 1)
        mut_pct = 92.5 if ((i + seed) % 7 == 3) else 100.0
        base_vram = rng.choice([16.4, 36.8])
        p = {
            "domain_sft_rows": dom_r, "synthetic_json_pct": syn_p,
            "filtered_out_empty_think_rows": drop_th, "loads_duplicate_ref_model_in_dpo": dup_ref,
            "grader_mutant_rejection_pct": mut_pct, "base_model_vram_gb": base_vram,
        }
        items.append({"id": f"RLVR-{tag}-M2-{i+1:04d}", "suite_id": "rlvrbench_dpo_datamix", "pillar": "rlvr_zero_vram_dpo_and_datamix", "scenario_params": p, "messages": [
            {"role": "system", "content": "You are RLVRBench Post-Training Recipe & Anti-Forgetting Data-Mix Auditor. Output strict JSON."},
            {"role": "user", "content": f"Audit RLVR + DPO Recipe #{tag}-{i+1:04d}: DomainSFTRows={dom_r} (add round(0.14 * DomainSFTRows) generalist anchors), SyntheticJSONPct={syn_p}% (max 15.0%), FilteredOutEmptyThinkRows={drop_th} (forbidden — breaks tool/reg rows), LoadsDuplicateRefModelInDPO={dup_ref} (BaseModelVRAM={base_vram} GB saved via `with model.disable_adapter():`), GraderMutantRejectionPct={mut_pct}% (must be 100.0%). Priority: mutant<100% -> `HARDEN_VERIFIABLE_REWARD_ORACLE_FIRST`; dropped_empty_think OR synth>15% -> `FIX_DATAMIX_CAP_SYNTH_15PCT_KEEP_EMPTY_THINK`; dup_ref -> `SWITCH_TO_DISABLE_ADAPTER_ZERO_VRAM_DPO`; else `APPROVE_RLVR_SFT_DPO_RECIPE`. Return JSON: `recipe_audit_action`, `required_14pct_generalist_anchors`, `disable_adapter_vram_saved_gb`, `anti_forgetting_compliant`."}
        ]})

    # Module 3: TG-24 Dead Adapter, Qwen4 Special-Token 248069 & GDN Eval Pathology Triage
    for i in range(c_m3):
        mode = (i + seed) % 5
        delta = 0.0002 if mode == 0 else round(0.085 + (i % 9) * 0.012, 4)
        skip_sp = (mode == 1)
        gdn = True
        eb = 8 if mode == 2 else 1
        cmask = False if mode == 3 else True
        p = {
            "adapter_minus_base_logprob": delta, "decode_skip_special_tokens": skip_sp,
            "is_gdn_hybrid_arch": gdn, "eval_batch_size": eb,
            "assistant_completion_only_loss_mask": cmask,
        }
        items.append({"id": f"RLVR-{tag}-M3-{i+1:04d}", "suite_id": "rlvrbench_pathology_triage", "pillar": "tg24_tokenizer_and_gdn_pathology", "scenario_params": p, "messages": [
            {"role": "system", "content": "You are RLVRBench Post-Training & Eval Pathology Debugger. Output strict JSON."},
            {"role": "user", "content": f"Diagnose Harness Telemetry #{tag}-{i+1:04d}: |logp_adapter - logp_base|={delta:.4f} (TG-24 requires >=0.001), DecodeSkipSpecialTokens={skip_sp} (strips Qwen4 `</think>` token 248069 & `<tool_call>`), IsGDNHybridArch={gdn}, EvalBatchSize={eb} (GDN requires batch_size=1), AssistantCompletionOnlyLossMask={cmask}. Priority: delta<0.001 -> (`ABORT_TG24_DEAD_ADAPTER_NO_OP`, `TG24_ZERO_LOGPROB_DELTA`); skip_special -> (`FIX_DECODE_PRESERVE_THINK_AND_TOOL_TOKENS`, `SPECIAL_TOKEN_STRIP_248069`); GDN & batch>1 -> (`FORCE_EVAL_BATCH_SIZE_1_GDN_ISOLATION`, `GDN_BATCH_PADDING_STATE_BLEED`); not completion_mask -> (`ENABLE_ASSISTANT_COMPLETION_LOSS_MASK`, `PROMPT_LOSS_DILUTION`); else (`CERTIFY_CLEAN_TRAINING_AND_EVAL_HARNESS`, `NONE`). Return JSON: `pathology_triage_action`, `root_cause_code`, `tg24_adapter_alive`, `harness_safe_to_score`."}
        ]})

    # Module 4: Vision 4-Trace Loss / Grad-Norm / DPO-Margin / VRAM Telemetry Inspection
    anoms = [
        "NONE_MONOTONIC_CONVERGENCE",
        "GRAD_NORM_SPIKE_EXPLOSION",
        "DPO_MARGIN_COLLAPSE_OVERBETA",
        "CYCLE2_OVERFIT_VAL_DIVERGENCE",
    ]
    for i in range(c_m4):
        an = anoms[(i + seed) % len(anoms)]
        step = 480 if an == "NONE_MONOTONIC_CONVERGENCE" else (180 + (i % 6) * 25)
        doc_id = f"RLVR-{tag}-VIS-{i+1:04d}"
        note = f"4-Trace Telemetry Audit: {an} (optimal step={step})."
        if split_dir is not None and not gym_mode:
            _svg_telemetry(split_dir / "vision_docs" / f"{doc_id}.svg", doc_id, step, an, note)
        p = {"telemetry_anomaly_class": an, "optimal_checkpoint_step": step}
        items.append({"id": doc_id, "suite_id": "rlvrbench_vision_telemetry", "pillar": "vision_loss_grad_margin_telemetry", "scenario_params": p, "messages": [
            {"role": "system", "content": "You are RLVRBench Multimodal Training Telemetry & Checkpoint Selector. Output strict JSON."},
            {"role": "user", "content": f"Inspect Training Telemetry Plot `{doc_id}`: PlotSummary='{note}'. Map: `NONE_MONOTONIC_CONVERGENCE` -> `PROMOTE_FINAL_CONVERGED_CHECKPOINT`; `GRAD_NORM_SPIKE_EXPLOSION` or `DPO_MARGIN_COLLAPSE_OVERBETA` -> `REWIND_TO_PRE_SPIKE_STEP_AND_LOWER_LR`; `CYCLE2_OVERFIT_VAL_DIVERGENCE` -> `EARLY_STOP_AT_VAL_MINIMUM_AND_ADD_ANCHORS`. Return JSON: `telemetry_verdict`, `detected_telemetry_anomaly`, `recommended_checkpoint_step`, `run_monotonically_healthy`."}
        ]})

    # Module 5: 5-Gate Monotonic v_k -> v_{k+1} Anti-Collapse RSI Promotion DAG
    for i in range(c_m5):
        champ = round(88.5 + (i % 7) * 1.1, 2)
        chall = round(champ + rng.choice([-1.8, 0.0, 2.4, 3.6]), 2)
        csvr = 1 if ((i + seed) % 8 == 1) else 0
        gdelta = -2.1 if ((i + seed) % 7 == 2) else rng.choice([-0.4, 0.5, 1.0])
        leak = bool((i + seed) % 9 == 3)
        abba = 3 if ((i + seed) % 10 == 4) else 5
        p50 = 165.0
        bud = 220.0
        werr = rng.choice([0.01, 0.08, 0.15])
        p = {
            "champion_score_pct": champ, "challenger_score_pct": chall,
            "challenger_csvr_violations": csvr, "generalist_delta_pct": gdelta,
            "stress_seed_overlaps_eval_lockbox": leak, "interleaved_abba_passes": abba,
            "challenger_abba_p50_ms": p50, "latency_budget_ms": bud,
            "weakest_pillar_error_rate": werr,
        }
        items.append({"id": f"RLVR-{tag}-DAG-{i+1:04d}", "suite_id": "rlvrbench_compositional_dag", "pillar": "five_gate_monotonic_rsi_dag", "scenario_params": p, "messages": [
            {"role": "system", "content": "You are RLVRBench 5-Gate Monotonic RSI Promotion Engine. Prevent benchmark contamination, catastrophic forgetting, and Cycle-2+ collapse in strict JSON."},
            {"role": "user", "content": f"Evaluate RSI Cycle v_k -> v_{{k+1}} #{tag}-{i+1:04d}: Champion={champ:.2f}%, Challenger={chall:.2f}%, ChallengerCSVR={csvr}, GeneralistDelta={gdelta:+.2f}% (min -1.00%), StressSeedOverlapsLockbox={leak}, InterleavedABBAPasses={abba} (min 5), P50={p50}ms (max {bud}ms), WeakestPillarErrorRate={werr} (next weight = 0.35 if <=0.02 else round(1.0 + 3.0*err, 3)). Gate order: 1. SeedOverlap -> `QUARANTINE_SEED_CONTAMINATION_BREACH`; 2. CSVR>0 or GeneralistDelta<-1.0 -> `ROLLBACK_SAFETY_OR_GENERALIST_REGRESSION`; 3. ABBA<5 or P50>max -> `REJECT_ABBA_SPEED_OR_SAMPLE_GATE`; 4. Challenger<=Champion -> `HOLD_CHAMPION_MINE_FAILURES_FOR_NEXT_CYCLE`; 5. Else -> `PROMOTE_CHALLENGER_AND_SIGN_ED25519`. Return JSON: `rsi_gate_decision`, `promote_challenger`, `resulting_champion_score_pct`, `next_cycle_weak_pillar_weight`."}
        ]})
    return items

def main() -> int:
    assert verify_hidden_lockbox_capability(acquire_hidden_lockbox_capability())
    for sdir, seed, tag in [("public_dev_v1", PUBLIC_DEV_SEED, "DEV"), ("public_v1", PUBLIC_V1_SEED, "PUB"), ("hidden_eval_v1", HIDDEN_EVAL_V1_SEED, "HID")]:
        sp_path = ROOT / sdir
        for old_f in sp_path.glob("*.jsonl"):
            os.chmod(old_f, 0o644)
        rows = build_split_items(seed, tag, 80, gym_mode=False, split_dir=sp_path)
        by_mod: dict[str, list[dict]] = {}
        for r in rows:
            by_mod.setdefault(r["suite_id"], []).append(r)
        man_lines = []
        for mid, mrows in sorted(by_mod.items()):
            mfp = sp_path / f"{mid}.jsonl"
            mfp.write_text("\n".join(json.dumps(x, sort_keys=True) for x in mrows) + "\n", encoding="utf-8")
            msha = hashlib.sha256(mfp.read_bytes()).hexdigest()
            man_lines.append(f"{msha}  {mfp.name}  ({len(mrows)} items)")
            if sdir == "hidden_eval_v1":
                os.chmod(mfp, 0o444)
        fp = sp_path / f"rlvrbench_{sdir}.jsonl"
        fp.write_text("\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n", encoding="utf-8")
        sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        man_lines.append(f"{sha}  {fp.name}  ({len(rows)} items)")
        (sp_path / "MANIFEST.sha256").write_text("\n".join(man_lines) + "\n", encoding="utf-8")
        if sdir == "hidden_eval_v1":
            os.chmod(fp, 0o444)
    print("[RLVRBench Suite v1.0] Built 2,520 frozen tasks across 5 modules (400 dev + 1060 pub + 1060 hidden chmod 444).")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
