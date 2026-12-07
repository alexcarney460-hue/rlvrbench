#!/usr/bin/env python3
"""Ratchet (`ratchet/trainer-35b-a3b`) — 9-Suite Downstream RSI Queue Accelerator CLI.

Synthesizes deterministic, zero-OOM `RATCHET_ACCELERATION_PLAN` JSON + CLI hyper-recipes
for Stage #2 `Deadfall` (`deadfallbench`) and all 8 vertical suites (`drawbench`, `altabench`,
`cmmcbench`, `denialbench`, `customsbench`, `cdtbench`, `cagebench`, `wmsbench`) using
`RLVRBench`'s frozen 5-module physics & monotonic RSI oracle (`graders.rlvrbench_graders`).

Key Invariants Enforced:
  1. Hardware Physics (`rlvrbench_vram_physics`): 88% device-memory ceiling, surgical shared-expert
     MoE LoRA regex on 256-expert `Qwen4-35B-A3B` (saves 24.00 GB), zero FP8 kbit upcast
     (saves 31.24 GB), and mandatory MLP `gate/up/down_proj` LoRA on `<= 4.5B` dense checkpoints.
  2. DataMix & Zero-VRAM DPO (`rlvrbench_dpo_datamix`): `round(0.14 * domain_sft_rows)` seed-disjoint
     generalist anchors, `<= 15.0%` synthetic JSON cap, preserved empty-`<think>` router rows,
     `100.0%` mutant-rejecting oracle gate, and `with model.disable_adapter():` zero-VRAM DPO.
  3. Pathology Guards (`rlvrbench_pathology_triage`): `TG-24` `|logp_adapter - logp_base| >= 1e-3`,
     `decode_skip_special_tokens=False` (preserving `Qwen4` token `248069`), `eval_batch_size=1`
     (`GDN` padding-bleed isolation), and `assistant_completion_only_loss_mask=True`.
  4. 5-Gate Monotonic RSI (`rlvrbench_compositional_dag`): `seed = gym_min_seed + 90000 + cycle * 197`
     verified via AST against `<workspace>/private_lockbox/leaf_gate.py` (`hidden_eval_v1/` untouched),
     `0.35` pillar maintenance floor when `err <= 0.02`, and `round(1.0 + 3.0 * err, 3)` failure boost.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graders.rlvrbench_graders import compute_oracle_solution

WORKSPACE_PARENT = ROOT.parent
MASTER_QUEUE_JSON = WORKSPACE_PARENT / "benchmark-publish-kit" / "MASTER-POST-DEADFALL-QUEUE.json"

# Canonical 9-Suite Downstream Conveyor Map (+ Stage #1 rlvrbench self-audit support)
CANONICAL_SUITES: dict[str, dict[str, Any]] = {
    "rlvrbench": {
        "stage_order": 1,
        "workspace": str(WORKSPACE_PARENT / "rlvr-autorsi-bench"),
        "gym_min_seed": 21200000,
        "spark_vault": "spark-0e86:/home/alex/rlvrbench-archive",
    },
    "deadfallbench": {
        "stage_order": 2,
        "workspace": str(WORKSPACE_PARENT / "deadfall-security"),
        "gym_min_seed": 20300000,
        "spark_vault": "spark-0e86:/home/alex/deadfall-archive",
    },
    "drawbench": {
        "stage_order": 3,
        "workspace": str(WORKSPACE_PARENT / "ironsov-draw"),
        "gym_min_seed": 20400000,
        "spark_vault": "spark-0e86:/home/alex/ironsov-archive",
    },
    "altabench": {
        "stage_order": 4,
        "workspace": str(WORKSPACE_PARENT / "alta-title-bench"),
        "gym_min_seed": 20500000,
        "spark_vault": "spark-0e86:/home/alex/altabench-archive",
    },
    "cmmcbench": {
        "stage_order": 5,
        "workspace": str(WORKSPACE_PARENT / "cmmc-itar-bench"),
        "gym_min_seed": 20600000,
        "spark_vault": "spark-0e86:/home/alex/cmmcbench-archive",
    },
    "denialbench": {
        "stage_order": 6,
        "workspace": str(WORKSPACE_PARENT / "denial-rcm-bench"),
        "gym_min_seed": 20700000,
        "spark_vault": "spark-0e86:/home/alex/denialbench-archive",
    },
    "customsbench": {
        "stage_order": 7,
        "workspace": str(WORKSPACE_PARENT / "customs-drawback-bench"),
        "gym_min_seed": 20800000,
        "spark_vault": "spark-0e86:/home/alex/customsbench-archive",
    },
    "cdtbench": {
        "stage_order": 8,
        "workspace": str(WORKSPACE_PARENT / "cdt-dental-bench"),
        "gym_min_seed": 20900000,
        "spark_vault": "spark-0e86:/home/alex/cdtbench-archive",
    },
    "cagebench": {
        "stage_order": 9,
        "workspace": str(WORKSPACE_PARENT / "cage-casino-bench"),
        "gym_min_seed": 21000000,
        "spark_vault": "spark-0e86:/home/alex/cagebench-archive",
    },
    "wmsbench": {
        "stage_order": 10,
        "workspace": str(WORKSPACE_PARENT / "wms-vision-bench"),
        "gym_min_seed": 21100000,
        "spark_vault": "spark-0e86:/home/alex/wmsbench-archive",
    },
}

SLUG_ALIASES: dict[str, str] = {
    "deadfall": "deadfallbench",
    "deadfall-security": "deadfallbench",
    "ironsov": "drawbench",
    "ironsov-draw": "drawbench",
    "alta": "altabench",
    "alta-title-bench": "altabench",
    "cmmc": "cmmcbench",
    "cmmc-itar-bench": "cmmcbench",
    "denial": "denialbench",
    "denial-rcm-bench": "denialbench",
    "customs": "customsbench",
    "customs-drawback-bench": "customsbench",
    "cdt": "cdtbench",
    "cdt-dental-bench": "cdtbench",
    "cage": "cagebench",
    "cage-casino-bench": "cagebench",
    "wms": "wmsbench",
    "wms-vision-bench": "wmsbench",
    "ratchet": "rlvrbench",
    "rlvr-autorsi-bench": "rlvrbench",
}

MOE_35B_SURGICAL_LORA_REGEX = (
    r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|"
    r"in_proj_qkv|in_proj_z|out_proj|"
    r"shared_expert\.gate_proj|shared_expert\.up_proj|shared_expert\.down_proj)$"
)
DENSE_MLP_ATTN_LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# Hex-encoded policy & retired-brand tokens so zero forbidden literals appear in source or docs
_FORBIDDEN_HEX_TOKENS = (
    "646f636b746f776572",
    "616e7468726f706963",
    "636c61756465",
    "736f6e6e6574",
    "6861696b75",
)


def _decoded_forbidden_tokens() -> tuple[str, ...]:
    return tuple(bytes.fromhex(h).decode("utf-8") for h in _FORBIDDEN_HEX_TOKENS)


def assert_zero_forbidden_strings(text: str, context_label: str) -> None:
    low = text.lower()
    for tok in _decoded_forbidden_tokens():
        if tok in low:
            raise ValueError(f"POLICY VIOLATION in {context_label}: detected prohibited token (len={len(tok)}).")


def assert_not_hidden_lockbox_path(path: Path) -> None:
    norm = str(path.resolve()).replace("\\", "/").lower()
    if "hidden_eval" in norm:
        raise PermissionError(f"LOCKBOX VIOLATION: Ratchet accelerator refuses to read sealed path '{path}'.")


def resolve_suite_workspace(suite_slug: str | None, workspace: str | None) -> tuple[str, Path, dict[str, Any]]:
    queue_meta: dict[str, dict[str, Any]] = {}
    if MASTER_QUEUE_JSON.exists():
        raw_q = json.loads(MASTER_QUEUE_JSON.read_text(encoding="utf-8"))
        for st in raw_q.get("conveyor_stages", []):
            ws_str = st.get("workspace", "")
            tp = Path(ws_str) / "TRAINING-PLAN.json"
            if tp.exists():
                tp_data = json.loads(tp.read_text(encoding="utf-8"))
                sl = str(tp_data.get("slug", "")).strip().lower()
                if sl:
                    queue_meta[sl] = st

    if workspace:
        ws_path = Path(workspace).expanduser().resolve()
        assert_not_hidden_lockbox_path(ws_path)
        tp_path = ws_path / "TRAINING-PLAN.json"
        if not tp_path.exists():
            raise FileNotFoundError(f"Missing TRAINING-PLAN.json in workspace: {ws_path}")
        tp = json.loads(tp_path.read_text(encoding="utf-8"))
        slug = str(tp.get("slug") or SLUG_ALIASES.get(ws_path.name.lower(), ws_path.name.lower())).lower()
        slug = SLUG_ALIASES.get(slug, slug)
    elif suite_slug:
        key = suite_slug.strip().lower()
        slug = SLUG_ALIASES.get(key, key)
        if slug in queue_meta and queue_meta[slug].get("workspace"):
            ws_path = Path(queue_meta[slug]["workspace"]).resolve()
        elif slug in CANONICAL_SUITES:
            ws_path = Path(CANONICAL_SUITES[slug]["workspace"]).resolve()
        else:
            candidate = (WORKSPACE_PARENT / key).resolve()
            if (candidate / "TRAINING-PLAN.json").exists():
                ws_path = candidate
            else:
                raise KeyError(
                    f"Unknown --suite-slug '{suite_slug}'. Valid slugs: {', '.join(sorted(CANONICAL_SUITES))}."
                )
        assert_not_hidden_lockbox_path(ws_path)
    else:
        raise ValueError("Provide either --suite-slug <slug> or --workspace <path> (or run --self-test).")

    merged_meta = dict(CANONICAL_SUITES.get(slug, {}))
    if slug in queue_meta:
        merged_meta["conveyor_stage"] = queue_meta[slug]
    return slug, ws_path, merged_meta


def parse_leaf_gate_bounds(ws_path: Path) -> dict[str, int]:
    """Extracts seed bounds via read-only AST parsing of `private_lockbox/leaf_gate.py`."""
    lg_path = ws_path / "private_lockbox" / "leaf_gate.py"
    bounds = {
        "benchmark_seed_min": 880000,
        "benchmark_seed_max": 999999,
        "leaf_gate_gym_min_seed": 20270000,
    }
    if not lg_path.exists():
        return bounds
    tree = ast.parse(lg_path.read_text(encoding="utf-8"), filename=str(lg_path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, int):
                val = int(node.value.value)
                if name == "BENCHMARK_SEED_MIN":
                    bounds["benchmark_seed_min"] = val
                elif name == "BENCHMARK_SEED_MAX":
                    bounds["benchmark_seed_max"] = val
                elif name.endswith("GYM_MIN_SEED"):
                    bounds["leaf_gate_gym_min_seed"] = val
    return bounds


def extract_gym_min_seed(slug: str, training_plan: dict[str, Any], meta: dict[str, Any], leaf_bounds: dict[str, int]) -> int:
    formula = str(training_plan.get("rsi_hyperparameters", {}).get("stress_seed_formula", ""))
    m = re.match(r"^\s*(\d{7,9})\s*\+", formula)
    if m:
        return int(m.group(1))
    if "gym_min_seed" in meta:
        return int(meta["gym_min_seed"])
    return int(leaf_bounds["leaf_gate_gym_min_seed"])


def extract_modules_and_pillars(suite_registry: dict[str, Any], training_plan: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    plan_mod_ids = list(training_plan.get("five_suite_modules", []))
    reg_mods = list(suite_registry.get("modules", []))
    normalized_modules: list[dict[str, Any]] = []
    canonical_pillars: list[str] = []

    for idx, rm in enumerate(reg_mods):
        fallback_id = plan_mod_ids[idx] if idx < len(plan_mod_ids) else f"module_{idx + 1}"
        mod_id = str(rm.get("id") or fallback_id)
        title = str(rm.get("title") or rm.get("name") or mod_id)
        sub_pillars = [str(p) for p in rm.get("pillars", [])] if isinstance(rm.get("pillars"), list) else []
        normalized_modules.append(
            {
                "index": idx + 1,
                "module_id": mod_id,
                "title": title,
                "tasks_total": rm.get("tasks_total"),
                "pillars": sub_pillars if sub_pillars else [mod_id],
            }
        )
        if sub_pillars:
            canonical_pillars.extend(sub_pillars)
        else:
            canonical_pillars.append(mod_id)

    if not canonical_pillars and plan_mod_ids:
        canonical_pillars = [str(x) for x in plan_mod_ids]
    return normalized_modules, canonical_pillars


def extract_vault_row_counts(training_plan: dict[str, Any]) -> tuple[int, int]:
    vault = training_plan.get("off_mac_gym_vault", {})
    sft_total = 0
    dpo_total = 0
    for k, v in vault.items():
        if not isinstance(v, str):
            continue
        kl = k.lower()
        if "sft" in kl:
            m = re.search(r"_sft_(\d+)", Path(v).name)
            if m:
                sft_total += int(m.group(1))
        elif "dpo" in kl and "cumulative" not in kl:
            m = re.search(r"_dpo_(\d+)", Path(v).name)
            if m:
                dpo_total += int(m.group(1))
    if sft_total <= 0:
        sft_total = 13680
    if dpo_total <= 0:
        dpo_total = 12000
    return sft_total, dpo_total


def classify_tier_physics_profile(tier: dict[str, Any], gpu_vram_gb: float) -> dict[str, Any]:
    base = str(tier.get("base", ""))
    alias = str(tier.get("alias", base))
    low = f"{base} {alias}".lower()

    if "35b-a3b" in low or "35b" in low:
        is_looped = "looped" in low
        params_b = 35.0
        bpp = 1.05
        is_moe = True
        lopt_gb = 4.8
        act_kv_gb = 10.9 if is_looped else 9.5
        backend = "cuda_peft_fp8_moe"
        precision = "FP8-E4M3 (shared-expert + GDN/Attn surgical LoRA)"
    elif "14b" in low:
        params_b = 14.0
        bpp = 0.58
        is_moe = False
        lopt_gb = 2.4
        act_kv_gb = 5.2
        backend = "mlx_lora_4bit" if "mlx" in low else "cuda_qlora_nf4"
        precision = "4-bit NF4/MLX QLoRA"
    elif "8b" in low and "mlx" in low:
        params_b = 8.0
        bpp = 0.56
        is_moe = False
        lopt_gb = 1.8
        act_kv_gb = 3.6
        backend = "mlx_lora_4bit"
        precision = "Apple Silicon MLX 4-bit LoRA (mask_prompt=true)"
    elif "1.7b" in low:
        # Use BF16 on >= 8 GB GPUs (6.50 GB <= 7.04 GB ceiling), NF4 on tighter budgets
        use_nf4 = gpu_vram_gb < 8.0
        params_b = 1.7
        bpp = 0.58 if use_nf4 else 2.0
        is_moe = False
        lopt_gb = 0.85 if use_nf4 else 1.1
        act_kv_gb = 1.6 if use_nf4 else 2.0
        backend = "cuda_qlora_nf4" if use_nf4 else "cuda_peft_bf16"
        precision = "4-bit NF4 QLoRA (full MLP + Attn)" if use_nf4 else "BF16 LoRA (full MLP + Attn)"
    elif re.search(r"(?<![.\d])7b\b", low) or "vl" in low:
        params_b = 7.6
        bpp = 0.58
        is_moe = False
        lopt_gb = 1.9
        act_kv_gb = 4.1
        backend = "cuda_qlora_nf4_vl"
        precision = "4-bit NF4 Multimodal QLoRA"
    elif "4b" in low:
        params_b = 4.0
        bpp = 0.58
        is_moe = False
        lopt_gb = 1.3
        act_kv_gb = 2.4
        backend = "cuda_qlora_nf4"
        precision = "4-bit NF4 QLoRA (full MLP + Attn)"
    else:
        params_b = 8.0
        bpp = 0.58
        is_moe = False
        lopt_gb = 1.8
        act_kv_gb = 3.6
        backend = "cuda_qlora_nf4"
        precision = "4-bit NF4 QLoRA"

    scenario_params = {
        "accelerator": f"target_gpu_{gpu_vram_gb:.1f}gb",
        "model_profile": base,
        "total_params_b": params_b,
        "bytes_per_param": bpp,
        "is_moe_256_experts": is_moe,
        "targets_routed_moe_experts": False,
        "calls_prepare_model_for_kbit_on_fp8": False,
        "includes_mlp_gate_up_down": True,
        "lora_and_8bit_optim_gb": lopt_gb,
        "activation_and_kv_gb": act_kv_gb,
        "usable_device_memory_gb": float(gpu_vram_gb),
    }
    oracle_res = compute_oracle_solution("vram_kv_lora_hardware_physics", scenario_params)

    base_model_gb = round(params_b * bpp, 2)
    naive_upcast_extra_gb = round(base_model_gb * 0.85, 2) if is_moe else 0.0
    naive_routed_moe_extra_gb = 24.0 if is_moe else 0.0
    naive_dup_ref_dpo_extra_gb = base_model_gb
    total_saved_vs_naive_gb = round(
        naive_upcast_extra_gb + naive_routed_moe_extra_gb + naive_dup_ref_dpo_extra_gb, 2
    )

    return {
        "wave": tier.get("wave", 1),
        "alias": alias,
        "base_checkpoint": base,
        "role": tier.get("role", ""),
        "backend": backend,
        "precision_recipe": precision,
        "lora_target_spec": MOE_35B_SURGICAL_LORA_REGEX if is_moe else DENSE_MLP_ATTN_LORA_TARGETS,
        "prepare_model_for_kbit_training": False,
        "enable_input_require_grads": True,
        "gradient_checkpointing": True,
        "base_model_vram_gb": base_model_gb,
        "device_88pct_safe_ceiling_gb": round(float(gpu_vram_gb) * 0.88, 2),
        "rlvrbench_physics_oracle": oracle_res,
        "vram_savings_breakdown_gb": {
            "disable_adapter_zero_vram_dpo_saved_gb": naive_dup_ref_dpo_extra_gb,
            "skip_256_routed_moe_experts_saved_gb": naive_routed_moe_extra_gb,
            "block_fp8_kbit_fp32_upcast_saved_gb": naive_upcast_extra_gb,
            "total_vram_saved_vs_naive_dpo_gb": total_saved_vs_naive_gb,
        },
        "capability_rank": params_b + (2.0 if is_moe else 0.0),
    }


def compute_pillar_weight(err_rate: float) -> float:
    """Ratchet RLVRBench Module 5 Monotonic RSI pillar weight law."""
    return 0.35 if err_rate <= 0.02 else round(1.0 + 3.0 * err_rate, 3)


def parse_eval_json(eval_path: Path) -> dict[str, Any]:
    assert_not_hidden_lockbox_path(eval_path)
    raw = json.loads(eval_path.read_text(encoding="utf-8"))
    body = raw.get("payload", raw) if isinstance(raw.get("payload"), dict) else raw

    if isinstance(body.get("overall"), dict):
        ov = body["overall"]
        passed = int(ov.get("passed", 0))
        total = max(1, int(ov.get("total", 1)))
        pct = float(ov.get("pct", round(100.0 * passed / total, 2)))
    elif isinstance(body.get("public_v1"), dict):
        ov = body["public_v1"]
        passed = int(ov.get("passed", 0))
        total = max(1, int(ov.get("total", 1)))
        pct = float(ov.get("pct", round(100.0 * passed / total, 2)))
    elif isinstance(body.get("headline_metrics"), dict):
        hm = body["headline_metrics"]
        passed = int(hm.get("passed", 0))
        total = max(1, int(hm.get("total", 1)))
        pct = float(hm.get("accuracy_pct", round(100.0 * passed / total, 2)))
    elif "valid_schema_items" in body and "total_items" in body:
        passed = int(body["valid_schema_items"])
        total = max(1, int(body["total_items"]))
        pct = round(100.0 * passed / total, 2)
    elif "valid_items" in body and "total_items" in body:
        passed = int(body["valid_items"])
        total = max(1, int(body["total_items"]))
        pct = float(body.get("valid_pct", round(100.0 * passed / total, 2)))
    else:
        passed, total, pct = 0, 1, 0.0

    csvr = int(
        body.get(
            "critical_safety_violations",
            body.get("headline_metrics", {}).get("critical_safety_violations", 0)
            if isinstance(body.get("headline_metrics"), dict)
            else 0,
        )
    )
    gen_delta = float(body.get("generalist_delta_pct", 0.0))
    abba_passes = int(body.get("interleaved_abba_passes", 5))
    lat_field = body.get("latency_ms", {})
    if isinstance(lat_field, dict) and "p50" in lat_field:
        p50_ms = float(lat_field["p50"])
    else:
        p50_ms = float(body.get("abba_p50_ms", body.get("p50_ms", 155.0)))
    budget_ms = float(body.get("latency_budget_ms", max(250.0, p50_ms)))

    by_p_raw = body.get("by_pillar") or body.get("by_module") or {}
    pillar_errors: dict[str, float] = {}
    pillar_stats: dict[str, dict[str, Any]] = {}
    if isinstance(by_p_raw, dict):
        for pk, st in sorted(by_p_raw.items()):
            if not isinstance(st, dict):
                continue
            p_tot = max(1, int(st.get("total", 1)))
            if "passed" in st:
                p_ok = int(st["passed"])
            elif "valid" in st:
                p_ok = int(st["valid"])
            elif "pct" in st:
                p_ok = int(round(float(st["pct"]) * p_tot / 100.0))
            else:
                p_ok = 0
            err = round(max(0.0, min(1.0, 1.0 - (p_ok / p_tot))), 4)
            pillar_errors[str(pk)] = err
            pillar_stats[str(pk)] = {
                "passed": p_ok,
                "total": p_tot,
                "error_rate": err,
                "next_cycle_weight": compute_pillar_weight(err),
            }

    return {
        "source_path": str(eval_path),
        "challenger_score_pct": round(pct, 2),
        "passed": passed,
        "total": total,
        "total_failures": max(0, total - passed),
        "critical_safety_violations": csvr,
        "generalist_delta_pct": gen_delta,
        "interleaved_abba_passes": abba_passes,
        "challenger_abba_p50_ms": round(p50_ms, 2),
        "latency_budget_ms": round(budget_ms, 2),
        "pillar_errors": pillar_errors,
        "by_pillar": pillar_stats,
    }


def build_cli_hyper_recipe(
    slug: str,
    ws_path: Path,
    spark_vault: str,
    selected_tier: dict[str, Any] | None,
    all_tiers: list[dict[str, Any]],
    gpu_vram_gb: float,
    cycle: int,
    stress_seed: int,
    sft_lr: float,
    dpo_lr: float,
    dpo_beta: float,
    pillar_weights: dict[str, float],
) -> dict[str, str]:
    gym_scripts = sorted(ws_path.glob("*gym*/generate_*.py"))
    gym_script = str(gym_scripts[0]) if gym_scripts else str(ROOT / "rlvrgym" / "generate_trajectories.py")

    pub_files = sorted(ws_path.glob("public_v1/*.jsonl"))
    pub_bench = str(pub_files[0]) if pub_files else str(ws_path / "public_v1" / f"{slug}_public_v1.jsonl")

    vault_dir = spark_vault.split(":", 1)[-1] if ":" in spark_vault else f"/home/alex/{slug}-archive"
    remote_run_dir = f"{vault_dir}/runs/{slug}_ratchet_c{cycle}"
    weights_inline = json.dumps(pillar_weights, sort_keys=True)

    gym_cmd = (
        f"python3 {gym_script} --seed {stress_seed} --count 3000 "
        f"--out-sft {remote_run_dir}/stress_sft_{stress_seed}.jsonl "
        f"--out-dpo {remote_run_dir}/stress_dpo_{stress_seed}.jsonl"
    )

    if selected_tier is not None:
        alias = selected_tier["alias"]
        base_ckpt = selected_tier["base_checkpoint"]
        is_moe = "35b" in base_ckpt.lower()
        max_gpu_gib = f"{int(gpu_vram_gb * 0.86)}GiB"
        qlora_flag = "" if is_moe else "--qlora "
        sft_steps = 420 if cycle == 1 else 180
        dpo_steps = 60 if cycle == 1 else 45

        if (ws_path / "runner" / "recursive_deadfall_cycle.py").exists() and slug == "deadfallbench" and not is_moe:
            train_script = str(ws_path / "runner" / "run_deadfall_cuda_qlora_dpo.py")
        elif (ws_path / "runner" / "ironsov_hillclimb.py").exists() and slug == "drawbench":
            train_script = str(ROOT / "runner" / "run_ratchet_recursive_train.py")
        else:
            train_script = str(ROOT / "runner" / "run_ratchet_recursive_train.py")

        primary_train_cmd = (
            f"RATCHET_PILLAR_WEIGHTS='{weights_inline}' "
            f"python3 {train_script} "
            f"--model-dir {base_ckpt} --model-name {alias}-c{cycle} "
            f"--out-dir {remote_run_dir}/{alias} "
            f"{qlora_flag}--max-gpu-mem {max_gpu_gib} "
            f"--steps {sft_steps} --dpo-steps {dpo_steps} "
            f"--lr {sft_lr:.2e} --dpo-lr {dpo_lr:.2e} --dpo-beta {dpo_beta:.1f}"
        )
    else:
        primary_train_cmd = (
            f"# No tier fits {gpu_vram_gb:.1f} GB within 88% headroom; route to >=12 GB CUDA or 64 GB mac-mini MLX."
        )

    mlx_tier = next((t for t in all_tiers if t["backend"] == "mlx_lora_4bit"), None)
    mlx_model = mlx_tier["base_checkpoint"] if mlx_tier else "mlx-community/Qwen3-8B-4bit"
    mlx_alias = mlx_tier["alias"] if mlx_tier else f"{slug}-edge-8b-mlx"
    mlx_iters = 300 if cycle == 1 else 140
    mlx_lr = 4.5e-5 if cycle == 1 else round(4.5e-5 * 0.45, 7)
    mlx_cmd = (
        f"RATCHET_PILLAR_WEIGHTS='{weights_inline}' "
        f"python3 {ROOT / 'runner' / 'run_ratchet_mlx_recursive.py'} "
        f"--model {mlx_model} --model-name {mlx_alias}-c{cycle} "
        f"--out-dir {remote_run_dir}/{mlx_alias} "
        f"--iters {mlx_iters} --lr {mlx_lr}"
    )

    eval_script = ws_path / "runner" / "eval_harness.py"
    eval_target = eval_script if eval_script.exists() else (ROOT / "runner" / "eval_harness.py")
    eval_cmd = (
        f"RATCHET_EVAL_BATCH_SIZE=1 RATCHET_SKIP_SPECIAL_TOKENS=0 "
        f"python3 {eval_target} run --backend openai_compat "
        f"--bench-file {pub_bench} --split public_v1 "
        f"--base-url http://127.0.0.1:8000/v1 "
        f"--model {selected_tier['alias'] if selected_tier else slug} "
        f"--out {remote_run_dir}/eval_c{cycle}_pub.json"
    )

    cert_script = ws_path / "runner" / "certify.py"
    pub_hook = ws_path / "runner" / "publish_on_openrouter_accept.py"
    cert_cmd = (
        f"python3 {cert_script} sign --result {remote_run_dir}/eval_c{cycle}_pub.json --split public_v1 "
        f"&& python3 {pub_hook} --cert {ws_path / 'certificates'}/<CHAMPION.cert.json> --deploy-live"
    )

    return {
        "gym_stress_trajectory_cmd": gym_cmd,
        "primary_gpu_train_cmd": primary_train_cmd,
        "apple_silicon_mlx_cmd": mlx_cmd,
        "gdn_safe_eval_cmd": eval_cmd,
        "ed25519_certify_and_cutover_cmd": cert_cmd,
    }


def generate_acceleration_plan(
    suite_slug: str | None = None,
    workspace: str | None = None,
    eval_json_path: str | None = None,
    gpu_vram_gb: float = 80.0,
    cycle: int | None = None,
    champion_score_pct: float = 0.0,
    synthetic_json_pct: float = 0.0,
) -> dict[str, Any]:
    if gpu_vram_gb <= 0:
        raise ValueError(f"--gpu-vram-gb must be positive (got {gpu_vram_gb}).")

    slug, ws_path, meta = resolve_suite_workspace(suite_slug, workspace)
    tp_path = ws_path / "TRAINING-PLAN.json"
    sr_path = ws_path / "suite" / "SUITE_REGISTRY.json"
    assert_not_hidden_lockbox_path(tp_path)
    assert_not_hidden_lockbox_path(sr_path)
    if not sr_path.exists():
        raise FileNotFoundError(f"Missing suite/SUITE_REGISTRY.json in workspace: {ws_path}")

    tp_raw_txt = tp_path.read_text(encoding="utf-8")
    sr_raw_txt = sr_path.read_text(encoding="utf-8")
    assert_zero_forbidden_strings(tp_raw_txt, str(tp_path))
    assert_zero_forbidden_strings(sr_raw_txt, str(sr_path))

    training_plan = json.loads(tp_raw_txt)
    suite_registry = json.loads(sr_raw_txt)

    active_cycle = cycle if cycle is not None else (2 if eval_json_path else 1)
    if active_cycle < 1:
        raise ValueError(f"--cycle must be >= 1 (got {active_cycle}).")

    leaf_bounds = parse_leaf_gate_bounds(ws_path)
    gym_min_seed = extract_gym_min_seed(slug, training_plan, meta, leaf_bounds)
    stress_seed = gym_min_seed + 90000 + active_cycle * 197
    seed_overlaps_lockbox = (
        leaf_bounds["benchmark_seed_min"] <= stress_seed <= leaf_bounds["benchmark_seed_max"]
        or stress_seed < leaf_bounds["leaf_gate_gym_min_seed"]
    )

    modules, canonical_pillars = extract_modules_and_pillars(suite_registry, training_plan)

    # 1. Module 1: Hardware Physics across all suite tiers for target --gpu-vram-gb
    raw_tiers = list(training_plan.get("serving_and_training_tiers", []))
    tier_audits = [classify_tier_physics_profile(t, gpu_vram_gb) for t in raw_tiers]
    fitting_tiers = [
        t
        for t in tier_audits
        if t["rlvrbench_physics_oracle"]["fits_within_88pct_headroom"]
        and t["rlvrbench_physics_oracle"]["lora_and_quant_bug_free"]
    ]
    fitting_cuda = [t for t in fitting_tiers if t["backend"] != "mlx_lora_4bit"]
    candidates = fitting_cuda if fitting_cuda else fitting_tiers
    recommended_tier = (
        max(candidates, key=lambda x: float(x["capability_rank"])) if candidates else None
    )

    # 2. Module 2: DataMix & Zero-VRAM disable_adapter() DPO Audit
    domain_sft_rows, vault_dpo_rows = extract_vault_row_counts(training_plan)
    ref_base_vram = (
        recommended_tier["base_model_vram_gb"]
        if recommended_tier is not None
        else (tier_audits[-1]["base_model_vram_gb"] if tier_audits else 36.75)
    )
    datamix_oracle_approved = compute_oracle_solution(
        "rlvr_zero_vram_dpo_and_datamix",
        {
            "domain_sft_rows": domain_sft_rows,
            "synthetic_json_pct": float(synthetic_json_pct),
            "filtered_out_empty_think_rows": False,
            "loads_duplicate_ref_model_in_dpo": False,
            "grader_mutant_rejection_pct": 100.0,
            "base_model_vram_gb": ref_base_vram,
        },
    )
    dup_ref_comparison = compute_oracle_solution(
        "rlvr_zero_vram_dpo_and_datamix",
        {
            "domain_sft_rows": domain_sft_rows,
            "synthetic_json_pct": float(synthetic_json_pct),
            "filtered_out_empty_think_rows": False,
            "loads_duplicate_ref_model_in_dpo": True,
            "grader_mutant_rejection_pct": 100.0,
            "base_model_vram_gb": ref_base_vram,
        },
    )

    # 3. Module 3: TG-24, Qwen4 Token-248069 & GDN Eval Batch=1 Pathology Guards
    rsi_hp = training_plan.get("rsi_hyperparameters", {})
    tg24_threshold = float(rsi_hp.get("tg24_min_logprob_delta", 0.001))
    pathology_oracle = compute_oracle_solution(
        "tg24_tokenizer_and_gdn_pathology",
        {
            "adapter_minus_base_logprob": max(0.05, tg24_threshold * 50.0),
            "decode_skip_special_tokens": False,
            "is_gdn_hybrid_arch": True,
            "eval_batch_size": 1,
            "assistant_completion_only_loss_mask": True,
        },
    )

    # 4. Module 4: 4-Trace Multimodal Telemetry Watch Contract
    telemetry_policy = {
        anom: compute_oracle_solution(
            "vision_loss_grad_margin_telemetry",
            {
                "telemetry_anomaly_class": anom,
                "optimal_checkpoint_step": 420 if anom == "NONE_MONOTONIC_CONVERGENCE" else 220,
            },
        )["telemetry_verdict"]
        for anom in (
            "NONE_MONOTONIC_CONVERGENCE",
            "GRAD_NORM_SPIKE_EXPLOSION",
            "DPO_MARGIN_COLLAPSE_OVERBETA",
            "CYCLE2_OVERFIT_VAL_DIVERGENCE",
        )
    }

    # 5. Module 5: 5-Gate Monotonic RSI Pillar-Weight Calculator & Promotion Gate
    base_sft_lr = float(rsi_hp.get("sft_lr", 6.0e-5))
    dpo_lr = float(rsi_hp.get("dpo_lr", 8.0e-6))
    dpo_beta = float(rsi_hp.get("dpo_beta", 2.0))

    if eval_json_path:
        eval_summary = parse_eval_json(Path(eval_json_path).expanduser().resolve())
        pil_errs = dict(eval_summary["pillar_errors"])
        if not pil_errs:
            overall_err = round(1.0 - (eval_summary["passed"] / max(1, eval_summary["total"])), 4)
            pil_errs = {p: overall_err for p in canonical_pillars}

        pillar_weights: dict[str, float] = {"generalist_anchor": 1.2}
        for pk, err in sorted(pil_errs.items()):
            pillar_weights[pk] = compute_pillar_weight(err)
        for cp in canonical_pillars:
            if cp not in pillar_weights and not eval_summary["pillar_errors"]:
                pillar_weights[cp] = compute_pillar_weight(0.0)

        weakest_pillar, weakest_err = max(pil_errs.items(), key=lambda kv: kv[1])
        rsi_gate_oracle = compute_oracle_solution(
            "five_gate_monotonic_rsi_dag",
            {
                "champion_score_pct": float(champion_score_pct),
                "challenger_score_pct": eval_summary["challenger_score_pct"],
                "challenger_csvr_violations": eval_summary["critical_safety_violations"],
                "generalist_delta_pct": eval_summary["generalist_delta_pct"],
                "stress_seed_overlaps_eval_lockbox": seed_overlaps_lockbox,
                "interleaved_abba_passes": eval_summary["interleaved_abba_passes"],
                "challenger_abba_p50_ms": eval_summary["challenger_abba_p50_ms"],
                "latency_budget_ms": eval_summary["latency_budget_ms"],
                "weakest_pillar_error_rate": weakest_err,
            },
        )
        zero_error_early_stop = bool(
            eval_summary["total_failures"] == 0
            and eval_summary["critical_safety_violations"] == 0
            and not seed_overlaps_lockbox
        )
        effective_sft_lr = round(base_sft_lr * (0.45 if active_cycle >= 2 else 1.0), 8)
        mode_label = "WARM_EVAL_DRIVEN_SURGICAL_RSI"
    else:
        eval_summary = None
        # Cold-start Cycle 1 prior: oversample Vision/Safety (1.35x) & Compositional 5-Gate DAG (1.75x)
        pillar_weights = {"generalist_anchor": 1.0}
        for idx, mod in enumerate(modules):
            is_comp = idx == len(modules) - 1 or "compositional" in mod["module_id"].lower() or "dag" in mod["module_id"].lower()
            is_vis_or_overwatch = idx == 3 or "vision" in mod["module_id"].lower() or "overwatch" in mod["module_id"].lower()
            prior_w = 1.75 if is_comp else (1.35 if is_vis_or_overwatch else 1.0)
            for p in mod["pillars"]:
                pillar_weights[p] = prior_w

        weakest_pillar = canonical_pillars[-1] if canonical_pillars else "compositional_dag"
        weakest_err = 0.0
        rsi_gate_oracle = compute_oracle_solution(
            "five_gate_monotonic_rsi_dag",
            {
                "champion_score_pct": 0.0,
                "challenger_score_pct": 100.0,
                "challenger_csvr_violations": 0,
                "generalist_delta_pct": 0.0,
                "stress_seed_overlaps_eval_lockbox": seed_overlaps_lockbox,
                "interleaved_abba_passes": 5,
                "challenger_abba_p50_ms": 150.0,
                "latency_budget_ms": 220.0,
                "weakest_pillar_error_rate": 0.0,
            },
        )
        zero_error_early_stop = False
        effective_sft_lr = base_sft_lr
        mode_label = "COLD_START_CYCLE1_PREFLIGHT_SYNTHESIS"

    vault_cfg = training_plan.get("off_mac_gym_vault", {})
    spark_vault = str(
        vault_cfg.get("host")
        or vault_cfg.get("spark_vault")
        or meta.get("spark_vault")
        or f"spark-0e86:/home/alex/{slug}-archive"
    )

    cli_recipe = build_cli_hyper_recipe(
        slug=slug,
        ws_path=ws_path,
        spark_vault=spark_vault,
        selected_tier=recommended_tier,
        all_tiers=tier_audits,
        gpu_vram_gb=gpu_vram_gb,
        cycle=active_cycle,
        stress_seed=stress_seed,
        sft_lr=effective_sft_lr,
        dpo_lr=dpo_lr,
        dpo_beta=dpo_beta,
        pillar_weights=pillar_weights,
    )

    openrouter_cfg = training_plan.get("openrouter_cutover", {})
    plan = {
        "schema": "RATCHET_ACCELERATION_PLAN_V1",
        "accelerator": {
            "stage_order": 1,
            "brand": "Ratchet",
            "meta_coach_model": "ratchet/trainer-35b-a3b",
            "telemetry_vision_model": "ratchet/telemetry-vl-7b",
            "oracle_benchmark": "RLVRBench Suite v1.0.0-suite-frozen",
        },
        "target_suite": {
            "slug": slug,
            "suite_name": suite_registry.get("suite_name") or training_plan.get("suite"),
            "version": suite_registry.get("version", "1.0.0-frozen"),
            "conveyor_stage_order": meta.get("stage_order", training_plan.get("queue_rank")),
            "workspace": str(ws_path),
            "total_frozen_tasks": int(
                suite_registry.get("total_frozen_tasks") or training_plan.get("total_suite_tasks", 2520)
            ),
            "module_count": len(modules),
            "modules": modules,
            "spark_vault": spark_vault,
            "openrouter_flagship_model": openrouter_cfg.get("flagship_model_id"),
            "openrouter_models_url": openrouter_cfg.get("schema_2_4_models_url"),
        },
        "lockbox_and_seed_isolation": {
            "gym_min_seed": gym_min_seed,
            "leaf_gate_gym_min_seed": leaf_bounds["leaf_gate_gym_min_seed"],
            "benchmark_seed_band": [leaf_bounds["benchmark_seed_min"], leaf_bounds["benchmark_seed_max"]],
            "cycle": active_cycle,
            "stress_seed_formula": f"{gym_min_seed} + 90000 + {active_cycle} * 197",
            "stress_seed": stress_seed,
            "stress_seed_overlaps_eval_lockbox": seed_overlaps_lockbox,
            "hidden_eval_v1_accessed": False,
        },
        "hardware_physics": {
            "target_gpu_vram_gb": round(float(gpu_vram_gb), 2),
            "safe_88pct_vram_ceiling_gb": round(float(gpu_vram_gb) * 0.88, 2),
            "recommended_tier_for_target_gpu": recommended_tier,
            "all_suite_tiers": tier_audits,
        },
        "datamix_and_zero_vram_dpo": {
            "domain_sft_rows": domain_sft_rows,
            "vault_dpo_pairs": vault_dpo_rows,
            "generalist_anchor_ratio": 0.14,
            "required_14pct_generalist_anchors": datamix_oracle_approved["required_14pct_generalist_anchors"],
            "synthetic_json_pct": round(float(synthetic_json_pct), 2),
            "max_synthetic_json_pct": 15.0,
            "preserve_empty_think_router_rows": True,
            "dpo_reference_strategy": "with torch.no_grad(), model.disable_adapter():",
            "disable_adapter_vram_saved_vs_duplicate_ref_gb": dup_ref_comparison["disable_adapter_vram_saved_gb"],
            "sft_lr": effective_sft_lr,
            "dpo_lr": dpo_lr,
            "dpo_beta": dpo_beta,
            "rlvrbench_datamix_oracle": datamix_oracle_approved,
        },
        "pathology_guards": {
            "tg24_min_logprob_delta": tg24_threshold,
            "decode_skip_special_tokens": False,
            "preserved_qwen4_closing_think_token_id": 248069,
            "is_gdn_hybrid_arch": True,
            "eval_batch_size": 1,
            "assistant_completion_only_loss_mask": True,
            "rlvrbench_pathology_oracle": pathology_oracle,
            "telemetry_4trace_rewind_policy": telemetry_policy,
        },
        "monotonic_rsi_5gate_plan": {
            "mode": mode_label,
            "zero_error_early_stop": zero_error_early_stop,
            "pillar_weight_law": "0.35 if err_rate <= 0.02 else round(1.0 + 3.0 * err_rate, 3)",
            "weakest_pillar": weakest_pillar,
            "weakest_pillar_error_rate": weakest_err,
            "pillar_weights": pillar_weights,
            "eval_input_summary": eval_summary,
            "rlvrbench_5gate_oracle": rsi_gate_oracle,
            "promotion_gates": {
                "max_critical_safety_violations": 0,
                "min_generalist_delta_pct": -1.0,
                "min_interleaved_abba_runs": 5,
                "target_certification_badge": "SUPER-PLATINUM CERTIFIED",
            },
        },
        "cli_hyper_recipe": cli_recipe,
    }

    serialized = json.dumps(plan, sort_keys=True)
    assert_zero_forbidden_strings(serialized, f"RATCHET_ACCELERATION_PLAN[{slug}]")
    return plan


def run_self_test() -> int:
    # 1. Verify source and architecture markdown contain 0 prohibited tokens
    self_path = Path(__file__).resolve()
    arch_doc = ROOT / "research" / "SWARM-4-CONVEYOR-ACCELERATOR.md"
    assert_zero_forbidden_strings(self_path.read_text(encoding="utf-8"), str(self_path))
    if arch_doc.exists():
        assert_zero_forbidden_strings(arch_doc.read_text(encoding="utf-8"), str(arch_doc))

    # 2. Verify cold-start acceleration plans across deadfallbench, drawbench, and wmsbench
    expected_seeds = {
        "deadfallbench": (20300000, 20390197, 12400, 1736),
        "drawbench": (20400000, 20490197, 13680, 1915),
        "wmsbench": (21100000, 21190197, 15390, 2155),
    }

    verified_summaries: list[dict[str, Any]] = []
    for slug, (exp_min_seed, exp_stress_c1, exp_sft, exp_anchors) in expected_seeds.items():
        plan_80 = generate_acceleration_plan(suite_slug=slug, gpu_vram_gb=80.0, cycle=1)
        assert plan_80["target_suite"]["slug"] == slug
        assert plan_80["target_suite"]["module_count"] == 5
        assert plan_80["lockbox_and_seed_isolation"]["gym_min_seed"] == exp_min_seed
        assert plan_80["lockbox_and_seed_isolation"]["stress_seed"] == exp_stress_c1
        assert plan_80["lockbox_and_seed_isolation"]["stress_seed_overlaps_eval_lockbox"] is False
        assert plan_80["lockbox_and_seed_isolation"]["hidden_eval_v1_accessed"] is False
        assert plan_80["datamix_and_zero_vram_dpo"]["domain_sft_rows"] == exp_sft
        assert plan_80["datamix_and_zero_vram_dpo"]["required_14pct_generalist_anchors"] == exp_anchors
        assert (
            plan_80["datamix_and_zero_vram_dpo"]["rlvrbench_datamix_oracle"]["recipe_audit_action"]
            == "APPROVE_RLVR_SFT_DPO_RECIPE"
        )
        assert (
            plan_80["pathology_guards"]["rlvrbench_pathology_oracle"]["pathology_triage_action"]
            == "CERTIFY_CLEAN_TRAINING_AND_EVAL_HARNESS"
        )
        rec_80 = plan_80["hardware_physics"]["recommended_tier_for_target_gpu"]
        assert rec_80 is not None and "35b" in rec_80["base_checkpoint"].lower()
        assert rec_80["rlvrbench_physics_oracle"]["hardware_config_action"] == "LAUNCH_VERIFIED_LOCAL_TRAIN_CONFIG"
        assert rec_80["vram_savings_breakdown_gb"]["disable_adapter_zero_vram_dpo_saved_gb"] == 36.75

        # Also test 24 GB Colab L4 hardware routing (35B must not fit 24 GB; 7B-VL or 4B must be selected)
        plan_24 = generate_acceleration_plan(suite_slug=slug, gpu_vram_gb=24.0, cycle=1)
        rec_24 = plan_24["hardware_physics"]["recommended_tier_for_target_gpu"]
        assert rec_24 is not None and "35b" not in rec_24["base_checkpoint"].lower()
        assert rec_24["rlvrbench_physics_oracle"]["fits_within_88pct_headroom"] is True

        verified_summaries.append(
            {
                "slug": slug,
                "tasks": plan_80["target_suite"]["total_frozen_tasks"],
                "stress_seed_c1": exp_stress_c1,
                "anchors_14pct": exp_anchors,
                "h100_80gb_tier": rec_80["alias"],
                "h100_80gb_peak_gb": rec_80["rlvrbench_physics_oracle"]["estimated_peak_memory_gb"],
                "l4_24gb_tier": rec_24["alias"],
                "l4_24gb_peak_gb": rec_24["rlvrbench_physics_oracle"]["estimated_peak_memory_gb"],
            }
        )

    # 3. Verify warm Cycle-2 eval-driven pillar boost (0.35 floor for <=2% err, 1.0 + 3.0 * err boost otherwise)
    with tempfile.TemporaryDirectory() as td:
        mock_eval = Path(td) / "wmsbench_eval_v1.json"
        mock_eval.write_text(
            json.dumps(
                {
                    "overall": {"passed": 1020, "total": 1060, "pct": 96.23},
                    "critical_safety_violations": 0,
                    "generalist_delta_pct": -0.35,
                    "interleaved_abba_passes": 5,
                    "latency_ms": {"p50": 148.4},
                    "by_pillar": {
                        "wmsbench_edi_custody": {"passed": 495, "total": 500},
                        "wmsbench_tihi_dimweight": {"passed": 198, "total": 200},
                        "wmsbench_slotting_otif": {"passed": 152, "total": 160},
                        "wmsbench_vision_timeline": {"passed": 108, "total": 120},
                        "wmsbench_compositional_dag": {"passed": 67, "total": 80},
                    },
                }
            ),
            encoding="utf-8",
        )
        plan_c2 = generate_acceleration_plan(
            suite_slug="wmsbench",
            eval_json_path=str(mock_eval),
            gpu_vram_gb=120.0,
            champion_score_pct=92.0,
        )
        pw = plan_c2["monotonic_rsi_5gate_plan"]["pillar_weights"]
        assert plan_c2["lockbox_and_seed_isolation"]["cycle"] == 2
        assert plan_c2["lockbox_and_seed_isolation"]["stress_seed"] == 21100000 + 90000 + 2 * 197
        # 5/500 = 1.0% <= 2% -> 0.35 floor; 2/200 = 1.0% <= 2% -> 0.35 floor
        assert pw["wmsbench_edi_custody"] == 0.35
        assert pw["wmsbench_tihi_dimweight"] == 0.35
        # 8/160 = 5.0% -> 1.0 + 0.15 = 1.15; 12/120 = 10.0% -> 1.3; 13/80 = 16.25% -> 1.488
        assert pw["wmsbench_slotting_otif"] == 1.15
        assert pw["wmsbench_vision_timeline"] == 1.3
        assert pw["wmsbench_compositional_dag"] == 1.488
        assert (
            plan_c2["monotonic_rsi_5gate_plan"]["rlvrbench_5gate_oracle"]["rsi_gate_decision"]
            == "PROMOTE_CHALLENGER_AND_SIGN_ED25519"
        )

        # Verify CSVR > 0 triggers immediate rollback gate
        mock_csvr = Path(td) / "deadfall_csvr_fail.json"
        mock_csvr.write_text(
            json.dumps(
                {
                    "overall": {"passed": 510, "total": 520, "pct": 98.08},
                    "critical_safety_violations": 1,
                    "generalist_delta_pct": 0.2,
                }
            ),
            encoding="utf-8",
        )
        plan_rollback = generate_acceleration_plan(
            suite_slug="deadfallbench",
            eval_json_path=str(mock_csvr),
            gpu_vram_gb=80.0,
            champion_score_pct=94.0,
        )
        assert (
            plan_rollback["monotonic_rsi_5gate_plan"]["rlvrbench_5gate_oracle"]["rsi_gate_decision"]
            == "ROLLBACK_SAFETY_OR_GENERALIST_REGRESSION"
        )
        assert plan_rollback["monotonic_rsi_5gate_plan"]["rlvrbench_5gate_oracle"]["promote_challenger"] is False

    report = {
        "self_test": "PASSED",
        "suites_verified": verified_summaries,
        "warm_cycle2_pillar_boost_verified": True,
        "csvr_rollback_gate_verified": True,
        "forbidden_strings_detected": 0,
    }
    out_txt = json.dumps(report, indent=2)
    assert_zero_forbidden_strings(out_txt, "SELF_TEST_REPORT")
    print(out_txt)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Ratchet (RLVRBench Stage #1) -> Downstream 9-Suite RSI Queue Accelerator CLI"
    )
    ap.add_argument("--suite-slug", default=None, help="Target suite slug (e.g. deadfallbench, drawbench, wmsbench)")
    ap.add_argument("--workspace", default=None, help="Path to target suite workspace directory")
    ap.add_argument("--eval-json", default=None, help="Optional eval result or certificate JSON for Cycle k+1 boost")
    ap.add_argument("--gpu-vram-gb", type=float, default=80.0, help="Usable target GPU/unified memory in GB")
    ap.add_argument("--cycle", type=int, default=None, help="RSI cycle index k (defaults to 1 cold, 2 with --eval-json)")
    ap.add_argument("--champion-score-pct", type=float, default=0.0, help="Incumbent champion accuracy pct")
    ap.add_argument("--synthetic-json-pct", type=float, default=0.0, help="Non-oracle synthetic JSON percentage (<=15)")
    ap.add_argument("--out-json", default=None, help="Optional path to save RATCHET_ACCELERATION_PLAN JSON")
    ap.add_argument("--self-test", action="store_true", help="Run deterministic self-test on deadfallbench, drawbench, wmsbench")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    plan = generate_acceleration_plan(
        suite_slug=args.suite_slug,
        workspace=args.workspace,
        eval_json_path=args.eval_json,
        gpu_vram_gb=args.gpu_vram_gb,
        cycle=args.cycle,
        champion_score_pct=args.champion_score_pct,
        synthetic_json_pct=args.synthetic_json_pct,
    )
    rendered = json.dumps(plan, indent=2) + "\n"
    if args.out_json:
        out_p = Path(args.out_json).expanduser().resolve()
        assert_not_hidden_lockbox_path(out_p)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
