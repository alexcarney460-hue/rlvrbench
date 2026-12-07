#!/usr/bin/env python3
"""Ratchet Apple Silicon MLX (`4B / 8B / 14B 4-bit`) — FullExactDecomp + Monotonic RSI Trainer.

Runs on `mac-mini` (`64 GB` Unified Memory) via `mlx_lm.lora` (`mask_prompt: true`):
  1. Seed-disjoint `RLVRBench` `FullExactDecomp` CoTs (`seed = 21210001`, 100% verified via `grade_item`) + 14% generalist anchors.
  2. Cycle 1 (`v1`) `mlx_lm.lora` training -> deterministic `RLVRBench` eval (`public_dev_v1`, `public_v1`, `stress_cycle1`).
  3. 0-error early stop OR Cycle 2 (`v2-Recursive`) pillar-weighted warm-resume (`1.0 + 3.0 * err_rate`) + Monotonic Ratchet Pawl Gate (`0` CSVR & `v2 >= v1`).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from generators.build_suite_v1 import build_split_items
from graders.rlvrbench_graders import compute_oracle_solution, grade_item
from private_lockbox.leaf_gate import assert_valid_gym_seed
from runner.run_ratchet_recursive_train import build_generalist_anchors, make_ratchet_cot, phash, wilson_ci_95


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


def write_mlx_yaml(
    yaml_path: Path,
    model_id: str,
    data_dir: Path,
    adapter_dir: Path,
    num_layers: int,
    rank: int,
    scale: float,
    iters: int,
    lr: float,
    resume_file: Path | None = None,
) -> None:
    warmup = max(15, int(iters * 0.08))
    end_lr = round(lr * 0.1, 8)
    lines = [
        f'model: "{model_id}"',
        "train: true",
        f'data: "{data_dir}"',
        "fine_tune_type: lora",
        f"num_layers: {num_layers}",
        "lora_parameters:",
        f"  rank: {rank}",
        f"  scale: {scale}",
        "  dropout: 0.05",
        "batch_size: 2",
        f"iters: {iters}",
        "val_batches: 6",
        f"learning_rate: {lr}",
        "lr_schedule:",
        "  name: cosine_decay",
        f"  warmup: {warmup}",
        f"  arguments: [{lr}, {iters}, {end_lr}]",
        "steps_per_report: 25",
        f"steps_per_eval: {max(50, iters // 2)}",
        f"save_every: {max(50, iters // 2)}",
        "max_seq_length: 2048",
        "grad_checkpoint: true",
        "mask_prompt: true",
        f'adapter_path: "{adapter_dir}"',
    ]
    if resume_file is not None:
        lines.append(f'resume_adapter_file: "{resume_file}"')
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-8B-4bit")
    ap.add_argument("--model-name", default="Ratchet-AppleSilicon-8B-MLX-4bit")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-layers", type=int, default=36)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=22.0)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--cycle2-iters", type=int, default=140)
    ap.add_argument("--lr", type=float, default=4.5e-5)
    ap.add_argument("--per-module-train", type=int, default=360)
    ap.add_argument("--eval-dev-limit", type=int, default=75)
    ap.add_argument("--eval-pub-limit", type=int, default=150)
    ap.add_argument("--resume-adapter", default=None, help="Optional initial adapter safetensors path for v3 Zero-CSVR polish")
    ap.add_argument("--done-marker", default="RATCHET_MLX_DONE")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args()

    dev_all = [json.loads(l) for l in (ROOT / "public_dev_v1/rlvrbench_public_dev_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pub_all = [json.loads(l) for l in (ROOT / "public_v1/rlvrbench_public_v1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    dev_eval = stratified(dev_all, args.eval_dev_limit)
    pub_eval = stratified(pub_all, args.eval_pub_limit)

    for it in dev_eval:
        assert grade_item(it, make_ratchet_cot(it))["passed"]
    if args.self_test_only:
        print(f"MLX_SELF_TEST_OK: {len(dev_eval)}/{len(dev_eval)} verified")
        return 0

    train_seed_base, stress_seed_base = 21210010, 21290200
    for r in range(10):
        assert_valid_gym_seed(train_seed_base + r)
    for r in range(5):
        assert_valid_gym_seed(stress_seed_base + r)
    forb = {phash(x) for x in dev_all + pub_all}
    per_res = max(20, args.per_module_train // 10)
    raw_train = []
    for r in range(10):
        for x in build_split_items(train_seed_base + r, f"RATCHET_MLX{r}", per_res, gym_mode=True):
            if phash(x) not in forb:
                raw_train.append(x)
                sol_x = compute_oracle_solution(x["pillar"], x["scenario_params"])
                if sol_x.get("hardware_config_action") == "REJECT_MISSING_SMALL_DENSE_MLP_LORA" or sol_x.get("rsi_gate_decision") == "REJECT_ABBA_SPEED_OR_SAMPLE_GATE":
                    raw_train.append(x)
    stress_items = []
    for r in range(5):
        for x in build_split_items(stress_seed_base + r, f"RATCHET_MLX_ST{r}", 5, gym_mode=True):
            if phash(x) not in forb:
                stress_items.append(x)
    anchors = build_generalist_anchors(train_seed_base + 77, max(24, int(round(len(raw_train) * 0.14))))

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    by_pil_rows: dict[str, list[dict]] = defaultdict(list)
    for it in raw_train:
        cot = make_ratchet_cot(it)
        assert grade_item(it, cot)["passed"]
        by_pil_rows[it["pillar"]].append({"messages": [it["messages"][0], it["messages"][1], {"role": "assistant", "content": cot}]})
    for a in anchors:
        by_pil_rows["generalist_anchor"].append({"messages": a["messages"]})

    def build_data_dir(ddir: Path, weights: dict[str, float], total_rows: int, seed: int) -> None:
        ddir.mkdir(parents=True, exist_ok=True)
        rng = random.Random(seed)
        keys = sorted(by_pil_rows.keys())
        w = [weights.get(k, 1.0) for k in keys]
        sampled = []
        for _ in range(total_rows):
            pk = rng.choices(keys, weights=w, k=1)[0]
            sampled.append(rng.choice(by_pil_rows[pk]))
        valid = [ rng.choice(by_pil_rows[k]) for k in keys for _ in range(6) ]
        (ddir / "train.jsonl").write_text("\n".join(json.dumps(r) for r in sampled) + "\n", encoding="utf-8")
        (ddir / "valid.jsonl").write_text("\n".join(json.dumps(r) for r in valid) + "\n", encoding="utf-8")

    data_v1 = out_dir / "data_v1"
    ad_v1 = out_dir / "adapters_v1"
    yaml_v1 = out_dir / "lora_v1.yaml"
    init_w = {k: 1.0 for k in by_pil_rows}
    if "vram_kv_lora_hardware_physics" in init_w:
        init_w["vram_kv_lora_hardware_physics"] = 2.2
    if "rlvr_zero_vram_dpo_and_datamix" in init_w:
        init_w["rlvr_zero_vram_dpo_and_datamix"] = 1.45
    build_data_dir(data_v1, init_w, max(900, args.iters * 3), 8801)
    res_p = Path(args.resume_adapter) if args.resume_adapter else None
    write_mlx_yaml(yaml_v1, args.model, data_v1, ad_v1, args.num_layers, args.rank, args.scale, args.iters, args.lr, resume_file=res_p)

    print(f"[{args.model_name}] Launching Cycle 1 MLX LoRA ({args.iters} iters)...", flush=True)
    subprocess.run([sys.executable, "-m", "mlx_lm.lora", "-c", str(yaml_v1)], check=True)

    from mlx_lm import generate, load

    def eval_mlx(adapter_dir: Path, items: list[dict], label: str) -> tuple[dict, list[dict]]:
        model, tok = load(args.model, adapter_path=str(adapter_dir))
        rows, fails, t0 = [], [], time.perf_counter()
        for idx, it in enumerate(items, 1):
            try:
                prompt = tok.apply_chat_template([it["messages"][0], it["messages"][1]], tokenize=False, add_generation_prompt=True, enable_thinking=True)
            except TypeError:
                prompt = tok.apply_chat_template([it["messages"][0], it["messages"][1]], tokenize=False, add_generation_prompt=True)
            ts = time.perf_counter()
            out_txt = generate(model, tok, prompt=prompt, max_tokens=768, verbose=False)
            if prompt.endswith("<think>") and not out_txt.lstrip().startswith("<think>"):
                out_txt = "<think>" + out_txt
            g = grade_item(it, out_txt)
            rows.append({
                "id": it["id"], "pillar": it["pillar"], "passed": bool(g["passed"]),
                "critical_safety_violation": bool(g["critical_safety_violation"]),
                "defect": g["defect"], "latency_ms": round((time.perf_counter() - ts) * 1000.0, 1),
            })
            if not g["passed"]:
                fails.append(it)
            if idx % 25 == 0 or idx == len(items):
                pn = sum(1 for r in rows if r["passed"])
                cn = sum(1 for r in rows if r["critical_safety_violation"])
                print(f"[MLX EVAL {args.model_name} ({label})] {idx}/{len(items)} passed={pn}/{idx} ({100.0*pn/idx:.2f}%) csvr={cn} dt={time.perf_counter()-t0:.0f}s", flush=True)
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
            "split": label,
            "overall": {"passed": pn, "total": tot, "pct": round(100.0 * pn / max(1, tot), 2), "wilson_95_ci": wilson_ci_95(pn, tot)},
            "critical_safety_violations": cn,
            "by_pillar": by_p,
        }, fails

    dev_v1, _ = eval_mlx(ad_v1, dev_eval, "public_dev_v1")
    pub_v1, _ = eval_mlx(ad_v1, pub_eval, "public_v1")
    stress_v1, stress_fails = eval_mlx(ad_v1, stress_items, "stress_cycle1")
    (out_dir / "eval_v1_pub.json").write_text(json.dumps(pub_v1, indent=2) + "\n", encoding="utf-8")

    best_tag, best_dev, best_pub, best_ad = "v1", dev_v1, pub_v1, ad_v1
    if len(stress_fails) == 0 and pub_v1["critical_safety_violations"] == 0:
        print(f"[RATCHET MLX EARLY-STOP] 0 stress failures ({pub_v1['overall']['pct']}% pub)!", flush=True)
    elif args.cycle2_iters > 0:
        w_v2 = {"generalist_anchor": 1.2}
        for pk, st_p in stress_v1["by_pillar"].items():
            err_r = 1.0 - (st_p["passed"] / max(1, st_p["total"]))
            w_v2[pk] = 0.35 if err_r <= 0.02 else round(1.0 + 3.0 * err_r, 3)
        for fit in stress_fails:
            by_pil_rows[fit["pillar"]].append({"messages": [fit["messages"][0], fit["messages"][1], {"role": "assistant", "content": make_ratchet_cot(fit)}]})
        data_v2 = out_dir / "data_v2"
        ad_v2 = out_dir / "adapters_v2"
        yaml_v2 = out_dir / "lora_v2.yaml"
        build_data_dir(data_v2, w_v2, max(500, args.cycle2_iters * 3), 8802)
        write_mlx_yaml(yaml_v2, args.model, data_v2, ad_v2, args.num_layers, args.rank, args.scale, args.cycle2_iters, round(args.lr * 0.45, 7), resume_file=ad_v1 / "adapters.safetensors")
        print(f"[RATCHET MLX RSI v1->v2] weights={w_v2}", flush=True)
        subprocess.run([sys.executable, "-m", "mlx_lm.lora", "-c", str(yaml_v2)], check=True)
        dev_v2, _ = eval_mlx(ad_v2, dev_eval, "public_dev_v1_v2")
        pub_v2, _ = eval_mlx(ad_v2, pub_eval, "public_v1_v2")
        (out_dir / "eval_v2_pub.json").write_text(json.dumps(pub_v2, indent=2) + "\n", encoding="utf-8")
        if pub_v2["critical_safety_violations"] == 0 and pub_v2["overall"]["pct"] >= pub_v1["overall"]["pct"]:
            best_tag, best_dev, best_pub, best_ad = "v2", dev_v2, pub_v2, ad_v2
            print(f"[RATCHET MLX PROMOTED v2] {pub_v1['overall']['pct']}% -> {pub_v2['overall']['pct']}%", flush=True)

    final_ad = out_dir / "adapter"
    if final_ad.exists():
        shutil.rmtree(final_ad)
    shutil.copytree(best_ad, final_ad)
    summary = {
        "model": args.model_name,
        "promoted_cycle": best_tag,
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
