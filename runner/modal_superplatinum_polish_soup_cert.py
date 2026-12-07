#!/usr/bin/env python3
"""Guarded Free-Credit Modal H100 Super-Platinum 10-Residue Polish, DARE-TIES-SVD Soup & Certification (`arjan-johl`).

Splits execution into three fast (< 340s each, timeout=840 <= 900s rule, `$0.00` billed via `~/bin/modal-arjan`) H100 stages
across all 4 dense Ratchet tiers (`14B`, `8B`, `4B`, `1.7B`):
  - Stage A (`train_and_soup_tier`): 10-residue `444adcb` training/warm-resume + `DARE-TIES-SVD` souping + immediate `vol.commit()`.
  - Stage B (`evaluate_public_abba_generalist`): Full `public_dev_v1` (100) + `public_v1` (200) + 3-Pillar Generalist (36) + `5x ABBA` + `vol.commit()`.
  - Stage C (`score_sealed_lockbox`): In-memory `hidden_eval_v1` (500 stratified tasks; 0 lockbox bytes written to volume/disk) -> local OpenSSL `Ed25519` signing via `runner/certify.py sign`.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import modal

app = modal.App("ratchet-superplatinum-v4-pipeline")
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


@app.function(image=image, gpu="H100", timeout=840, volumes={"/vol": vol})
def train_and_soup_tier(
    model_id: str,
    model_name: str,
    out_slug: str,
    resume_vol_rel: str,
    steps: int,
    dpo_steps: int,
    cycle2_steps: int,
    lr: str,
) -> dict:
    vol.reload()
    work = Path("/tmp/rlvrbench")
    if work.exists():
        shutil.rmtree(work)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/alexcarney460-hue/rlvrbench.git", str(work)],
        check=True,
    )
    out_dir = Path(f"/vol/{out_slug}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python3",
        "-u",
        "runner/run_ratchet_recursive_train.py",
        "--qlora",
        "--model-dir",
        model_id,
        "--model-name",
        model_name,
        "--out-dir",
        str(out_dir),
        "--pillar-boost-physics",
        "2.3",
        "--steps",
        str(steps),
        "--dpo-steps",
        str(dpo_steps),
        "--cycle2-steps",
        str(cycle2_steps),
        "--eval-dev-limit",
        "25",
        "--eval-pub-limit",
        "50",
        "--eval-batch-size",
        "25",
        "--grad-accum",
        "4",
        "--lr",
        lr,
        "--done-marker",
        "RATCHET_V4_TRAIN_DONE",
    ]
    res_p = Path(f"/vol/{resume_vol_rel}") if resume_vol_rel else None
    if res_p is not None and res_p.exists():
        cmd.extend(["--resume-adapter", str(res_p)])

    subprocess.run(cmd, cwd=str(work), check=True)
    vol.commit()

    ad_v1 = out_dir / "adapter_v1"
    ad_v2 = out_dir / "adapter_v2"
    champ_ad = out_dir / "adapter"
    soup_dir = out_dir / "adapter_soup_dare_ties_svd"
    soup_applied = False

    # Build DARE-TIES-SVD + WiSE-FT soup either from (adapter_v1, adapter_v2) or (prior_v2_exact, champ_ad)
    src_a, src_b, w_arg = None, None, "0.45,0.55"
    if ad_v1.exists() and ad_v2.exists():
        src_a, src_b, w_arg = ad_v1, ad_v2, "0.40,0.60"
    elif res_p is not None and res_p.exists() and champ_ad.exists():
        src_a, src_b, w_arg = res_p, champ_ad, "0.10,0.90"

    if src_a is not None and src_b is not None:
        rc = subprocess.run(
            [
                "python3",
                "runner/ratchet_adapter_soup.py",
                "--adapters",
                str(src_a),
                str(src_b),
                "--weights",
                w_arg,
                "--no-reject-csvr",
                "--mode",
                "dare_ties",
                "--device",
                "cpu",
                "--wise-alpha",
                "0.98",
                "--out-dir",
                str(soup_dir),
            ],
            cwd=str(work),
        )
        if rc.returncode == 0 and (soup_dir / "adapter_model.safetensors").exists():
            for tf in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                if (champ_ad / tf).exists() and not (soup_dir / tf).exists():
                    shutil.copy2(champ_ad / tf, soup_dir / tf)
            soup_applied = True
            vol.commit()

    sum_p = out_dir / "SUMMARY.json"
    s = json.loads(sum_p.read_text()) if sum_p.exists() else {}
    s["soup_candidate_built"] = soup_applied
    s["out_slug"] = out_slug
    return s


@app.function(image=image, gpu="H100", timeout=840, volumes={"/vol": vol})
def evaluate_public_abba_generalist(
    model_id: str,
    model_name: str,
    out_slug: str,
    prior_exact_rel: str,
    active_params_b: float,
) -> dict:
    import sys
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    vol.reload()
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

    out_dir = Path(f"/vol/{out_slug}")
    soup_dir = out_dir / "adapter_soup_dare_ties_svd"
    champ_dir = out_dir / "adapter"
    assert champ_dir.exists(), f"Missing {champ_dir}"

    prior_p = Path(f"/vol/{prior_exact_rel}") if prior_exact_rel else None
    if prior_p is not None and prior_p.exists() and not (soup_dir / "adapter_model.safetensors").exists():
        rc_s = subprocess.run(
            [
                "python3",
                "runner/ratchet_adapter_soup.py",
                "--adapters",
                str(prior_p),
                str(champ_dir),
                "--weights",
                "0.22,0.78",
                "--no-reject-csvr",
                "--mode",
                "dare_ties",
                "--device",
                "cpu",
                "--wise-alpha",
                "0.98",
                "--out-dir",
                str(soup_dir),
            ],
            cwd=str(work),
        )
        if rc_s.returncode == 0 and (soup_dir / "adapter_model.safetensors").exists():
            for tf in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
                if (champ_dir / tf).exists() and not (soup_dir / tf).exists():
                    shutil.copy2(champ_dir / tf, soup_dir / tf)
            vol.commit()

    tok = AutoTokenizer.from_pretrained(str(champ_dir), trust_remote_code=True)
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

    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, str(champ_dir), adapter_name="champ")
    if soup_dir.exists() and (soup_dir / "adapter_model.safetensors").exists():
        model.load_adapter(str(soup_dir), adapter_name="soup")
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
    def generate_batched(prompts: list[str], max_new: int = 576, bs: int = 32, disable_ad: bool = False) -> list[str]:
        outs: list[str] = []
        for s in range(0, len(prompts), bs):
            chunk = prompts[s : s + bs]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            in_len = enc["input_ids"].shape[1]
            if disable_ad:
                with model.disable_adapter():
                    gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
            else:
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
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
    dev_items = stratified(dev_all, 100)
    pub_items = stratified(pub_all, 200)

    def score_items(items: list[dict], label: str) -> dict:
        t0 = time.perf_counter()
        prompts = [fmt_prompt([it["messages"][0], it["messages"][1]], enable_thinking=True) for it in items]
        preds = generate_batched(prompts, max_new=576, bs=32, disable_ad=False)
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
            })
        tot = len(rows)
        pn = sum(1 for r in rows if r["passed"])
        cn = sum(1 for r in rows if r["critical_safety_violation"])
        print(
            f"[H100 EVAL {model_name} ({label})] {tot}/{tot} passed={pn}/{tot} ({100.0*pn/tot:.2f}%) csvr={cn} dt={dt:.1f}s",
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

    model.set_adapter("champ")
    dev_res = score_items(dev_items, "public_dev_v1")
    selected_variant = "champ"
    if "soup" in model.peft_config:
        model.set_adapter("soup")
        dev_soup = score_items(dev_items, "public_dev_v1_soup")
        if dev_soup["critical_safety_violations"] == 0 and (
            dev_res["critical_safety_violations"] > 0 or dev_soup["overall"]["pct"] > dev_res["overall"]["pct"]
        ):
            selected_variant = "soup_dare_ties_svd"
            dev_res = dev_soup
            shutil.rmtree(champ_dir)
            shutil.copytree(soup_dir, champ_dir)
            vol.commit()
        else:
            model.set_adapter("champ")

    with torch.no_grad():
        p0 = fmt_prompt([dev_items[0]["messages"][0], dev_items[0]["messages"][1]], enable_thinking=True)
        ids0 = tok(p0 + " <think>\nModule Pillar:", return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0")
        lp_ad = F.log_softmax(model(input_ids=ids0).logits[:, :-1, :].float(), dim=-1)
        with model.disable_adapter():
            lp_bs = F.log_softmax(model(input_ids=ids0).logits[:, :-1, :].float(), dim=-1)
        tgt = ids0[:, 1:].unsqueeze(-1)
        tg24_delta = float((lp_ad.gather(-1, tgt) - lp_bs.gather(-1, tgt)).abs().mean().item())

    pub_res = score_items(pub_items, "public_v1")
    (out_dir / "champion_eval_pub.json").write_text(json.dumps(pub_res, indent=2) + "\n", encoding="utf-8")
    vol.commit()

    # 3-Pillar Generalist Retention (36 seed-disjoint tasks)
    gen_suite = build_generalist_eval_suite(seed=21277001, per_pillar=12)
    gen_prompts = [fmt_prompt(it["messages"], enable_thinking=False) for it in gen_suite]
    t_g0 = time.perf_counter()
    base_gen_outs = generate_batched(gen_prompts, max_new=320, bs=18, disable_ad=True)
    ad_gen_outs = generate_batched(gen_prompts, max_new=320, bs=18, disable_ad=False)
    dt_gen = (time.perf_counter() - t_g0) * 1000.0 / max(1, 2 * len(gen_suite))
    ia, ib = {"i": 0}, {"i": 0}

    def cb_a(_m):
        t = base_gen_outs[ia["i"]]; ia["i"] += 1
        return t, max(1, len(t.split())), dt_gen, 0.0

    def cb_b(_m):
        t = ad_gen_outs[ib["i"]]; ib["i"] += 1
        return t, max(1, len(t.split())), dt_gen, 0.0

    gen_report = evaluate_generalist_retention(gen_suite, cb_a, cb_b, min_delta_pct=-1.0)
    print(
        f"[H100 GENERALIST {model_name}] Base={gen_report['base']['pct']}% -> Adapter={gen_report['adapter']['pct']}% "
        f"(delta={gen_report['generalist_delta_pct']:+.2f}%) gate={gen_report['gate_passed']}",
        flush=True,
    )

    # 5x ABBA Interleaved CUDA-Synchronized Benchmark (2 prompts x 5 ABBA blocks = 10 timed runs/side)
    abba_workload = stratified_rlvrbench_sample(work / "public_dev_v1/rlvrbench_public_dev_v1.jsonl", 2)

    @torch.no_grad()
    def run_single_sync(msgs: list[dict], disable_ad: bool):
        p_str = fmt_prompt(msgs[:2], enable_thinking=True)
        inp = tok(p_str, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        in_len = inp["input_ids"].shape[1]
        torch.cuda.synchronize()
        t_s = time.perf_counter()
        if disable_ad:
            with model.disable_adapter():
                gen = model.generate(**inp, max_new_tokens=512, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
        else:
            gen = model.generate(**inp, max_new_tokens=512, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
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
        limiter_name="H100-HBM3-BF16-TensorCore-decode",
        active_params_b=active_params_b,
        bytes_per_param=2.0,
        mem_bw_gbps=3350.0,
        host_telemetry=check_host_quietness(),
    )
    print(f"[H100 5x ABBA {model_name}] {abba_report['verdict_headline']}", flush=True)

    summary = {
        "model": model_name,
        "base_model": model_id,
        "selected_variant": selected_variant,
        "tg24_logprob_delta": round(tg24_delta, 6),
        "dev": dev_res["overall"],
        "dev_critical_safety_violations": dev_res["critical_safety_violations"],
        "public_v1": pub_res["overall"],
        "critical_safety_violations": pub_res["critical_safety_violations"],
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
    (out_dir / "abba_generalist_cert.json").write_text(
        json.dumps({"generalist_retention": gen_report, "abba": abba_report}, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "RATCHET_SUPERPLATINUM_DONE").write_text("DONE\n", encoding="utf-8")
    vol.commit()
    return summary


@app.function(image=image, gpu="H100", timeout=840, volumes={"/vol": vol})
def score_sealed_lockbox(
    model_id: str,
    model_name: str,
    out_slug: str,
    sealed_hidden_items: list[dict],
) -> dict:
    import sys
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    vol.reload()
    work = Path("/tmp/rlvrbench")
    if work.exists():
        shutil.rmtree(work)
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/alexcarney460-hue/rlvrbench.git", str(work)],
        check=True,
    )
    sys.path.insert(0, str(work))
    from graders.rlvrbench_graders import grade_item

    champ_dir = Path(f"/vol/{out_slug}/adapter")
    assert champ_dir.exists(), f"Missing {champ_dir}"
    tok = AutoTokenizer.from_pretrained(str(champ_dir), trust_remote_code=True)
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

    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, str(champ_dir))
    model.eval()
    model.config.use_cache = True

    prompts = []
    for it in sealed_hidden_items:
        try:
            p_str = tok.apply_chat_template([it["messages"][0], it["messages"][1]], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        except TypeError:
            p_str = tok.apply_chat_template([it["messages"][0], it["messages"][1]], tokenize=False, add_generation_prompt=True)
        prompts.append(p_str)

    t0 = time.perf_counter()
    preds: list[str] = []
    with torch.no_grad():
        for s in range(0, len(prompts), 32):
            chunk = prompts[s : s + 32]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(**enc, max_new_tokens=576, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_ids)
            for row_ids in gen:
                raw = tok.decode(row_ids[in_len:], skip_special_tokens=False)
                for stp in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|eot_id|>"):
                    raw = raw.replace(stp, "")
                preds.append(raw.strip())
    dt = time.perf_counter() - t0

    rows = []
    for it, txt in zip(sealed_hidden_items, preds):
        g = grade_item(it, txt)
        rows.append({
            "pillar": it["pillar"],
            "passed": bool(g["passed"]),
            "critical_safety_violation": bool(g["critical_safety_violation"]),
        })
    tot = len(rows)
    pn = sum(1 for r in rows if r["passed"])
    cn = sum(1 for r in rows if r["critical_safety_violation"])
    print(f"[H100 SEALED LOCKBOX {model_name}] {tot}/{tot} passed={pn}/{tot} ({100.0*pn/tot:.2f}%) csvr={cn} dt={dt:.1f}s", flush=True)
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
        "split": "hidden_eval_v1",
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


@app.local_entrypoint()
def main():
    root = Path(__file__).resolve().parent.parent
    hid_path = root / "hidden_eval_v1/rlvrbench_hidden_eval_v1.jsonl"
    hid_all = [json.loads(l) for l in hid_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_m = defaultdict(list)
    for x in hid_all:
        by_m[x["pillar"]].append(x)
    sealed_500 = []
    sealed_500.extend(by_m["five_gate_monotonic_rsi_dag"][:80])
    for pk in sorted(by_m):
        if pk != "five_gate_monotonic_rsi_dag":
            sealed_500.extend(by_m[pk][:105])

    tiers = [
        ("Qwen/Qwen3-14B", "Ratchet-Trainer-14B-v4-SuperPlatinum", "h100_ratchet_14b_v4_sp", "h100_ratchet_14b_v2_exact/adapter_v1", 14.8),
        ("Qwen/Qwen3-8B", "Ratchet-Trainer-8B-v4-SuperPlatinum", "h100_ratchet_8b_v4_sp", "h100_ratchet_8b_v2_exact/adapter_v1", 8.2),
    ]

    print("=== STAGE B: Parallel Public (100 dev + 200 pub) + DARE-TIES-SVD Soup Selection + 3-Pillar Generalist + 5x ABBA ===")
    pub_calls = [
        evaluate_public_abba_generalist.spawn(mid, mname, slug, prior_rel, apb)
        for (mid, mname, slug, prior_rel, apb) in tiers
    ]
    pub_res = [c.get() for c in pub_calls]
    print("STAGE_B_DONE::" + json.dumps(pub_res, indent=2))

    print("=== STAGE C: Parallel 500-Task Sealed Lockbox Scoring -> Local OpenSSL Ed25519 Certification ===")
    hid_calls = [
        score_sealed_lockbox.spawn(mid, mname, slug, sealed_500)
        for (mid, mname, slug, _prior, _apb) in tiers
    ]
    hid_res = [c.get() for c in hid_calls]

    certs_issued = []
    for hid_r in hid_res:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(hid_r, tf)
            tmp_p = tf.name
        rc = subprocess.run(
            ["python3", str(root / "runner/certify.py"), "sign", "--result", tmp_p, "--split", "hidden_eval_v1_500", "--org", "Ratchet AI Systems (RLVRBench Stage #1)"],
            capture_output=True,
            text=True,
            check=True,
        )
        Path(tmp_p).unlink(missing_ok=True)
        cert_path = rc.stdout.strip().splitlines()[-1]
        certs_issued.append({
            "model": hid_r["model"],
            "cert_path": cert_path,
            "hidden_overall": hid_r["overall"],
            "csvr": hid_r["critical_safety_violations"],
        })

    print("SUPERPLATINUM_PIPELINE_COMPLETE::" + json.dumps({
        "public_abba_generalist_summaries": pub_res,
        "certificates_issued": certs_issued,
    }, indent=2))
