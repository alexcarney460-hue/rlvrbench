#!/usr/bin/env python3
"""Orchestrate in-memory sealed-lockbox (`hidden_eval_v1`), `5x ABBA`, 3-pillar Generalist,
OpenSSL `Ed25519` signing, and live `rlvrbench-portal.vercel.app` verification across owned LAN nodes.

Zero lockbox items ever touch remote disk (passed strictly over SSH stdin into RAM).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_sealed_payload(per_pillar: int = 30) -> tuple[str, str]:
    hid_all = [
        json.loads(line)
        for line in (ROOT / "hidden_eval_v1/rlvrbench_hidden_eval_v1.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if per_pillar <= 0 or per_pillar * 5 >= len(hid_all):
        return "\n".join(json.dumps(x) for x in hid_all) + "\n", f"hidden_eval_v1_{len(hid_all)}"
    by_m = defaultdict(list)
    for x in hid_all:
        by_m[x["pillar"]].append(x)
    sel = []
    for pk in sorted(by_m):
        sel.extend(by_m[pk][:per_pillar])
    return "\n".join(json.dumps(x) for x in sel) + "\n", f"hidden_eval_v1_{len(sel)}"


def sign_and_verify(res_json: dict, split_name: str, slug: str) -> dict:
    cert_dir = ROOT / "certificates"
    cert_dir.mkdir(parents=True, exist_ok=True)
    summary_path = cert_dir / f"{slug}.gate_summary.json"
    summary_path.write_text(json.dumps(res_json, indent=2) + "\n", encoding="utf-8")

    hid_r = res_json["sealed_hidden_result"]
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(hid_r, tf)
        tmp_p = tf.name

    try:
        rc = subprocess.run(
            [
                "python3",
                str(ROOT / "runner/certify.py"),
                "sign",
                "--result",
                tmp_p,
                "--split",
                split_name,
                "--org",
                "Ratchet AI Systems (RLVRBench Stage #1)",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        Path(tmp_p).unlink(missing_ok=True)

    cert_path = Path(rc.stdout.strip().splitlines()[-1])
    rv = subprocess.run(
        ["python3", str(ROOT / "runner/certify.py"), "verify", "--cert", str(cert_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    local_verify = rv.stdout.strip()

    req = urllib.request.Request(
        "https://rlvrbench-portal.vercel.app/api/verify-cert",
        data=cert_path.read_bytes(),
        headers={"Content-Type": "application/json", "User-Agent": "Ratchet-Training-Lead/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        portal_verify = json.loads(resp.read().decode("utf-8"))

    cert_doc = json.loads(cert_path.read_text(encoding="utf-8"))
    badge = cert_doc["payload"]["certification_status"]["badge"]
    cid = cert_doc["payload"]["certificate_id"]
    hm = cert_doc["payload"]["headline_metrics"]
    print(
        f"[{res_json['model']}] CERT={cid} BADGE={badge} "
        f"HIDDEN={hm['passed']}/{hm['total']} ({hm['accuracy_pct']}%, csvr={hm['critical_safety_violations']}) "
        f"GEN_DELTA={res_json['generalist_retention']['delta_pct']:+.2f}% "
        f"ABBA={res_json['abba_5x']['verdict_word']} "
        f"LOCAL={local_verify} PORTAL_VALID={portal_verify.get('valid')}",
        flush=True,
    )
    return {
        "certificate_id": cid,
        "cert_path": str(cert_path),
        "badge": badge,
        "headline_metrics": hm,
        "portal_verify": portal_verify,
    }


def run_ssh_cert(host: str, remote_cmd: str, payload_jsonl: str, split_name: str, slug: str, timeout: int = 2400) -> dict:
    import time
    print(f"=== CERTIFYING {slug} ON {host} ===", flush=True)
    p = None
    for attempt in range(3):
        p = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=6", host, remote_cmd],
            input=payload_jsonl,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        if p.returncode == 0 and "OWNED_CERT_RESULT::" in (p.stdout or ""):
            break
        if p.returncode == 255 and attempt < 2:
            print(f"  [WARN] SSH rc=255 transient blip on {host} ({slug}), retrying ({attempt+1}/3)...", flush=True)
            time.sleep(5)
            continue
        break
    assert p is not None
    tail_out = p.stdout[-2000:] if p.stdout else ""
    if p.returncode != 0 or "OWNED_CERT_RESULT::" not in p.stdout:
        sys.stderr.write(f"STDOUT TAIL:\n{tail_out}\nSTDERR TAIL:\n{(p.stderr or '')[-1500:]}\n")
        raise RuntimeError(f"Remote cert failed on {host} ({slug}) rc={p.returncode}")
    for line in p.stdout.splitlines():
        if not line.startswith("OWNED_CERT_RESULT::"):
            print("  " + line, flush=True)
    res_line = p.stdout.split("OWNED_CERT_RESULT::", 1)[1].splitlines()[0]
    res_json = json.loads(res_line)
    return sign_and_verify(res_json, split_name, slug)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["alfred", "alfred-vl7b", "alfred-4b-polish", "macmini", "macmini-14b-cert", "macmini-4b-sp", "gx10-35b", "gx10-14b", "gx10-vl7b", "asusspark-35b"], required=True)
    ap.add_argument("--per-pillar", type=int, default=0, help="0 = full hidden_eval_v1 lockbox")
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--model-name", default="")
    args = ap.parse_args()

    payload_jsonl, split_name = load_sealed_payload(args.per_pillar)

    if args.suite == "alfred":
        targets = [
            ("Qwen/Qwen3-8B", "Ratchet-Trainer-8B-v4-SuperPlatinum", "/home/garde/workspace/work_ratchet_edge/cert_adapters/h100_ratchet_8b_v4_sp/adapter", "8.2", "12"),
            ("Qwen/Qwen3-4B", "Ratchet-Edge-4B-v4-SuperPlatinum", "/home/garde/workspace/work_ratchet_edge/cert_adapters/h100_ratchet_4b_v4_sp/adapter", "4.0", "16"),
            ("Qwen/Qwen3-1.7B", "Ratchet-Edge-1.7B-QLoRA", "/home/garde/workspace/work_ratchet_edge/results/alfred-ratchet-edge-1.7b-v1/adapter", "1.7", "16"),
        ]
        for mid, mname, adir, apb, bs in targets:
            slug = mname.lower().replace("-", "_").replace(".", "_")
            rcmd = (
                f"wsl /home/garde/workspace/work_ratchet_edge/run_cert_env.sh "
                f"--model-id {mid} --model-name {mname} --adapter-dir {adir} "
                f"--active-params-b {apb} --batch-size {bs} --max-new-tokens 512 "
                f"--pub-limit 50 --stdin-sealed-jsonl "
                f"--out-summary /home/garde/workspace/work_ratchet_edge/cert_adapters/{slug}_cert_summary.json"
            )
            run_ssh_cert("alfred", rcmd, payload_jsonl, split_name, slug, timeout=1800)

    elif args.suite == "macmini":
        # 1. Certify Ratchet-AppleSilicon-8B-MLX-v3-ExactZeroCSVR (90.0%, 0 CSVRs)
        slug8 = "ratchet_applesilicon_8b_mlx_v3_exactzerocsvr"
        rcmd8 = (
            "cd /Users/nettrux/work_ratchet_mlx && "
            "/Users/nettrux/mlx-train-venv/bin/python3 -u runner/run_mlx_lockbox_and_abba.py "
            "--model-id mlx-community/Qwen3-8B-4bit "
            "--model-name Ratchet-AppleSilicon-8B-MLX-v3-ExactZeroCSVR "
            "--adapter-dir /Users/nettrux/work_ratchet_mlx/results/macmini-ratchet-8b-mlx-v3/adapter "
            "--active-params-b 8.2 --max-new-tokens 512 --pub-limit 50 --stdin-sealed-jsonl "
            f"--out-summary /Users/nettrux/work_ratchet_mlx/results/{slug8}_cert_summary.json"
        )
        run_ssh_cert("mac-mini", rcmd8, payload_jsonl, split_name, slug8, timeout=2400)

        # 2. Polish 14B-MLX with 10-residue 444adcb seed pool (110 iters) -> archive to spark-0e86 -> certify!
        print("=== POLISHING Ratchet-AppleSilicon-14B-MLX-v4-SuperPlatinum ON mac-mini (10-residue 444adcb) ===", flush=True)
        polish14 = (
            "cd /Users/nettrux/work_ratchet_mlx && "
            "/Users/nettrux/mlx-train-venv/bin/python3 -u runner/run_ratchet_mlx_recursive.py "
            "--model mlx-community/Qwen3-14B-4bit "
            "--model-name Ratchet-AppleSilicon-14B-MLX-v4-SuperPlatinum "
            "--resume-adapter /Users/nettrux/work_ratchet_mlx/results/macmini-ratchet-14b-mlx-v3/adapter/adapters.safetensors "
            "--num-layers 40 --iters 140 --cycle2-iters 60 --lr 2.4e-5 "
            "--out-dir results/macmini-ratchet-14b-mlx-v4-sp "
            "--done-marker RATCHET_14B_MLX_V4_SP_DONE"
        )
        subprocess.run(["ssh", "-o", "ConnectTimeout=10", "mac-mini", polish14], check=True, timeout=2700)
        # Stream to spark-0e86 (0 Mac SSD bytes)
        p_src = subprocess.Popen(
            ["ssh", "-o", "ConnectTimeout=10", "mac-mini", "tar czf - -C /Users/nettrux/work_ratchet_mlx/results/macmini-ratchet-14b-mlx-v4-sp ."],
            stdout=subprocess.PIPE,
        )
        subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", "spark-0e86", "mkdir -p /home/alex/rlvrbench-archive/champions/macmini-ratchet-14b-mlx-v4-sp && tar xzf - -C /home/alex/rlvrbench-archive/champions/macmini-ratchet-14b-mlx-v4-sp"],
            stdin=p_src.stdout,
            check=True,
            timeout=300,
        )
        p_src.wait()

        slug14 = "ratchet_applesilicon_14b_mlx_v4_superplatinum"
        rcmd14 = (
            "cd /Users/nettrux/work_ratchet_mlx && "
            "/Users/nettrux/mlx-train-venv/bin/python3 -u runner/run_mlx_lockbox_and_abba.py "
            "--model-id mlx-community/Qwen3-14B-4bit "
            "--model-name Ratchet-AppleSilicon-14B-MLX-v4-SuperPlatinum "
            "--adapter-dir /Users/nettrux/work_ratchet_mlx/results/macmini-ratchet-14b-mlx-v4-sp/adapter "
            "--active-params-b 14.8 --max-new-tokens 512 --pub-limit 50 --stdin-sealed-jsonl "
            f"--out-summary /Users/nettrux/work_ratchet_mlx/results/{slug14}_cert_summary.json"
        )
        run_ssh_cert("mac-mini", rcmd14, payload_jsonl, split_name, slug14, timeout=2700)

    elif args.suite == "macmini-14b-cert":
        slug14 = "ratchet_applesilicon_14b_mlx_v4_superplatinum"
        rcmd14 = (
            "cd /Users/nettrux/work_ratchet_mlx && "
            "/Users/nettrux/mlx-train-venv/bin/python3 -u runner/run_mlx_lockbox_and_abba.py "
            "--model-id mlx-community/Qwen3-14B-4bit "
            "--model-name Ratchet-AppleSilicon-14B-MLX-v4-SuperPlatinum "
            "--adapter-dir /Users/nettrux/work_ratchet_mlx/results/macmini-ratchet-14b-mlx-v4-sp/adapter "
            "--active-params-b 14.8 --max-new-tokens 512 --pub-limit 50 --stdin-sealed-jsonl "
            f"--out-summary /Users/nettrux/work_ratchet_mlx/results/{slug14}_cert_summary.json"
        )
        run_ssh_cert("mac-mini", rcmd14, payload_jsonl, split_name, slug14, timeout=3600)

    elif args.suite == "macmini-4b-sp":
        print("=== POLISHING Ratchet-Edge-4B-MLX-v2-SuperPlatinum ON mac-mini (10-residue 444adcb) ===", flush=True)
        polish4m = (
            "cd /Users/nettrux/work_ratchet_mlx && "
            "/Users/nettrux/mlx-train-venv/bin/python3 -u runner/run_ratchet_mlx_recursive.py "
            "--model mlx-community/Qwen3-4B-4bit "
            "--model-name Ratchet-Edge-4B-MLX-v2-SuperPlatinum "
            "--resume-adapter /Users/nettrux/work_ratchet_mlx/results/macmini-ratchet-4b-mlx-v1/adapter/adapters.safetensors "
            "--num-layers 36 --iters 140 --cycle2-iters 0 --lr 3.0e-5 "
            "--eval-dev-limit 50 --eval-pub-limit 50 "
            "--out-dir results/macmini-ratchet-4b-mlx-v2-sp "
            "--done-marker RATCHET_4B_MLX_V2_SP_DONE && "
            "rm -f /Users/nettrux/work_ratchet_mlx/results/macmini-ratchet-4b-mlx-v2-sp/*/0000*_adapters.safetensors"
        )
        subprocess.run(["ssh", "-o", "ConnectTimeout=10", "mac-mini", polish4m], check=True, timeout=1800)
        p_src = subprocess.Popen(
            ["ssh", "-o", "ConnectTimeout=10", "mac-mini", "tar czhf - -C /Users/nettrux/work_ratchet_mlx/results/macmini-ratchet-4b-mlx-v2-sp SUMMARY.json adapter lora_v1.yaml"],
            stdout=subprocess.PIPE,
        )
        subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", "spark-0e86", "mkdir -p /home/alex/rlvrbench-archive/champions/macmini-ratchet-4b-mlx-v2-sp && tar xzf - -C /home/alex/rlvrbench-archive/champions/macmini-ratchet-4b-mlx-v2-sp"],
            stdin=p_src.stdout,
            check=True,
            timeout=300,
        )
        p_src.wait()

        slug4m = "ratchet_edge_4b_mlx_v2_superplatinum"
        rcmd4m = (
            "cd /Users/nettrux/work_ratchet_mlx && "
            "/Users/nettrux/mlx-train-venv/bin/python3 -u runner/run_mlx_lockbox_and_abba.py "
            "--model-id mlx-community/Qwen3-4B-4bit "
            "--model-name Ratchet-Edge-4B-MLX-v2-SuperPlatinum "
            "--adapter-dir /Users/nettrux/work_ratchet_mlx/results/macmini-ratchet-4b-mlx-v2-sp/adapter "
            "--active-params-b 4.0 --max-new-tokens 512 --pub-limit 50 --stdin-sealed-jsonl "
            f"--out-summary /Users/nettrux/work_ratchet_mlx/results/{slug4m}_cert_summary.json"
        )
        run_ssh_cert("mac-mini", rcmd4m, payload_jsonl, split_name, slug4m, timeout=2400)

    elif args.suite == "gx10-35b":
        ad = args.adapter_dir or "/home/alex/fleetie-qwen4/work_ratchet_35b_gx10/results/gx10-ratchet-35b-a3b-v4-sp/adapter"
        mname = args.model_name or "Ratchet-Qwen4-35B-A3B-Trainer-v4-SuperPlatinum"
        slug = mname.lower().replace("-", "_").replace(".", "_")
        rcmd = (
            "source /home/alex/fleetie-qwen4/env.sh && "
            "cd /home/alex/fleetie-qwen4/work_ratchet_35b_gx10 && "
            "/home/alex/fleetie-qwen4/venv/bin/python -u runner/run_owned_lan_lockbox_and_abba.py "
            "--model-id /home/alex/fleetie-qwen4/models/Qwen4-35B-A3B-FP8 "
            f"--model-name {mname} --adapter-dir {ad} "
            "--no-4bit --max-gpu-mem 84GiB --max-cpu-mem 20GiB "
            "--active-params-b 3.2 --batch-size 1 --max-new-tokens 512 "
            "--mem-bw-gbps 273.0 --limiter-name GB10-Blackwell-FP8-GDN-decode "
            "--pub-limit 50 --stdin-sealed-jsonl "
            f"--out-summary /home/alex/fleetie-qwen4/work_ratchet_35b_gx10/results/{slug}_cert_summary.json"
        )
        run_ssh_cert("gx10-6163", rcmd, payload_jsonl, split_name, slug, timeout=5400)

    elif args.suite == "gx10-vl7b":
        import base64
        from runner.run_ratchet_vl_telemetry_train import render_svg_to_png_bytes

        hid_p = ROOT / "hidden_eval_v1/rlvrbench_vision_telemetry.jsonl"
        hid_items = [json.loads(l) for l in hid_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.per_pillar > 0:
            hid_items = hid_items[: args.per_pillar]
        vl_rows = []
        for it in hid_items:
            svg_p = ROOT / "hidden_eval_v1/vision_docs" / f"{it['id']}.svg"
            png_b = render_svg_to_png_bytes(svg_p.read_text(encoding="utf-8"), 640, 360)
            vl_rows.append({
                "id": it["id"],
                "pillar": it["pillar"],
                "scenario_params": it["scenario_params"],
                "messages": it["messages"],
                "png_b64": base64.b64encode(png_b).decode("ascii"),
            })
        vl_payload = "\n".join(json.dumps(x) for x in vl_rows) + "\n"
        slug = "ratchet_telemetry_vl_7b_instruct"
        rcmd = (
            "source /home/alex/fleetie-qwen4/env.sh && "
            "cd /home/alex/fleetie-qwen4/work_ratchet_35b_gx10 && "
            "/home/alex/fleetie-qwen4/venv/bin/python -u runner/run_owned_lan_vl_7b_lockbox.py "
            "--model-id Qwen/Qwen2.5-VL-7B-Instruct "
            "--model-name Ratchet-Telemetry-VL-7B-Instruct "
            "--adapter-dir /home/alex/fleetie-qwen4/work_ratchet_35b_gx10/cert_adapters/h100_ratchet_vl_7b_v1/adapter "
            "--stdin-sealed-jsonl "
            f"--out-summary /home/alex/fleetie-qwen4/work_ratchet_35b_gx10/results/{slug}_cert_summary.json"
        )
        run_ssh_cert("gx10-6163", rcmd, vl_payload, f"hidden_eval_v1_multimodal_{len(vl_rows)}", slug, timeout=3600)

    elif args.suite == "gx10-14b":
        ad = args.adapter_dir or "/home/alex/fleetie-qwen4/work_ratchet_35b_gx10/cert_adapters/h100_ratchet_14b_v4_sp/adapter"
        mname = args.model_name or "Ratchet-Trainer-14B-v4-SuperPlatinum"
        slug = mname.lower().replace("-", "_").replace(".", "_")
        rcmd = (
            "source /home/alex/fleetie-qwen4/env.sh && "
            "cd /home/alex/fleetie-qwen4/work_ratchet_35b_gx10 && "
            "/home/alex/fleetie-qwen4/venv/bin/python -u runner/run_owned_lan_lockbox_and_abba.py "
            "--model-id Qwen/Qwen3-14B "
            f"--model-name {mname} --adapter-dir {ad} "
            "--active-params-b 14.8 --batch-size 16 --max-new-tokens 512 "
            "--mem-bw-gbps 273.0 --limiter-name GB10-Blackwell-NF4-decode "
            "--pub-limit 50 --stdin-sealed-jsonl "
            f"--out-summary /home/alex/fleetie-qwen4/work_ratchet_35b_gx10/results/{slug}_cert_summary.json"
        )
        run_ssh_cert("gx10-6163", rcmd, payload_jsonl, split_name, slug, timeout=2400)

    elif args.suite == "alfred-vl7b":
        import base64
        from runner.run_ratchet_vl_telemetry_train import render_svg_to_png_bytes

        hid_p = ROOT / "hidden_eval_v1/rlvrbench_vision_telemetry.jsonl"
        hid_items = [json.loads(l) for l in hid_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.per_pillar > 0:
            hid_items = hid_items[: args.per_pillar]
        vl_rows = []
        for it in hid_items:
            svg_p = ROOT / "hidden_eval_v1/vision_docs" / f"{it['id']}.svg"
            png_b = render_svg_to_png_bytes(svg_p.read_text(encoding="utf-8"), 640, 360)
            vl_rows.append({
                "id": it["id"],
                "pillar": it["pillar"],
                "scenario_params": it["scenario_params"],
                "messages": it["messages"],
                "png_b64": base64.b64encode(png_b).decode("ascii"),
            })
        vl_payload = "\n".join(json.dumps(x) for x in vl_rows) + "\n"
        slug = "ratchet_telemetry_vl_7b_instruct"
        rcmd = (
            "wsl /home/garde/workspace/work_ratchet_edge/run_vl_cert_env.sh "
            "--model-id Qwen/Qwen2.5-VL-7B-Instruct "
            "--model-name Ratchet-Telemetry-VL-7B-Instruct "
            "--adapter-dir /home/garde/workspace/work_ratchet_edge/cert_adapters/h100_ratchet_vl_7b_v1/adapter "
            "--load-in-4bit --stdin-sealed-jsonl "
            f"--out-summary /home/garde/workspace/work_ratchet_edge/cert_adapters/{slug}_cert_summary.json"
        )
        run_ssh_cert("alfred", rcmd, vl_payload, f"hidden_eval_v1_multimodal_{len(vl_rows)}", slug, timeout=1800)

    elif args.suite == "alfred-4b-polish":
        print("=== POLISHING Ratchet-Edge-4B-v5-SuperPlatinum ON alfred (10-residue 444adcb) ===", flush=True)
        polish4 = (
            "wsl /home/garde/workspace/work_ratchet_edge/run_train_env.sh "
            "--qlora --model-dir Qwen/Qwen3-4B "
            "--model-name Ratchet-Edge-4B-v5-SuperPlatinum "
            "--resume-adapter /home/garde/workspace/work_ratchet_edge/cert_adapters/h100_ratchet_4b_v4_sp/adapter "
            "--out-dir /home/garde/workspace/work_ratchet_edge/results/alfred-ratchet-edge-4b-v5-sp "
            "--pillar-boost-physics 2.4 "
            "--steps 120 --dpo-steps 30 --cycle2-steps 0 "
            "--grad-accum 4 --lr 2.8e-5 --eval-batch-size 16 "
            "--eval-dev-limit 50 --eval-pub-limit 100 "
            "--done-marker RATCHET_4B_V5_SP_DONE"
        )
        subprocess.run(["ssh", "-o", "ConnectTimeout=10", "alfred", polish4], check=True, timeout=1800)
        p_src = subprocess.Popen(
            ["ssh", "-o", "ConnectTimeout=10", "alfred", "wsl tar czf - -C /home/garde/workspace/work_ratchet_edge/results/alfred-ratchet-edge-4b-v5-sp ."],
            stdout=subprocess.PIPE,
        )
        subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", "spark-0e86", "mkdir -p /home/alex/rlvrbench-archive/champions/alfred-ratchet-edge-4b-v5-sp && tar xzf - -C /home/alex/rlvrbench-archive/champions/alfred-ratchet-edge-4b-v5-sp"],
            stdin=p_src.stdout,
            check=True,
            timeout=300,
        )
        p_src.wait()

        slug4 = "ratchet_edge_4b_v5_superplatinum"
        rcmd4 = (
            "wsl /home/garde/workspace/work_ratchet_edge/run_cert_env.sh "
            "--model-id Qwen/Qwen3-4B --model-name Ratchet-Edge-4B-v5-SuperPlatinum "
            "--adapter-dir /home/garde/workspace/work_ratchet_edge/results/alfred-ratchet-edge-4b-v5-sp/adapter "
            "--active-params-b 4.0 --batch-size 16 --max-new-tokens 512 "
            "--pub-limit 50 --stdin-sealed-jsonl "
            f"--out-summary /home/garde/workspace/work_ratchet_edge/cert_adapters/{slug4}_cert_summary.json"
        )
        run_ssh_cert("alfred", rcmd4, payload_jsonl, split_name, slug4, timeout=1800)

    elif args.suite == "asusspark-35b":
        ad = args.adapter_dir or "/home/garde/fleetie-qwen4/work_ratchet_35b/results/gx10-ratchet-35b-a3b-v4-sp/adapter"
        mname = args.model_name or "Ratchet-Qwen4-35B-A3B-Trainer-v4-SuperPlatinum"
        slug = mname.lower().replace("-", "_").replace(".", "_")
        rcmd = (
            "wsl /home/garde/fleetie-qwen4/work_ratchet_35b/run_35b_cert_env.sh "
            "--model-id /home/garde/fleetie-qwen4/models/Qwen4-35B-A3B-FP8 "
            f"--model-name {mname} --adapter-dir {ad} "
            "--no-4bit --max-gpu-mem 68GiB --max-cpu-mem 16GiB "
            "--active-params-b 3.2 --batch-size 1 --max-new-tokens 512 "
            "--mem-bw-gbps 273.0 --limiter-name N1X-Blackwell-FP8-GDN-decode "
            "--pub-limit 50 --stdin-sealed-jsonl "
            f"--out-summary /home/garde/fleetie-qwen4/work_ratchet_35b/results/{slug}_cert_summary.json"
        )
        run_ssh_cert("asusspark", rcmd, payload_jsonl, split_name, slug, timeout=7200)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
