#!/usr/bin/env python3
"""Ratchet 6-Account Colab GPU Hunter & Instant Auto-Deployer (`GUARD-RATCHET`).

Implements `colab-gpu-hunter-and-vm-caps.md` (`GUARD-20` / `colab_slot_hunter.py`) across Arjan's
Google AI Ultra account (`ar`: `efae47aa3abb117c67c4e0c2`, 2,940+ CCUs, all 4/4 slots assigned to Ratchet)
plus Ratchet's 50% share accounts (`rc` [4], `ga` [4], `pu` [2] = 14 Colab VMs total for Ratchet):
  - Enforces 4 active VMs max per Google account and 2x max per accelerator tier (`HTTP 412` on a 3rd same-tier GPU
    switches cleanly to remaining `<2` tiers instead of halting!).
  - Uses `--rotate-one-per-account` (`1` GPU tier request per open account per wave, 65s timeout) so concurrent
    `/tun/m/assign` requests never collide on the same Google account.
  - Aborts immediately on HTTP 429 / 401 / 403 / CAPTCHA / auth errors.
  - Audits `walkie compute google status --json` after every wave (`--idle 180` keep-alive).
  - Auto-deploys `Ratchet` (`v1 -> Stress Mine -> v2-Recursive`) immediately onto every newly acquired GPU:
      * `H100` / `A100` (40-80 GB) -> `Ratchet-Trainer-32B-Arjan-QLoRA` (`Qwen/Qwen3-32B`)
      * `L4` / `G4` (24 GB)        -> `Ratchet-Trainer-14B-Arjan-QLoRA` (`Qwen/Qwen3-14B`)
      * `T4` (16 GB)               -> `Ratchet-Trainer-8B-Arjan-QLoRA` (`Qwen/Qwen3-8B`)
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

WALKIE = os.path.expanduser("~/.local/bin/walkie")
STATE_DIR = Path(os.path.expanduser("~/.local/state/ratchet-gpu-hunter"))

ACCOUNTS = {
    "ar": "efae47aa3abb117c67c4e0c2",
    "rc": "cad6cc57af673832126ed5ab",
    "ga": "f5d5851fedac34f8948973a9",
    "pu": "0b4f226cc6fa3a4528b31f77",
    "ae": "464813ac4402d370e39a6705",
    "al": "5634a0a56f42c7784147993e",
}

ROTATION_ORDER = ["A100", "L4", "G4", "H100", "L4", "T4"]
ABORT_PATTERNS = ("429", "too many requests", "captcha", "verify you are human", "401", "403", "forbidden", "unauthorized")


def get_status() -> dict:
    r = subprocess.run([WALKIE, "compute", "google", "status", "--json"], capture_output=True, text=True, timeout=45)
    if r.returncode != 0:
        raise RuntimeError(f"walkie status failed: {(r.stderr or r.stdout).strip()}")
    data = json.loads(r.stdout)
    return data if isinstance(data, dict) else {"vms": data}


def vms_for_account(st: dict, tag: str, aid: str) -> list[dict]:
    vms = st.get("vms") or st.get("activeVms") or []
    out = []
    for v in vms:
        vaid = str(v.get("account_id") or v.get("accountId") or "")
        vemail = str(v.get("account_label") or v.get("account") or v.get("email") or "").lower()
        vname = str(v.get("name") or "")
        if (vaid and vaid.startswith(aid[:8])) or vemail.startswith(f"{tag}*") or f"-{tag}-" in vname:
            out.append(v)
    return out


def tier_counts(acct_vms: list[dict]) -> Counter:
    c: Counter = Counter()
    for v in acct_vms:
        g = str(v.get("accelerator") or v.get("gpu") or "").upper()
        for t in ("H100", "A100", "G4", "L4", "T4"):
            if t in g:
                c[t] += 1
                break
    return c


def classify_err(out: str) -> str:
    lo = (out or "").lower()
    for pat in ABORT_PATTERNS:
        if pat in lo:
            return f"ABORT:{pat}"
    if "412" in lo or "too_many_assignments" in lo or "too many" in lo:
        return "412_cap"
    if "503" in lo or "unavailable" in lo:
        return "503_unavailable"
    if "timeout" in lo:
        return "timeout"
    return (out.splitlines()[-1][:80] if out else "err")


def attempt_one_per_account(tag: str, aid: str, gpu: str, wave: int, slot_num: int, idle_min: int) -> dict:
    name = f"ratchet-{tag}-{gpu.lower()}-s{slot_num}w{wave % 100}"
    t0 = time.time()
    try:
        r = subprocess.run(
            [WALKIE, "compute", "google", "start", "--account", aid, "--gpu", gpu, "--name", name, "--idle", str(idle_min), "--yes"],
            capture_output=True, text=True, timeout=65,
        )
        dt = round(time.time() - t0, 1)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        return {"ok": r.returncode == 0, "acct": tag, "gpu": gpu, "name": name, "dt": dt, "out": out[-300:]}
    except subprocess.TimeoutExpired:
        return {"ok": False, "acct": tag, "gpu": gpu, "name": name, "dt": round(time.time() - t0, 1), "out": "TIMEOUT_65S"}


def deploy_ratchet_to_vm(vm_name: str, gpu_tier: str) -> bool:
    g = (gpu_tier or "T4").upper()
    if any(x in g for x in ("H100", "A100")):
        model_id, model_name, lr, steps = "Qwen/Qwen3-32B", f"Ratchet-Trainer-32B-{g}-QLoRA", "5.0e-5", "420"
    elif any(x in g for x in ("L4", "G4")):
        model_id, model_name, lr, steps = "Qwen/Qwen3-14B", f"Ratchet-Trainer-14B-{g}-QLoRA", "6.2e-5", "420"
    else:
        model_id, model_name, lr, steps = "Qwen/Qwen3-8B", "Ratchet-Trainer-8B-Arjan-QLoRA", "7.2e-5", "400"

    slug = f"hunted_{vm_name.replace('-', '_')}"
    code = f"""
import os, pathlib, shutil, subprocess, time
root = pathlib.Path('/content/work_ratchet')
if not (root / 'runner/run_ratchet_recursive_train.py').exists():
    if root.exists():
        shutil.rmtree(root)
    subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/alexcarney460-hue/rlvrbench.git', str(root)], check=True)
else:
    subprocess.run(['git', '-C', str(root), 'pull', '--ff-only'], check=False)
sup = root / 'ratchet_supervisor.py'
sup.write_text('''import os, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for pkg in ("peft", "bitsandbytes", "accelerate"):
    if subprocess.run([sys.executable, "-c", f"import {{pkg}}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft", "bitsandbytes", "accelerate"], check=False)
subprocess.call([
    sys.executable, "-u", "/content/work_ratchet/runner/run_ratchet_recursive_train.py",
    "--qlora", "--model-dir", {model_id!r}, "--model-name", {model_name!r},
    "--out-dir", "/content/work_ratchet/results/{slug}",
    "--steps", {steps!r}, "--dpo-steps", "60", "--cycle2-steps", "160",
    "--grad-accum", "4", "--lr", {lr!r}, "--done-marker", "RATCHET_COLAB_DONE"
], cwd="/content/work_ratchet")
''')
logf = open('/content/work_ratchet/ratchet_colab.log', 'a')
p = subprocess.Popen(['python3', '-u', str(sup)], cwd='/content/work_ratchet', stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, close_fds=True, start_new_session=True)
time.sleep(1.0)
print(f"DEPLOYED_OK::pid={{p.pid}} alive={{os.path.exists(f'/proc/{{p.pid}}')}} model={model_name}")
"""
    try:
        r = subprocess.run([WALKIE, "compute", "google", "exec", vm_name, "--code", code, "--timeout", "35"], capture_output=True, text=True, timeout=42)
        ok = "DEPLOYED_OK::" in (r.stdout + "\n" + r.stderr)
        print(f"  [AUTO-DEPLOY {vm_name} ({g})] ok={ok} {(r.stdout or r.stderr).splitlines()[-1] if (r.stdout or r.stderr) else ''}", flush=True)
        return ok
    except Exception as exc:
        print(f"  [AUTO-DEPLOY {vm_name} ERROR] {exc}", flush=True)
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accounts", default="ar,rc,ga,pu,ae,al")
    ap.add_argument("--waves", type=int, default=240, help="Number of hunting waves (with --pause-s 25s = ~100 min persistent daemon)")
    ap.add_argument("--pause-s", type=float, default=25.0, help="Polite pause between rotated 1-per-account waves")
    ap.add_argument("--full-sleep-s", type=float, default=120.0, help="Sleep interval when all accounts are 4/4 full in --daemon mode")
    ap.add_argument("--idle-min", type=int, default=180)
    ap.add_argument("--daemon", action="store_true", help="Keep guarding 4/4 slots per account across job lifetimes")
    ap.add_argument("--auto-deploy", action="store_true", default=True)
    args = ap.parse_args()

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    tags = [x.strip().lower() for x in args.accounts.split(",") if x.strip() in ACCOUNTS]

    st0 = get_status()
    known_vms = {str(v.get("name") or v.get("endpoint")) for v in (st0.get("vms") or st0.get("activeVms") or [])}
    blocked_tiers: dict[str, set[str]] = {t: set() for t in tags}

    wave = 0
    while wave < args.waves or args.daemon:
        wave += 1
        try:
            st = get_status()
        except Exception as exc:
            print(f"[GUARD-RATCHET wave {wave}] transient status error: {exc}", flush=True)
            time.sleep(args.pause_s)
            continue

        jobs: list[tuple[str, str, str, int]] = []
        for t in tags:
            aid = ACCOUNTS[t]
            avms = vms_for_account(st, t, aid)
            if len(avms) >= 4:
                blocked_tiers[t].clear()
                continue
            tc = tier_counts(avms)
            eligible = [g for g in ROTATION_ORDER if tc[g] < 2 and g not in blocked_tiers[t]]
            if not eligible:
                blocked_tiers[t].clear()
                eligible = [g for g in ROTATION_ORDER if tc[g] < 2]
            if eligible:
                chosen_gpu = eligible[(wave - 1) % len(eligible)]
                jobs.append((t, aid, chosen_gpu, len(avms) + 1))

        if not jobs:
            if not args.daemon:
                print(f"[GUARD-RATCHET] All accounts {tags} at 4/4 VMs! Exiting.", flush=True)
                return 0
            time.sleep(args.full_sleep_s)
            continue

        print(f"[GUARD-RATCHET wave {wave}] rotated 1-per-account probe: {[(j[0], j[2], f'slot#{j[3]}/4') for j in jobs]}", flush=True)
        abort_hit = None
        with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
            futs = [ex.submit(attempt_one_per_account, t, aid, g, wave, snum, args.idle_min) for t, aid, g, snum in jobs]
            for f in as_completed(futs):
                res = f.result()
                if res["ok"]:
                    print(f"  [WIN!] {res['acct']} acquired {res['gpu']} -> {res['name']} in {res['dt']}s", flush=True)
                else:
                    ec = classify_err(res["out"])
                    print(f"  [WAIT] {res['acct']} {res['gpu']} ({res['dt']}s) -> {ec}", flush=True)
                    if ec == "412_cap":
                        blocked_tiers[res["acct"]].add(res["gpu"])
                    if ec.startswith("ABORT:"):
                        abort_hit = res

        st_after = get_status()
        for v in (st_after.get("vms") or st_after.get("activeVms") or []):
            vname = str(v.get("name") or v.get("endpoint"))
            vgpu = str(v.get("accelerator") or v.get("gpu") or "T4")
            if vname not in known_vms:
                known_vms.add(vname)
                print(f"  [NEW VM AUDIT] {vname} ({vgpu}) on {v.get('account_label') or v.get('account')}", flush=True)
                if args.auto_deploy and vname.startswith("ratchet-"):
                    deploy_ratchet_to_vm(vname, vgpu)
                    (STATE_DIR / "acquired_vms.jsonl").open("a", encoding="utf-8").write(
                        json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "name": vname, "gpu": vgpu, "wave": wave}) + "\n"
                    )

        if abort_hit is not None:
            print(f"[GUARD-RATCHET ABORT] {abort_hit}", flush=True)
            return 2

        time.sleep(args.pause_s)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
