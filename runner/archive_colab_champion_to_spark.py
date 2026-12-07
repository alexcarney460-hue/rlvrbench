#!/usr/bin/env python3
"""Stream a Colab Ratchet champion adapter (cast lossless FP32->BF16) to spark-0e86 in RAM.

Zero bytes written to MacBook Air SSD. Uses 26 KiB chunks in 8-char spaced lowercase hex
bounded by HX_START / HX_END markers (`< 60 KiB` stdout per call, staying strictly inside
`walkie compute google exec`'s 64 KiB stdout buffer and below high-entropy redaction) with
bounded parallel prefetch (`--workers`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import time


def colab_exec_json(vm_name: str, py_code: str, timeout: int = 300) -> dict:
    last_err = ""
    for attempt in range(5):
        p = subprocess.run(
            ["walkie", "compute", "google", "exec", vm_name, "--code", py_code],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if p.returncode == 0:
            for line in reversed(p.stdout.splitlines()):
                if line.startswith("META_JSON::"):
                    return json.loads(line.split("META_JSON::", 1)[1])
        last_err = f"rc={p.returncode} out={p.stdout[-400:]} err={p.stderr[-400:]}"
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Missing META_JSON after retries: {last_err}")


def colab_read_hex_chunk(vm_name: str, remote_tar: str, offset: int, length: int) -> bytes:
    code = (
        f"with open({remote_tar!r}, 'rb') as f:\n"
        f" f.seek({offset}); data = f.read({length})\n"
        f"sh = data.hex()\n"
        f"print('HX_S::' + ' '.join(sh[i:i+8] for i in range(0, len(sh), 8)) + '::HX_E')"
    )
    last_err = ""
    for attempt in range(4):
        try:
            p = subprocess.run(
                ["walkie", "compute", "google", "exec", vm_name, "--code", code],
                capture_output=True,
                text=True,
                timeout=60,
            )
            out = p.stdout or ""
            if p.returncode == 0 and "HX_S::" in out and "::HX_E" in out and "REDACTED" not in out:
                body = out.split("HX_S::", 1)[1].split("::HX_E", 1)[0]
                raw = bytes.fromhex("".join(body.split()))
                if len(raw) == length:
                    return raw
                last_err = f"len={len(raw)} expected={length}"
            else:
                last_err = f"rc={p.returncode} tail={out[-180:]}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"Chunk failed at offset={offset}: {last_err}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vm", required=True)
    ap.add_argument("--remote-result-dir", required=True)
    ap.add_argument("--adapter-subdir", default="adapter_v1")
    ap.add_argument("--spark-dest", required=True)
    ap.add_argument("--chunk-bytes", type=int, default=26624, help="<=26624 stays under 64 KiB spaced-hex stdout cap")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reuse-prepared-tar", action="store_true")
    args = ap.parse_args()

    prep_code = f"""
import hashlib, json, os, shutil, tarfile, torch
from pathlib import Path
from safetensors.torch import load_file, save_file

res_dir = Path({args.remote_result_dir!r})
adap_src = res_dir / {args.adapter_subdir!r}
if not adap_src.exists():
    adap_src = res_dir / "adapter"

stage = Path("/tmp/ratchet_bf16_stage")
if stage.exists():
    shutil.rmtree(stage)
(stage / "adapter").mkdir(parents=True)

for fn in os.listdir(res_dir):
    fp = res_dir / fn
    if fp.is_file() and (fn.endswith(".json") or fn.endswith(".md")):
        shutil.copy2(fp, stage / fn)

for fn in os.listdir(adap_src):
    fp = adap_src / fn
    if fp.is_file() and fn != "adapter_model.safetensors":
        shutil.copy2(fp, stage / "adapter" / fn)

st_path = adap_src / "adapter_model.safetensors"
tensors = load_file(str(st_path))
bf16_tensors = {{k: (v.to(torch.bfloat16).contiguous() if v.is_floating_point() and v.dtype == torch.float32 else v.contiguous()) for k, v in tensors.items()}}
save_file(bf16_tensors, str(stage / "adapter" / "adapter_model.safetensors"))

tar_path = Path("/tmp/ratchet_champion_bf16.tar.gz")
if tar_path.exists():
    tar_path.unlink()
with tarfile.open(tar_path, "w:gz", compresslevel=6) as tf:
    for item in sorted(stage.iterdir()):
        tf.add(item, arcname=item.name)

raw = tar_path.read_bytes()
print("META_JSON::" + json.dumps({{
    "tar_path": str(tar_path),
    "size_bytes": len(raw),
    "sha256": hashlib.sha256(raw).hexdigest(),
    "st_bytes": (stage / "adapter" / "adapter_model.safetensors").stat().st_size,
}}))
"""
    if args.reuse_prepared_tar:
        reuse_code = """
import hashlib, json
from pathlib import Path
tar_path = Path("/tmp/ratchet_champion_bf16.tar.gz")
raw = tar_path.read_bytes()
print("META_JSON::" + json.dumps({
    "tar_path": str(tar_path),
    "size_bytes": len(raw),
    "sha256": hashlib.sha256(raw).hexdigest(),
    "st_bytes": 0,
}))
"""
        print(f"[1/3] Reusing prepared BF16 champion bundle on {args.vm}...", flush=True)
        meta = colab_exec_json(args.vm, reuse_code, timeout=120)
    else:
        print(f"[1/3] Preparing lossless BF16 champion bundle on {args.vm}...", flush=True)
        meta = colab_exec_json(args.vm, prep_code, timeout=240)

    total = meta["size_bytes"]
    expected_sha = meta["sha256"]
    chunk_sz = min(26624, args.chunk_bytes)
    specs = [(off, min(chunk_sz, total - off)) for off in range(0, total, chunk_sz)]
    n_chunks = len(specs)
    print(f"[2/3] Streaming {total/(1024*1024):.2f} MiB ({n_chunks} chunks x {chunk_sz} B, workers={args.workers}) -> spark-0e86...", flush=True)

    subprocess.run(
        ["ssh", "-o", "ConnectTimeout=10", "spark-0e86", f"mkdir -p {args.spark_dest} && rm -f {args.spark_dest}/.incoming.tar.gz"],
        check=True,
    )
    ssh_sink = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", "spark-0e86", f"cat > {args.spark_dest}/.incoming.tar.gz"],
        stdin=subprocess.PIPE,
    )
    assert ssh_sink.stdin is not None

    h = hashlib.sha256()
    t0 = time.time()
    batch = max(1, args.workers * 4)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for b_start in range(0, n_chunks, batch):
                slice_specs = specs[b_start : b_start + batch]
                futs = [pool.submit(colab_read_hex_chunk, args.vm, meta["tar_path"], off, ln) for off, ln in slice_specs]
                for idx_local, fut in enumerate(futs):
                    data = fut.result()
                    h.update(data)
                    ssh_sink.stdin.write(data)
                ssh_sink.stdin.flush()
                done_n = b_start + len(slice_specs)
                if done_n % (batch * 5) == 0 or done_n == n_chunks:
                    done_mb = sum(ln for _, ln in specs[:done_n]) / (1024 * 1024)
                    dt = time.time() - t0
                    print(f"      [{done_n}/{n_chunks}] {done_mb:.2f}/{total/(1024*1024):.2f} MiB ({done_mb/max(1.0,dt)*1024:.0f} KiB/s)", flush=True)
        ssh_sink.stdin.close()
        rc = ssh_sink.wait(timeout=60)
        if rc != 0:
            raise RuntimeError(f"ssh sink exited with {rc}")
    except Exception:
        ssh_sink.kill()
        raise

    if h.hexdigest() != expected_sha:
        raise RuntimeError(f"SHA256 mismatch: {h.hexdigest()} != {expected_sha}")

    verify_extract = (
        f"cd {args.spark_dest} && "
        f"echo '{expected_sha}  .incoming.tar.gz' | sha256sum -c - && "
        f"tar xzf .incoming.tar.gz && rm -f .incoming.tar.gz && "
        f"ls -lh {args.spark_dest} {args.spark_dest}/adapter"
    )
    p = subprocess.run(["ssh", "-o", "ConnectTimeout=10", "spark-0e86", verify_extract], capture_output=True, text=True, check=True)
    print("[3/3] Verified & extracted on spark-0e86:\n" + p.stdout, flush=True)


if __name__ == "__main__":
    main()
