#!/usr/bin/env python3
"""Zero-Mac-SSD Direct Streamer: Modal Volume `ratchet-champions-vol` -> `spark-0e86:/home/alex/rlvrbench-archive/champions/`.

Uses a CPU-only (`gpu=None`, ~$0.001 free credit, `$0.00` billed via `~/bin/modal-arjan`) Modal reader
to tar+gzip each champion's `SUMMARY.json`, `champion_eval_pub.json`, `abba_generalist_cert.json`, and `adapter/`
in memory and pipe the byte stream directly over SSH into `spark-0e86` without writing any checkpoint bytes to Mac SSD.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import subprocess
import tarfile
import modal

app = modal.App("ratchet-vol-to-spark-streamer")
vol = modal.Volume.from_name("ratchet-champions-vol", create_if_missing=False)


@app.function(cpu=2.0, timeout=300, volumes={"/vol": vol})
def pack_champion_tar_gz(slug: str) -> tuple[str, bytes, dict]:
    vol.reload()
    d = Path(f"/vol/{slug}")
    if not d.exists():
        return slug, b"", {"error": "missing"}
    summary = {}
    if (d / "SUMMARY.json").exists():
        summary = json.loads((d / "SUMMARY.json").read_text(encoding="utf-8"))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for fname in (
            "SUMMARY.json",
            "champion_eval_pub.json",
            "champion_eval_dev.json",
            "abba_generalist_cert.json",
            "RATCHET_SUPERPLATINUM_DONE",
            "RATCHET_V4_TRAIN_DONE",
            "RATCHET_VL_TELEMETRY_DONE",
        ):
            fp = d / fname
            if fp.exists():
                tf.add(str(fp), arcname=f"{slug}/{fname}")
        ad = d / "adapter"
        if not ad.exists() and (d / "adapter_v1").exists():
            ad = d / "adapter_v1"
        if ad.exists():
            tf.add(str(ad), arcname=f"{slug}/adapter")
    return slug, buf.getvalue(), summary


@app.local_entrypoint()
def main(slugs_csv: str = "h100_ratchet_14b_v4_sp,h100_ratchet_8b_v4_sp,h100_ratchet_4b_v4_sp,h100_ratchet_1_7b_v4_sp,h100_ratchet_vl_7b_v1"):
    slugs = [s.strip() for s in slugs_csv.split(",") if s.strip()]
    archived = []
    for slug, raw_tar, summary in pack_champion_tar_gz.map(slugs):
        if not raw_tar:
            print(f"[SKIP] {slug}: not found on volume")
            continue
        mb = round(len(raw_tar) / (1024.0 * 1024.0), 2)
        p = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "spark-0e86",
                "mkdir -p /home/alex/rlvrbench-archive/champions && tar -xzf - -C /home/alex/rlvrbench-archive/champions",
            ],
            input=raw_tar,
            capture_output=True,
            timeout=120,
        )
        assert p.returncode == 0, f"SSH archive to spark-0e86 failed for {slug}: {p.stderr.decode()}"
        print(f"[ARCHIVED -> spark-0e86] {slug} ({mb} MiB streamed in RAM, 0 Mac SSD bytes)")
        archived.append({"slug": slug, "size_mib": mb, "summary": summary})
    print("ARCHIVE_RECEIPT::" + json.dumps(archived, indent=2))
