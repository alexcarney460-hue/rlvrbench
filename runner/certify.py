#!/usr/bin/env python3
"""RLVRBench Suite — OpenSSL Ed25519 Certificate Authority & Printable HTML Audit Report."""
from __future__ import annotations
import argparse, base64, hashlib, html, json, os, subprocess, tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PRIV_KEY = Path(os.path.expanduser("~/keys/rlvrbench-signing.pem"))
DEFAULT_PUB_KEY = ROOT / "keys/rlvrbench_ed25519.pub.pem"

def _js_safe_nums(x):
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, float) and x.is_integer():
        return int(x)
    if isinstance(x, dict):
        return {k: _js_safe_nums(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_js_safe_nums(v) for v in x]
    return x

def canonical_bytes(p: dict) -> bytes:
    return json.dumps(p, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

def key_fingerprint(pub: Path) -> str:
    return "ed25519:" + hashlib.sha256(pub.read_bytes()).hexdigest()[:16]

def ensure_keys(priv: Path = DEFAULT_PRIV_KEY, pub: Path = DEFAULT_PUB_KEY) -> tuple[Path, Path]:
    priv.parent.mkdir(parents=True, exist_ok=True); pub.parent.mkdir(parents=True, exist_ok=True)
    if not priv.exists():
        subprocess.run(["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(priv)], check=True, capture_output=True)
        os.chmod(priv, 0o600)
    if not pub.exists():
        subprocess.run(["openssl", "pkey", "-in", str(priv), "-pubout", "-out", str(pub)], check=True, capture_output=True)
        os.chmod(pub, 0o644)
    return priv, pub

def sign_bytes(data: bytes, priv: Path) -> str:
    with tempfile.TemporaryDirectory() as td:
        m, s = Path(td)/"m.bin", Path(td)/"s.sig"
        m.write_bytes(data)
        subprocess.run(["openssl", "pkeyutl", "-sign", "-inkey", str(priv), "-rawin", "-in", str(m), "-out", str(s)], check=True, capture_output=True)
        return base64.b64encode(s.read_bytes()).decode("ascii")

def verify_certificate_dict(cert: dict, pub: Path = DEFAULT_PUB_KEY) -> tuple[bool, str]:
    if not isinstance(cert, dict) or "payload" not in cert or "proof" not in cert:
        return False, "Malformed certificate"
    raw = canonical_bytes(cert["payload"])
    if hashlib.sha256(raw).hexdigest() != cert["proof"].get("payload_sha256"):
        return False, "Payload SHA-256 mismatch"
    try:
        sig = base64.b64decode(cert["proof"]["signature_b64"], validate=True)
    except Exception:
        return False, "Invalid base64 signature"
    with tempfile.TemporaryDirectory() as td:
        m, s = Path(td)/"m.bin", Path(td)/"s.sig"
        m.write_bytes(raw); s.write_bytes(sig)
        r = subprocess.run(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", str(pub), "-rawin", "-in", str(m), "-sigfile", str(s)], capture_output=True)
        return (r.returncode == 0), ("VALID Ed25519 Certificate" if r.returncode == 0 else "Invalid signature")

def build_certificate(res: dict, split: str, tier: str, org: str, priv: Path, pub: Path) -> dict:
    ov = res["overall"]; cv = int(res.get("critical_safety_violations", 0))
    badge = "SUPER-PLATINUM CERTIFIED" if (ov["pct"] >= 95.0 and cv == 0) else ("PLATINUM CERTIFIED" if (ov["pct"] >= 90.0 and cv == 0) else "AUDIT RECORDED")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cid = "RLVR-V1-" + hashlib.sha256(f"{res['model']}|{split}|{ov['passed']}|{now}".encode()).hexdigest()[:12].upper()
    hid_p = ROOT / "hidden_eval_v1/rlvrbench_hidden_eval_v1.jsonl"
    lsha = hashlib.sha256(hid_p.read_bytes()).hexdigest() if hid_p.exists() else "pinned"
    payload = {
        "certificate_id": cid, "issued_at_utc": now, "issuer": "RLVRBench Suite Authority",
        "benchmark": "RLVRBench Suite", "audit_tier": tier, "organization": org,
        "model_evaluated": res["model"],
        "evaluation_split": {"name": split, "lockbox_sha256": lsha, "tasks_evaluated": ov["total"]},
        "certification_status": {"badge": badge},
        "headline_metrics": {"passed": ov["passed"], "total": ov["total"], "accuracy_pct": ov["pct"], "critical_safety_violations": cv},
        "by_pillar": res.get("by_pillar", {}),
    }
    payload = _js_safe_nums(payload)
    raw = canonical_bytes(payload)
    return {"payload": payload, "proof": {"algorithm": "Ed25519", "payload_sha256": hashlib.sha256(raw).hexdigest(), "public_key_fingerprint": key_fingerprint(pub), "signature_b64": sign_bytes(raw, priv)}}

def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-keys")
    ps = sub.add_parser("sign"); ps.add_argument("--result", required=True); ps.add_argument("--split", default="hidden_840"); ps.add_argument("--tier", default="enterprise"); ps.add_argument("--org", default="RLVRBench Suite Labs"); ps.add_argument("--out-dir", default=str(ROOT/"certificates"))
    pv = sub.add_parser("verify"); pv.add_argument("--cert", required=True)
    args = ap.parse_args()
    priv, pub = ensure_keys()
    if args.cmd == "init-keys":
        print(key_fingerprint(pub)); return 0
    if args.cmd == "sign":
        res = json.loads(Path(args.result).read_text(encoding="utf-8"))
        cert = build_certificate(res, args.split, args.tier, args.org, priv, pub)
        cid = cert["payload"]["certificate_id"]
        od = Path(args.out_dir); od.mkdir(parents=True, exist_ok=True)
        (od / f"{cid}.cert.json").write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
        (od / f"{cid}.report.html").write_text(f"<html><body><h1>{html.escape(cid)} — {html.escape(cert['payload']['certification_status']['badge'])}</h1><p>Model: {html.escape(res['model'])} · Score: {res['overall']['pct']}% · CSVR: {res['critical_safety_violations']}</p></body></html>", encoding="utf-8")
        print(od / f"{cid}.cert.json"); return 0
    if args.cmd == "verify":
        ok, msg = verify_certificate_dict(json.loads(Path(args.cert).read_text(encoding="utf-8")), pub)
        print(msg); return 0 if ok else 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
