#!/usr/bin/env python3
"""RLVRBench Suite — Self-Serve Commercial Evaluation Portal, Stripe + x402 Revenue Engine & Verifier."""
from __future__ import annotations
import argparse, hashlib, json, sys, urllib.parse
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from runner import certify

BLOCKED = ("anthropic", "claude", "fable", "sonnet", "haiku", "opus")
SKU_CATALOG = {
  "dev_free": {
    "name": "Public Apache-2.0 Dev Suite (All 5 RLVR, Local AI & RSI Modules \u00b7 400 Tasks)",
    "price_usd": 0,
    "billing": "free_apache2",
    "split": "public_dev_400"
  },
  "vram_physics_500": {
    "name": "Module 1 (Local/Cloud VRAM Physics & MoE/PEFT Surgery) Sealed 500-Task Audit",
    "price_usd": 699,
    "billing": "one_time",
    "split": "physics_hidden_500"
  },
  "datamix_pathology_360": {
    "name": "Modules 2+3 (Zero-VRAM DPO, DataMix & TG-24/GDN Pathology) Sealed Audit",
    "price_usd": 899,
    "billing": "one_time",
    "split": "datamix_hidden_360"
  },
  "vision_telemetry_120": {
    "name": "Module 4 (Multimodal Training Telemetry & Checkpoint Selection) Sealed Audit",
    "price_usd": 899,
    "billing": "one_time",
    "split": "vision_hidden_120"
  },
  "pro_sealed_840": {
    "name": "Full 5-Module RLVRBench Sealed 1,060-Task AI R&D Certification",
    "price_usd": 1499,
    "billing": "one_time",
    "split": "hidden_1060"
  },
  "ci_gate_monthly": {
    "name": "Continuous AI Lab Post-Training & Monotonic RSI Regression Gate",
    "price_usd": 1999,
    "billing": "monthly",
    "split": "hidden_1060"
  },
  "enterprise_rlvr_license": {
    "name": "Enterprise AI Lab Bake-Off & RLVRGym Post-Training Corpus License",
    "price_usd": 25000,
    "billing": "annual_license",
    "split": "full_suite_plus_rlvrgym"
  }
}

def sha_f(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): return
    def _json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj, indent=2).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)

    def do_GET(self) -> None:
        p = urllib.parse.urlparse(self.path).path
        if p == "/api/health":
            self._json(HTTPStatus.OK, {
                "status": "ok", "benchmark": "RLVRBench Suite v1.0.0-frozen",
                "payment_rails": ["stripe_checkout_staged", "x402_usdc_quote_staged"],
                "dev_sha256": sha_f(ROOT / "public_dev_v1/rlvrbench_public_dev_v1.jsonl"),
                "hidden_sha256": sha_f(ROOT / "hidden_eval_v1/rlvrbench_hidden_eval_v1.jsonl"),
                "ed25519_fingerprint": certify.key_fingerprint(certify.DEFAULT_PUB_KEY) if certify.DEFAULT_PUB_KEY.exists() else None,
            }); return
        if p == "/api/skus":
            self._json(HTTPStatus.OK, {"benchmark": "RLVRBench Suite", "skus": SKU_CATALOG}); return
        if p == "/api/dev-download":
            raw = (ROOT / "public_dev_v1/rlvrbench_public_dev_v1.jsonl").read_bytes()
            self.send_response(HTTPStatus.OK); self.send_header("Content-Type", "application/x-ndjson"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw); return
        if p == "/api/sample-cert":
            priv, pub = certify.ensure_keys()
            demo = {"model": "RLVRBench Suite-Demo-Oracle", "overall": {"passed": 840, "total": 840, "pct": 100.0}, "critical_safety_violations": 0, "by_pillar": {}}
            self._json(HTTPStatus.OK, certify.build_certificate(demo, "hidden_840", "enterprise", "RLVRBench Suite Demo", priv, pub)); return
        if p in ("/", "/index.html"):
            raw = (ROOT / "web/index.html").read_bytes()
            self.send_response(HTTPStatus.OK); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw); return
        self._json(HTTPStatus.NOT_FOUND, {"error": p})

    def do_POST(self) -> None:
        p = urllib.parse.urlparse(self.path).path
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode("utf-8")) if 0 < n <= 2_000_000 else {}
        if p == "/api/verify-cert":
            ok, msg = certify.verify_certificate_dict(body.get("certificate", body))
            self._json(HTTPStatus.OK, {"valid": ok, "message": msg}); return
        if p == "/api/submit-eval":
            org = str(body.get("organization") or "").strip()
            mdl = str(body.get("model_id") or "").strip()
            url = str(body.get("base_url") or "").strip()
            sku_k = str(body.get("sku") or "pro_sealed_840").strip()
            if sku_k not in SKU_CATALOG or not org or not mdl:
                self._json(HTTPStatus.BAD_REQUEST, {"error": "Missing required fields"}); return
            if any(b in f"{url} {mdl}".lower() for b in BLOCKED):
                self._json(HTTPStatus.BAD_REQUEST, {"error": "Anthropic/Claude prohibited", "code": "POLICY_PROVIDER_BLOCKED"}); return
            sku = SKU_CATALOG[sku_k]
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            oid = "RLVR-V1-ORD-" + hashlib.sha256(f"{org}|{mdl}|{sku_k}|{now}".encode()).hexdigest()[:8].upper()
            order = {
                "order_id": oid, "created_at_utc": now, "mode": "LOCAL_STAGING_NO_LIVE_CHARGE",
                "organization": org, "model_id": mdl, "base_url": url, "sku": sku_k, "sku_details": sku,
                "stripe_checkout_stub": {"currency": "usd", "amount_cents": int(sku["price_usd"])*100, "product_name": f"RLVRBench Suite — {sku['name']}"},
                "x402_payment_quote": {"protocol": "x402-v1", "asset": "USDC", "amount_usdc": f"{sku['price_usd']:.2f}", "settlement_memo": f"rlvrbench:{oid}"},
            }
            (ROOT / "staged_orders" / f"{oid}.json").write_text(json.dumps(order, indent=2) + "\n", encoding="utf-8")
            self._json(HTTPStatus.CREATED, order); return
        self._json(HTTPStatus.NOT_FOUND, {"error": p})

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8797)
    args = ap.parse_args(); certify.ensure_keys()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    finally: srv.server_close()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
