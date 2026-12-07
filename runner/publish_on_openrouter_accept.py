#!/usr/bin/env python3
"""Publishes Certified Ratchet (RLVRBench Local AI & Monotonic RSI Suite) Champion Upon OpenRouter Provider Acceptance."""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KIT_ROOT = Path("/Users/alexcarney/workspace/benchmark-publish-kit")
SLUG = "rlvrbench"
MODEL_ID = "ratchet/trainer-35b-a3b"

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--cert', required=True, help='Signed SUPER-PLATINUM / PLATINUM .cert.json')
    ap.add_argument('--hf-id', default='', help='FORBIDDEN (closed-weights policy): must always remain empty')
    ap.add_argument('--deploy-live', action='store_true')
    args = ap.parse_args()
    if args.hf_id.strip():
        raise RuntimeError('REFUSED: Ratchet models are 100% proprietary closed-weights (Alex standing rule 2026-12-07). Never attach or publish a HuggingFace weights ID!')
    # 1. Cryptographically verify Ed25519 certificate + 0 CSVR before publishing!
    subprocess.run([sys.executable, str(ROOT / 'runner/certify.py'), 'verify', '--cert', args.cert], check=True)
    cert = json.loads(Path(args.cert).read_text(encoding='utf-8'))
    hm = cert['payload']['headline_metrics']
    if int(hm.get('critical_safety_violations', 0)) != 0:
        raise RuntimeError('REFUSED: Cannot publish a model with >0 CSVR violations to OpenRouter!')
    # 2. Stamp certified score + cert ID into Vercel OpenRouter Schema 2.4 v1/models.json (strictly closed-weights: hugging_face_id = "")
    v_models_p = KIT_ROOT / 'dist' / SLUG / 'vercel_app/public/v1/models.json'
    if v_models_p.exists():
        mobj = json.loads(v_models_p.read_text(encoding='utf-8'))
        mobj['data'][0]['hugging_face_id'] = ""
        mobj['data'][0]['description'] = (
            f"Certified {cert['payload']['certification_status']['badge']} ({hm['accuracy_pct']:.2f}%, 0.00% CSVR, "
            f"cert {cert['payload']['certificate_id']}) on the 5-Module, 2,520-task {cert['payload']['benchmark']}."
        )
        v_models_p.write_text(json.dumps(mobj, indent=2) + '\n', encoding='utf-8')
    if args.deploy_live:
        subprocess.run(['vercel', 'deploy', '--prod', '--yes', '--name', f'{SLUG}-portal'], cwd=str(KIT_ROOT / 'dist' / SLUG / 'vercel_app'), check=True)
        subprocess.run([sys.executable, str(KIT_ROOT / 'rsi_engine/perpetual_rsi_orchestrator.py'), 'mark-openrouter-live', '--slug', SLUG], check=True)
    print(f'[OPENROUTER CUTOVER READY] {MODEL_ID} verified ({cert["payload"]["certificate_id"]})')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
