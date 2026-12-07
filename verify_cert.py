#!/usr/bin/env python3
"""Standalone Zero-Dependency OpenSSL Ed25519 Certificate Verifier."""
import base64, hashlib, json, subprocess, sys, tempfile
from pathlib import Path

PUB_KEY = Path(__file__).resolve().parent / 'keys/rlvrbench_ed25519.pub.pem'

def verify(cert_path: str) -> int:
    cert = json.loads(Path(cert_path).read_text(encoding='utf-8'))
    payload = cert['payload']
    cbytes = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    proof = cert.get('proof', cert)
    exp_sha = proof.get('payload_sha256') or cert.get('payload_sha256')
    sig_b64 = proof.get('signature_b64') or cert.get('signature_ed25519_b64')
    if hashlib.sha256(cbytes).hexdigest() != exp_sha:
        print('INVALID: SHA-256 payload digest mismatch'); return 1
    with tempfile.TemporaryDirectory() as td:
        m, s = Path(td)/'m.bin', Path(td)/'s.sig'
        m.write_bytes(cbytes); s.write_bytes(base64.b64decode(sig_b64))
        r = subprocess.run(['openssl','pkeyutl','-verify','-pubin','-inkey',str(PUB_KEY),'-rawin','-in',str(m),'-sigfile',str(s)], capture_output=True)
        if r.returncode != 0:
            print('INVALID: Ed25519 signature verification failed'); return 1
    print('VALID Ed25519 Certificate:', payload.get('certificate_id', cert.get('certificate_id')))
    return 0

if __name__ == '__main__':
    raise SystemExit(verify(sys.argv[1]))
