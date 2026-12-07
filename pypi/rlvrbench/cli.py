#!/usr/bin/env python3
import argparse, json, sys, urllib.request

PORTAL_URL = 'https://rlvrbench.com'
BLOCKED = ('anthropic', 'claude', 'fable', 'sonnet', 'haiku', 'opus')

def main() -> int:
    ap = argparse.ArgumentParser(prog='rlvrbench', description='RLVRBench Suite v1 CLI')
    sub = ap.add_subparsers(dest='cmd', required=True)
    ps = sub.add_parser('submit', help='Order sealed server-side hidden lockbox audit (Stripe or x402 USDC)')
    ps.add_argument('--org', required=True)
    ps.add_argument('--email', default='')
    ps.add_argument('--model', required=True)
    ps.add_argument('--base-url', required=True)
    ps.add_argument('--sku', default='pro_audit')
    ps.add_argument('--rail', choices=['x402', 'stripe'], default='x402')
    ps.add_argument('--portal', default=PORTAL_URL)
    args = ap.parse_args()
    if args.cmd == 'submit':
        chk = f'{args.base_url} {args.model}'.lower()
        if any(b in chk for b in BLOCKED):
            sys.stderr.write('POLICY_PROVIDER_BLOCKED: Anthropic/Claude endpoints are prohibited.\n'); return 2
        req = urllib.request.Request(
            args.portal.rstrip('/') + '/api/submit-eval',
            data=json.dumps({'organization': args.org, 'contact_email': args.email, 'model_id': args.model, 'base_url': args.base_url, 'sku': args.sku, 'payment_rail': args.rail}).encode(),
            headers={'Content-Type': 'application/json'}, method='POST',
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            print(r.read().decode())
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
