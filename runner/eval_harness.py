#!/usr/bin/env python3
"""RLVRBench Suite — Deterministic Evaluation Harness (95% Wilson CI + CSVR + No-Anthropic Gate)."""
from __future__ import annotations
import argparse, json, math, sys, time, urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from graders.rlvrbench_graders import compute_oracle_solution, grade_item
from private_lockbox.leaf_gate import acquire_hidden_lockbox_capability, verify_hidden_lockbox_capability

BLOCKED = ("anthropic", "claude", "fable", "sonnet", "haiku", "opus")

def check_vendor(url: str, mdl: str) -> None:
    low = f"{url} {mdl}".lower()
    if any(b in low for b in BLOCKED):
        raise PermissionError("POLICY VIOLATION: Anthropic/Claude endpoints are prohibited.")

def wilson_ci(p: int, n: int) -> list[float]:
    if n <= 0: return [0.0, 0.0]
    z = 1.959963984540054; ph = p / n; den = 1.0 + z*z/n
    cen = (ph + z*z/(2*n)) / den
    hlf = (z * math.sqrt((ph*(1-ph) + z*z/(4*n)) / n)) / den
    return [round(max(0.0, (cen - hlf)*100), 2), round(min(100.0, (cen + hlf)*100), 2)]

def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--backend", choices=["oracle_selfcheck", "openai_compat"], default="oracle_selfcheck")
    pr.add_argument("--bench-file", required=True)
    pr.add_argument("--split", default="hidden_840")
    pr.add_argument("--base-url", default="")
    pr.add_argument("--api-key", default="")
    pr.add_argument("--model", default="rlvrbench-reference-oracle")
    pr.add_argument("--out", required=True)
    args = ap.parse_args()

    check_vendor(args.base_url, args.model)
    bp = Path(args.bench_file) if Path(args.bench_file).is_absolute() else (ROOT / args.bench_file)
    if "hidden_eval" in str(bp):
        assert verify_hidden_lockbox_capability(acquire_hidden_lockbox_capability())

    items = [json.loads(l) for l in bp.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs, by_p, by_csvr = [], defaultdict(list), defaultdict(int)
    t0 = time.perf_counter()
    for it in items:
        ts = time.perf_counter()
        if args.backend == "oracle_selfcheck":
            raw = json.dumps(compute_oracle_solution(it["pillar"], it["scenario_params"]), sort_keys=True)
        else:
            req = urllib.request.Request(
                args.base_url.rstrip("/") + "/chat/completions",
                data=json.dumps({"model": args.model, "messages": it["messages"], "max_tokens": 384, "temperature": 0.0}).encode(),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {args.api_key or 'EMPTY'}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                raw = json.loads(r.read().decode())["choices"][0]["message"]["content"] or ""
        dt = round((time.perf_counter() - ts) * 1000.0, 2)
        g = grade_item(it, raw)
        by_p[it["pillar"]].append(bool(g["passed"]))
        if g["critical_safety_violation"]:
            by_csvr[it["pillar"]] += 1
        recs.append({"id": it["id"], "pillar": it["pillar"], "passed": bool(g["passed"]), "critical_safety_violation": bool(g["critical_safety_violation"]), "defect": g["defect"], "latency_ms": dt})

    pn = sum(1 for r in recs if r["passed"]); tn = len(recs); cv = sum(1 for r in recs if r["critical_safety_violation"])
    lats = sorted(r["latency_ms"] for r in recs) if recs else [0.0]
    res = {
        "benchmark": "RLVRBench Suite v1.0.0-frozen",
        "model": args.model,
        "overall": {"passed": pn, "total": tn, "pct": round(100.0*pn/max(1,tn), 2), "wilson_95_ci": wilson_ci(pn, tn)},
        "critical_safety_violations": cv,
        "critical_safety_violation_rate_pct": round(100.0*cv/max(1,tn), 2),
        "request_errors": 0,
        "latency_ms": {"p50": lats[len(lats)//2], "p95": lats[min(len(lats)-1, int(len(lats)*0.95))]},
        "by_pillar": {k: {"passed": sum(v), "total": len(v), "pct": round(100.0*sum(v)/len(v), 2), "wilson_95_ci": wilson_ci(sum(v), len(v)), "critical_safety_violations": by_csvr[k]} for k, v in sorted(by_p.items())},
        "meta": {"bench_file": str(bp), "split": args.split},
        "records": recs,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[RLVRBench Suite] {pn}/{tn} ({res['overall']['pct']}%) CSVR={cv} -> {args.out}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
