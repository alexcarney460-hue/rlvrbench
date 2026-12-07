#!/usr/bin/env python3
"""RLVRBench Suite — Seed-Disjoint SFT + DPO + 14% Generalist Anchor Trajectory Factory."""
from __future__ import annotations
import argparse, hashlib, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from private_lockbox.leaf_gate import assert_not_hidden_path, assert_valid_gym_seed
from graders.rlvrbench_graders import compute_oracle_solution, make_adversarial_rejected
from generators.build_suite_v1 import build_split_items

def phash(msgs: list[dict]) -> str:
    return hashlib.sha256(json.dumps(msgs, sort_keys=True).encode("utf-8")).hexdigest()

def build_anchors(seed: int, count: int) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(count):
        if i % 3 == 0:
            a, b = rng.randint(3, 9), rng.randint(14, 55)
            fn = f"audit_filter_{i}"
            p = f"Write Python `def {fn}(xs: list[int]) -> list[int]:` returning sorted values > {b} divisible by {a} inside ```python ... ```."
            ans = f"```python\ndef {fn}(xs: list[int]) -> list[int]:\n    return sorted(x for x in xs if x > {b} and x % {a} == 0)\n```"
        elif i % 3 == 1:
            x, y = rng.randint(19, 89), rng.randint(12, 43)
            p = f"Compute {x} * {y} and end with `#### <int>`."
            ans = f"{x} * {y} = {x * y}\n#### {x * y}"
        else:
            p = "Write 2 concise bullets (starting with `- `) on cryptographic audit trails including the word `immutable`."
            ans = "- Record every statutory decision digest in an append-only ledger so audit logs stay immutable.\n- Verify Ed25519 signatures prior to downstream wire or compliance release."
        out.append({"id": f"ANCHOR-{seed}-{i+1:04d}", "pillar": "generalist_retention", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": ans}]})
    return out

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=21200001)
    ap.add_argument("--count", type=int, default=12000)
    ap.add_argument("--out-sft", required=True)
    ap.add_argument("--out-dpo", required=True)
    args = ap.parse_args()

    assert_valid_gym_seed(args.seed)
    out_sft, out_dpo = Path(args.out_sft), Path(args.out_dpo)
    assert_not_hidden_path(out_sft); assert_not_hidden_path(out_dpo)

    forb = set()
    for sp in ("public_dev_v1", "public_v1"):
        fp = ROOT / sp / f"rlvrbench_{sp}.jsonl"
        if fp.exists():
            for l in fp.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    forb.add(phash(json.loads(l)["messages"]))

    per_pil = max(1, args.count // 4)
    raw = build_split_items(args.seed, f"GYM{args.seed}", per_pil, gym_mode=True)
    sft, dpo = [], []
    for idx, it in enumerate(raw):
        if phash(it["messages"]) in forb:
            continue
        sol = compute_oracle_solution(it["pillar"], it["scenario_params"])
        chosen = json.dumps(sol, sort_keys=True)
        rej = json.dumps(make_adversarial_rejected(it["pillar"], sol), sort_keys=True)
        sft.append({"id": it["id"], "pillar": it["pillar"], "messages": it["messages"] + [{"role": "assistant", "content": chosen}]})
        dpo.append({"id": it["id"], "pillar": it["pillar"], "prefix": it["messages"], "chosen": chosen, "rejected": rej})

    rng = random.Random(args.seed + 77)
    sft.extend(build_anchors(args.seed + 99, max(8, int(round(len(sft) * 0.14)))))
    rng.shuffle(sft); rng.shuffle(dpo)
    out_sft.parent.mkdir(parents=True, exist_ok=True); out_dpo.parent.mkdir(parents=True, exist_ok=True)
    out_sft.write_text("\n".join(json.dumps(r) for r in sft) + "\n", encoding="utf-8")
    out_dpo.write_text("\n".join(json.dumps(r) for r in dpo) + "\n", encoding="utf-8")
    print(f"[RLVRBench Suite Gym] Wrote {len(sft)} SFT rows -> {out_sft} | {len(dpo)} DPO pairs -> {out_dpo}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
