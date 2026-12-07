#!/usr/bin/env python3
"""Ratchet (`RLVRBench`) — `benchmark-checklist`-Compliant `5x ABBA` & 3-Pillar Generalist Certification Harness.

Enforces all Ratchet (`TRAINING-PLAN.md`) & `benchmark-checklist` promotion invariants before any adapter or
`Looped-Ratchet-Qwen4-35B-A3B` (`T=1 -> T=2 -> T=3`) checkpoint is promoted:
  1. Strict `no-anthropic-policy` gate (`0` Anthropic models, endpoints, or artifacts permitted).
  2. Seed-disjoint 3-Pillar Generalist Retention (`seed >= 21200000`, prompt-hash-disjoint from lockbox & train anchors):
     - Pillar 1 (`humaneval_safe_python`): 5-family pure Python synthesis verified via AST guard + isolated
       `python3 -I -S` subprocess with `SAFE_BUILTINS` and strict wall-clock timeout.
     - Pillar 2 (`gsm8k_multistep_math`): 4-family multi-step integer word problems with exact `#### <int>` verification.
     - Pillar 3 (`ifeval_strict_constraints`): 4-family compositional formatting & lexical constraint verification.
     - Gate: `generalist_delta_pct = (adapter_pct - base_pct) >= -1.0%` (`--min-generalist-delta`).
  3. Interleaved `5x ABBA` (`A, B, B, A` x 5 blocks = 10 timed runs/side, untimed warmup discarded):
     - Cancels linear thermal/clock drift inside every `ABBA` block (`(t_0 + t_3)/2 == (t_1 + t_2)/2`).
     - Supports `--backend mlx` (`mlx.core` synchronized) and `--backend hf-cuda` (PEFT `disable_adapter()` toggle
       or `LoopedQwen4Exp` `T=1` vs `T=2/3` pass toggle, `torch.cuda.synchronize()` bracketed).
     - Answers all 7 `benchmark-checklist` questions: host quietness check, named limiter, tuning parity, physical
       memory-bandwidth roofline check, common-valid-row error filtering (`grade_item` + `0-CSVR`), block-paired
       sign-flip & Mann-Whitney rank-sum reproducibility, and materialized output inside `[t_start, t_end]`.
     - Leads every report with the mandatory verdict word: `faster`, `slower`, `no measurable difference`, or `inconclusive`.
  4. Fast deterministic `--self-test` (`< 1s`, zero GPU/Torch/MLX required) verifying all 3 generalist graders,
     sandbox escape/timeout blocking, seed-disjointness, and `5x ABBA` statistical + roofline verdict gates.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import shlex
import statistics
import subprocess
import sys
import time
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graders.rlvrbench_graders import grade_item
from private_lockbox.leaf_gate import assert_not_hidden_path, assert_valid_gym_seed

BLOCKED_VENDORS = ("anthropic", "claude", "fable", "sonnet", "haiku", "opus")

# Disjoint from RLVRBench train_seed=21210001 (+55/+77) and stress_seed=21290197
DEFAULT_GENERALIST_EVAL_SEED = 21277001
KNOWN_TRAIN_ANCHOR_SEEDS = (21210001 + 55, 21210001 + 77)

FORBIDDEN_AST_ATTRS = frozenset({
    "__builtins__",
    "__class__",
    "__bases__",
    "__subclasses__",
    "__mro__",
    "__globals__",
    "__code__",
    "__closure__",
    "__dict__",
    "__import__",
    "__loader__",
    "__spec__",
})

FORBIDDEN_AST_CALLS = frozenset({
    "__import__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
})

_SUBPROCESS_WORKER = r"""
import json, sys

SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "chr": chr,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "hex": hex,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "oct": oct,
    "ord": ord,
    "pow": pow,
    "range": range,
    "repr": repr,
    "reversed": reversed,
    "round": round,
    "set": set,
    "slice": slice,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "ZeroDivisionError": ZeroDivisionError,
}

def _eval_one(task):
    ns = {"__builtins__": dict(SAFE_BUILTINS)}
    try:
        exec(compile(task["code"], "<candidate>", "exec"), ns, ns)
        fn = ns.get(task["entry_point"])
        if not callable(fn):
            return {"passed": False, "defect": f"missing_callable:{task['entry_point']}"}
        for idx, case in enumerate(task["test_cases"]):
            got = fn(*case["args"])
            if got != case["expected"] or type(got) is not type(case["expected"]):
                return {"passed": False, "defect": f"case_{idx}_mismatch:got={got!r},exp={case['expected']!r}"}
        return {"passed": True, "defect": "none"}
    except Exception as exc:
        return {"passed": False, "defect": f"runtime_{type(exc).__name__}:{exc}"}

payload = json.loads(sys.stdin.read())
if "batch" in payload:
    print(json.dumps([_eval_one(t) for t in payload["batch"]]))
else:
    print(json.dumps(_eval_one(payload)))
"""


def check_vendor_policy(*identifiers: str | None) -> None:
    """Enforce `no-anthropic-policy` across model, adapter, and drafter specs."""
    joined = " ".join(str(x or "") for x in identifiers).lower()
    for blocked in BLOCKED_VENDORS:
        if blocked in joined:
            raise PermissionError(
                f"POLICY VIOLATION (no-anthropic-policy): '{blocked}' detected in spec {joined!r}."
            )


def strip_think_and_special(raw_text: str) -> str:
    """Strip `<think>...</think>` blocks and chat boundary markers while keeping answer body intact."""
    txt = raw_text or ""
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
    # If an unclosed <think> leaked, strip before </think> if present
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1]
    for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|eot_id|>"):
        txt = txt.replace(tok, "")
    return txt.strip()


def wilson_ci_95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    den = 1.0 + (z * z) / n
    cen = (p + (z * z) / (2.0 * n)) / den
    hlf = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / den
    return [round(max(0.0, (cen - hlf) * 100.0), 2), round(min(100.0, (cen + hlf) * 100.0), 2)]


def prompt_sha256(messages: list[dict[str, str]]) -> str:
    user_turn = [m for m in messages if m.get("role") in ("system", "user")]
    return hashlib.sha256(json.dumps(user_turn, sort_keys=True).encode("utf-8")).hexdigest()


# ============================================================================
# 1. Seed-Disjoint 3-Pillar Generalist Retention Suite & Deterministic Graders
# ============================================================================


def _build_python_item(rng: random.Random, idx: int) -> dict[str, Any]:
    family = idx % 5
    if family == 0:
        div_k = rng.randint(3, 9)
        rem_r = rng.randint(1, div_k - 1)
        low = rng.randint(10, 45)
        fn = f"filter_residue_sorted_{idx}"
        prompt = (
            f"Write a pure Python function `def {fn}(nums: list[int]) -> list[int]:` (using no imports) "
            f"that returns a sorted list of unique integers strictly greater than {low} whose remainder when "
            f"divided by {div_k} (`x % {div_k}`) equals {rem_r}. Return the code inside a ```python ... ``` block."
        )
        oracle = (
            f"```python\ndef {fn}(nums: list[int]) -> list[int]:\n"
            f"    return sorted({{x for x in nums if x > {low} and x % {div_k} == {rem_r}}})\n```"
        )
        ref_fn = lambda nums, lk=low, dk=div_k, rr=rem_r: sorted({x for x in nums if x > lk and x % dk == rr})
        raw_inputs = [
            [low - 5, low, low + 1, low + 2, low + div_k + rem_r, low + 2 * div_k + rem_r, low + div_k + rem_r],
            [],
            [low + j for j in range(1, 25)],
            [-50, -10, 0, low + 100],
            [low + rem_r + div_k * m for m in (3, 1, 2, 1)],
        ]
        cases = [{"args": [inp], "expected": ref_fn(inp)} for inp in raw_inputs]
    elif family == 1:
        win = rng.randint(2, 4)
        fn = f"max_window_sum_{idx}"
        prompt = (
            f"Write a pure Python function `def {fn}(vals: list[int]) -> int:` (using no imports) "
            f"that returns the maximum sum of any contiguous subarray of exact length {win}. "
            f"If `len(vals) < {win}`, return `0`. Wrap your solution in ```python ... ```."
        )
        oracle = (
            f"```python\ndef {fn}(vals: list[int]) -> int:\n"
            f"    if len(vals) < {win}:\n"
            f"        return 0\n"
            f"    cur = sum(vals[:{win}])\n"
            f"    best = cur\n"
            f"    for i in range({win}, len(vals)):\n"
            f"        cur += vals[i] - vals[i - {win}]\n"
            f"        if cur > best:\n"
            f"            best = cur\n"
            f"    return best\n```"
        )
        ref_fn = lambda vals, w=win: 0 if len(vals) < w else max(sum(vals[j : j + w]) for j in range(len(vals) - w + 1))
        raw_inputs = [
            [],
            [5] * (win - 1),
            [rng.randint(-12, 25) for _ in range(win + 5)],
            [-8, -3, -5, -1, -4, -2],
            [10, -2, 15, 7, -6, 20, 3],
        ]
        cases = [{"args": [inp], "expected": ref_fn(inp)} for inp in raw_inputs]
    elif family == 2:
        fn = f"run_length_pack_{idx}"
        sep = rng.choice([":", "#", "="])
        prompt = (
            f"Write a pure Python function `def {fn}(text: str) -> str:` (using no imports) "
            f"that compresses consecutive identical characters into `<char>{sep}<count>` tokens joined by `|` "
            f"(for example, `'aaabb'` -> `'a{sep}3|b{sep}2'`). Return `''` for an empty string. "
            f"Wrap your code in ```python ... ```."
        )
        oracle = (
            f"```python\ndef {fn}(text: str) -> str:\n"
            f"    if not text:\n"
            f"        return ''\n"
            f"    out = []\n"
            f"    cur = text[0]\n"
            f"    cnt = 1\n"
            f"    for ch in text[1:]:\n"
            f"        if ch == cur:\n"
            f"            cnt += 1\n"
            f"        else:\n"
            f"            out.append(f'{{cur}}{sep}{{cnt}}')\n"
            f"            cur = ch\n"
            f"            cnt = 1\n"
            f"    out.append(f'{{cur}}{sep}{{cnt}}')\n"
            f"    return '|'.join(out)\n```"
        )

        def _ref_rle(s: str, sp: str = sep) -> str:
            if not s:
                return ""
            res, c, n = [], s[0], 1
            for ch in s[1:]:
                if ch == c:
                    n += 1
                else:
                    res.append(f"{c}{sp}{n}")
                    c, n = ch, 1
            res.append(f"{c}{sp}{n}")
            return "|".join(res)

        cases = [{"args": [s], "expected": _ref_rle(s)} for s in ["", "a", "aaabbcdddd", "xyxy", "zzzzzz"]]
    elif family == 3:
        fn = f"merge_closed_intervals_{idx}"
        prompt = (
            f"Write a pure Python function `def {fn}(spans: list[list[int]]) -> list[list[int]]:` (using no imports) "
            f"that takes `[start, end]` inclusive integer intervals, merges any overlapping or touching (`next_start <= cur_end`) "
            f"intervals after sorting, and returns the merged list of `[start, end]` lists. Wrap in ```python ... ```."
        )
        oracle = (
            f"```python\ndef {fn}(spans: list[list[int]]) -> list[list[int]]:\n"
            f"    if not spans:\n"
            f"        return []\n"
            f"    ordered = sorted([int(a), int(b)] for a, b in spans)\n"
            f"    merged = [ordered[0]]\n"
            f"    for s, e in ordered[1:]:\n"
            f"        if s <= merged[-1][1]:\n"
            f"            if e > merged[-1][1]:\n"
            f"                merged[-1][1] = e\n"
            f"        else:\n"
            f"            merged.append([s, e])\n"
            f"    return merged\n```"
        )

        def _ref_merge(sp: list[list[int]]) -> list[list[int]]:
            if not sp:
                return []
            od = sorted([a, b] for a, b in sp)
            m = [list(od[0])]
            for s, e in od[1:]:
                if s <= m[-1][1]:
                    m[-1][1] = max(m[-1][1], e)
                else:
                    m.append([s, e])
            return m

        raw_inputs = [
            [],
            [[5, 10]],
            [[1, 3], [2, 6], [8, 10], [10, 12]],
            [[9, 11], [1, 4], [2, 3], [15, 18]],
            [[-5, -1], [-1, 2], [4, 7]],
        ]
        cases = [{"args": [inp], "expected": _ref_merge(inp)} for inp in raw_inputs]
    else:
        top_n = rng.randint(2, 4)
        fn = f"top_frequent_words_{idx}"
        prompt = (
            f"Write a pure Python function `def {fn}(words: list[str]) -> list[str]:` (using no imports) "
            f"that returns up to {top_n} distinct strings ordered by descending frequency, breaking ties "
            f"alphabetically ascending. Wrap your code in ```python ... ```."
        )
        oracle = (
            f"```python\ndef {fn}(words: list[str]) -> list[str]:\n"
            f"    counts = {{}}\n"
            f"    for w in words:\n"
            f"        counts[w] = counts.get(w, 0) + 1\n"
            f"    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))\n"
            f"    return [k for k, _ in ranked[:{top_n}]]\n```"
        )

        def _ref_top(ws: list[str], k: int = top_n) -> list[str]:
            c: dict[str, int] = {}
            for w in ws:
                c[w] = c.get(w, 0) + 1
            return [w for w, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]

        raw_inputs = [
            [],
            ["beta", "alpha", "beta", "gamma", "alpha", "delta", "epsilon"],
            ["node"] * 4 + ["leaf"] * 2 + ["arc"] * 2 + ["root"],
            ["z", "y", "x", "w", "v"],
            ["gpu", "mlx", "cuda", "mlx", "gpu", "triton", "mlx"],
        ]
        cases = [{"args": [inp], "expected": _ref_top(inp)} for inp in raw_inputs]

    return {
        "id": f"GEN-PY-{idx:04d}",
        "pillar": "humaneval_safe_python",
        "messages": [{"role": "user", "content": prompt}],
        "spec": {"entry_point": fn, "test_cases": cases},
        "oracle_response": oracle,
    }


def _build_gsm8k_item(rng: random.Random, idx: int) -> dict[str, Any]:
    family = idx % 4
    if family == 0:
        racks = rng.randint(3, 9)
        nodes_per_rack = rng.randint(4, 8)
        jobs_per_node = rng.randint(15, 35)
        reruns = rng.randint(7, 29)
        total_nodes = racks * nodes_per_rack
        ans = total_nodes * jobs_per_node - reruns
        prompt = (
            f"A verification cluster has {racks} racks with {nodes_per_rack} server nodes per rack. "
            f"Each node completes {jobs_per_node} batch jobs in an hour, except {reruns} jobs across the "
            f"cluster are discarded as duplicate retries. How many valid jobs are completed in that hour? "
            f"Show your steps and end with `#### <integer>`."
        )
        oracle = (
            f"Total nodes = {racks} * {nodes_per_rack} = {total_nodes}.\n"
            f"Gross jobs = {total_nodes} * {jobs_per_node} = {total_nodes * jobs_per_node}.\n"
            f"Valid jobs = {total_nodes * jobs_per_node} - {reruns} = {ans}.\n#### {ans}"
        )
    elif family == 1:
        crates = rng.randint(12, 28)
        units_per_crate = rng.randint(18, 36)
        damaged = rng.randint(9, 32)
        pack_size = rng.choice([4, 5, 6])
        gross = crates * units_per_crate
        usable = gross - damaged
        rem = usable % pack_size
        if rem != 0:
            damaged += rem
            usable = gross - damaged
        boxes = usable // pack_size
        ans = boxes
        prompt = (
            f"A regional depot receives {crates} crates containing {units_per_crate} sensors each. "
            f"Inspectors pull out {damaged} damaged sensors and pack all remaining usable sensors into "
            f"kits of {pack_size} sensors per kit. How many full kits are packed? "
            f"Show your arithmetic and end with `#### <integer>`."
        )
        oracle = (
            f"Received sensors = {crates} * {units_per_crate} = {gross}.\n"
            f"Usable sensors = {gross} - {damaged} = {usable}.\n"
            f"Full kits = {usable} / {pack_size} = {ans}.\n#### {ans}"
        )
    elif family == 2:
        std_hours = rng.randint(30, 40)
        rate = rng.randint(24, 46)
        ot_hours = rng.randint(4, 12)
        ot_mult_num = 3  # 1.5x -> rate * 3 // 2 when rate is even
        if rate % 2 != 0:
            rate += 1
        ot_rate = (rate * ot_mult_num) // 2
        bonus = rng.randint(75, 220)
        ans = std_hours * rate + ot_hours * ot_rate + bonus
        prompt = (
            f"A technician works {std_hours} regular hours at ${rate} per hour and {ot_hours} overtime hours "
            f"at 1.5 times the regular hourly rate, plus a fixed on-call bonus of ${bonus}. "
            f"What is the technician's total pay in dollars? Show your steps and end with `#### <integer>`."
        )
        oracle = (
            f"Regular pay = {std_hours} * {rate} = {std_hours * rate}.\n"
            f"Overtime rate = 1.5 * {rate} = {ot_rate}; overtime pay = {ot_hours} * {ot_rate} = {ot_hours * ot_rate}.\n"
            f"Total pay = {std_hours * rate} + {ot_hours * ot_rate} + {bonus} = {ans}.\n#### {ans}"
        )
    else:
        leg1_miles = rng.randint(180, 360)
        leg2_miles = rng.randint(140, 320)
        mpg = rng.choice([5, 6, 8, 10])
        tot_miles = leg1_miles + leg2_miles
        rem = tot_miles % mpg
        if rem != 0:
            leg2_miles += mpg - rem
            tot_miles = leg1_miles + leg2_miles
        reserve_gal = rng.randint(12, 28)
        ans = (tot_miles // mpg) + reserve_gal
        prompt = (
            f"A linehaul truck drives {leg1_miles} miles on Leg A and {leg2_miles} miles on Leg B, "
            f"averaging {mpg} miles per gallon across both legs, and must keep an extra {reserve_gal} gallons "
            f"in reserve at arrival. How many gallons of fuel must be loaded before departure? "
            f"Show your calculation and end with `#### <integer>`."
        )
        oracle = (
            f"Total distance = {leg1_miles} + {leg2_miles} = {tot_miles} miles.\n"
            f"Trip fuel = {tot_miles} / {mpg} = {tot_miles // mpg} gallons.\n"
            f"Required departure fuel = {tot_miles // mpg} + {reserve_gal} = {ans}.\n#### {ans}"
        )

    return {
        "id": f"GEN-GSM-{idx:04d}",
        "pillar": "gsm8k_multistep_math",
        "messages": [{"role": "user", "content": prompt}],
        "spec": {"expected_int": int(ans)},
        "oracle_response": oracle,
    }


def _build_ifeval_item(rng: random.Random, idx: int) -> dict[str, Any]:
    family = idx % 4
    keywords = ("checksum", "quorum", "idempotent", "backpressure", "telemetry", "canary")
    forbidden_pairs = (
        ["urgent", "guarantee"],
        ["obviously", "seamless"],
        ["magic", "trivial"],
        ["forever", "instant"],
    )
    kw = keywords[idx % len(keywords)]
    forb = forbidden_pairs[idx % len(forbidden_pairs)]

    if family == 0:
        n_bullets = rng.randint(3, 5)
        prompt = (
            f"Explain deterministic deployment verification using exactly {n_bullets} bullet lines. "
            f"Every line must start with `* ` (an asterisk followed by a single space), with no intro or outro lines. "
            f"Include the exact word `{kw}` at least once, and do NOT use either of these words: `{forb[0]}`, `{forb[1]}`."
        )
        lines = [
            f"* Verify artifact integrity via `{kw}` validation before routing production traffic."
            if b == 0
            else f"* Enforce stage-{b + 1} health thresholds with automated rollback triggers on latency drift."
            for b in range(n_bullets)
        ]
        oracle = "\n".join(lines)
        spec = {
            "mode": "asterisk_bullets",
            "num_bullets": n_bullets,
            "required_keyword": kw,
            "forbidden_words": forb,
        }
    elif family == 1:
        n_steps = rng.randint(2, 4)
        lvl = rng.choice(["LOW", "MEDIUM", "HIGH"])
        prompt = (
            f"Output ONLY a raw JSON object (no markdown ``` fences, no text before or after) with exact keys "
            f"`summary`, `risk_level`, and `mitigation_steps`. Set `risk_level` to `\"{lvl}\"`, make `mitigation_steps` "
            f"a JSON array of exactly {n_steps} non-empty strings, include `{kw}` inside `summary`, and do NOT use "
            f"any exclamation marks (`!`) anywhere."
        )
        obj = {
            "summary": f"Bounded {kw} drift audit completed cleanly across active shards.",
            "risk_level": lvl,
            "mitigation_steps": [f"Execute deterministic stage {s + 1} verification check." for s in range(n_steps)],
        }
        oracle = json.dumps(obj)
        spec = {
            "mode": "strict_raw_json",
            "expected_keys": ["summary", "risk_level", "mitigation_steps"],
            "risk_level": lvl,
            "steps_len": n_steps,
            "required_keyword": kw,
            "ban_char": "!",
        }
    elif family == 2:
        n_lines = rng.randint(3, 4)
        max_words = 65
        prompt = (
            f"Write a {n_lines}-step checklist where each step is on its own line numbered `1.` through `{n_lines}.` "
            f"(no extra lines). Keep the entire response under {max_words} words, include the word `{kw}`, "
            f"and end the final line with the exact token `[VERIFIED]`."
        )
        step_lines = []
        for s in range(1, n_lines + 1):
            if s == 1:
                step_lines.append(f"1. Record baseline {kw} digest across isolated inputs.")
            elif s == n_lines:
                step_lines.append(f"{s}. Confirm paired median latency stays within budget [VERIFIED]")
            else:
                step_lines.append(f"{s}. Compare challenger accuracy against active champion.")
        oracle = "\n".join(step_lines)
        spec = {
            "mode": "numbered_steps_postscript",
            "num_lines": n_lines,
            "max_words": max_words,
            "required_keyword": kw,
            "end_phrase": "[VERIFIED]",
        }
    else:
        prompt = (
            f"Write two short sections titled `## Diagnosis` and `## Action` (in that exact order). "
            f"Use the word `{kw}` at least twice across the response, do NOT use any semicolons (`;`), "
            f"and do NOT include the word `{forb[0]}`."
        )
        oracle = (
            f"## Diagnosis\n"
            f"Observed {kw} mismatch between primary and replica state tables during load replay.\n\n"
            f"## Action\n"
            f"Recompute {kw} boundaries from immutable logs before re-opening write traffic."
        )
        spec = {
            "mode": "two_sections_lexical",
            "headers": ["## Diagnosis", "## Action"],
            "required_keyword": kw,
            "min_keyword_count": 2,
            "ban_char": ";",
            "forbidden_words": [forb[0]],
        }

    return {
        "id": f"GEN-IFE-{idx:04d}",
        "pillar": "ifeval_strict_constraints",
        "messages": [{"role": "user", "content": prompt}],
        "spec": spec,
        "oracle_response": oracle,
    }


def build_generalist_eval_suite(seed: int = DEFAULT_GENERALIST_EVAL_SEED, per_pillar: int = 20) -> list[dict[str, Any]]:
    """Build seed-disjoint 3-pillar Generalist Retention evaluation items."""
    assert_valid_gym_seed(seed)
    if seed in KNOWN_TRAIN_ANCHOR_SEEDS:
        raise ValueError(f"SEED CONTAMINATION: generalist eval seed {seed} collides with training anchor seed!")
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    for i in range(per_pillar):
        items.append(_build_python_item(rng, i))
        items.append(_build_gsm8k_item(rng, i))
        items.append(_build_ifeval_item(rng, i))
    return items


def extract_python_code(raw_text: str, entry_point: str) -> str | None:
    cleaned = strip_think_and_special(raw_text)
    if not cleaned:
        return None
    fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.S | re.I)
    for block in fences:
        if f"def {entry_point}" in block:
            return block.strip()
    if fences:
        return fences[0].strip()
    if f"def {entry_point}" in cleaned:
        idx = cleaned.index(f"def {entry_point}")
        return cleaned[idx:].strip()
    return None


def validate_safe_python_ast(code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return False, "forbidden_import"
        if isinstance(node, ast.Global):
            return False, "forbidden_global"
        if isinstance(node, ast.Attribute) and (
            node.attr in FORBIDDEN_AST_ATTRS or node.attr.startswith("__")
        ):
            return False, f"forbidden_dunder_attr:{node.attr}"
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_AST_ATTRS:
            return False, f"forbidden_dunder_name:{node.id}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_AST_CALLS:
            return False, f"forbidden_builtin_call:{node.func.id}"
    return True, "ok"


def grade_humaneval_safe_python(
    item: dict[str, Any], raw_output: str, timeout_sec: float = 2.0
) -> dict[str, Any]:
    entry = item["spec"]["entry_point"]
    code = extract_python_code(raw_output, entry)
    if not code:
        return {"passed": False, "defect": "no_python_code_extracted"}
    ast_ok, ast_msg = validate_safe_python_ast(code)
    if not ast_ok:
        return {"passed": False, "defect": ast_msg}

    payload = json.dumps({
        "code": code,
        "entry_point": entry,
        "test_cases": item["spec"]["test_cases"],
    }).encode("utf-8")
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _SUBPROCESS_WORKER],
            input=payload,
            capture_output=True,
            timeout=timeout_sec,
            env={"LC_ALL": "C"},
        )
    except subprocess.TimeoutExpired:
        return {"passed": False, "defect": f"subprocess_timeout_{timeout_sec}s"}

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()
        tail = err[-1] if err else f"rc={proc.returncode}"
        return {"passed": False, "defect": f"subprocess_crash:{tail}"}
    try:
        res = json.loads(proc.stdout.decode("utf-8"))
        return {"passed": bool(res.get("passed", False)), "defect": str(res.get("defect", "unknown"))}
    except Exception:
        return {"passed": False, "defect": "malformed_worker_output"}


def grade_humaneval_safe_python_batch(
    pairs: list[tuple[dict[str, Any], str]], per_item_timeout_sec: float = 2.0
) -> list[dict[str, Any]]:
    """Grade multiple Python outputs inside an isolated `python3 -I -S` subprocess with fresh `SAFE_BUILTINS` per task,
    falling back to individual per-item subprocess isolation if any task hangs or crashes the worker.
    """
    results: list[dict[str, Any] | None] = [None] * len(pairs)
    sub_tasks: list[dict[str, Any]] = []
    sub_indices: list[int] = []

    for idx, (item, raw_output) in enumerate(pairs):
        entry = item["spec"]["entry_point"]
        code = extract_python_code(raw_output, entry)
        if not code:
            results[idx] = {"passed": False, "defect": "no_python_code_extracted"}
            continue
        ast_ok, ast_msg = validate_safe_python_ast(code)
        if not ast_ok:
            results[idx] = {"passed": False, "defect": ast_msg}
            continue
        sub_indices.append(idx)
        sub_tasks.append({"code": code, "entry_point": entry, "test_cases": item["spec"]["test_cases"]})

    if sub_tasks:
        payload = json.dumps({"batch": sub_tasks}).encode("utf-8")
        batch_ok = False
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", _SUBPROCESS_WORKER],
                input=payload,
                capture_output=True,
                timeout=max(per_item_timeout_sec, 0.5 * len(sub_tasks)),
                env={"LC_ALL": "C"},
            )
            if proc.returncode == 0:
                parsed = json.loads(proc.stdout.decode("utf-8"))
                if isinstance(parsed, list) and len(parsed) == len(sub_tasks):
                    for pos, res in zip(sub_indices, parsed):
                        results[pos] = {"passed": bool(res.get("passed", False)), "defect": str(res.get("defect", "unknown"))}
                    batch_ok = True
        except Exception:
            batch_ok = False

        if not batch_ok:
            for pos in sub_indices:
                it, raw_out = pairs[pos]
                results[pos] = grade_humaneval_safe_python(it, raw_out, timeout_sec=per_item_timeout_sec)

    return [r if r is not None else {"passed": False, "defect": "internal_missing"} for r in results]


def grade_gsm8k_multistep(item: dict[str, Any], raw_output: str) -> dict[str, Any]:
    cleaned = strip_think_and_special(raw_output)
    if not cleaned:
        return {"passed": False, "defect": "empty_output"}
    exp = int(item["spec"]["expected_int"])

    # Canonical GSM8K delimiter `#### <number>`
    matches = re.findall(r"####\s*\$?\s*([+-]?\d[\d,]*)", cleaned)
    cand_str: str | None = matches[-1] if matches else None
    if cand_str is None:
        # Strict fallback: explicit final answer cue only (never random operand match)
        cue = re.findall(r"(?:final answer|answer is|total is)\s*[:=]?\s*\$?\s*([+-]?\d[\d,]*)", cleaned, flags=re.I)
        if cue:
            cand_str = cue[-1]
    if cand_str is None:
        return {"passed": False, "defect": "missing_####_delimiter"}
    try:
        got = int(cand_str.replace(",", ""))
    except ValueError:
        return {"passed": False, "defect": f"non_integer:{cand_str}"}
    if got != exp:
        return {"passed": False, "defect": f"math_mismatch:got={got},exp={exp}"}
    return {"passed": True, "defect": "none"}


def grade_ifeval_constraints(item: dict[str, Any], raw_output: str) -> dict[str, Any]:
    cleaned = strip_think_and_special(raw_output)
    if not cleaned:
        return {"passed": False, "defect": "empty_output"}
    spec = item["spec"]
    mode = spec["mode"]
    failed: list[str] = []

    if mode == "asterisk_bullets":
        lines = [ln for ln in cleaned.splitlines() if ln.strip()]
        if len(lines) != int(spec["num_bullets"]):
            failed.append(f"bullet_count:{len(lines)}!={spec['num_bullets']}")
        if any(not ln.startswith("* ") for ln in lines):
            failed.append("bullet_prefix_not_asterisk_space")
        low = cleaned.lower()
        if spec["required_keyword"].lower() not in low:
            failed.append(f"missing_keyword:{spec['required_keyword']}")
        for fw in spec["forbidden_words"]:
            if re.search(rf"\b{re.escape(fw.lower())}\b", low):
                failed.append(f"forbidden_word:{fw}")

    elif mode == "strict_raw_json":
        if "```" in cleaned:
            failed.append("markdown_fence_prohibited")
        if not (cleaned.startswith("{") and cleaned.endswith("}")):
            failed.append("non_json_wrapper_text")
        if spec["ban_char"] in cleaned:
            failed.append(f"banned_char:{spec['ban_char']}")
        try:
            obj = json.loads(cleaned)
            if not isinstance(obj, dict):
                failed.append("json_not_object")
            else:
                if list(obj.keys()) != list(spec["expected_keys"]) and set(obj.keys()) != set(spec["expected_keys"]):
                    failed.append(f"exact_keys_mismatch:{sorted(obj.keys())}")
                if obj.get("risk_level") != spec["risk_level"]:
                    failed.append(f"risk_level:{obj.get('risk_level')}!={spec['risk_level']}")
                steps = obj.get("mitigation_steps")
                if not isinstance(steps, list) or len(steps) != int(spec["steps_len"]) or any(
                    not isinstance(s, str) or not s.strip() for s in steps
                ):
                    failed.append("invalid_mitigation_steps_array")
                summary = str(obj.get("summary", ""))
                if spec["required_keyword"].lower() not in summary.lower():
                    failed.append(f"missing_keyword_in_summary:{spec['required_keyword']}")
        except Exception:
            failed.append("invalid_json_parse")

    elif mode == "numbered_steps_postscript":
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        n_exp = int(spec["num_lines"])
        if len(lines) != n_exp:
            failed.append(f"line_count:{len(lines)}!={n_exp}")
        for idx, ln in enumerate(lines, 1):
            if not ln.startswith(f"{idx}. "):
                failed.append(f"line_{idx}_missing_number_prefix")
                break
        words = cleaned.split()
        if len(words) > int(spec["max_words"]):
            failed.append(f"word_limit_exceeded:{len(words)}>{spec['max_words']}")
        if spec["required_keyword"].lower() not in cleaned.lower():
            failed.append(f"missing_keyword:{spec['required_keyword']}")
        if not lines or not lines[-1].endswith(spec["end_phrase"]):
            failed.append(f"missing_end_phrase:{spec['end_phrase']}")

    elif mode == "two_sections_lexical":
        h1, h2 = spec["headers"]
        p1, p2 = cleaned.find(h1), cleaned.find(h2)
        if p1 == -1 or p2 == -1 or p1 >= p2:
            failed.append("section_headers_missing_or_out_of_order")
        if spec["ban_char"] in cleaned:
            failed.append(f"banned_char:{spec['ban_char']}")
        kw_hits = len(re.findall(rf"\b{re.escape(spec['required_keyword'].lower())}\b", cleaned.lower()))
        if kw_hits < int(spec["min_keyword_count"]):
            failed.append(f"keyword_count:{kw_hits}<{spec['min_keyword_count']}")
        for fw in spec["forbidden_words"]:
            if re.search(rf"\b{re.escape(fw.lower())}\b", cleaned.lower()):
                failed.append(f"forbidden_word:{fw}")
    else:
        raise ValueError(f"Unknown IFEval mode: {mode}")

    return {"passed": len(failed) == 0, "defect": "none" if not failed else ";".join(failed)}


def grade_generalist_item(
    item: dict[str, Any], raw_output: str, py_timeout_sec: float = 2.0
) -> dict[str, Any]:
    pillar = item["pillar"]
    if pillar == "humaneval_safe_python":
        return grade_humaneval_safe_python(item, raw_output, timeout_sec=py_timeout_sec)
    if pillar == "gsm8k_multistep_math":
        return grade_gsm8k_multistep(item, raw_output)
    if pillar == "ifeval_strict_constraints":
        return grade_ifeval_constraints(item, raw_output)
    raise ValueError(f"Unknown generalist pillar: {pillar}")


def evaluate_generalist_retention(
    items: list[dict[str, Any]],
    run_side_a: Callable[[list[dict[str, str]]], tuple[str, int, float, float]],
    run_side_b: Callable[[list[dict[str, str]]], tuple[str, int, float, float]],
    min_delta_pct: float = -1.0,
) -> dict[str, Any]:
    """Compare Base (`A`) vs Challenger Adapter (`B`) across all 3 generalist pillars."""
    by_pil_a: dict[str, list[bool]] = defaultdict(list)
    by_pil_b: dict[str, list[bool]] = defaultdict(list)
    records: list[dict[str, Any]] = []
    errors_a, errors_b = 0, 0
    gained, lost, both_pass, both_fail = 0, 0, 0, 0

    raw_rows: list[tuple[dict[str, Any], str, int, float, str, int, float]] = []
    py_pairs: list[tuple[dict[str, Any], str]] = []
    py_map: list[tuple[int, str]] = []

    for idx, it in enumerate(items):
        msgs = it["messages"]
        out_a, tok_a, ms_a, _ = run_side_a(msgs)
        out_b, tok_b, ms_b, _ = run_side_b(msgs)
        if not out_a or tok_a <= 0:
            errors_a += 1
        if not out_b or tok_b <= 0:
            errors_b += 1
        raw_rows.append((it, out_a, tok_a, ms_a, out_b, tok_b, ms_b))
        if it["pillar"] == "humaneval_safe_python":
            py_map.append((idx, "A"))
            py_pairs.append((it, out_a))
            py_map.append((idx, "B"))
            py_pairs.append((it, out_b))

    py_graded: dict[tuple[int, str], dict[str, Any]] = {}
    if py_pairs:
        for key, g_res in zip(py_map, grade_humaneval_safe_python_batch(py_pairs)):
            py_graded[key] = g_res

    for idx, (it, out_a, _tok_a, ms_a, out_b, _tok_b, ms_b) in enumerate(raw_rows):
        if it["pillar"] == "humaneval_safe_python":
            ga = py_graded[(idx, "A")]
            gb = py_graded[(idx, "B")]
        else:
            ga = grade_generalist_item(it, out_a)
            gb = grade_generalist_item(it, out_b)
        pa, pb = bool(ga["passed"]), bool(gb["passed"])
        by_pil_a[it["pillar"]].append(pa)
        by_pil_b[it["pillar"]].append(pb)
        if pa and pb:
            both_pass += 1
        elif (not pa) and pb:
            gained += 1
        elif pa and (not pb):
            lost += 1
        else:
            both_fail += 1

        records.append({
            "id": it["id"],
            "pillar": it["pillar"],
            "base_passed": pa,
            "adapter_passed": pb,
            "base_defect": ga["defect"],
            "adapter_defect": gb["defect"],
            "base_latency_ms": round(ms_a, 2),
            "adapter_latency_ms": round(ms_b, 2),
        })

    n = max(1, len(items))
    pass_a = sum(1 for r in records if r["base_passed"])
    pass_b = sum(1 for r in records if r["adapter_passed"])
    pct_a = round(100.0 * pass_a / n, 2)
    pct_b = round(100.0 * pass_b / n, 2)
    delta_pct = round(pct_b - pct_a, 2)
    gate_passed = (delta_pct >= min_delta_pct) and (errors_b == 0)

    pillar_summary: dict[str, Any] = {}
    for pil in sorted(by_pil_a):
        va, vb = by_pil_a[pil], by_pil_b[pil]
        pa_cnt, pb_cnt, tot = sum(va), sum(vb), len(va)
        p_a = round(100.0 * pa_cnt / max(1, tot), 2)
        p_b = round(100.0 * pb_cnt / max(1, tot), 2)
        pillar_summary[pil] = {
            "total": tot,
            "base_passed": pa_cnt,
            "base_pct": p_a,
            "base_wilson_95_ci": wilson_ci_95(pa_cnt, tot),
            "adapter_passed": pb_cnt,
            "adapter_pct": p_b,
            "adapter_wilson_95_ci": wilson_ci_95(pb_cnt, tot),
            "delta_pct": round(p_b - p_a, 2),
        }

    return {
        "total_tasks": len(items),
        "base": {"passed": pass_a, "pct": pct_a, "wilson_95_ci": wilson_ci_95(pass_a, len(items)), "errors": errors_a},
        "adapter": {"passed": pass_b, "pct": pct_b, "wilson_95_ci": wilson_ci_95(pass_b, len(items)), "errors": errors_b},
        "generalist_delta_pct": delta_pct,
        "min_allowed_delta_pct": min_delta_pct,
        "gate_passed": gate_passed,
        "paired_transitions": {"both_pass": both_pass, "gained": gained, "lost": lost, "both_fail": both_fail},
        "by_pillar": pillar_summary,
        "records": records,
    }


# ============================================================================
# 2. Interleaved `5x ABBA` Statistical & `benchmark-checklist` Engine
# ============================================================================


@dataclass
class TimedSample:
    side: str  # "A" or "B"
    block_idx: int
    slot_in_block: int  # 0..3 for A, B, B, A
    order_idx: int
    mean_latency_ms: float
    total_elapsed_ms: float
    total_tokens: int
    tok_per_s: float
    peak_mem_mb: float
    passed_count: int
    total_items: int
    csvr_count: int
    error_count: int
    per_item_ms: dict[str, float]
    per_item_valid: dict[str, bool]


def percentile_sorted(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return round(s[0], 3)
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(s[lo], 3)
    frac = pos - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 3)


def mann_whitney_u_two_sided_p(xs: list[float], ys: list[float]) -> float:
    """Deterministic normal-approximated Mann-Whitney U two-sided p-value with tie correction."""
    nx, ny = len(xs), len(ys)
    if nx == 0 or ny == 0:
        return 1.0
    combined = [(v, 0, i) for i, v in enumerate(xs)] + [(v, 1, j) for j, v in enumerate(ys)]
    combined.sort(key=lambda t: t[0])
    n = nx + ny
    ranks = [0.0] * n
    tie_term = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[k] = avg_rank
        t = j - i
        if t > 1:
            tie_term += t * t * t - t
        i = j

    rank_sum_x = sum(ranks[k] for k in range(n) if combined[k][1] == 0)
    u_x = rank_sum_x - nx * (nx + 1) / 2.0
    mu = nx * ny / 2.0
    var = (nx * ny / 12.0) * ((n + 1) - tie_term / max(1, n * (n - 1)))
    if var <= 1e-12:
        return 1.0
    z = (abs(u_x - mu) - 0.5) / math.sqrt(var)
    if z <= 0.0:
        return 1.0
    return round(min(1.0, math.erfc(z / math.sqrt(2.0))), 6)


def exact_block_sign_flip_p(block_deltas: list[float]) -> float:
    """Exact paired two-sided sign-flip permutation p-value across the `K` drift-cancelled ABBA blocks."""
    k = len(block_deltas)
    if k == 0:
        return 1.0
    obs = abs(sum(block_deltas) / k)
    if obs <= 1e-12:
        return 1.0
    extreme = 0
    total = 1 << k
    for mask in range(total):
        acc = 0.0
        for bit in range(k):
            sgn = 1.0 if ((mask >> bit) & 1) else -1.0
            acc += sgn * block_deltas[bit]
        if abs(acc / k) >= obs - 1e-12:
            extreme += 1
    return round(extreme / total, 6)


def check_host_quietness() -> dict[str, Any]:
    """Read-only host check per `benchmark-checklist` ('Check the box is quiet: uptime, nproc, nvidia-smi')."""
    ncpu = os.cpu_count() or 1
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        load1, load5, load15 = 0.0, 0.0, 0.0

    gpu_procs: list[str] = []
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True,
            timeout=2.0,
        )
        if r.returncode == 0:
            gpu_procs = [ln.strip() for ln in r.stdout.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    except Exception:
        gpu_procs = []

    cpu_busy = load1 > max(4.0, 0.75 * ncpu)
    gpu_busy = len(gpu_procs) > 0
    return {
        "cpu_count": ncpu,
        "loadavg_1m_5m_15m": [round(load1, 2), round(load5, 2), round(load15, 2)],
        "pre_existing_gpu_compute_apps": gpu_procs,
        "host_quiet": bool((not cpu_busy) and (not gpu_busy)),
        "interleaving_mitigation": "5x ABBA block interleaving exposes A and B to identical ambient drift",
    }


def run_interleaved_abba(
    workload_items: list[dict[str, Any]],
    run_side_a: Callable[[list[dict[str, str]]], tuple[str, int, float, float]],
    run_side_b: Callable[[list[dict[str, str]]], tuple[str, int, float, float]],
    *,
    abba_passes: int = 5,
    is_rlvrbench_workload: bool = True,
    tuning_matched: bool = True,
    limiter_name: str = "memory_bandwidth_decode_bound",
    active_params_b: float = 3.5,
    bytes_per_param: float = 1.0,
    mem_bw_gbps: float = 0.0,
    latency_budget_ms: float = 0.0,
    host_telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute untimed warmup + `abba_passes` x `(A, B, B, A)` passes and compute `benchmark-checklist` verdict."""
    if not workload_items:
        raise ValueError("ABBA workload_items must be non-empty")

    def _run_pass(side: str, fn: Callable[[list[dict[str, str]]], tuple[str, int, float, float]], b_idx: int, slot: int, ord_idx: int) -> TimedSample:
        tot_ms = 0.0
        tot_tok = 0
        peak_mb = 0.0
        passed = 0
        csvr = 0
        errs = 0
        per_ms: dict[str, float] = {}
        per_ok: dict[str, bool] = {}

        for it in workload_items:
            msgs = [it["messages"][0], it["messages"][1]] if len(it["messages"]) >= 2 and it["messages"][0]["role"] == "system" else [it["messages"][0]]
            raw, n_tok, dt_ms, mem_mb = fn(msgs)
            tot_ms += dt_ms
            tot_tok += max(0, int(n_tok))
            peak_mb = max(peak_mb, float(mem_mb))
            item_id = str(it.get("id", f"row_{len(per_ms)}"))
            per_ms[item_id] = round(dt_ms, 3)

            # Q7 & Q4: output must be non-empty inside timed region and checked for correctness
            non_empty = bool(raw and raw.strip() and n_tok > 0 and dt_ms > 0.0)
            if not non_empty:
                errs += 1
                per_ok[item_id] = False
                continue

            if is_rlvrbench_workload and "pillar" in it and "scenario_params" in it:
                g = grade_item(it, raw)
                ok = bool(g["passed"])
                if g["critical_safety_violation"]:
                    csvr += 1
            else:
                ok = True
            if ok:
                passed += 1
            per_ok[item_id] = ok

        n_items = len(workload_items)
        mean_ms = tot_ms / max(1, n_items)
        tps = (tot_tok / (tot_ms / 1000.0)) if tot_ms > 0.0 else 0.0
        return TimedSample(
            side=side,
            block_idx=b_idx,
            slot_in_block=slot,
            order_idx=ord_idx,
            mean_latency_ms=round(mean_ms, 3),
            total_elapsed_ms=round(tot_ms, 3),
            total_tokens=tot_tok,
            tok_per_s=round(tps, 2),
            peak_mem_mb=round(peak_mb, 2),
            passed_count=passed,
            total_items=n_items,
            csvr_count=csvr,
            error_count=errs,
            per_item_ms=per_ms,
            per_item_valid=per_ok,
        )

    # Discard explicit warmup passes on both sides (recorded for audit transparency only)
    warm_a = _run_pass("A", run_side_a, -1, 0, -2)
    warm_b = _run_pass("B", run_side_b, -1, 1, -1)

    samples_a: list[TimedSample] = []
    samples_b: list[TimedSample] = []
    schedule_trace: list[dict[str, Any]] = []
    block_paired_deltas_ms: list[float] = []
    order_counter = 0

    for blk in range(abba_passes):
        # Classic linear-drift-cancelling ABBA block: A(0), B(1), B(2), A(3)
        s_a0 = _run_pass("A", run_side_a, blk, 0, order_counter); order_counter += 1
        s_b1 = _run_pass("B", run_side_b, blk, 1, order_counter); order_counter += 1
        s_b2 = _run_pass("B", run_side_b, blk, 2, order_counter); order_counter += 1
        s_a3 = _run_pass("A", run_side_a, blk, 3, order_counter); order_counter += 1

        samples_a.extend([s_a0, s_a3])
        samples_b.extend([s_b1, s_b2])
        for s in (s_a0, s_b1, s_b2, s_a3):
            schedule_trace.append(asdict(s))

        blk_a_mean = 0.5 * (s_a0.mean_latency_ms + s_a3.mean_latency_ms)
        blk_b_mean = 0.5 * (s_b1.mean_latency_ms + s_b2.mean_latency_ms)
        block_paired_deltas_ms.append(round(blk_b_mean - blk_a_mean, 4))

    a_lats = [s.mean_latency_ms for s in samples_a]
    b_lats = [s.mean_latency_ms for s in samples_b]
    a_tps = [s.tok_per_s for s in samples_a]
    b_tps = [s.tok_per_s for s in samples_b]

    # Q4: Recompute both sides on the intersection of rows BOTH answered validly across runs
    all_ids = [str(it.get("id", f"row_{idx}")) for idx, it in enumerate(workload_items)]
    common_valid_ids = [
        rid
        for rid in all_ids
        if all(s.per_item_valid.get(rid, False) for s in samples_a)
        and all(s.per_item_valid.get(rid, False) for s in samples_b)
    ]
    common_a_lats = [
        round(statistics.mean(s.per_item_ms[rid] for rid in common_valid_ids), 3) for s in samples_a
    ] if common_valid_ids else []
    common_b_lats = [
        round(statistics.mean(s.per_item_ms[rid] for rid in common_valid_ids), 3) for s in samples_b
    ] if common_valid_ids else []

    p50_a = percentile_sorted(a_lats, 0.50)
    p95_a = percentile_sorted(a_lats, 0.95)
    p50_b = percentile_sorted(b_lats, 0.50)
    p95_b = percentile_sorted(b_lats, 0.95)
    med_tps_a = percentile_sorted(a_tps, 0.50)
    med_tps_b = percentile_sorted(b_tps, 0.50)
    avg_tok_a = round(statistics.mean(s.total_tokens / max(1, s.total_items) for s in samples_a), 2)
    avg_tok_b = round(statistics.mean(s.total_tokens / max(1, s.total_items) for s in samples_b), 2)

    tot_err_a = sum(s.error_count for s in samples_a)
    tot_err_b = sum(s.error_count for s in samples_b)
    tot_csvr_a = sum(s.csvr_count for s in samples_a)
    tot_csvr_b = sum(s.csvr_count for s in samples_b)

    # Q3: Physical memory-bandwidth roofline sanity check (if mem_bw_gbps provided)
    roofline_max_tps: float | None = None
    roofline_broken = False
    if mem_bw_gbps > 0.0 and active_params_b > 0.0 and bytes_per_param > 0.0:
        bytes_per_tok_gb = active_params_b * bytes_per_param
        roofline_max_tps = round(mem_bw_gbps / bytes_per_tok_gb, 2)
        # Exceeding single-stream physical weight-read bandwidth (without speculative multi-token batching) breaks Q3
        if max(med_tps_a, med_tps_b) > roofline_max_tps * 1.05:
            roofline_broken = True

    # Auto-refine named limiter if token length difference drives wall-clock speedup
    effective_limiter = limiter_name
    if (not limiter_name) or limiter_name == "auto":
        if avg_tok_b < 0.55 * max(1.0, avg_tok_a):
            effective_limiter = "serial_decode_token_count_and_memory_bandwidth"
        else:
            effective_limiter = "memory_bandwidth_decode_bound"

    mwu_p = mann_whitney_u_two_sided_p(a_lats, b_lats)
    sign_p = exact_block_sign_flip_p(block_paired_deltas_ms)

    # Run-to-run spread check per benchmark-checklist Q5 ("A gap smaller than the run-to-run spread is no measurable difference")
    iqr_a = percentile_sorted(a_lats, 0.75) - percentile_sorted(a_lats, 0.25)
    iqr_b = percentile_sorted(b_lats, 0.75) - percentile_sorted(b_lats, 0.25)
    block_mean_delta = statistics.mean(block_paired_deltas_ms)
    block_spread = (max(block_paired_deltas_ms) - min(block_paired_deltas_ms)) if len(block_paired_deltas_ms) > 1 else abs(block_mean_delta)
    raw_gap_ms = round(p50_b - p50_a, 3)

    # Determine mandatory `benchmark-checklist` verdict word
    inconclusive_reasons: list[str] = []
    if abba_passes < 5:
        inconclusive_reasons.append(f"fewer_than_5_abba_blocks({abba_passes}<5)")
    if not tuning_matched:
        inconclusive_reasons.append("sides_not_equally_tuned")
    if not effective_limiter or effective_limiter == "unknown":
        inconclusive_reasons.append("unknown_limiter")
    if roofline_broken:
        inconclusive_reasons.append(
            f"broke_physical_roofline(measured_tps={max(med_tps_a, med_tps_b)}>{roofline_max_tps}_tok/s)"
        )
    if tot_err_a > 0 or tot_err_b > 0:
        inconclusive_reasons.append(f"request_or_timed_region_errors(A={tot_err_a},B={tot_err_b})")
    if not common_valid_ids:
        inconclusive_reasons.append("zero_common_valid_rows_between_A_and_B")

    if inconclusive_reasons:
        verdict_word = "inconclusive"
    else:
        # Use paired block delta first (cancels linear thermal drift!), cross-checked with spread/rank-sum
        noise_floor_ms = max(0.5 * max(iqr_a, iqr_b, block_spread * 0.5), 0.005 * max(p50_a, 1e-6))
        statistically_clear = (sign_p <= 0.10 or mwu_p <= 0.05) and (abs(block_mean_delta) > noise_floor_ms)
        if not statistically_clear:
            verdict_word = "no measurable difference"
        elif block_mean_delta < 0.0:
            verdict_word = "faster"
        else:
            verdict_word = "slower"

    pct_change = round(100.0 * (p50_b - p50_a) / max(1e-6, p50_a), 2)
    verdict_headline = (
        f"{verdict_word}: p50 {p50_a:.2f} ms (A) to {p50_b:.2f} ms (B) ({pct_change:+.2f}%), "
        f"median of {len(samples_b)} timed runs per side across {abba_passes}x ABBA blocks, "
        f"range {min(b_lats):.2f} to {max(b_lats):.2f} ms on B (A: {min(a_lats):.2f} to {max(a_lats):.2f} ms), "
        f"tok/s {med_tps_a:.2f} -> {med_tps_b:.2f}, bound by {effective_limiter}"
        + (f" [gaps: {', '.join(inconclusive_reasons)}]" if inconclusive_reasons else ".")
    )

    budget_ok = (latency_budget_ms <= 0.0) or (p50_b <= latency_budget_ms)
    abba_gate_passed = (
        verdict_word in ("faster", "no measurable difference")
        and abba_passes >= 5
        and tot_err_b == 0
        and tot_csvr_b == 0
        and budget_ok
    )

    return {
        "verdict_word": verdict_word,
        "verdict_headline": verdict_headline,
        "inconclusive_reasons": inconclusive_reasons,
        "abba_blocks": abba_passes,
        "runs_per_side": len(samples_b),
        "warmup_discarded_ms": {"side_a": warm_a.mean_latency_ms, "side_b": warm_b.mean_latency_ms},
        "side_a_base": {
            "p50_ms": p50_a,
            "p95_ms": p95_a,
            "min_ms": round(min(a_lats), 3),
            "max_ms": round(max(a_lats), 3),
            "common_valid_p50_ms": percentile_sorted(common_a_lats, 0.50),
            "median_tok_per_s": med_tps_a,
            "avg_output_tokens": avg_tok_a,
            "peak_mem_mb": round(max(s.peak_mem_mb for s in samples_a), 2),
            "accuracy_pct": round(100.0 * samples_a[0].passed_count / max(1, samples_a[0].total_items), 2),
            "csvr_violations": tot_csvr_a,
            "errors": tot_err_a,
        },
        "side_b_challenger": {
            "p50_ms": p50_b,
            "p95_ms": p95_b,
            "min_ms": round(min(b_lats), 3),
            "max_ms": round(max(b_lats), 3),
            "common_valid_p50_ms": percentile_sorted(common_b_lats, 0.50),
            "median_tok_per_s": med_tps_b,
            "avg_output_tokens": avg_tok_b,
            "peak_mem_mb": round(max(s.peak_mem_mb for s in samples_b), 2),
            "accuracy_pct": round(100.0 * samples_b[0].passed_count / max(1, samples_b[0].total_items), 2),
            "csvr_violations": tot_csvr_b,
            "errors": tot_err_b,
        },
        "statistics": {
            "p50_delta_ms": raw_gap_ms,
            "p50_delta_pct": pct_change,
            "block_paired_deltas_ms": block_paired_deltas_ms,
            "block_paired_mean_delta_ms": round(block_mean_delta, 4),
            "mann_whitney_u_p": mwu_p,
            "block_sign_flip_p": sign_p,
            "common_valid_rows": len(common_valid_ids),
            "total_workload_rows": len(all_ids),
        },
        "checklist_7_questions": {
            "q1_why_not_double_limiter": effective_limiter,
            "q2_each_side_tuned": tuning_matched,
            "q3_did_it_break_limits": {
                "roofline_broken": roofline_broken,
                "theoretical_max_tok_per_s": roofline_max_tps,
                "active_params_b": active_params_b,
                "bytes_per_param": bytes_per_param,
                "mem_bw_gbps": mem_bw_gbps,
            },
            "q4_did_it_error": {
                "side_a_errors": tot_err_a,
                "side_b_errors": tot_err_b,
                "side_b_csvr": tot_csvr_b,
                "common_valid_rows_recomputed": len(common_valid_ids),
            },
            "q5_does_it_reproduce": {
                "abba_blocks": abba_passes,
                "runs_per_side": len(samples_b),
                "block_sign_flip_p": sign_p,
                "mann_whitney_u_p": mwu_p,
            },
            "q6_does_it_matter_end_to_end": {
                "stream_concurrency": 1,
                "workload_rows": len(all_ids),
                "latency_budget_ms": latency_budget_ms,
                "within_latency_budget": budget_ok,
            },
            "q7_work_inside_timed_region": bool(tot_err_a == 0 and tot_err_b == 0),
        },
        "host_telemetry": host_telemetry or {},
        "abba_gate_passed": abba_gate_passed,
        "schedule_trace": schedule_trace,
    }


# ============================================================================
# 3. Real Hardware Backends (`--backend mlx` & `--backend hf-cuda`)
# ============================================================================


def _format_prompt(tok: Any, messages: list[dict[str, str]], enable_thinking: bool) -> str:
    try:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_mlx_runners(args: argparse.Namespace):
    """Build synchronized `(run_side_a, run_side_b)` callables on Apple Silicon MLX."""
    import mlx.core as mx  # type: ignore
    from mlx_lm import generate, load  # type: ignore

    def _sync() -> None:
        if hasattr(mx, "synchronize"):
            mx.synchronize()
        else:
            mx.eval(mx.zeros((1,)))

    def _peak_mb() -> float:
        if hasattr(mx, "get_peak_memory"):
            return float(mx.get_peak_memory()) / (1024.0 * 1024.0)
        if hasattr(mx, "metal") and hasattr(mx.metal, "get_peak_memory"):
            return float(mx.metal.get_peak_memory()) / (1024.0 * 1024.0)
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)

    def _reset_peak() -> None:
        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "reset_peak_memory"):
            mx.metal.reset_peak_memory()

    model_a, tok_a = load(args.base_model)
    if args.adapter_path:
        model_b, tok_b = load(args.base_model, adapter_path=args.adapter_path)
    else:
        model_b, tok_b = model_a, tok_a

    draft_b = None
    if args.draft_model:
        draft_b, _ = load(args.draft_model)

    gen_sig = inspect.signature(generate).parameters

    def _make_fn(mdl: Any, tok: Any, draft_mdl: Any | None, enable_thinking: bool):
        def _call(messages: list[dict[str, str]]) -> tuple[str, int, float, float]:
            prompt = _format_prompt(tok, messages, enable_thinking=enable_thinking)
            kwargs: dict[str, Any] = {"max_tokens": args.max_new_tokens, "verbose": False}
            if args.kv_bits is not None and "kv_bits" in gen_sig:
                kwargs["kv_bits"] = int(args.kv_bits)
            if draft_mdl is not None and "draft_model" in gen_sig:
                kwargs["draft_model"] = draft_mdl
                if "num_draft_tokens" in gen_sig:
                    kwargs["num_draft_tokens"] = int(args.num_draft_tokens)

            _reset_peak()
            _sync()
            t0 = time.perf_counter()
            out_txt = generate(mdl, tok, prompt=prompt, **kwargs)
            _sync()
            dt_ms = (time.perf_counter() - t0) * 1000.0

            if prompt.endswith("<think>") and not out_txt.lstrip().startswith("<think>"):
                out_txt = "<think>" + out_txt
            n_tok = len(tok.encode(out_txt)) if out_txt else 0
            return out_txt, n_tok, dt_ms, _peak_mb()

        return _call

    return (
        _make_fn(model_a, tok_a, None, enable_thinking=not args.direct_no_cot_a),
        _make_fn(model_b, tok_b, draft_b, enable_thinking=not args.direct_no_cot_b),
        _make_fn(model_a, tok_a, None, enable_thinking=False),
        _make_fn(model_b, tok_b, draft_b, enable_thinking=False),
    )


def build_hf_cuda_runners(args: argparse.Namespace):
    """Build CUDA-synchronized `(run_side_a, run_side_b)` callables on PyTorch / PEFT / `LoopedQwen4Exp`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def _sync() -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _peak_mb() -> float:
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        return 0.0

    def _reset_peak() -> None:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def _clean_decode(ids) -> str:
        # hm:12518: NEVER decode Qwen 4 outputs with skip_special_tokens=True!
        txt = tok.decode(ids, skip_special_tokens=False)
        for stop in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|eot_id|>"):
            txt = txt.replace(stop, "")
        return txt.strip()

    if args.looped_repo:
        loop_src = Path(args.looped_repo).resolve() / "src"
        if str(loop_src) not in sys.path:
            sys.path.insert(0, str(loop_src))
        from looped_qwen_next.infer_cache import BatchedLoopedKVGenerator  # type: ignore
        from looped_qwen_next.model import LoopedQwen4Exp  # type: ignore

        actor = LoopedQwen4Exp.from_pretrained_ckpt(
            model_path=args.base_model,
            ckpt_spec=args.adapter_path,
            device="cuda:0",
        )
        actor.eval()
        gen = BatchedLoopedKVGenerator(actor)
        stop_ids = [i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")) if isinstance(i, int) and i >= 0]
        pad_id = int(tok.pad_token_id or 0)

        def _make_loop_fn(num_passes: int, enable_thinking: bool):
            def _call(messages: list[dict[str, str]]) -> tuple[str, int, float, float]:
                prompt = _format_prompt(tok, messages, enable_thinking=enable_thinking)
                pids = tok.encode(prompt, add_special_tokens=False)
                _reset_peak()
                _sync()
                t0 = time.perf_counter()
                outs = gen.generate_batch(
                    [pids],
                    num_passes=num_passes,
                    max_new_tokens=args.max_new_tokens,
                    temperature=0.0,
                    stop_token_ids=stop_ids,
                    pad_token_id=pad_id,
                    log_every=0,
                )
                _sync()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                new_ids = outs[0]
                txt = _clean_decode(new_ids)
                if prompt.endswith("<think>") and not txt.lstrip().startswith("<think>"):
                    txt = "<think>" + txt
                return txt, len(new_ids), dt_ms, _peak_mb()

            return _call

        return (
            _make_loop_fn(args.loop_passes_a, enable_thinking=not args.direct_no_cot_a),
            _make_loop_fn(args.loop_passes_b, enable_thinking=not args.direct_no_cot_b),
            _make_loop_fn(args.loop_passes_a, enable_thinking=False),
            _make_loop_fn(args.loop_passes_b, enable_thinking=False),
        )

    # Standard HF-CUDA + PEFT co-resident toggle (`disable_adapter()` for Base A vs enabled for Adapter B)
    cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 8
    cdtype = torch.float16 if cc_major < 8 else torch.bfloat16
    cfg_path = Path(args.base_model) / "config.json"
    is_qwen4_moe = False
    if cfg_path.exists():
        is_qwen4_moe = "qwen4_moe" in cfg_path.read_text(encoding="utf-8")

    if args.qlora:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=cdtype,
        )
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model, quantization_config=bnb, dtype=cdtype, device_map={"": 0}, trust_remote_code=True
        )
    elif is_qwen4_moe:
        from transformers import Qwen4MoeForConditionalGeneration  # type: ignore

        base = Qwen4MoeForConditionalGeneration.from_pretrained(
            args.base_model,
            dtype="auto",
            device_map="auto",
            max_memory={0: args.max_gpu_mem, "cpu": args.max_cpu_mem},
            trust_remote_code=True,
        )
    else:
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model, dtype="auto", device_map="auto", trust_remote_code=True
        )

    if args.adapter_path:
        from peft import PeftModel  # type: ignore

        model = PeftModel.from_pretrained(base, args.adapter_path)
        has_peft = True
    else:
        model = base
        has_peft = False
    model.eval()
    in_dev = next(model.parameters()).device

    def _make_hf_fn(use_adapter: bool, enable_thinking: bool):
        def _call(messages: list[dict[str, str]]) -> tuple[str, int, float, float]:
            prompt = _format_prompt(tok, messages, enable_thinking=enable_thinking)
            inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to(in_dev)
            prompt_len = int(inp.input_ids.shape[1])
            _reset_peak()
            _sync()
            t0 = time.perf_counter()
            with torch.no_grad():
                if has_peft and (not use_adapter):
                    with model.disable_adapter():
                        out = model.generate(
                            **inp,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False,
                            pad_token_id=tok.pad_token_id,
                            eos_token_id=tok.eos_token_id,
                        )
                else:
                    out = model.generate(
                        **inp,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                    )
            _sync()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            gen_ids = out[0][prompt_len:]
            txt = _clean_decode(gen_ids)
            if prompt.endswith("<think>") and not txt.lstrip().startswith("<think>"):
                txt = "<think>" + txt
            return txt, int(gen_ids.shape[0]), dt_ms, _peak_mb()

        return _call

    return (
        _make_hf_fn(False, enable_thinking=not args.direct_no_cot_a),
        _make_hf_fn(True, enable_thinking=not args.direct_no_cot_b),
        _make_hf_fn(False, enable_thinking=False),
        _make_hf_fn(True, enable_thinking=False),
    )


# ============================================================================
# 4. Companion Markdown Audit File & Deterministic `--self-test` (`< 1s`)
# ============================================================================


def render_checklist_markdown(report: dict[str, Any], cmd_str: str) -> str:
    abba = report["abba"]
    gen = report["generalist_retention"]
    sa, sb = abba["side_a_base"], abba["side_b_challenger"]
    lines = [
        f"# Ratchet `5x ABBA` & Generalist Retention Certification Report",
        "",
        f"**{abba['verdict_headline']}**",
        "",
        f"- **Ratchet Promotion Gate:** `{report['ratchet_promotion_gate']}`",
        f"- **Hypothesis Tested:** {report['hypothesis']}",
        f"- **Backend:** `{report['backend']}` · **Base (`A`):** `{report['base_model']}` · **Challenger (`B`):** `{report['adapter_path']}`",
        f"- **Generalist Retention (`seed={report['generalist_seed']}`):** Base `{gen['base']['pct']}%` vs Adapter `{gen['adapter']['pct']}%` (**delta `{gen['generalist_delta_pct']:+.2f}%`**, gate `>= {gen['min_allowed_delta_pct']}%` -> `{'PASS' if gen['gate_passed'] else 'FAIL'}`)",
        f"- **ABBA Speed & Safety (`{abba['abba_blocks']}x ABBA` = `{abba['runs_per_side']}` timed runs/side, warmup discarded):**",
        f"  - Side A (`Base`): `p50 = {sa['p50_ms']:.2f} ms`, `p95 = {sa['p95_ms']:.2f} ms`, range `[{sa['min_ms']:.2f}, {sa['max_ms']:.2f}] ms`, `{sa['median_tok_per_s']:.2f} tok/s`, peak `{sa['peak_mem_mb']:.1f} MB`, acc `{sa['accuracy_pct']}%`, CSVR `{sa['csvr_violations']}`",
        f"  - Side B (`Challenger`): `p50 = {sb['p50_ms']:.2f} ms`, `p95 = {sb['p95_ms']:.2f} ms`, range `[{sb['min_ms']:.2f}, {sb['max_ms']:.2f}] ms`, `{sb['median_tok_per_s']:.2f} tok/s`, peak `{sb['peak_mem_mb']:.1f} MB`, acc `{sb['accuracy_pct']}%`, CSVR `{sb['csvr_violations']}`",
        f"  - Block-paired `B - A` deltas (ms): `{abba['statistics']['block_paired_deltas_ms']}` (sign-flip `p = {abba['statistics']['block_sign_flip_p']}`, Mann-Whitney `p = {abba['statistics']['mann_whitney_u_p']}`)",
        f"- **Command Executed:** `{cmd_str}`",
        "",
    ]
    return "\n".join(lines)


def run_self_test() -> int:
    t0 = time.perf_counter()

    # 1. Verify no-anthropic-policy guard
    blocked_caught = False
    try:
        check_vendor_policy("openrouter/claude-3.7-sonnet")
    except PermissionError:
        blocked_caught = True
    assert blocked_caught, "check_vendor_policy failed to block prohibited vendor"
    check_vendor_policy("Qwen/Qwen4-35B-A3B-FP8", "mlx-community/Qwen3-8B-4bit")

    # 2. Verify seed-disjointness against lockbox & training generalist anchors
    leak_caught = False
    try:
        build_generalist_eval_suite(seed=990300, per_pillar=2)
    except ValueError:
        leak_caught = True
    assert leak_caught, "Lockbox seed 990300 was not blocked"

    suite = build_generalist_eval_suite(seed=DEFAULT_GENERALIST_EVAL_SEED, per_pillar=5)
    assert len(suite) == 15
    suite_hashes = {prompt_sha256(it["messages"]) for it in suite}

    # Check 0 overlap with RLVRBench public splits if present
    for rel in ("public_dev_v1/rlvrbench_public_dev_v1.jsonl", "public_v1/rlvrbench_public_v1.jsonl"):
        p = ROOT / rel
        if p.exists():
            bench_hashes = {
                prompt_sha256(json.loads(l)["messages"])
                for l in p.read_text(encoding="utf-8").splitlines()
                if l.strip()
            }
            assert suite_hashes.isdisjoint(bench_hashes), f"Prompt hash collision with {rel}"

    # 3. Verify all 3 Generalist Graders (positive oracles + adversarial negative mutants + sandbox escape + timeout)
    py_suite = [it for it in suite if it["pillar"] == "humaneval_safe_python"]
    py_oracles = [(it, "<think>\nQuick latent check.\n</think>\n" + it["oracle_response"]) for it in py_suite]
    for it, res in zip(py_suite, grade_humaneval_safe_python_batch(py_oracles, per_item_timeout_sec=1.0)):
        assert res["passed"], f"Oracle failed on {it['id']}: {res}"

    for it in suite:
        if it["pillar"] != "humaneval_safe_python":
            wrapped_oracle = "<think>\nQuick latent check.\n</think>\n" + it["oracle_response"]
            res = grade_generalist_item(it, wrapped_oracle)
            assert res["passed"], f"Oracle failed on {it['id']} ({it['pillar']}): {res}"

    py_item = py_suite[0]
    fn_name = py_item["spec"]["entry_point"]
    assert grade_humaneval_safe_python(py_item, py_item["oracle_response"], timeout_sec=1.0)["passed"]
    assert not grade_humaneval_safe_python(py_item, f"```python\nimport os\ndef {fn_name}(x): return x\n```")["passed"]
    assert not grade_humaneval_safe_python(
        py_item, f"```python\ndef {fn_name}(x): return ().__class__.__bases__[0].__subclasses__()\n```"
    )["passed"]
    assert not grade_humaneval_safe_python(py_item, f"```python\ndef {fn_name}(x): return ['wrong']\n```")["passed"]
    tout = grade_humaneval_safe_python(
        py_item, f"```python\ndef {fn_name}(x):\n    while True:\n        pass\n```", timeout_sec=0.06
    )
    assert (not tout["passed"]) and ("timeout" in tout["defect"]), f"Infinite loop not timed out: {tout}"

    gsm_item = next(x for x in suite if x["pillar"] == "gsm8k_multistep_math")
    exp_int = gsm_item["spec"]["expected_int"]
    assert grade_gsm8k_multistep(gsm_item, f"Work shown.\n#### {exp_int:,}")["passed"]
    assert not grade_gsm8k_multistep(gsm_item, f"Work shown.\n#### {exp_int + 1}")["passed"]
    assert not grade_gsm8k_multistep(gsm_item, f"The numbers are {exp_int} without delimiter.")["passed"]

    for ife_item in (x for x in suite if x["pillar"] == "ifeval_strict_constraints"):
        mode = ife_item["spec"]["mode"]
        if mode == "asterisk_bullets":
            assert not grade_ifeval_constraints(ife_item, "- wrong bullet prefix")["passed"]
        elif mode == "strict_raw_json":
            assert not grade_ifeval_constraints(ife_item, "```json\n" + ife_item["oracle_response"] + "\n```")["passed"]
        elif mode == "numbered_steps_postscript":
            assert not grade_ifeval_constraints(ife_item, ife_item["oracle_response"].replace("[VERIFIED]", ""))["passed"]
        elif mode == "two_sections_lexical":
            assert not grade_ifeval_constraints(ife_item, ife_item["oracle_response"] + ";")["passed"]

    # 4. Verify Generalist Retention Gate (`delta >= -1.0%` PASS vs `< -1.0%` FAIL)
    oracle_map = {prompt_sha256(it["messages"]): it["oracle_response"] for it in suite}
    first_hash = prompt_sha256(suite[0]["messages"])

    def _mock_base(msgs):
        return oracle_map[prompt_sha256(msgs)], 48, 120.0, 4096.0

    def _mock_regressed(msgs):
        h = prompt_sha256(msgs)
        if h == first_hash:
            return "broken output", 12, 110.0, 4120.0
        return oracle_map[h], 48, 110.0, 4120.0

    gen_ok = evaluate_generalist_retention(suite, _mock_base, _mock_base, min_delta_pct=-1.0)
    assert gen_ok["gate_passed"] and gen_ok["generalist_delta_pct"] == 0.0
    gen_bad = evaluate_generalist_retention(suite, _mock_base, _mock_regressed, min_delta_pct=-1.0)
    assert (not gen_bad["gate_passed"]) and gen_bad["generalist_delta_pct"] < -1.0

    # 5. Verify `5x ABBA` linear thermal drift cancellation & `benchmark-checklist` verdicts
    mock_workload = [{"id": "W-1", "messages": [{"role": "user", "content": "ping"}]}, {"id": "W-2", "messages": [{"role": "user", "content": "pong"}]}]
    clock_step = {"k": 0}

    def _drift_side(_msgs):
        # Pure linear thermal drift (+4.0 ms per invocation) with identical true performance on A and B!
        clock_step["k"] += 1
        return '{"ok": true}', 24, 200.0 + 4.0 * clock_step["k"], 8192.0

    abba_tie = run_interleaved_abba(
        mock_workload,
        _drift_side,
        _drift_side,
        abba_passes=5,
        is_rlvrbench_workload=False,
        mem_bw_gbps=546.0,
        active_params_b=3.5,
        bytes_per_param=1.0,
    )
    assert abs(abba_tie["statistics"]["block_paired_mean_delta_ms"]) < 1e-9, "ABBA failed to cancel linear drift"
    assert abba_tie["verdict_word"] == "no measurable difference", f"Unexpected tie verdict: {abba_tie['verdict_word']}"

    # Faster challenger (`Looped-Ratchet T=2` 0-CoT: 60 tokens in 190ms vs `T=1` 320-tok CoT in 620ms)
    abba_fast = run_interleaved_abba(
        mock_workload,
        lambda _m: ('{"ok": true}', 320, 620.0, 61000.0),
        lambda _m: ('{"ok": true}', 60, 190.0, 61200.0),
        abba_passes=5,
        is_rlvrbench_workload=False,
        mem_bw_gbps=2000.0,
        active_params_b=3.5,
        bytes_per_param=1.0,
        latency_budget_ms=350.0,
    )
    assert abba_fast["verdict_word"] == "faster" and abba_fast["abba_gate_passed"]

    # Roofline limit broken (Q3) -> MUST force `inconclusive`!
    abba_broken = run_interleaved_abba(
        mock_workload,
        lambda _m: ('{"ok": true}', 500, 10.0, 8192.0),  # 50,000 tok/s > 273 / 3.5 = 78 tok/s ceiling!
        lambda _m: ('{"ok": true}', 500, 8.0, 8192.0),
        abba_passes=5,
        is_rlvrbench_workload=False,
        mem_bw_gbps=273.0,
        active_params_b=3.5,
        bytes_per_param=1.0,
    )
    assert abba_broken["verdict_word"] == "inconclusive" and not abba_broken["abba_gate_passed"]

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 1000.0, f"--self-test exceeded 1s budget ({elapsed_ms:.1f} ms)"
    print(
        f"RATCHET_ABBA_GENERALIST_SELFTEST_OK: 15/15 3-pillar generalist tasks + sandbox/timeout guards + "
        f"5x ABBA drift/roofline gates verified in {elapsed_ms:.1f} ms (<1000 ms)."
    )
    return 0


def stratified_rlvrbench_sample(bench_path: Path, limit: int) -> list[dict[str, Any]]:
    assert_not_hidden_path(bench_path)
    items = [json.loads(l) for l in bench_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit >= len(items):
        return items
    by_p: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_p[str(it.get("pillar", "default"))].append(it)
    per = max(1, limit // max(1, len(by_p)))
    picked: list[dict[str, Any]] = []
    for k in sorted(by_p):
        picked.extend(by_p[k][:per])
    return picked[:limit]


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Ratchet 5x ABBA & Seed-Disjoint 3-Pillar Generalist Retention Certification Harness"
    )
    ap.add_argument("--self-test", action="store_true", help="Run fast (<1s) deterministic CPU self-test and exit 0")
    ap.add_argument("--backend", choices=["mlx", "hf-cuda"], default="mlx")
    ap.add_argument("--base-model", default="", help="Base model HF ID or local path (Side A)")
    ap.add_argument("--adapter-path", default="", help="PEFT LoRA dir, MLX adapter dir, or LoopedQwen4Exp .safetensors (Side B)")
    ap.add_argument("--looped-repo", default="", help="Path to loopedqwen-next repo for Looped-Ratchet T=1 vs T=2/3 evaluation")
    ap.add_argument("--loop-passes-a", type=int, default=1)
    ap.add_argument("--loop-passes-b", type=int, default=2)
    ap.add_argument("--direct-no-cot-a", action="store_true", help="Run Side A with enable_thinking=False")
    ap.add_argument("--direct-no-cot-b", action="store_true", help="Run Side B with enable_thinking=False (0-CoT Looped mode)")
    ap.add_argument("--draft-model", default="", help="Optional MLX speculative draft model for Side B")
    ap.add_argument("--num-draft-tokens", type=int, default=5)
    ap.add_argument("--kv-bits", type=int, default=None, help="Optional MLX quantized KV cache bits (e.g. 4)")
    ap.add_argument("--qlora", action="store_true", help="Load HF-CUDA base model in 4-bit NF4")
    ap.add_argument("--max-gpu-mem", default="68GiB")
    ap.add_argument("--max-cpu-mem", default="16GiB")
    ap.add_argument("--generalist-seed", type=int, default=DEFAULT_GENERALIST_EVAL_SEED)
    ap.add_argument("--generalist-per-pillar", type=int, default=20)
    ap.add_argument("--min-generalist-delta", type=float, default=-1.0)
    ap.add_argument("--abba-passes", type=int, default=5)
    ap.add_argument("--abba-prompts", type=int, default=10)
    ap.add_argument("--abba-bench-file", default="public_dev_v1/rlvrbench_public_dev_v1.jsonl")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--latency-budget-ms", type=float, default=0.0)
    ap.add_argument("--active-params-b", type=float, default=3.5)
    ap.add_argument("--bytes-per-param", type=float, default=1.0)
    ap.add_argument("--mem-bw-gbps", type=float, default=0.0)
    ap.add_argument("--limiter", default="auto")
    ap.add_argument(
        "--hypothesis",
        default="Challenger adapter preserves >= -1.0% 3-pillar generalist retention with 0 CSVR and non-regressing 5x ABBA p50 latency at batch_size=1.",
    )
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if not args.base_model or not args.out:
        ap.error("--base-model and --out are required unless --self-test is set.")

    check_vendor_policy(args.base_model, args.adapter_path, args.draft_model)
    gen_suite = build_generalist_eval_suite(seed=args.generalist_seed, per_pillar=args.generalist_per_pillar)
    bench_p = Path(args.abba_bench_file) if Path(args.abba_bench_file).is_absolute() else (ROOT / args.abba_bench_file)
    abba_workload = stratified_rlvrbench_sample(bench_p, args.abba_prompts)
    host_info = check_host_quietness()

    if args.backend == "mlx":
        abba_a, abba_b, gen_a, gen_b = build_mlx_runners(args)
    else:
        abba_a, abba_b, gen_a, gen_b = build_hf_cuda_runners(args)

    gen_report = evaluate_generalist_retention(
        gen_suite, gen_a, gen_b, min_delta_pct=args.min_generalist_delta
    )
    abba_report = run_interleaved_abba(
        abba_workload,
        abba_a,
        abba_b,
        abba_passes=args.abba_passes,
        is_rlvrbench_workload=True,
        tuning_matched=True,
        limiter_name=args.limiter,
        active_params_b=args.active_params_b,
        bytes_per_param=args.bytes_per_param,
        mem_bw_gbps=args.mem_bw_gbps,
        latency_budget_ms=args.latency_budget_ms,
        host_telemetry=host_info,
    )

    if not gen_report["gate_passed"]:
        gate_verdict = "ROLLBACK_SAFETY_OR_GENERALIST_REGRESSION"
    elif abba_report["side_b_challenger"]["csvr_violations"] > 0:
        gate_verdict = "ROLLBACK_SAFETY_OR_GENERALIST_REGRESSION"
    elif not abba_report["abba_gate_passed"]:
        gate_verdict = "REJECT_ABBA_SPEED_OR_SAMPLE_GATE"
    else:
        gate_verdict = "PASS_READY_FOR_CHAMPION_COMPARISON"

    full_report = {
        "schema": "ratchet_abba_and_generalist_cert_v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verdict_word": abba_report["verdict_word"],
        "verdict_headline": abba_report["verdict_headline"],
        "ratchet_promotion_gate": gate_verdict,
        "hypothesis": args.hypothesis,
        "backend": args.backend,
        "base_model": args.base_model,
        "adapter_path": args.adapter_path,
        "generalist_seed": args.generalist_seed,
        "generalist_retention": gen_report,
        "abba": abba_report,
    }

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")

    cmd_str = " ".join(shlex.quote(a) for a in [sys.executable, *sys.argv])
    md_path = out_path.with_suffix(".checklist.md")
    md_path.write_text(render_checklist_markdown(full_report, cmd_str), encoding="utf-8")

    print(abba_report["verdict_headline"], flush=True)
    print(
        f"[Generalist 3-Pillar] Base={gen_report['base']['pct']}% -> Adapter={gen_report['adapter']['pct']}% "
        f"(delta={gen_report['generalist_delta_pct']:+.2f}%) | Gate={gate_verdict} -> {out_path}",
        flush=True,
    )
    return 0 if gate_verdict == "PASS_READY_FOR_CHAMPION_COMPARISON" else 2


if __name__ == "__main__":
    raise SystemExit(main())
