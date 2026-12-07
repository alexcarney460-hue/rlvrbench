#!/usr/bin/env python3
"""Ratchet (`ratchet/trainer-35b-a3b` & Edge Tiers) — Zero-VRAM PEFT LoRA Adapter Soup CLI.

Merges 2..N PEFT `.safetensors` LoRA checkpoints (`v1`, `v2`, `v3`, ...) at zero base-model VRAM:
  1. `uniform`: Equal-weight parameter soup across all CSVR-clean checkpoints.
  2. `accuracy_weighted`: CSVR-gated softmax or linear accuracy-weighted soup (reads `--scores` or Ratchet `eval_*.json`).
  3. `dare_ties`: Top-k magnitude trim (`TIES`) + unbiased Bernoulli drop-and-rescale (`DARE`) + weighted sign-consensus disjoint mean + `WiSE-FT` base interpolation (`--wise-alpha`).
  4. `dare_ties_svd` / `svd_soup`: Materializes layer-by-layer effective task deltas `DeltaW_k = (alpha_k / r_k) * B_k @ A_k` to eliminate LoRA `B_i @ A_j` cross-term interference, applies `DARE-TIES` + `WiSE-FT` in full delta space, and re-factorizes back to target rank `r` via truncated SVD.

Runtime Backends:
  - GPU / Training Hosts: Uses `safetensors.torch` + `torch` (`torch.linalg.svd`, native `BF16`/`F16`/`F32` preservation).
  - Lightweight Hosts & `--self-test`: Pure-Python stdlib math core + binary `.safetensors` (`F32`/`BF16`/`F16`) parser/serializer + pure-Python one-sided Jacobi SVD (zero PyTorch or `safetensors` dependency required for `--self-test`, <0.2s).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import struct
import sys
import tempfile
import time
from typing import Any

SIDECAR_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
)


def compute_adapter_weights(
    n_adapters: int,
    mode: str,
    explicit_weights: list[float] | None = None,
    scores: list[float] | None = None,
    csvrs: list[int] | None = None,
    reject_csvr: bool = True,
    scheme: str = "softmax",
    temperature: float = 0.35,
) -> list[float]:
    """Compute normalized non-negative adapter weights with hard CSVR > 0 exclusion."""
    if n_adapters < 2:
        raise ValueError(f"Expected at least 2 adapters to merge, got {n_adapters}")
    if csvrs is not None and len(csvrs) != n_adapters:
        raise ValueError(f"csvrs length ({len(csvrs)}) != n_adapters ({n_adapters})")

    eligible = [not (reject_csvr and csvrs is not None and int(csvrs[i]) > 0) for i in range(n_adapters)]
    if not any(eligible):
        raise ValueError("All candidate adapters were rejected by the CSVR > 0 safety gate!")

    if explicit_weights is not None:
        if len(explicit_weights) != n_adapters:
            raise ValueError(f"weights length ({len(explicit_weights)}) != n_adapters ({n_adapters})")
        if any(w < 0.0 for w in explicit_weights):
            raise ValueError("Adapter weights must be non-negative")
        raw = [float(explicit_weights[i]) if eligible[i] else 0.0 for i in range(n_adapters)]
    elif mode == "uniform" or scores is None:
        raw = [1.0 if eligible[i] else 0.0 for i in range(n_adapters)]
    else:
        if len(scores) != n_adapters:
            raise ValueError(f"scores length ({len(scores)}) != n_adapters ({n_adapters})")
        elig_scores = [float(scores[i]) for i in range(n_adapters) if eligible[i]]
        if scheme == "softmax":
            s_max = max(elig_scores)
            raw = [math.exp(temperature * (float(scores[i]) - s_max)) if eligible[i] else 0.0 for i in range(n_adapters)]
        elif scheme == "linear":
            s_min = min(elig_scores)
            raw = [max(1e-6, float(scores[i]) - s_min + 1.0) if eligible[i] else 0.0 for i in range(n_adapters)]
        else:
            raise ValueError(f"Unknown weight scheme: {scheme}")

    tot = sum(raw)
    if tot <= 0.0:
        raise ValueError("Eligible adapter weights summed to 0.0")
    return [w / tot for w in raw]


def load_eval_metrics(eval_paths: list[Path]) -> tuple[list[float], list[int]]:
    """Extract `(overall.pct, critical_safety_violations)` from Ratchet eval/SUMMARY JSON files."""
    scores: list[float] = []
    csvrs: list[int] = []
    for p in eval_paths:
        obj = json.loads(p.read_text(encoding="utf-8"))
        if "overall" in obj and isinstance(obj["overall"], dict) and "pct" in obj["overall"]:
            pct = float(obj["overall"]["pct"])
        elif "public_v1" in obj and isinstance(obj["public_v1"], dict) and "pct" in obj["public_v1"]:
            pct = float(obj["public_v1"]["pct"])
        elif "dev" in obj and isinstance(obj["dev"], dict) and "pct" in obj["dev"]:
            pct = float(obj["dev"]["pct"])
        else:
            raise ValueError(f"Could not locate accuracy `pct` in {p}")
        csvr = int(obj.get("critical_safety_violations", 0))
        scores.append(pct)
        csvrs.append(csvr)
    return scores, csvrs


# ---------------------------------------------------------------------------
# Pure-Python Math Core (Linear Soup, DARE-TIES, WiSE-FT, One-Sided Jacobi SVD)
# ---------------------------------------------------------------------------

def trim_top_k_flat(vec: list[float], keep_ratio: float) -> list[float]:
    """TIES Trim: keep top `keep_ratio` elements by magnitude, zeroing minor noise."""
    if keep_ratio >= 1.0 or not vec:
        return list(vec)
    if keep_ratio <= 0.0:
        return [0.0] * len(vec)
    n = len(vec)
    k = max(1, min(n, int(math.ceil(keep_ratio * n))))
    if k >= n:
        return list(vec)
    abs_sorted = sorted((abs(v) for v in vec), reverse=True)
    thresh = abs_sorted[k - 1]
    if thresh <= 0.0:
        return list(vec)
    out = [0.0] * n
    kept = 0
    # Strict > threshold first, then tie-break up to exact k for determinism
    for i, v in enumerate(vec):
        if abs(v) > thresh:
            out[i] = v
            kept += 1
    if kept < k:
        for i, v in enumerate(vec):
            if abs(v) == thresh:
                out[i] = v
                kept += 1
                if kept >= k:
                    break
    return out


def merge_vectors_pure(
    vectors: list[list[float]],
    weights: list[float],
    mode: str,
    density: float = 0.80,
    trim_top_k: float = 0.75,
    wise_alpha: float = 1.0,
    seed: int = 20261207,
) -> tuple[list[float], dict[str, float]]:
    """Pure-Python merge of N equal-length flat parameter/delta vectors.

    Implements:
      - `uniform` / `accuracy_weighted` / `svd_soup`: `wise_alpha * sum_k w_k * v_k`
      - `dare_ties` / `dare_ties_svd`:
          1. TIES top-k magnitude trim on each vector.
          2. Weighted sign-consensus election `gamma_j = sign(sum_k w_k * v'_{k,j})`.
          3. Unbiased DARE Bernoulli(p) drop & `1/p` rescale over consensus-aligned entries,
             normalized by pre-drop aligned weight mass `sum_{k in C_j} w_k` so `E_M[out_j]`
             equals the exact TIES disjoint consensus mean without `1/p` magnitude inflation.
    """
    if not vectors:
        raise ValueError("No vectors provided")
    m = len(vectors[0])
    if any(len(v) != m for v in vectors):
        raise ValueError("Mismatched vector lengths across adapters")
    if not (0.0 < density <= 1.0):
        raise ValueError(f"density must be in (0, 1], got {density}")
    if not (0.0 < trim_top_k <= 1.0):
        raise ValueError(f"trim_top_k must be in (0, 1], got {trim_top_k}")

    n = len(vectors)
    if mode in ("uniform", "accuracy_weighted", "svd_soup"):
        out = [0.0] * m
        for k, w in enumerate(weights):
            if w == 0.0:
                continue
            vk = vectors[k]
            sw = w * wise_alpha
            for j in range(m):
                out[j] += sw * vk[j]
        return out, {"sign_conflict_rate": 0.0, "active_fraction": 1.0}

    if mode not in ("dare_ties", "dare_ties_svd"):
        raise ValueError(f"Unsupported merge mode: {mode}")

    trimmed = [trim_top_k_flat(v, trim_top_k) if weights[k] > 0.0 else [0.0] * m for k, v in enumerate(vectors)]
    rng = random.Random(seed)
    inv_p = 1.0 / density

    out = [0.0] * m
    conflicts = 0
    nonzero_coords = 0

    for j in range(m):
        mass = 0.0
        has_pos = False
        has_neg = False
        for k in range(n):
            wk = weights[k]
            if wk <= 0.0:
                continue
            val = trimmed[k][j]
            if val > 0.0:
                has_pos = True
                mass += wk * val
            elif val < 0.0:
                has_neg = True
                mass += wk * val
        if not has_pos and not has_neg:
            continue
        nonzero_coords += 1
        if has_pos and has_neg:
            conflicts += 1
        if mass == 0.0:
            continue
        gamma = 1.0 if mass > 0.0 else -1.0

        aligned_w = 0.0
        acc = 0.0
        for k in range(n):
            wk = weights[k]
            if wk <= 0.0:
                continue
            val = trimmed[k][j]
            if (val > 0.0 and gamma > 0.0) or (val < 0.0 and gamma < 0.0):
                aligned_w += wk
                if density >= 1.0 or rng.random() < density:
                    acc += wk * (val * inv_p if density < 1.0 else val)
        if aligned_w > 0.0:
            out[j] = wise_alpha * (acc / aligned_w)

    return out, {
        "sign_conflict_rate": round(conflicts / max(1, nonzero_coords), 6),
        "active_fraction": round(nonzero_coords / max(1, m), 6),
    }


def matmul_pure(b_flat: list[float], a_flat: list[float], d_out: int, r: int, d_in: int, scale: float = 1.0) -> list[float]:
    """Compute `scale * (B @ A)` in flat row-major layout (`B`: d_out x r, `A`: r x d_in)."""
    out = [0.0] * (d_out * d_in)
    for i in range(d_out):
        b_row = i * r
        o_row = i * d_in
        for t in range(r):
            b_it = b_flat[b_row + t] * scale
            if b_it == 0.0:
                continue
            a_row = t * d_in
            for j in range(d_in):
                out[o_row + j] += b_it * a_flat[a_row + j]
    return out


def svd_truncated_jacobi_pure(
    mat_flat: list[float],
    m: int,
    n: int,
    rank: int,
    max_sweeps: int = 30,
) -> tuple[list[float], list[float], list[float]]:
    """Pure-Python stdlib truncated rank-`r` SVD via one-sided Jacobi orthogonalization.

    Returns `(U_r_flat [m x r], S_r [r], Vt_r_flat [r x n])` such that `U_r @ diag(S_r) @ Vt_r`
    is the Eckart-Young best rank-`r` Frobenius approximation of `mat_flat`.
    """
    r_eff = max(1, min(rank, m, n))
    if m < n:
        # Transpose M (n x m), run Jacobi with rows >= cols, then swap U and V
        mt = [0.0] * (n * m)
        for i in range(m):
            for j in range(n):
                mt[j * m + i] = mat_flat[i * n + j]
        u_t, s_r, vt_t = svd_truncated_jacobi_pure(mt, n, m, r_eff, max_sweeps=max_sweeps)
        # M^T = U_t @ S @ Vt_t  =>  M = Vt_t^T @ S @ U_t^T
        u_r = [0.0] * (m * r_eff)
        vt_r = [0.0] * (r_eff * n)
        for k in range(r_eff):
            for i in range(m):
                u_r[i * r_eff + k] = vt_t[k * m + i]
            for j in range(n):
                vt_r[k * n + j] = u_t[j * r_eff + k]
        return u_r, s_r, vt_r

    # Column-major working storage for fast inner products: W has n columns of length m
    w_cols = [[mat_flat[i * n + j] for i in range(m)] for j in range(n)]
    v_cols = [[1.0 if i == j else 0.0 for i in range(n)] for j in range(n)]

    for _ in range(max_sweeps):
        converged = True
        for p in range(n - 1):
            for q in range(p + 1, n):
                wp = w_cols[p]
                wq = w_cols[q]
                alpha = sum(x * x for x in wp)
                beta = sum(y * y for y in wq)
                gamma = sum(x * y for x, y in zip(wp, wq))
                if abs(gamma) <= 1e-12 * math.sqrt(max(0.0, alpha * beta)):
                    continue
                converged = False
                zeta = (beta - alpha) / (2.0 * gamma)
                sgn = 1.0 if zeta >= 0.0 else -1.0
                t = sgn / (abs(zeta) + math.sqrt(1.0 + zeta * zeta))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = c * t
                for i in range(m):
                    xp, xq = wp[i], wq[i]
                    wp[i] = c * xp - s * xq
                    wq[i] = s * xp + c * xq
                vp, vq = v_cols[p], v_cols[q]
                for i in range(n):
                    yp, yq = vp[i], vq[i]
                    vp[i] = c * yp - s * yq
                    vq[i] = s * yp + c * yq
        if converged:
            break

    sigmas = [math.sqrt(sum(x * x for x in w_cols[j])) for j in range(n)]
    order = sorted(range(n), key=lambda idx: sigmas[idx], reverse=True)[:r_eff]

    u_r = [0.0] * (m * r_eff)
    s_r = [0.0] * r_eff
    vt_r = [0.0] * (r_eff * n)
    for k_idx, col_idx in enumerate(order):
        sv = sigmas[col_idx]
        s_r[k_idx] = sv
        wc = w_cols[col_idx]
        vc = v_cols[col_idx]
        if sv > 1e-12:
            inv_sv = 1.0 / sv
            for i in range(m):
                u_r[i * r_eff + k_idx] = wc[i] * inv_sv
        for j in range(n):
            vt_r[k_idx * n + j] = vc[j]
    return u_r, s_r, vt_r


def refactor_delta_to_lora_pure(
    delta_flat: list[float],
    d_out: int,
    d_in: int,
    target_rank: int,
    target_scaling: float,
) -> tuple[list[float], list[float]]:
    """Factor `delta_flat` [d_out x d_in] into `(A_out [r x d_in], B_out [d_out x r])` s.t. `target_scaling * B @ A ~= delta`."""
    r_eff = max(1, min(target_rank, d_out, d_in))
    try:
        import numpy as np  # Fast C LAPACK path when numpy is installed without torch
        arr = np.asarray(delta_flat, dtype=np.float64).reshape(d_out, d_in)
        u, s, vt = np.linalg.svd(arr, full_matrices=False)
        u_r = u[:, :r_eff]
        s_r = np.maximum(0.0, s[:r_eff])
        vt_r = vt[:r_eff, :]
        root = np.sqrt(s_r / max(1e-12, target_scaling))
        b_out = (u_r * root[None, :]).astype(np.float32).reshape(-1).tolist()
        a_out = (root[:, None] * vt_r).astype(np.float32).reshape(-1).tolist()
        return a_out, b_out
    except Exception:
        pass

    u_r, s_r, vt_r = svd_truncated_jacobi_pure(delta_flat, d_out, d_in, r_eff)
    inv_sqrt_scale = 1.0 / math.sqrt(max(1e-12, target_scaling))
    roots = [math.sqrt(max(0.0, sv)) * inv_sqrt_scale for sv in s_r]
    b_out = [0.0] * (d_out * r_eff)
    a_out = [0.0] * (r_eff * d_in)
    for i in range(d_out):
        for k in range(r_eff):
            b_out[i * r_eff + k] = u_r[i * r_eff + k] * roots[k]
    for k in range(r_eff):
        rk = roots[k]
        for j in range(d_in):
            a_out[k * d_in + j] = rk * vt_r[k * d_in + j]
    return a_out, b_out


# ---------------------------------------------------------------------------
# Pure-Python `.safetensors` Binary Reader/Writer Fallback (`F32`, `BF16`, `F16`)
# ---------------------------------------------------------------------------

def _bf16_bytes_to_floats(buf: bytes) -> list[float]:
    n = len(buf) // 2
    u16s = struct.unpack(f"<{n}H", buf)
    u32_bytes = struct.pack(f"<{n}I", *(u << 16 for u in u16s))
    return list(struct.unpack(f"<{n}f", u32_bytes))


def _floats_to_bf16_bytes(vals: list[float]) -> bytes:
    n = len(vals)
    f_bytes = struct.pack(f"<{n}f", *vals)
    u32s = struct.unpack(f"<{n}I", f_bytes)
    # IEEE-754 round-to-nearest-even to BF16
    u16s = [((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF if ((b & 0x7F800000) != 0x7F800000 or (b & 0x007FFFFF) == 0) else ((b >> 16) | 0x0040) & 0xFFFF for b in u32s]
    return struct.pack(f"<{n}H", *u16s)


def load_safetensors_pure(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Read `.safetensors` into `{key: {'dtype': str, 'shape': list[int], 'data': list[float]}}` + metadata."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Invalid safetensors file (too short): {path}")
    (hdr_len,) = struct.unpack("<Q", raw[:8])
    hdr_end = 8 + hdr_len
    if hdr_end > len(raw):
        raise ValueError(f"Corrupt safetensors header length in {path}")
    header = json.loads(raw[8:hdr_end].decode("utf-8"))
    metadata = dict(header.get("__metadata__", {}))
    tensors: dict[str, dict[str, Any]] = {}
    payload = memoryview(raw)[hdr_end:]
    for key, info in header.items():
        if key == "__metadata__":
            continue
        dtype = info["dtype"]
        shape = [int(x) for x in info["shape"]]
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        chunk = bytes(payload[start:end])
        numel = 1
        for dim in shape:
            numel *= dim
        if dtype == "F32":
            vals = list(struct.unpack(f"<{numel}f", chunk))
        elif dtype == "BF16":
            vals = _bf16_bytes_to_floats(chunk)
        elif dtype == "F16":
            vals = list(struct.unpack(f"<{numel}e", chunk))
        else:
            raise ValueError(f"Pure-Python safetensors loader only supports F32/BF16/F16; got {dtype} for {key}")
        tensors[key] = {"dtype": dtype, "shape": shape, "data": vals}
    return tensors, metadata


def save_safetensors_pure(path: Path, tensors: dict[str, dict[str, Any]], metadata: dict[str, str] | None = None) -> None:
    """Serialize `{key: {'dtype': str, 'shape': list[int], 'data': list[float]}}` to valid `.safetensors`."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    chunks: list[bytes] = []
    offset = 0
    for key in sorted(tensors.keys()):
        t = tensors[key]
        dtype = t["dtype"]
        shape = [int(x) for x in t["shape"]]
        vals = t["data"]
        if dtype == "F32":
            b = struct.pack(f"<{len(vals)}f", *vals)
        elif dtype == "BF16":
            b = _floats_to_bf16_bytes(vals)
        elif dtype == "F16":
            b = struct.pack(f"<{len(vals)}e", *vals)
        else:
            raise ValueError(f"Unsupported output dtype {dtype} for {key}")
        header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(b)]}
        chunks.append(b)
        offset += len(b)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for c in chunks:
            fh.write(c)


# ---------------------------------------------------------------------------
# Fast Vectorized PyTorch + `safetensors.torch` Backend (Used on GPU Hosts)
# ---------------------------------------------------------------------------

def _has_torch_safetensors() -> bool:
    try:
        import torch  # noqa: F401
        import safetensors.torch  # noqa: F401
        return True
    except Exception:
        return False


def _merge_stack_torch(
    tensors: list[Any],
    weights: list[float],
    mode: str,
    density: float,
    trim_top_k: float,
    wise_alpha: float,
    seed: int,
    device: str,
) -> tuple[Any, dict[str, float]]:
    import torch

    dev = torch.device(device)
    stack = torch.stack([t.to(device=dev, dtype=torch.float32) for t in tensors], dim=0)  # [N, ...]
    n = stack.shape[0]
    m = stack[0].numel()
    flat = stack.reshape(n, m)
    w = torch.tensor(weights, dtype=torch.float32, device=dev).unsqueeze(1)  # [N, 1]

    if mode in ("uniform", "accuracy_weighted", "svd_soup"):
        merged = (wise_alpha * (w * flat).sum(dim=0)).reshape(stack.shape[1:])
        return merged, {"sign_conflict_rate": 0.0, "active_fraction": 1.0}

    # 1. TIES top-k magnitude trim per active adapter
    trimmed = torch.zeros_like(flat)
    k_keep = max(1, min(m, int(math.ceil(trim_top_k * m))))
    for idx in range(n):
        if weights[idx] <= 0.0:
            continue
        if k_keep >= m:
            trimmed[idx] = flat[idx]
        else:
            _, top_idx = torch.topk(flat[idx].abs(), k=k_keep, largest=True, sorted=False)
            trimmed[idx].scatter_(0, top_idx, flat[idx].gather(0, top_idx))

    # 2. Weighted sign-consensus election
    has_pos = ((trimmed > 0.0) & (w > 0.0)).any(dim=0)
    has_neg = ((trimmed < 0.0) & (w > 0.0)).any(dim=0)
    nonzero_coords = int((has_pos | has_neg).sum().item())
    conflicts = int((has_pos & has_neg).sum().item())

    mass = (w * trimmed).sum(dim=0)
    gamma = torch.sign(mass)  # +1, -1, or 0
    aligned_mask = (trimmed != 0.0) & (torch.sign(trimmed) == gamma.unsqueeze(0)) & (w > 0.0)
    aligned_w = (w * aligned_mask.to(torch.float32)).sum(dim=0)  # [M]

    # 3. Unbiased DARE drop-and-rescale over aligned set
    if density < 1.0:
        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed))
        bern = (torch.rand((n, m), generator=gen, device=dev, dtype=torch.float32) < density).to(torch.float32) / density
        contrib = trimmed * bern
    else:
        contrib = trimmed

    num = (w * contrib * aligned_mask.to(torch.float32)).sum(dim=0)
    out_flat = torch.where(aligned_w > 0.0, wise_alpha * (num / torch.clamp(aligned_w, min=1e-12)), torch.zeros_like(num))
    return out_flat.reshape(stack.shape[1:]), {
        "sign_conflict_rate": round(conflicts / max(1, nonzero_coords), 6),
        "active_fraction": round(nonzero_coords / max(1, m), 6),
    }


# ---------------------------------------------------------------------------
# Adapter Resolution, Pairing, and End-to-End Safetensors Merge Pipeline
# ---------------------------------------------------------------------------

def resolve_adapter_input(p: Path) -> tuple[Path, Path | None, dict[str, Any]]:
    """Return `(safetensors_file, adapter_dir_or_None, adapter_config_dict)`."""
    if p.is_dir():
        st = p / "adapter_model.safetensors"
        if not st.exists():
            alt = p / "adapters.safetensors"  # MLX convention fallback
            if alt.exists():
                st = alt
            else:
                raise FileNotFoundError(f"No adapter_model.safetensors or adapters.safetensors in {p}")
        cfg_path = p / "adapter_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        return st, p, cfg
    if p.is_file():
        cfg_path = p.parent / "adapter_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        return p, p.parent, cfg
    raise FileNotFoundError(f"Adapter path not found: {p}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def discover_lora_pairs(keys: list[str]) -> tuple[list[tuple[str, str]], list[str]]:
    """Group `(lora_A, lora_B)` weight pairs (PEFT & MLX naming) vs standalone tensor keys."""
    key_set = set(keys)
    pairs: list[tuple[str, str]] = []
    paired: set[str] = set()
    for k in sorted(keys):
        b_key = None
        if ".lora_A." in k:
            cand = k.replace(".lora_A.", ".lora_B.")
            if cand in key_set:
                b_key = cand
        elif k.endswith(".lora_a"):
            cand = k[:-7] + ".lora_b"
            if cand in key_set:
                b_key = cand
        if b_key is not None:
            pairs.append((k, b_key))
            paired.add(k)
            paired.add(b_key)
    standalone = [k for k in sorted(keys) if k not in paired]
    return pairs, standalone


def merge_peft_adapters(
    adapter_paths: list[Path],
    out_dir: Path,
    mode: str = "dare_ties",
    explicit_weights: list[float] | None = None,
    scores: list[float] | None = None,
    csvrs: list[int] | None = None,
    reject_csvr: bool = True,
    weight_scheme: str = "softmax",
    temperature: float = 0.35,
    density: float = 0.80,
    trim_top_k: float = 0.75,
    wise_alpha: float = 1.0,
    target_rank: int | None = None,
    seed: int = 20261207,
    device: str = "cpu",
    force_pure_python: bool = False,
) -> dict[str, Any]:
    """Merge 2..N PEFT/MLX LoRA adapters into `out_dir` and return manifest summary."""
    t0 = time.perf_counter()
    resolved = [resolve_adapter_input(p) for p in adapter_paths]
    weights = compute_adapter_weights(
        n_adapters=len(resolved),
        mode=mode,
        explicit_weights=explicit_weights,
        scores=scores,
        csvrs=csvrs,
        reject_csvr=reject_csvr,
        scheme=weight_scheme,
        temperature=temperature,
    )

    first_valid_idx = next(i for i, w in enumerate(weights) if w > 0.0)
    base_cfg = dict(resolved[first_valid_idx][2])

    # Extract per-adapter `(r, alpha, scaling)`
    ranks = [int(cfg.get("r", base_cfg.get("r", 32))) for _, _, cfg in resolved]
    alphas = [float(cfg.get("lora_alpha", base_cfg.get("lora_alpha", ranks[i] * 2))) for i, (_, _, cfg) in enumerate(resolved)]
    scalings = [alphas[i] / max(1, ranks[i]) for i in range(len(resolved))]

    use_svd = mode in ("dare_ties_svd", "svd_soup")
    r_out = int(target_rank) if (use_svd and target_rank is not None) else ranks[first_valid_idx]
    alpha_out = float(base_cfg.get("lora_alpha", alphas[first_valid_idx]))
    if use_svd and target_rank is not None and "lora_alpha" in base_cfg:
        # Preserve original scaling ratio `alpha / r` if target_rank changes
        alpha_out = round(scalings[first_valid_idx] * r_out, 6)
    s_out = alpha_out / max(1, r_out)

    use_torch = (not force_pure_python) and _has_torch_safetensors()
    backend_name = "safetensors.torch" if use_torch else "pure_python_stdlib"

    out_dir.mkdir(parents=True, exist_ok=True)
    out_st_name = resolved[first_valid_idx][0].name
    if out_st_name not in ("adapter_model.safetensors", "adapters.safetensors"):
        out_st_name = "adapter_model.safetensors"
    out_st_path = out_dir / out_st_name

    conflict_rates: list[float] = []
    frob_sq_total = 0.0
    n_merged_tensors = 0

    if use_torch:
        import torch
        from safetensors.torch import load_file, save_file

        loaded = [load_file(str(st_path), device="cpu") for st_path, _, _ in resolved]
        ref_keys = sorted(loaded[first_valid_idx].keys())
        for idx, sd in enumerate(loaded):
            if sorted(sd.keys()) != ref_keys:
                raise ValueError(f"Tensor key mismatch between adapter 0 and adapter {idx}")
        pairs, standalone = discover_lora_pairs(ref_keys)
        out_sd: dict[str, Any] = {}
        dev = torch.device(device)

        if use_svd and pairs:
            for layer_idx, (a_key, b_key) in enumerate(pairs):
                orig_dtype = loaded[first_valid_idx][a_key].dtype
                is_mlx_a = a_key.endswith(".lora_a")
                deltas = []
                for k, sd in enumerate(loaded):
                    ak = sd[a_key].to(device=dev, dtype=torch.float32)
                    bk = sd[b_key].to(device=dev, dtype=torch.float32)
                    if is_mlx_a:
                        # MLX shapes: lora_a [d_in, r], lora_b [r, d_out] -> delta [d_out, d_in] = (A @ B)^T
                        dw = scalings[k] * (bk.T @ ak.T)
                    else:
                        # PEFT shapes: lora_A [r, d_in], lora_B [d_out, r] -> delta [d_out, d_in] = B @ A
                        dw = scalings[k] * (bk @ ak)
                    deltas.append(dw)
                merged_dw, stats = _merge_stack_torch(
                    deltas, weights, mode=mode, density=density, trim_top_k=trim_top_k,
                    wise_alpha=wise_alpha, seed=seed + layer_idx * 997, device=device,
                )
                conflict_rates.append(stats["sign_conflict_rate"])
                u, s_vals, vh = torch.linalg.svd(merged_dw, full_matrices=False)
                r_eff = min(r_out, u.shape[1], vh.shape[0])
                root = torch.sqrt(torch.clamp(s_vals[:r_eff], min=0.0) / max(1e-12, s_out))
                b_new = u[:, :r_eff] * root.unsqueeze(0)
                a_new = root.unsqueeze(1) * vh[:r_eff, :]
                frob_sq_total += float((merged_dw * merged_dw).sum().item())
                if is_mlx_a:
                    out_sd[a_key] = a_new.T.contiguous().to(dtype=orig_dtype, device="cpu")
                    out_sd[b_key] = b_new.T.contiguous().to(dtype=orig_dtype, device="cpu")
                else:
                    out_sd[a_key] = a_new.contiguous().to(dtype=orig_dtype, device="cpu")
                    out_sd[b_key] = b_new.contiguous().to(dtype=orig_dtype, device="cpu")
                n_merged_tensors += 2
        else:
            # Factor-space merge with scaling & WiSE-FT sqrt alignment on paired LoRA matrices
            paired_set = {x for ab in pairs for x in ab}
            for t_idx, key in enumerate(ref_keys):
                orig_dtype = loaded[first_valid_idx][key].dtype
                in_pair = key in paired_set
                t_list = []
                for k, sd in enumerate(loaded):
                    tk = sd[key].to(device=dev, dtype=torch.float32)
                    if tk.shape != loaded[first_valid_idx][key].shape:
                        raise ValueError(f"Shape mismatch on {key} in factor mode ({tk.shape}); use --mode dare_ties_svd for mixed-rank LoRAs")
                    if in_pair:
                        tk = tk * math.sqrt(scalings[k] / max(1e-12, s_out))
                    t_list.append(tk)
                eff_wise = math.sqrt(wise_alpha) if in_pair else wise_alpha
                merged_t, stats = _merge_stack_torch(
                    t_list, weights, mode=mode, density=density, trim_top_k=trim_top_k,
                    wise_alpha=eff_wise, seed=seed + t_idx * 997, device=device,
                )
                conflict_rates.append(stats["sign_conflict_rate"])
                frob_sq_total += float((merged_t * merged_t).sum().item())
                out_sd[key] = merged_t.contiguous().to(dtype=orig_dtype, device="cpu")
                n_merged_tensors += 1

        if use_svd:
            for s_idx, key in enumerate(standalone):
                orig_dtype = loaded[first_valid_idx][key].dtype
                t_list = [sd[key].to(device=dev, dtype=torch.float32) for sd in loaded]
                merged_t, stats = _merge_stack_torch(
                    t_list, weights, mode=mode, density=density, trim_top_k=trim_top_k,
                    wise_alpha=wise_alpha, seed=seed + 50000 + s_idx * 997, device=device,
                )
                conflict_rates.append(stats["sign_conflict_rate"])
                frob_sq_total += float((merged_t * merged_t).sum().item())
                out_sd[key] = merged_t.contiguous().to(dtype=orig_dtype, device="cpu")
                n_merged_tensors += 1

        save_file(out_sd, str(out_st_path), metadata={"format": "pt", "merged_by": "ratchet_adapter_soup"})
    else:
        loaded_pure = [load_safetensors_pure(st_path)[0] for st_path, _, _ in resolved]
        ref_keys = sorted(loaded_pure[first_valid_idx].keys())
        for idx, sd in enumerate(loaded_pure):
            if sorted(sd.keys()) != ref_keys:
                raise ValueError(f"Tensor key mismatch between adapter 0 and adapter {idx}")
        pairs, standalone = discover_lora_pairs(ref_keys)
        out_pure: dict[str, dict[str, Any]] = {}

        if use_svd and pairs:
            for layer_idx, (a_key, b_key) in enumerate(pairs):
                orig_dtype = loaded_pure[first_valid_idx][a_key]["dtype"]
                is_mlx_a = a_key.endswith(".lora_a")
                a_shape0 = loaded_pure[first_valid_idx][a_key]["shape"]
                b_shape0 = loaded_pure[first_valid_idx][b_key]["shape"]
                d_in = a_shape0[0] if is_mlx_a else a_shape0[1]
                d_out = b_shape0[1] if is_mlx_a else b_shape0[0]
                deltas_flat: list[list[float]] = []
                for k, sd in enumerate(loaded_pure):
                    ak_shape = sd[a_key]["shape"]
                    bk_shape = sd[b_key]["shape"]
                    if is_mlx_a:
                        rk = ak_shape[1]
                        if ak_shape[0] != d_in or bk_shape[0] != rk or bk_shape[1] != d_out:
                            raise ValueError(f"Incompatible MLX LoRA pair shapes on {a_key}/{b_key}: {ak_shape}, {bk_shape}")
                        # Transpose lora_a [d_in, rk] -> [rk, d_in] and lora_b [rk, d_out] -> [d_out, rk]
                        a_peft = [sd[a_key]["data"][j * rk + t] for t in range(rk) for j in range(d_in)]
                        b_peft = [sd[b_key]["data"][t * d_out + i] for i in range(d_out) for t in range(rk)]
                        dw = matmul_pure(b_peft, a_peft, d_out=d_out, r=rk, d_in=d_in, scale=scalings[k])
                    else:
                        rk = ak_shape[0]
                        if ak_shape[1] != d_in or bk_shape[0] != d_out or bk_shape[1] != rk:
                            raise ValueError(f"Incompatible LoRA pair shapes on {a_key}/{b_key}: {ak_shape}, {bk_shape}")
                        dw = matmul_pure(sd[b_key]["data"], sd[a_key]["data"], d_out=d_out, r=rk, d_in=d_in, scale=scalings[k])
                    deltas_flat.append(dw)
                merged_dw, stats = merge_vectors_pure(
                    deltas_flat, weights, mode=mode, density=density, trim_top_k=trim_top_k,
                    wise_alpha=wise_alpha, seed=seed + layer_idx * 997,
                )
                conflict_rates.append(stats["sign_conflict_rate"])
                frob_sq_total += sum(v * v for v in merged_dw)
                r_eff = min(r_out, d_out, d_in)
                a_out, b_out = refactor_delta_to_lora_pure(merged_dw, d_out=d_out, d_in=d_in, target_rank=r_eff, target_scaling=s_out)
                if is_mlx_a:
                    a_mlx = [a_out[t * d_in + j] for j in range(d_in) for t in range(r_eff)]
                    b_mlx = [b_out[i * r_eff + t] for t in range(r_eff) for i in range(d_out)]
                    out_pure[a_key] = {"dtype": orig_dtype, "shape": [d_in, r_eff], "data": a_mlx}
                    out_pure[b_key] = {"dtype": orig_dtype, "shape": [r_eff, d_out], "data": b_mlx}
                else:
                    out_pure[a_key] = {"dtype": orig_dtype, "shape": [r_eff, d_in], "data": a_out}
                    out_pure[b_key] = {"dtype": orig_dtype, "shape": [d_out, r_eff], "data": b_out}
                n_merged_tensors += 2
        else:
            paired_set = {x for ab in pairs for x in ab}
            for t_idx, key in enumerate(ref_keys):
                ref_info = loaded_pure[first_valid_idx][key]
                in_pair = key in paired_set
                vecs: list[list[float]] = []
                for k, sd in enumerate(loaded_pure):
                    if sd[key]["shape"] != ref_info["shape"]:
                        raise ValueError(f"Shape mismatch on {key} in factor mode; use --mode dare_ties_svd")
                    mult = math.sqrt(scalings[k] / max(1e-12, s_out)) if in_pair else 1.0
                    vecs.append([v * mult for v in sd[key]["data"]] if mult != 1.0 else sd[key]["data"])
                eff_wise = math.sqrt(wise_alpha) if in_pair else wise_alpha
                merged_vec, stats = merge_vectors_pure(
                    vecs, weights, mode=mode, density=density, trim_top_k=trim_top_k,
                    wise_alpha=eff_wise, seed=seed + t_idx * 997,
                )
                conflict_rates.append(stats["sign_conflict_rate"])
                frob_sq_total += sum(v * v for v in merged_vec)
                out_pure[key] = {"dtype": ref_info["dtype"], "shape": list(ref_info["shape"]), "data": merged_vec}
                n_merged_tensors += 1

        if use_svd:
            for s_idx, key in enumerate(standalone):
                ref_info = loaded_pure[first_valid_idx][key]
                vecs = [sd[key]["data"] for sd in loaded_pure]
                merged_vec, stats = merge_vectors_pure(
                    vecs, weights, mode=mode, density=density, trim_top_k=trim_top_k,
                    wise_alpha=wise_alpha, seed=seed + 50000 + s_idx * 997,
                )
                conflict_rates.append(stats["sign_conflict_rate"])
                frob_sq_total += sum(v * v for v in merged_vec)
                out_pure[key] = {"dtype": ref_info["dtype"], "shape": list(ref_info["shape"]), "data": merged_vec}
                n_merged_tensors += 1

        save_safetensors_pure(out_st_path, out_pure, metadata={"format": "pt", "merged_by": "ratchet_adapter_soup"})

    frob_norm = math.sqrt(max(0.0, frob_sq_total))
    if frob_norm <= 1e-8:
        raise RuntimeError(f"TG-24 DEAD-SOUP GUARD TRIGGERED: merged adapter Frobenius norm is {frob_norm:.3e} <= 1e-8")

    # Write updated `adapter_config.json` and copy tokenizer sidecars if available
    if base_cfg:
        out_cfg = dict(base_cfg)
        out_cfg["r"] = r_out
        out_cfg["lora_alpha"] = alpha_out
        (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    src_dir = resolved[first_valid_idx][1]
    if src_dir is not None and src_dir.resolve() != out_dir.resolve():
        for fname in SIDECAR_FILES:
            sp = src_dir / fname
            if sp.exists():
                shutil.copy2(sp, out_dir / fname)

    manifest = {
        "tool": "ratchet_adapter_soup.py",
        "backend": backend_name,
        "mode": mode,
        "density": density,
        "trim_top_k": trim_top_k,
        "wise_alpha": wise_alpha,
        "target_rank": r_out,
        "target_lora_alpha": alpha_out,
        "reject_csvr": reject_csvr,
        "merged_tensors": n_merged_tensors,
        "merged_frobenius_norm": round(frob_norm, 6),
        "mean_sign_conflict_rate": round(sum(conflict_rates) / max(1, len(conflict_rates)), 6),
        "output_safetensors": str(out_st_path),
        "output_sha256": sha256_file(out_st_path),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "inputs": [
            {
                "path": str(adapter_paths[i]),
                "safetensors": str(resolved[i][0]),
                "sha256": sha256_file(resolved[i][0]),
                "weight": round(weights[i], 6),
                "score": scores[i] if scores is not None else None,
                "csvr": csvrs[i] if csvrs is not None else None,
            }
            for i in range(len(resolved))
        ],
    }
    (out_dir / "soup_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Lightweight Pure-Python Synthetic Tensor & `.safetensors` Self-Test (<0.2s)
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    t0 = time.perf_counter()

    # 1. Verify CSVR-gated accuracy weighting
    w_acc = compute_adapter_weights(
        n_adapters=3,
        mode="accuracy_weighted",
        scores=[91.0, 97.5, 95.0],
        csvrs=[0, 1, 0],  # v2 has 1 CSVR -> MUST receive exact 0.0 weight!
        reject_csvr=True,
        scheme="softmax",
        temperature=0.40,
    )
    assert w_acc[1] == 0.0, f"CSVR safety gate failed: expected w[1]==0.0, got {w_acc}"
    assert w_acc[2] > w_acc[0] > 0.0 and abs(sum(w_acc) - 1.0) < 1e-9, f"Invalid weights: {w_acc}"

    # 2. Verify DARE-TIES sign-consensus pruning & WiSE-FT scaling
    v1 = [0.80, -0.50, 0.01, 0.40]
    v2 = [0.60, -0.70, -0.02, -0.90]
    v3 = [-0.75, -0.60, 0.015, 0.50]
    # At density=1.0, trim_top_k=0.75 (drops smallest 1 of 4 entries -> index 2 zeroed!):
    #   idx 0: (+0.80 + 0.60 - 0.75)/3 > 0 -> consensus '+', aligned {0.80, 0.60} -> mean = 0.70
    #   idx 1: all '-' -> mean = -0.60
    #   idx 2: trimmed to 0.0 across all 3 -> 0.0
    #   idx 3: (+0.40 - 0.90 + 0.50) == 0.0 under equal weights; use unequal weights [0.4, 0.2, 0.4] -> +0.18 > 0 -> mean = 0.45
    merged_ties, st_ties = merge_vectors_pure(
        [v1, v2, v3],
        weights=[0.4, 0.2, 0.4],
        mode="dare_ties",
        density=1.0,
        trim_top_k=0.75,
        wise_alpha=0.90,
        seed=42,
    )
    assert abs(merged_ties[0] - 0.90 * ((0.4 * 0.80 + 0.2 * 0.60) / 0.6)) < 1e-6, f"Bad idx 0: {merged_ties}"
    assert abs(merged_ties[1] - 0.90 * (0.4 * -0.50 + 0.2 * -0.70 + 0.4 * -0.60)) < 1e-6, f"Bad idx 1: {merged_ties}"
    assert merged_ties[2] == 0.0, f"Expected trimmed idx 2 == 0.0, got {merged_ties[2]}"
    assert abs(merged_ties[3] - 0.90 * ((0.4 * 0.40 + 0.4 * 0.50) / 0.8)) < 1e-6, f"Bad idx 3: {merged_ties}"
    assert st_ties["sign_conflict_rate"] > 0.0

    # Verify DARE (density < 1.0) unbiasedness over repeated Monte-Carlo seeds on identical vectors
    mc_vals = [
        merge_vectors_pure([[1.25] * 16, [1.25] * 16, [1.25] * 16], [1 / 3, 1 / 3, 1 / 3], mode="dare_ties", density=0.65, trim_top_k=1.0, wise_alpha=1.0, seed=100 + s)[0]
        for s in range(40)
    ]
    mc_mean = sum(sum(row) / len(row) for row in mc_vals) / len(mc_vals)
    assert abs(mc_mean - 1.25) < 0.05, f"DARE rescaling biased! Expected ~1.25, got {mc_mean:.4f}"

    # 3. Verify Delta-SVD eliminates LoRA B_i @ A_j cross-term interference
    # Adapter 1 rank-2 activates basis col 0; Adapter 2 rank-2 activates orthogonal basis col 1 with flipped sign parameterization
    d_out, d_in, r = 5, 4, 2
    a1 = [1.0, 0.0, 0.0, 0.0,  0.0, 0.0, 0.0, 0.0]  # [2 x 4]
    b1 = [2.0, 0.0,  0.0, 0.0,  0.0, 0.0,  0.0, 0.0,  0.0, 0.0]  # [5 x 2] -> B1@A1 has 2.0 at (0,0)
    a2 = [0.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0]  # [2 x 4]
    b2 = [0.0, 0.0,  0.0, 3.0,  0.0, 0.0,  0.0, 0.0,  0.0, 0.0]  # [5 x 2] -> B2@A2 has 3.0 at (1,1)
    dw1 = matmul_pure(b1, a1, d_out, r, d_in, scale=2.0)
    dw2 = matmul_pure(b2, a2, d_out, r, d_in, scale=2.0)
    true_avg = [0.5 * (x + y) for x, y in zip(dw1, dw2)]

    # Pure stdlib Jacobi SVD check directly (independent of numpy/torch)
    u_j, s_j, vt_j = svd_truncated_jacobi_pure(true_avg, d_out, d_in, rank=2)
    rec_j = [0.0] * (d_out * d_in)
    for i in range(d_out):
        for j in range(d_in):
            rec_j[i * d_in + j] = sum(u_j[i * 2 + k] * s_j[k] * vt_j[k * d_in + j] for k in range(2))
    svd_err = math.sqrt(sum((x - y) ** 2 for x, y in zip(true_avg, rec_j)))
    assert svd_err < 1e-6, f"Pure-Python Jacobi SVD reconstruction error too large: {svd_err}"

    # 4. End-to-End `.safetensors` (`BF16` + `F32`) + `eval_v*_pub.json` CLI pipeline round-trip
    with tempfile.TemporaryDirectory(prefix="ratchet_soup_selftest_") as tmp:
        tmp_root = Path(tmp)
        ad_dirs = []
        eval_paths = []
        pcts = [92.5, 96.0, 95.5]
        csvr_flags = [0, 0, 0]
        for idx in range(3):
            adir = tmp_root / f"adapter_v{idx + 1}"
            adir.mkdir(parents=True, exist_ok=True)
            (adir / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "r": 2, "lora_alpha": 4, "target_modules": ["q_proj"]}, indent=2),
                encoding="utf-8",
            )
            (adir / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 2048}), encoding="utf-8")
            rng = random.Random(700 + idx)
            tensors = {
                "base_model.model.layers.0.self_attn.q_proj.lora_A.weight": {
                    "dtype": "BF16",
                    "shape": [2, 6],
                    "data": [0.25 + 0.05 * idx + 0.02 * rng.uniform(-1.0, 1.0) for _ in range(12)],
                },
                "base_model.model.layers.0.self_attn.q_proj.lora_B.weight": {
                    "dtype": "BF16",
                    "shape": [8, 2],
                    "data": [0.30 - 0.03 * idx + 0.02 * rng.uniform(-1.0, 1.0) for _ in range(16)],
                },
                "base_model.model.norm.weight": {
                    "dtype": "F32",
                    "shape": [8],
                    "data": [1.0 + 0.01 * idx for _ in range(8)],
                },
            }
            save_safetensors_pure(adir / "adapter_model.safetensors", tensors, metadata={"format": "pt"})
            ep = tmp_root / f"eval_v{idx + 1}_pub.json"
            ep.write_text(
                json.dumps({"overall": {"pct": pcts[idx]}, "critical_safety_violations": csvr_flags[idx]}),
                encoding="utf-8",
            )
            ad_dirs.append(adir)
            eval_paths.append(ep)

        sc, cv = load_eval_metrics(eval_paths)
        out_soup = tmp_root / "adapter_v4_soup"
        manifest = merge_peft_adapters(
            adapter_paths=ad_dirs,
            out_dir=out_soup,
            mode="dare_ties_svd",
            scores=sc,
            csvrs=cv,
            density=0.80,
            trim_top_k=0.75,
            wise_alpha=0.95,
            seed=20261207,
            force_pure_python=True,
        )
        assert (out_soup / "adapter_model.safetensors").exists()
        assert (out_soup / "adapter_config.json").exists()
        assert (out_soup / "tokenizer_config.json").exists()
        assert (out_soup / "soup_manifest.json").exists()
        assert manifest["merged_frobenius_norm"] > 0.1
        reloaded, meta = load_safetensors_pure(out_soup / "adapter_model.safetensors")
        assert meta.get("merged_by") == "ratchet_adapter_soup"
        assert reloaded["base_model.model.layers.0.self_attn.q_proj.lora_A.weight"]["shape"] == [2, 6]
        assert reloaded["base_model.model.layers.0.self_attn.q_proj.lora_B.weight"]["shape"] == [8, 2]

        # Also verify factor-space `uniform`, `accuracy_weighted`, and `dare_ties` modes end-to-end
        for m_name in ("uniform", "accuracy_weighted", "dare_ties"):
            m_dir = tmp_root / f"out_{m_name}"
            m_man = merge_peft_adapters(
                adapter_paths=ad_dirs,
                out_dir=m_dir,
                mode=m_name,
                scores=sc,
                csvrs=cv,
                density=0.85,
                trim_top_k=0.80,
                wise_alpha=0.95,
                seed=20261207,
                force_pure_python=True,
            )
            assert m_man["merged_frobenius_norm"] > 0.1

    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"SELF_TEST_OK: ratchet_adapter_soup verified (uniform, accuracy_weighted+CSVR_gate, "
        f"DARE-TIES+WiSE-FT, Jacobi/SVD delta refactor, BF16/F32 safetensors I/O) in {dt_ms:.1f}ms "
        f"[torch_safetensors_installed={_has_torch_safetensors()}]"
    )
    return 0


def parse_csv_floats(raw: str | None) -> list[float] | None:
    if not raw:
        return None
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def parse_csv_ints(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge 2..N PEFT/MLX safetensors LoRA adapters (Uniform, Accuracy-Weighted, DARE-TIES, DARE-TIES-SVD + WiSE-FT).")
    ap.add_argument("--adapters", nargs="+", help="2..N adapter directories or .safetensors paths (`v1 v2 v3`).")
    ap.add_argument("--out-dir", help="Output directory for merged PEFT LoRA adapter + `soup_manifest.json`.")
    ap.add_argument("--mode", choices=["uniform", "accuracy_weighted", "dare_ties", "dare_ties_svd", "svd_soup"], default="dare_ties_svd")
    ap.add_argument("--weights", default=None, help="Optional comma-separated explicit adapter weights (e.g. `0.2,0.35,0.45`).")
    ap.add_argument("--scores", default=None, help="Optional comma-separated eval accuracy pcts (e.g. `92.5,95.0,96.5`).")
    ap.add_argument("--csvrs", default=None, help="Optional comma-separated integer CSVR counts (e.g. `0,0,0`).")
    ap.add_argument("--eval-jsons", nargs="*", default=None, help="Optional Ratchet `eval_v*_dev.json` / `SUMMARY.json` files to auto-extract scores & CSVRs.")
    ap.add_argument("--weight-scheme", choices=["softmax", "linear"], default="softmax")
    ap.add_argument("--temperature", type=float, default=0.35, help="Softmax inverse-temperature on accuracy pct points.")
    ap.add_argument("--no-reject-csvr", action="store_true", help="Disable automatic weight=0 exclusion of CSVR > 0 adapters.")
    ap.add_argument("--density", type=float, default=0.80, help="DARE retention density p in (0, 1].")
    ap.add_argument("--trim-top-k", type=float, default=0.75, help="TIES top-k magnitude retention ratio in (0, 1].")
    ap.add_argument("--wise-alpha", type=float, default=1.0, help="WiSE-FT base-model interpolation multiplier in (0, 1.5] (e.g. 0.95).")
    ap.add_argument("--target-rank", type=int, default=None, help="Optional output LoRA rank `r` when using `dare_ties_svd` or `svd_soup`.")
    ap.add_argument("--seed", type=int, default=20261207, help="Deterministic RNG seed for DARE drop masks.")
    ap.add_argument("--device", default="cpu", help="Compute device for torch backend (`cpu` default for 0 GPU VRAM; `cuda:0` optional).")
    ap.add_argument("--pure-python", action="store_true", help="Force pure-Python safetensors/SVD backend even if torch is installed.")
    ap.add_argument("--self-test", action="store_true", help="Run lightweight pure-Python synthetic tensor & safetensors self-test and exit.")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.adapters or len(args.adapters) < 2:
        ap.error("--adapters requires at least 2 adapter paths (unless --self-test is passed)")
    if not args.out_dir:
        ap.error("--out-dir is required (unless --self-test is passed)")

    scores = parse_csv_floats(args.scores)
    csvrs = parse_csv_ints(args.csvrs)
    if args.eval_jsons:
        ev_scores, ev_csvrs = load_eval_metrics([Path(p) for p in args.eval_jsons])
        if scores is None:
            scores = ev_scores
        if csvrs is None:
            csvrs = ev_csvrs

    manifest = merge_peft_adapters(
        adapter_paths=[Path(p) for p in args.adapters],
        out_dir=Path(args.out_dir),
        mode=args.mode,
        explicit_weights=parse_csv_floats(args.weights),
        scores=scores,
        csvrs=csvrs,
        reject_csvr=not args.no_reject_csvr,
        weight_scheme=args.weight_scheme,
        temperature=args.temperature,
        density=args.density,
        trim_top_k=args.trim_top_k,
        wise_alpha=args.wise_alpha,
        target_rank=args.target_rank,
        seed=args.seed,
        device=args.device,
        force_pure_python=args.pure_python,
    )
    w_str = ", ".join(f"{inp['weight']:.3f}" for inp in manifest["inputs"])
    print(
        f"[RATCHET SOUP OK] mode={manifest['mode']} backend={manifest['backend']} weights=[{w_str}] "
        f"frob={manifest['merged_frobenius_norm']:.4f} conflict={manifest['mean_sign_conflict_rate']:.4f} "
        f"out={manifest['output_safetensors']} ({manifest['elapsed_sec']:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
