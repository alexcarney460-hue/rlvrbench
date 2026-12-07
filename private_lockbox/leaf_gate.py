#!/usr/bin/env python3
"""Leaf Capability Gate for RLVRBench Suite Sealed Lockbox Isolation."""
from __future__ import annotations
import hashlib, inspect, sys
from pathlib import Path

PUBLIC_DEV_SEED = 990100
PUBLIC_V1_SEED = 990200
HIDDEN_EVAL_V1_SEED = 990300
BENCHMARK_SEED_MIN = 990000
BENCHMARK_SEED_MAX = 999999
GYM_MIN_SEED = 21200000

class _HiddenLockboxCapability:
    __slots__ = ("_nonce",)
    def __init__(self, nonce: str) -> None:
        object.__setattr__(self, "_nonce", nonce)

_SECRET = hashlib.sha256(b"rlvrbench-leaf-lockbox-20261205").hexdigest()

def _check_clean() -> None:
    for m in list(sys.modules.keys()):
        if "rlvrgym" in m.lower() or "train_" in m.lower():
            raise PermissionError(f"LOCKBOX VIOLATION: Training module '{m}' loaded; hidden_eval_v1 blocked.")
    for fi in inspect.stack():
        if "/rlvrgym/" in fi.filename.replace("\\", "/").lower():
            raise PermissionError("LOCKBOX VIOLATION: Caller inside rlvrgym/; access blocked.")

def acquire_hidden_lockbox_capability() -> _HiddenLockboxCapability:
    _check_clean()
    return _HiddenLockboxCapability(_SECRET)

def verify_hidden_lockbox_capability(cap: object) -> bool:
    _check_clean()
    return isinstance(cap, _HiddenLockboxCapability) and getattr(cap, "_nonce", None) == _SECRET

def assert_valid_gym_seed(seed: int) -> None:
    if BENCHMARK_SEED_MIN <= seed <= BENCHMARK_SEED_MAX or seed < GYM_MIN_SEED:
        raise ValueError(f"SEED CONTAMINATION BLOCKED: seed {seed} < {GYM_MIN_SEED}")

def assert_not_hidden_path(path: Path) -> None:
    r = str(path.resolve()).replace("\\", "/").lower()
    if "hidden_eval" in r or "private_lockbox" in r:
        raise PermissionError(f"LOCKBOX VIOLATION: Forbidden path '{path}'")
