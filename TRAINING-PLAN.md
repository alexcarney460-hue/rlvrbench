# RLVRBench Local AI Physics & Monotonic RSI Suite — Attached Perpetual RSI Training & OpenRouter Cutover Plan

- **Queue Rank (Post-Deadfall):** `#1`
- **Governing Skill:** [`portfolio-rsi-queue`](file:///Users/alexcarney/.agents/skills/portfolio-rsi-queue/SKILL.md)
- **5-Module Frozen Suite (`2,520` Tasks):**
1. `rlvrbench_vram_physics`
2. `rlvrbench_dpo_datamix`
3. `rlvrbench_pathology_triage`
4. `rlvrbench_vision_telemetry`
5. `rlvrbench_compositional_dag`
- **Off-Mac RLVR Vault (`0` Mac SSD Bytes):** `spark-0e86:/home/alex/rlvrbench-archive` (`/home/alex/rlvrbench-archive/datasets/rlvrgym_sft_15390_v1.jsonl` + `/home/alex/rlvrbench-archive/datasets/rlvrgym_dpo_13500_v1.jsonl`)

## 1. Multi-Tier Specialist Architecture
1. **`rlvrbench-edge-4b-qlora` (`Qwen/Qwen3-4B`) & `rlvrbench-edge-8b-mlx` (`Qwen3-8B-4bit`):** `<50ms` 5-module router & inline BEC prefilter.
2. **`rlvrbench-vision-7b` (`Qwen2.5-VL-7B`):** Module 4 visual scan & tamper specialist (`0.00%` BEC leak CSVR).
3. **`rlvrbench-core-35b-a3b` (`Qwen4-35B-A3B-FP8`):** Shared `3B`-active MoE backbone with 3 hot-swappable specialist LoRAs (`Core+Specialist`, `Fintech/Underwriting`, `5-Gate Compositional DAG`).

## 2. Perpetual RSI (`v_k -> v_{k+1}`) Execution Loop
- **SFT + Zero-VRAM Exact DPO:** `MLP + Attn` LoRA (`q/k/v/o + gate/up/down`), `sft_lr=6e-5` (token-balanced + `14%` generalist anchors), `with model.disable_adapter():` DPO (`dpo_lr=8e-6`, `beta=2.0`), `TG-24 > 1e-3`.
- **Strict Gates:** `batch_size=1`, `skip_special_tokens=False`, **`0.00% CSVR`**, **`generalist_delta_pct >= -1.0%`**, and **`>= 5` interleaved `ABBA` latency passes**.
- **Seed-Disjoint Failure Mining:** `seed = 21200000 + 90000 + cycle * 197` (barred from `hidden_eval_v1` by `leaf_gate.py`) -> appends failures to `onpolicy_dpo_cumulative.jsonl` and boosts weak pillars (`1.0 + 3.0 * error_rate`).

## 3. Automated Publication Upon OpenRouter Acceptance
Perpetual RSI cycles run continuously until `rlvrbench` OpenRouter Provider status reaches `APPROVED_LIVE`, then execute:
```bash
python3 runner/publish_on_openrouter_accept.py --cert certificates/<CHAMPION>.cert.json --deploy-live
```
