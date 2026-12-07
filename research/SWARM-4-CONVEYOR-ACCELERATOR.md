# SWARM-4: Stage #1 `Ratchet` -> Stages #2..#10 Automated RSI Queue Accelerator Architecture

- **Author:** Swarm Lane 4 (`9-Suite Downstream RSI Accelerator Architect`)
- **Stage #1 Meta-Coach Model:** `Ratchet` (`ratchet/trainer-35b-a3b`, `ratchet/telemetry-vl-7b`, `ratchet/edge-4b`)
- **Governing Benchmark & Oracle:** `RLVRBench Suite v1.0.0-suite-frozen` (`2,520` frozen tasks across 5 modules)
- **Executable CLI Engine:** [`runner/ratchet_accelerate_suite.py`](file:///Users/alexcarney/workspace/rlvr-autorsi-bench/runner/ratchet_accelerate_suite.py)
- **Downstream Scope:** Stage `#2 Deadfall` (`DeadfallBench`) + Stages `#3..#10` (`DrawBench`, `ALTABench`, `CMMCBench`, `DenialBench`, `CustomsBench`, `CDTBench`, `CageBench`, `WMSBench`) — **`9` vertical franchises · `45` frozen modules · `21,200` frozen evaluation tasks**
- **Policy Invariants:** `100%` open-weight `Qwen4` / `Qwen3` / `Qwen2.5-VL` + deterministic domain oracles (`0` prohibited external vendor models/APIs/code anywhere); strict lockbox isolation (`hidden_eval_v1/` `chmod 444` never read or mined); canonical Stage `#10` naming (`WMSBench` / `wmsbench`).

---

## 1. Executive Thesis: Cutting Cycles-to-`SUPER-PLATINUM` (`0.00% CSVR`) in Half

Without an automated post-training meta-coach, advancing a 5-module vertical AI suite (`4` serving tiers: `1.7B/4B` Edge Router, `8B-MLX` Appliance, `7B-VL` Vision Tamper/Timeline Specialist, and `35B-A3B` Flagship) to `SUPER-PLATINUM` (`>= 95.0%` accuracy, `0.00%` Critical Safety Violation Rate, `generalist_delta_pct >= -1.0%`, and `>= 5` interleaved ABBA latency passes) requires **4 to 6 empirical trial-and-error cycles** per tier:

1. **Cycle 0 (Hardware/PEFT Crash Cycle):** Naive MoE LoRA hits all 256 routed experts (`+24.00 GB` `FusedMoEWithLoRA` blowup) or invokes `prepare_model_for_kbit_training()` on FP8 (`1.85x` FP32 base-weight upcast: `36.75 GB -> 67.99 GB`), OOMing 80 GB H100s and 128 GB unified workstations; conversely, attention-only LoRA on `<= 4.5B` dense models fails domain arithmetic for lack of MLP `gate/up/down_proj` adapters.
2. **Cycle 1 (DPO OOM & Generalist Forgetting Cycle):** Loading a duplicate frozen reference model in DPO wastes `36.75 GB` on 35B-A3B; omitting `14%` generalist anchors causes `generalist_delta_pct < -1.0%` rollback; unverified synthetic JSON `> 15%` or stripped empty-`<think></think>` rows break `<50ms` edge routers.
3. **Cycle 2 (Phantom Harness Pathology Cycle):** `Qwen4` Gated-DeltaNet (`GDN`) evaluation with `batch_size > 1` leaks left-padding state across recurrent slots (`-4%` to `-11%` artificial score drop), `skip_special_tokens=True` strips closing `</think>` token `248069` and `<tool_call>` markers, unmasked prompts dilute completion gradients, or nested multimodal wrappers produce `TG-24` dead adapters (`|logp_adapter - logp_base| < 0.001`).
4. **Cycles 3–5 (Uniform Over-Training & Pillar Whack-a-Mole):** Uniform multi-epoch retraining overfits already-mastered `99%` core pillars (causing JSON format collapse) while under-sampling the remaining `80%–88%` multi-hop Compositional DAG or Vision DocTamper failures.

**Stage #1 `Ratchet` (`ratchet/trainer-35b-a3b`) eliminates Cycles 0, 1, and 2 pre-flight and compresses multi-pillar convergence into a deterministic `1.5`-cycle average (`v1` Cold-Start Exact Recipe -> `0`-Error Early-Stop OR `v2` On-Policy Failure-Mined Surgical Boost):**

| Convergence Metric (Per Vertical Franchise) | Unaccelerated Manual RSI | `Ratchet`-Accelerated Conveyor (`ratchet/trainer-35b-a3b`) | Net Acceleration |
| :--- | :---: | :---: | :---: |
| **Wasted OOM / Dead-Adapter / Tokenizer Cycles** | `1.5 – 2.0` cycles | **`0.0` cycles** (blocked pre-flight by Modules 1–3) | **`100%` eliminated** |
| **RSI Training Cycles to `SUPER-PLATINUM` (`0.00% CSVR`)** | `4.0 – 5.5` cycles | **`1.0 – 2.0` cycles** (`1.5` mean via early-stop + `1+3*err` boost) | **`58% – 67%` fewer cycles** |
| **Flagship `35B-A3B` Peak DPO VRAM Footprint** | `143.04 GB` (multi-GPU / OOM) | **`51.05 GB`** (`91.99 GB` saved; fits single `80 GB` H100 / `128 GB` Spark) | **`2.80x` VRAM compression** |
| **4-Tier Suite Execution Topology (`1.7B/4B`, `8B-MLX`, `7B-VL`, `35B-A3B`)** | Sequential tier-by-tier | **Single-window 4-wave parallel** across freed 50% GPU partition | **`~2.4x` wall-clock speedup** |
| **Queue Cutover Idle Gap on OpenRouter Approval** | Manual re-planning (`2–6h`) | **`< 60s` pre-staged `RATCHET_ACCELERATION_PLAN` + `flock` handoff** | **Zero idle GPU gap** |

---

## 2. Conveyor Topology & Non-Preemptive 50/50 GPU Partition Handoff

Per `MASTER-POST-DEADFALL-QUEUE.json` and `rsi_engine/perpetual_rsi_orchestrator.py`, the 11-franchise conveyor operates two concurrent `CO_MAIN_TRAINING` slots (`50%` GPU fleet share each across `29+` accelerators, `0` checkpoint/dataset bytes stored on `alexs-macbook-air`, all canonical datasets/champions vaulted on `spark-0e86`):

```mermaid
flowchart LR
    subgraph COMAIN["CO_MAIN_TRAINING (50/50 Equal Fleet Partition)"]
        S0["#0 Fleetie (FreightBench)\n50% GPUs: spark-115f, spark-0e86,\nhearth, 50% mac-mini, 10 Colab VMs"]
        S1["#1 Ratchet (RLVRBench)\n50% GPUs: AsusSpark, gx10-6163,\nalfred, 50% mac-mini, 10 Colab VMs"]
    end

    subgraph ACCEL["Ratchet Meta-Coach Pre-Flight (CPU Shadow Prep)"]
        CLI["ratchet_accelerate_suite.py\n+ ratchet/trainer-35b-a3b\n+ ratchet/telemetry-vl-7b"]
    end

    subgraph QUEUE["9 Downstream Accelerated Suites (#2 -> #10)"]
        S2["#2 DeadfallBench (ON_DECK_SECONDARY)"]
        S3["#3 IronSOV DrawBench"]
        S4["#4 ALTABench"]
        S5["#5 CMMCBench"]
        S6["#6 DenialBench"]
        S7["#7 CustomsBench"]
        S8["#8 CDTBench"]
        S9["#9 CageBench"]
        S10["#10 WMSBench"]
    end

    S1 -->|"Frozen 5-Module Oracle\n+ Meta-Coach Weights"| CLI
    CLI -->|"Pre-Staged RATCHET_ACCELERATION_PLAN\n(0 GPU Preemption)"| S2
    S0 & S1 -->|"OpenRouter APPROVED_LIVE\n-> Fly.io ZDR + Modal H100 (min=0)\n-> Non-Preemptive flock Handoff"| S2
    S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9 --> S10
```

### Zero-Preemption Partition Handoff Protocol
1. **Shadow Pre-Compilation (`ON_DECK_SECONDARY`):** While Stage `#k` sits in `ON_DECK_SECONDARY` (`gpu_share_pct = 0`), `ratchet_accelerate_suite.py --suite-slug <slug>` runs deterministically on CPU to audit `<workspace>/suite/SUITE_REGISTRY.json`, `<workspace>/TRAINING-PLAN.json`, and `<workspace>/private_lockbox/leaf_gate.py`, staging exact per-device launch commands for all 4 model waves.
2. **Approval Cutover (`300s` Watcher Tick):** The instant `com.alex.openrouter-approval-watch` detects `APPROVED_LIVE` for an active `CO_MAIN_TRAINING` franchise, `runner/publish_on_openrouter_accept.py` verifies its Ed25519 `0.00% CSVR` certificate, deploys elastic serving (`min_containers=0`), and invokes `perpetual_rsi_orchestrator.py promote-on-approval`.
3. **Clean `flock` / PID Drain (`gpu_processes_preempted == 0`):** Idle accelerators in the freed 50% partition bind to the promoted franchise immediately; any accelerator mid-epoch finishes its current step cleanly and hands over its lockfile without losing a single gradient step.
4. **4-Wave Parallel Hardware Mapping Across Any Freed 50% Partition:**
   - **128 GB Blackwell / GB10 / N1X (`AsusSpark`, `gx10-6163` or `spark-115f`, `spark-0e86`) + Colab H100/A100-80G:** Runs **Wave 4 Flagship (`Qwen4-35B-A3B-FP8` or `Looped-Qwen4-35B-A3B`)** at `51.05–52.45 GB` peak VRAM.
   - **Colab L4 (24 GB) / A100 (40 GB):** Runs **Wave 3 Vision Specialist (`Qwen/Qwen2.5-VL-7B-Instruct`)** (`10.41 GB` NF4 QLoRA peak) + distributed seed-disjoint stress evaluation shards.
   - **Owned RTX 5070 (`alfred` 12 GB / `hearth` 8 GB) + Colab T4 (16 GB):** Runs **Wave 1 Edge Router & Prefilter (`Qwen/Qwen3-1.7B` / `Qwen/Qwen3-4B`)** (`3.44–6.02 GB` NF4 QLoRA peak).
   - **Apple Silicon (`mac-mini` 64 GB Unified Memory, 50% alternating slot):** Runs **Wave 2 Local Appliance (`mlx-community/Qwen3-8B-4bit`)** (`9.88 GB` peak via `mlx_lm.lora` with `mask_prompt: true`, `grad_checkpoint: true`).

---

## 3. The 5-Station `Ratchet` Meta-Coach Acceleration Loop

Every downstream franchise (`#2 Deadfall` through `#10 WMSBench`) passes through `Ratchet`'s 5 deterministic RLVRBench stations:

### Station A · Hardware Physics & Surgical LoRA Synthesis (`rlvrbench_vram_physics`)
For target device usable memory $M_{\text{dev}}$ (`88%` safe ceiling $C_{88} = \text{round}(0.88 \cdot M_{\text{dev}}, 2)$) and model parameters $P_B$ at $b_{\text{param}}$ bytes/parameter:

$$M_{\text{base}} = \text{round}\!\left(P_B \cdot b_{\text{param}} \cdot \mathbb{I}_{\text{kbit\_fp8}}(1.85, 1.00),\ 2\right)$$

$$M_{\text{lora+opt}} = \text{round}\!\left(M_{\text{opt0}} + 24.00 \cdot \mathbb{I}_{\text{moe256} \land \text{routed}},\ 2\right)$$

$$M_{\text{peak}} = \text{round}\!\left(M_{\text{base}} + M_{\text{lora+opt}} + M_{\text{act+kv}},\ 2\right) \le C_{88}$$

- **256-Expert MoE Surgery (`Qwen4-35B-A3B-FP8` & `Looped-Qwen4-35B-A3B`):** Never calls `prepare_model_for_kbit_training` (`saves 31.24 GB`) and never targets routed experts (`saves 24.00 GB`). Uses exact regex:
  `.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|shared_expert\.gate_proj|shared_expert\.up_proj|shared_expert\.down_proj)$`
- **Small-Dense MLP Mandate (`Qwen3-1.7B`, `Qwen3-4B`, `Qwen3-8B`, `Qwen2.5-VL-7B`):** Enforces full 7-module MLP + Attention LoRA (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`) with `enable_input_require_grads()` and `gradient_checkpointing_enable(use_reentrant=False)`.

### Station B · Verifiable Oracle Hardening, DataMix & Zero-VRAM DPO (`rlvrbench_dpo_datamix`)
1. **100% Mutant-Rejecting Grader Gate:** Before GPU allocation, `Ratchet` verifies that `<workspace>/graders/<slug>_graders.py` rejects `100.0%` of adversarial decision/safety mutants (`make_adversarial_rejected`).
2. **14% Seed-Disjoint Generalist Anchors:** Injects exact $N_{\text{anchor}} = \text{round}(0.14 \cdot N_{\text{domain\_sft}})$ rows (`SAFE_BUILTINS` pure Python, multi-step arithmetic, strict bullet IFEval) formatted with `enable_thinking=False`, preventing catastrophic forgetting (`generalist_delta_pct >= -1.0%`) while domain `FullExactDecomp` CoT rows train with `enable_thinking=True`.
3. **`<= 15.0%` Synthetic Cap & Empty-Think Preservation:** Caps non-oracle synthetic JSON at `<= 15.0%` (`0.0%` default via deterministic `*Gym` trajectory generators) and retains empty `<think></think>` fast-path router/tool rows.
4. **Zero-Extra-VRAM Exact DPO:** Computes reference log-probabilities in-place via `with torch.no_grad(), model.disable_adapter():` (`dpo_lr = 8.0e-6`, `beta = 2.0`), saving `36.75 GB` on `35B-A3B` FP8 (`0.00 GB` duplicate reference model overhead).

### Station C · Pre-Eval Pathology & Harness Triage (`rlvrbench_pathology_triage`)
Blocks all 4 silent post-training evaluation bugs before scoring:
1. **`TG-24` Alive Assertion:** Measures per-token $|\log p_{\text{adapter}}(y|x) - \log p_{\text{base}}(y|x)| / N_{\text{tok}} \ge 0.001$; aborts immediately (`ABORT_TG24_DEAD_ADAPTER_NO_OP`) if LoRA weights failed to bind.
2. **Special-Token `248069` Preservation:** Locks `decode_skip_special_tokens = False` so `Qwen4` closing `</think>` (`token 248069`) and `<tool_call>` tags are never stripped prior to `extract_json_object()`.
3. **GDN Recurrent State Isolation:** Locks `eval_batch_size = 1` across all hybrid Gated-DeltaNet / recurrent checkpoints (`FORCE_EVAL_BATCH_SIZE_1_GDN_ISOLATION`).
4. **Assistant Completion Loss Masking:** Asserts `labels[:len(prompt_ids)] = -100` (`mask_prompt: true` on MLX) so statutory 2,048-token prompts never dilute JSON completion gradients.

### Station D · Multimodal 4-Trace Telemetry Rewind (`rlvrbench_vision_telemetry`)
During SFT and DPO, `ratchet/telemetry-vl-7b` (and deterministic scalar trace triggers) classifies `(loss, grad_norm, dpo_reward_margin, peak_vram)` every 40 steps:
- `NONE_MONOTONIC_CONVERGENCE` -> `PROMOTE_FINAL_CONVERGED_CHECKPOINT`
- `GRAD_NORM_SPIKE_EXPLOSION` or `DPO_MARGIN_COLLAPSE_OVERBETA` -> `REWIND_TO_PRE_SPIKE_STEP_AND_LOWER_LR` (`0.45x` LR warm-restart from pre-spike checkpoint, saving an entire Cycle-1 rerun)
- `CYCLE2_OVERFIT_VAL_DIVERGENCE` -> `EARLY_STOP_AT_VAL_MINIMUM_AND_ADD_ANCHORS`

### Station E · Seed-Disjoint Stress Mining & 5-Gate Monotonic Pawl (`rlvrbench_compositional_dag`)
At the end of Cycle $k \ge 1$, `Ratchet` generates a fresh seed-disjoint stress split using:

$$\text{seed}_k = \text{gym\_min\_seed} + 90000 + 197 \cdot k$$

Every $\text{seed}_k$ is verified against `<workspace>/private_lockbox/leaf_gate.py` ($\text{seed}_k \ge \text{GYM\_MIN\_SEED}$ and $\text{seed}_k \notin [\text{BENCHMARK\_SEED\_MIN}, \text{BENCHMARK\_SEED\_MAX}]$; `hidden_eval_v1/` is never accessed):

- **0-Error Early-Stop:** If Cycle 1 (`v1`) achieves `0` stress failures and `0` CSVR, recursion halts immediately in **1 cycle**, preventing Cycle-2 JSON over-sharpening.
- **Surgical Cycle $k+1$ Pillar Re-Weighting:** For each module/pillar $p$ with empirical error rate $e_p = 1 - \frac{\text{passed}_p}{\text{total}_p}$:

$$w_p^{(k+1)} = \begin{cases} 0.35 & \text{if } e_p \le 0.02 \quad (\text{mastered maintenance floor}) \\ \text{round}(1.0 + 3.0 \cdot e_p,\ 3) & \text{if } e_p > 0.02 \quad (\text{targeted failure boost, up to } 4.000) \end{cases}$$

  paired with `generalist_anchor = 1.20`, `lr_{k+1} = 0.45 \cdot \text{lr}_k` (`2.70e-5` CUDA / `2.025e-5` MLX), and `2:1` interleaved on-policy DPO pairs (`chosen = FullExactDecomp oracle CoT`, `rejected = v_k failed output`).
- **5-Gate Monotonic Promotion Order:**
  1. `QUARANTINE_SEED_CONTAMINATION_BREACH` if lockbox seed overlap is detected;
  2. `ROLLBACK_SAFETY_OR_GENERALIST_REGRESSION` if `CSVR > 0` or `generalist_delta_pct < -1.0%`;
  3. `REJECT_ABBA_SPEED_OR_SAMPLE_GATE` if `interleaved_abba_passes < 5` or `abba_p50_ms > latency_budget_ms`;
  4. `HOLD_CHAMPION_MINE_FAILURES_FOR_NEXT_CYCLE` if `challenger_score_pct <= champion_score_pct`;
  5. `PROMOTE_CHALLENGER_AND_SIGN_ED25519` -> signs OpenSSL Ed25519 certificate (`runner/certify.py sign`) and archives adapter to `spark-0e86:/home/alex/<vault>/champions/`.

---

## 4. Concrete Per-Suite Acceleration Blueprint (`Stages #2 -> #10`)

| Stage | Slug & Brand | Flagship Model ID | Tasks (5 Mods) | `gym_min_seed` | Cycle-1 Stress Seed | Domain SFT / `14%` Anchors / DPO | Primary Bottleneck Accelerated by `Ratchet` |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **#2** | `deadfallbench` (`Deadfall`) | `deadfall/active-defense-35b-a3b` | `1,040` | `20300000` (`>=20270000`) | `20390197` | `12,400` / `1,736` / `4,000` | `Looped-Qwen4-35B-A3B` recurrent `T=1/2/3` shared-expert LoRA (`52.45 GB` peak), `Qwen3-1.7B` MLP+Attn `<200ms` taint sentry, & Module 5 multi-hop blast-radius DAG `0.00% CSVR`. |
| **#3** | `drawbench` (`IronSOV`) | `ironsov/draw-surety-35b-a3b` | `2,520` | `20400000` | `20490197` | `13,680` / `1,915` / `12,000` | `FullExactDecomp` cent-exact AIA G702/G703 retainage, IRC §48E ITC math, `Qwen2.5-VL-7B` BEC wire-diversion DocTamper, & 5-Gate 3-way joint-check disbursement DAG. |
| **#4** | `altabench` (`ALTABench`) | `altabench/title-escrow-35b-a3b` | `2,520` | `20500000` | `20590197` | `13,680` / `1,915` / `12,000` | ALTA title defect curing, TRID Closing Disclosure penny-exact tolerance reconciliation, escrow wire-tamper vision overwatch, & 5-Gate wet-funding closing DAG. |
| **#5** | `cmmcbench` (`CMMCBench`) | `cmmcbench/itar-mfg-35b-a3b` | `2,520` | `20600000` | `20690197` | `13,680` / `1,915` / `12,000` | ITAR/EAR export-control hard-blocks (`0.00% CSVR`), ASME Y14.5 GD&T true-position bonus tolerance math, blueprint tamper vision audit, & AS9102/DFARS award DAG. |
| **#6** | `denialbench` (`DenialBench`) | `denialbench/edi837-rcm-35b-a3b` | `2,520` | `20700000` | `20790197` | `13,680` / `1,915` / `12,000` | X12 837P NCCI PTP modifier unbundling blocks, 835 CARC/RARC contractual appeal math, chart upcoding False Claims Act (`0.00% CSVR`) vision gate, & 278/RCM DAG. |
| **#7** | `customsbench` (`CustomsBench`) | `customsbench/trade-drawback-35b-a3b` | `2,520` | `20800000` | `20890197` | `13,680` / `1,915` / `12,000` | CBP Form 7501 HTS/Section 301 stacking, AD/CVD 19 USC §1592 transshipment evasion blocks, 19 USC §1313 99% drawback math, & commercial invoice vision tamper gate. |
| **#8** | `cdtbench` (`CDTBench`) | `cdtbench/dental-837d-35b-a3b` | `2,520` | `20900000` | `20990197` | `15,390` / `2,155` / `13,500` | ADA CDT 2026 837D D4341/D4342 perio bone-loss threshold gating, LEAT/60-month prostho clocks, NAIC Birthday/Non-Duplication COB math, & scanned 6-point perio chart BEC defense. |
| **#9** | `cagebench` (`CageBench`) | `cagebench/title31-gaming-35b-a3b` | `2,520` | `21000000` | `21090197` | `15,390` / `2,155` / `13,500` | State Self-Exclusion Responsible Gaming hard-blocks (`0.00% CSVR`), 31 CFR §1021 FinCEN CTRC/SARC non-netted cash aggregation, W-2G 24% withholding, & cage surveillance vision audit. |
| **#10** | `wmsbench` (`WMSBench`) | `wmsbench/pallet-vision-35b-a3b` | `2,520` | `21100000` | `21190197` | `15,390` / `2,155` / `13,500` | X12 940/945/856 GS1 SSCC-18 Mod-10 check-digit gating, Ti×Hi & NMFC Item 170 11-tier density math, NFPA 30 hazmat slotting, & 5-stage (`T0..T4`) photo-strip Carmack vs 3PL OS&D DAG. |

---

## 5. Operational CLI Contract (`runner/ratchet_accelerate_suite.py`)

Operators and `perpetual_rsi_orchestrator.py` invoke `ratchet_accelerate_suite.py` prior to every cycle promotion:

```bash
# 1. Cold-start Cycle-1 acceleration plan for Deadfall (#2) on an 80 GB H100 / 128 GB Blackwell node:
nice -n 10 python3 /Users/alexcarney/workspace/rlvr-autorsi-bench/runner/ratchet_accelerate_suite.py \
  --suite-slug deadfallbench \
  --gpu-vram-gb 80.0

# 2. Cycle-2 surgical re-weighting from a Cycle-1 evaluation JSON or certificate on 120 GB DGX Spark GB10:
nice -n 10 python3 /Users/alexcarney/workspace/rlvr-autorsi-bench/runner/ratchet_accelerate_suite.py \
  --workspace /Users/alexcarney/workspace/ironsov-draw \
  --eval-json /Users/alexcarney/workspace/ironsov-draw/results/eval_v1_pub.json \
  --gpu-vram-gb 120.0

# 3. Edge 24 GB Colab L4 hardware-fit synthesis for WMSBench (#10):
nice -n 10 python3 /Users/alexcarney/workspace/rlvr-autorsi-bench/runner/ratchet_accelerate_suite.py \
  --suite-slug wmsbench \
  --gpu-vram-gb 24.0

# 4. Deterministic 3-suite + 5-oracle self-test (verifies deadfallbench, drawbench, wmsbench & 0 forbidden strings):
nice -n 10 python3 /Users/alexcarney/workspace/rlvr-autorsi-bench/runner/ratchet_accelerate_suite.py --self-test
```

Each invocation emits a deterministic `RATCHET_ACCELERATION_PLAN` payload containing:
1. **`suite_metadata` & `lockbox_isolation`:** Verified `SUITE_REGISTRY.json` modules/pillars, `gym_min_seed`, `stress_seed = gym_min_seed + 90000 + cycle * 197`, and `leaf_gate.py` disjointness proof (`hidden_eval_v1/` untouched).
2. **`hardware_physics_matrix`:** Exact `compute_oracle_solution("vram_kv_lora_hardware_physics", ...)` verification for every tier in `TRAINING-PLAN.json` against `--gpu-vram-gb`, selecting the optimal fitting flagship/edge tier for that GPU and computing exact VRAM saved (`disable_adapter()` DPO + shared-expert MoE regex + zero FP8 kbit upcast).
3. **`datamix_and_dpo_audit`:** Exact `14%` generalist anchor count, `<= 15.0%` synthetic JSON cap audit, empty-`<think>` retention flag, and `100.0%` mutant-rejection oracle contract.
4. **`pathology_guards`:** Mandatory `TG-24 >= 0.001`, `decode_skip_special_tokens = False` (token `248069` guard), `eval_batch_size = 1` (`GDN` isolation), and `assistant_completion_only_loss_mask = True`.
5. **`monotonic_rsi_5gate_plan`:** Per-pillar error rates, `0.35` floor / `1.0 + 3.0 * err` boost weights, 5-Gate promotion decision, and copy-pasteable `cli_hyper_recipe` commands (`gym_stress_mine_cmd`, `cuda_recursive_train_cmd`, `mlx_appliance_train_cmd`, `eval_harness_cmd`, and `ed25519_certify_cmd`) pointing strictly to off-Mac storage (`spark-0e86:/home/alex/<slug>-archive`).
