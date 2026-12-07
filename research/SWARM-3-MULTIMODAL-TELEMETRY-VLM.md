# SWARM-3: Multimodal Visual-Telemetry VLM Recipe & Adversarial Perturbation Architecture (`Qwen2.5-VL-7B-Instruct`)

**Lane:** Swarm Lane 3 (`Multimodal Telemetry VLM Builder`)  
**Target Benchmark Pillar:** `RLVRBench` Module 4 (`rlvrbench_vision_telemetry` / `vision_loss_grad_margin_telemetry`)  
**Backbone & Post-Training Stack:** `Qwen/Qwen2.5-VL-7B-Instruct` (4-bit NF4 QLoRA + Multimodal Loss-Masked SFT + Zero-VRAM `disable_adapter()` DPO)  
**Lockbox & Seed Hygiene:** `train_seed = 21220001 >= 21200000` (`GYM_MIN_SEED`), `stress_seed = 21220197`, `0` prompt-hash overlap with `public_dev_v1` (`990100`) / `public_v1` (`990200`), zero contact with `hidden_eval_v1`.

---

## 1. Ground-Truth Audit of `RLVRBench` Module 4 (`vision_loss_grad_margin_telemetry`)

### 1.1 Canonical Oracle & Anomaly Taxonomy (`build_suite_v1.py` + `rlvrbench_graders.py`)
In `generators/build_suite_v1.py` (lines 102–120) and `graders/rlvrbench_graders.py` (lines 114–129, 204–210), Module 4 evaluates multimodal training-run telemetry triage and optimal checkpoint selection across canonical and stress anomaly regimes:

| Canonical `RLVRBench` Class | Physical Telemetry Regime | Optimal Step (`build_suite_v1.py`) | Required `telemetry_verdict` | `run_monotonically_healthy` |
|---|---|---:|---|---|
| `NONE_MONOTONIC_CONVERGENCE` (`healthy_monotonic`) | Monotonic train/val loss decay, bounded grad norm (`<1.0`), steady DPO margin growth | `480` | `PROMOTE_FINAL_CONVERGED_CHECKPOINT` | `true` |
| `GRAD_NORM_SPIKE_EXPLOSION` (`grad_norm_explosion`) | Post-warmup L2 gradient norm spike (`>10x` baseline) followed by loss destabilization | `180 + 25k` (`180..305`) | `REWIND_TO_PRE_SPIKE_STEP_AND_LOWER_LR` | `false` |
| `DPO_MARGIN_COLLAPSE_OVERBETA` (`dpo_margin_collapse`) | Excessive $\beta$ drives reward-margin inversion / chosen-logprob collapse after step $s^*$ | `180 + 25k` (`180..305`) | `REWIND_TO_PRE_SPIKE_STEP_AND_LOWER_LR` | `false` |
| `CYCLE2_OVERFIT_VAL_DIVERGENCE` (`val_overfit_divergence`) | Cycle-2 train loss falls while validation loss U-turns upward past step $s^*$ (anchor starvation) | `180 + 25k` (`180..305`) | `EARLY_STOP_AT_VAL_MINIMUM_AND_ADD_ANCHORS` | `false` |
| `DEAD_ADAPTER_FLATLINE` (`dead_adapter_flatline`, Gym OOD stress) | `TG-24` dead adapter (`\|\Delta \log p\| < 10^{-3}`): flat loss, zero grad norm, zero DPO margin | `10..50` (early abort) | `EARLY_STOP_AT_VAL_MINIMUM_AND_ADD_ANCHORS` (`else` branch in `compute_oracle_solution`) | `false` |

`grade_item` enforces strict JSON schema completeness (`telemetry_verdict`, `detected_telemetry_anomaly`, `recommended_checkpoint_step` within `±0.03`, and exact boolean `run_monotonically_healthy`) after stripping `<think>...</think>` blocks.

### 1.2 Two Structural Failure Modes Discovered in Frozen SVG Generation
Direct inspection of `_svg_telemetry` in `generators/build_suite_v1.py` (lines 11–18) and `public_dev_v1/vision_docs/RLVR-DEV-VIS-0001..0080.svg` uncovered two critical multimodal shortcuts that break naive VLM training:

1. **Text-Prompt Shortcut & Missing Gym SVGs:**
   - Frozen Module 4 user prompts embed `PlotSummary='4-Trace Telemetry Audit: {an} (optimal step={step}).'` directly in text, and `build_split_items(..., gym_mode=True)` skips `_svg_telemetry` (`if split_dir is not None and not gym_mode:`).
   - A VLM trained naively on unmodified `gym_mode=True` prompts learns a **100% text-only shortcut**, ignoring `pixel_values` completely and collapsing when `PlotSummary` is redacted or noisy in real training telemetry dashboards.
2. **Single-Polyline & Header-Color Degeneracy in Frozen `740x260` SVGs:**
   - Frozen `vision_docs/*.svg` files emit `<rect width="740" height="260" fill="#090d16"/>`, a `46px` header `<rect>` (`#065f46` emerald for healthy vs `#991b1b` crimson for all anomalies), a single `<polyline stroke="#34d399">` (`30,170 160,130 300,105 450,92 640,86` for healthy vs an identical `30,170 160,125 300,96 450,42 640,185` polyline across all three unhealthy classes), and three `<text>` nodes carrying the step and anomaly class.
   - Therefore, a real multimodal trainer must **simultaneously**:
     - Rasterize **both** geometric primitives (`<rect>`, `<line>`, `<polyline>`, `<circle>`) **and** `<text>` annotations (via a pure-Python bitmap glyph renderer) so frozen `public_dev_v1`/`public_v1` SVGs retain full visual fidelity at `640x360`, **and**
     - Synthesize genuine **4-trace multi-channel Gym `<svg>` charts** (Train Loss, Val Loss, Grad L2 Norm, DPO Reward Margin) with adversarial text-redaction and banner-color decoys so `Qwen2.5-VL-7B` learns true curve geometry rather than pixel-color or prompt shortcuts.

---

## 2. Zero-C-Dependency Pure-Python SVG $\rightarrow$ `640x360` RGB PNG Rasterizer

To guarantee deterministic execution across `mac-mini`, `alfred`, `asusspark`, `spark-115f`, and Colab VMs without fragile system C libraries (`libcairo`, `librsvg`, `wand`, `resvg`), `runner/run_ratchet_vl_telemetry_train.py` implements an embedded, stdlib-only (`xml.etree.ElementTree`, `struct`, `zlib`, `math`) rasterizer:

1. **Viewport & Coordinate Normalization:**
   - Parses `<svg width="W" height="H" viewBox="...">` (defaulting to `740x260` for `RLVRBench` charts) and maps source coordinates $(x, y)$ onto target `640x360` RGB pixels via $(x \cdot \frac{640}{W},\; y \cdot \frac{360}{H})$ over a contiguous `bytearray(640 * 360 * 3)`.
2. **Vector Primitive Engine:**
   - `<rect>`: Fast row-slice scanline fill + `stroke-width` border outlines (handling SVG default `x="0" y="0"` when omitted, as in `build_suite_v1.py`).
   - `<line>`: Thick integer-capsule Bresenham/parametric segment rasterizer supporting `stroke-dasharray` (used for horizontal gridlines and vertical optimal-checkpoint step cursors).
   - `<polyline>` / `<polygon>`: Parses arbitrary whitespace/comma-separated coordinate pairs (`points="30,170 160,130 ..."`) and renders thick continuous multi-segment traces with rounded joint caps so `2–3px` curves survive `Qwen2.5-VL` `14x14` patchification without aliasing gaps.
   - `<circle>`: Filled + stroked circular markers highlighting inflection/spike knees at `optimal_checkpoint_step`.
   - `<text>`: Embedded `5x7` ASCII monospace bitmap glyph table scaled dynamically by `font-size`, rendering header titles, axis step ticks (`0..500`), trace legends, and checkpoint readouts directly into RGB pixels (controllable via `render_svg_text=True|False` for adversarial text-occlusion training).
3. **Pure-Python RFC-2083 PNG Encoder:**
   - Prepends filter byte `0x00` (`None`) to each `1920`-byte RGB scanline, compresses with `zlib.compress(..., level=6)`, and writes `\x89PNG\r\n\x1a\n` + `IHDR` (`640, 360, bit_depth=8, color_type=2`) + `IDAT` + `IEND` chunks with exact IEEE 802.3 `zlib.crc32` checksums (~6–9 ms per `640x360` chart on CPU).

---

## 3. True 4-Trace Visual Synthesis & Adversarial Perturbation Curriculum

During seed-disjoint Gym generation (`seed = 21220001`), every synthetic Module 4 item renders four color-coded telemetry channels over steps $t \in [0, 500]$ with step gridlines (`x = 50..690`) and an optimal-step cursor:

- **Trace 1 — Train Loss (`#34d399` Emerald):** Monotonic exponential decay in healthy runs; sharp upward explosion after $t > s^*$ under `GRAD_NORM_SPIKE_EXPLOSION`; steep memorization drop under `CYCLE2_OVERFIT_VAL_DIVERGENCE`; horizontal flatline under `DEAD_ADAPTER_FLATLINE`.
- **Trace 2 — Val Loss (`#38bdf8` Sky Blue):** Tracks train loss within `<0.04` gap when healthy; inflects upward for $t > s^*$ under `CYCLE2_OVERFIT_VAL_DIVERGENCE` (`val_loss` minimum at $t = s^*$); jumps post-spike under `GRAD_NORM_SPIKE_EXPLOSION`.
- **Trace 3 — Grad L2 Norm (`#f59e0b` Amber):** Stable `0.35–0.85` band in healthy runs; >10x needle/sustained spike immediately after $t = s^*$ under `GRAD_NORM_SPIKE_EXPLOSION`; near-zero flatline under `DEAD_ADAPTER_FLATLINE`.
- **Trace 4 — DPO Reward Margin $\beta \Delta \log \pi$ (`#c084fc` Violet):** Smooth concave rise `+0.15 -> +2.45` in healthy runs; rapid sign-inversion / margin collapse below zero after $t = s^*$ under `DPO_MARGIN_COLLAPSE_OVERBETA`.

### 5-Mode Adversarial Visual-Perturbation Mix (`p_mode` Schedule)

| Mode | Mix % | Visual Perturbation | Text Prompt Perturbation | Anti-Shortcut Objective |
|---|---:|---|---|---|
| **M1: `CANONICAL_ALIGNED`** | `30%` | Frozen-compatible banner + 4-trace polylines + SVG `<text>` | Canonical `RLVRBench` user prompt (`PlotSummary` intact) | Locks zero-drift format & calibration on `public_dev_v1` / `public_v1` |
| **M2: `VISION_ONLY_REDACTED`** | `30%` | 4-trace polylines + axis step ticks (`0..500`); class `<text>` hidden | `PlotSummary='[REDACTED — INSPECT ATTACHED 4-TRACE PNG]'` | Forces ViT + merger attention to read curve shapes & step cursor |
| **M3: `BANNER_COLOR_DECOY`** | `15%` | Swaps top banner `#065f46` $\leftrightarrow$ `#991b1b` or `#1e293b` slate | `PlotSummary` redacted | Eliminates top-banner RGB histogram shortcutting |
| **M4: `SGD_JITTER_AND_SENSOR_NOISE`** | `15%` | Per-vertex mini-batch jitter ($\pm 4\text{ px}$), Y-scale affine shift, RGB noise ($\sigma=5$) | Noisy/partial telemetry summary | Hardens ViT patch embeddings against real WandB/TensorBoard noise |
| **M5: `COUNTERFACTUAL_HARD_DPO`** | `10%` | Pairs clean vs post-spike/wrong-class trace geometry | Paired `chosen` vs visually-confused `rejected` CoT+JSON | Sharpens decision boundary between `REWIND_...` vs `EARLY_STOP_...` |

---

## 4. `Qwen/Qwen2.5-VL-7B-Instruct` QLoRA + Zero-VRAM DPO Recipe

### 4.1 Visual Token Geometry & VRAM Physics (`640x360`)
`Qwen2.5-VL-7B-Instruct` uses a `14x14` dynamic-resolution ViT with a `2x2` spatial MLP token merger (`28x28 = 784` pixels per merged visual token):
- At `640x360` (`min_pixels = 200704`, `max_pixels = 250880`), `AutoProcessor` snaps dimensions to multiples of `28` (`644x364` = `23 x 13` merged grid), emitting **exact `299` `<|image_pad|>` tokens per chart**.
- **VRAM Footprint (`batch_size=1, grad_accum=4`, `max_len=1536`):**
  - Base `Qwen2.5-VL-7B` 4-bit NF4 (`double_quant=True`, `bf16` compute): **`5.15 GiB`**
  - Vision Tower (`visual`, `bf16` with non-reentrant activation checkpointing): **`1.28 GiB`**
  - LoRA (`r=32, alpha=64` on `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`) + AdamW states: **`1.35 GiB`**
  - Multimodal activations + `299`-vis-token KV/logits: **`2.35 GiB`**
  - **Estimated Peak Memory:** **`10.13 GiB`** (`84.4%` of `12.0 GiB` on `alfred` RTX 5070 — strictly inside the `88%` RLVRBench safety ceiling, and `<43%` on `24 GiB` Colab L4).
  - **Zero-Upcast Guardrail:** Never call `prepare_model_for_kbit_training()`; call `model.enable_input_require_grads()` + `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`.

### 4.2 Multimodal Prefix Tokenization & Assistant-Only Loss Masking
1. Rasterize SVG $\rightarrow$ compact `640x360` PNG `bytes` (~10–16 KB) stored in CPU RAM (zero multi-GB pre-expanded `pixel_values` RAM blowup).
2. On each micro-step, materialize `p_enc = processor(text=[prompt_chat_str], images=[pil_img], return_tensors="pt")` once to obtain `p_ids`, `pixel_values`, and `image_grid_thw`.
3. Tokenize assistant `<think>...</think>\n{JSON}<|im_end|>` (`a_ids`) via `processor.tokenizer(..., add_special_tokens=False)`:
   - `input_ids = p_ids + a_ids`
   - `labels = [-100] * len(p_ids) + a_ids` (100% of `<|image_pad|>` and user prompt tokens masked out of cross-entropy loss).
4. Interleave **14% text-only generalist retention anchors** (`SAFE_BUILTINS` Python, multi-step GSM8K, 3-bullet `rollback` IFEval with `enable_thinking=False`, `pixel_values=None`) to prevent JSON format collapse.

### 4.3 Zero-VRAM Multimodal DPO & Dual `TG-24` + `VCLS` Gate
- **Zero-VRAM Multimodal DPO (`beta = 0.15..0.25` for VLM, `lr = 6e-6`):**
  ```python
  with torch.no_grad(), model.disable_adapter():
      ref_c = seq_vl_logprob(pair["chosen"])
      ref_r = seq_vl_logprob(pair["rejected"])
  pol_c = seq_vl_logprob(pair["chosen"])
  pol_r = seq_vl_logprob(pair["rejected"])
  dpo_loss = -F.logsigmoid(args.dpo_beta * ((pol_c - ref_c) - (pol_r - ref_r)))
  ```
  Saves **`6.43 GiB`** of duplicate reference VLM + ViT weights and incorporates hard visual negatives:
  1. Confusing `GRAD_NORM_SPIKE_EXPLOSION` (`REWIND_TO_PRE_SPIKE_STEP_AND_LOWER_LR`) vs `CYCLE2_OVERFIT_VAL_DIVERGENCE` (`EARLY_STOP_AT_VAL_MINIMUM_AND_ADD_ANCHORS`).
  2. Selecting a post-spike checkpoint step ($s^* + 75$) instead of the pre-spike knee ($s^*$).
  3. Hallucinating `PROMOTE_FINAL_CONVERGED_CHECKPOINT` (`run_monotonically_healthy: true`) on a red-banner / collapsed-margin chart.
- **Dual Post-Train Verification Gate:**
  1. **`TG-24` Adapter Liveness:** Per-token `|logp_adapter(I, x, y) - logp_base(I, x, y)| >= 1e-3`.
  2. **`VCLS` (Visual Counterfactual Logprob Sensitivity):** On redacted-text prompts, `|logp_adapter(I_healthy, x_redacted, y_healthy) - logp_adapter(I_spike, x_redacted, y_healthy)| >= 1e-3`, proving live visual gradient flow before running `batch_size=1, skip_special_tokens=False` Module 4 certification.

---

## 5. Remote Offload Execution Commands (Never Run Weights on MacBook Air)

```bash
# 1. Local <2s stdlib self-test (PNG header + RGB variance + 25/25 FullExactDecomp CoT + seed/hash hygiene)
nice -n 10 /opt/homebrew/bin/python3 /Users/alexcarney/workspace/rlvr-autorsi-bench/runner/run_ratchet_vl_telemetry_train.py --self-test-only

# 2. Remote GPU training on Colab L4 (24 GiB) / alfred (12 GiB RTX 5070) / spark-115f (128 GiB)
python3 runner/run_ratchet_vl_telemetry_train.py \
  --model-dir Qwen/Qwen2.5-VL-7B-Instruct \
  --model-name ratchet-vl-7b-telemetry-v1 \
  --out-dir /tmp/ratchet-vl-7b-telemetry-v1 \
  --steps 260 --dpo-steps 60 --cycle2-steps 100 \
  --train-count 640 --lr 5e-5 --dpo-lr 6e-6 --dpo-beta 0.2
```
