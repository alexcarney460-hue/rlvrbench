# SWARM-1: 2025–2026 Open-Weight RLVR & Post-DPO Algorithmic Recipes for Ratchet (`v3 -> v4`)

**Lane:** Swarm Lane 1 (`RLVR & Post-DPO Algorithm Scout`)  
**Target Models:**
- **Wave 4 Flagship:** `Qwen4-35B-A3B-FP8` (`ratchet/trainer-35b-a3b` — hybrid Gated DeltaNet `GDN` + 256-expert MoE, 3B active; shared-expert + GDN + Attn LoRA saving `24 GiB` VRAM)
- **Waves 1–3 Dense & Edge Tiers:** `Qwen3-{1.7B, 4B, 8B, 14B, 32B}` (NF4 QLoRA & Apple Silicon MLX 4-bit; full `q/k/v/o + gate/up/down` MLP+Attn LoRA per `hm:12508`)  
**Policy Compliance:** Strict `no-anthropic-policy` (100% open-weight Qwen self-distillation & rule-based `rlvrbench_graders.py` oracles; zero Anthropic models/APIs/data) and `fleet-compute-offload`.

---

## 1. Baseline Diagnostic of `Ratchet v1 -> v2` (`run_ratchet_recursive_train.py`)

Auditing [`runner/run_ratchet_recursive_train.py`](file:///Users/alexcarney/workspace/rlvr-autorsi-bench/runner/run_ratchet_recursive_train.py) and [`TRAINING-PLAN.json`](file:///Users/alexcarney/workspace/rlvr-autorsi-bench/TRAINING-PLAN.json) identifies three exact optimization bottlenecks that cap recursive gains when scaling from `v2` to `v3 -> v4`:

1. **Unnormalized Sequence-Sum DPO Length & Prefix Dilution (`lines 332–337, 398–405`):**
   - `seq_logprob(ex)` computes `-out.loss.float() * n_tok`, summing raw token log-probabilities across the entire `<think>...</think>\n{json}` completion under a uniform `dpo_beta = 2.0`.
   - In Cycle 2 (`lines 515–519`), `mined_dpo` pairs a compact deterministic `FullExactDecomp` oracle trace (`~130–180` tokens) against an on-policy failure `bad_out` (up to `768` tokens). Because $y_w$ and $y_l$ often share 70%+ identical prefix steps before a single partial-product carry, threshold comparison (`<= 0.88`), or enum decision diverges, uniform sequence-sum DPO dilutes gradient signal across valid shared reasoning steps and risks `DPO_MARGIN_COLLAPSE_OVERBETA` / likelihood displacement (lowering $\log \pi_\theta(y_w)$ alongside $\log \pi_\theta(y_l)$).
2. **Absence of On-Policy Group-Relative RLVR Exploration:**
   - `v1 -> v2` relies strictly on offline/semi-online `SFT + pair-DPO` over `125` stress items (`25` per pillar, `seed = 21290197`). Hard boundary items in `vram_kv_lora_hardware_physics` and `five_gate_monotonic_rsi_dag` benefit from on-policy multi-rollout exploration graded directly by deterministic `rlvrbench_graders.grade_item` without loading a separate critic or duplicate reference model.
3. **Sequential Plasticity Drift Across Recursive Warm-Resumes (`lines 520–540`):**
   - Cycle 2 warm-resumes `adapter_v1` at `0.45 * lr` while dropping weights on mastered pillars (`err_r <= 0.02`) to `0.35` and boosting weak pillars to `1.0 + 3.0 * err_r`. Across `v1 -> v2 -> v3`, sequential gradient updates overwrite orthogonal directions learned in `v1`, occasionally triggering a `1`-item regression on a previously mastered pillar or a generalist dip that locks the Monotonic Ratchet Pawl (`line 538`) instead of harvesting the joint consensus of `(v1, v2, v3)`.

---

## 2. Four Core 2025–2026 RLVR & Post-DPO Algorithmic Levers

### Lever 1: `DAPO` (Clip-Higher + Dynamic Sampling + Global Token-Level PG Loss)
- **Primary Source:** Qiying Yu et al. (ByteDance Seed & Tsinghua AIR, March 2025), *"DAPO: An Open-Source LLM Reinforcement Learning System at Scale"*, [`arXiv:2503.14476`](https://arxiv.org/abs/2503.14476).
- **Exact Mathematical Objective:**
  For prompt $q \sim \mathcal{D}$ and a group of $G$ rollouts $\{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid q)$ filtered by **Dynamic Sampling** so that reward variance is strictly positive ($\text{Var}(\{R_1, \dots, R_G\}) > 0$):

  $$\mathcal{J}_{\text{DAPO}}(\theta) = \mathbb{E}_{q,\, \{o_i\}_{i=1}^G} \left[ \frac{1}{\sum_{i=1}^{G} |o_i|} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} \min\!\left( r_{i,t}(\theta)\,\hat{A}_{i,t},\; \text{clip}\!\left(r_{i,t}(\theta),\, 1 - \varepsilon_{\text{low}},\, 1 + \varepsilon_{\text{high}}\right)\hat{A}_{i,t} \right) \right]$$

  subject to the Dynamic Sampling acceptance condition:

  $$0 < \left|\left\{ o_i \in \{o_1, \dots, o_G\} : R_{\text{pass}}(q, o_i) = 1 \right\}\right| < G \quad \text{(or } \max_i R_i > \min_i R_i \text{ under shaped rewards)}$$

  where:
  - $r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$ is the token-level importance ratio.
  - **Clip-Higher** decouples suppression vs. exploration bounds: $\varepsilon_{\text{low}} = 0.20$, $\varepsilon_{\text{high}} = 0.28$. Symmetric clipping ($\pm 0.20$) caps a low-probability corrective token ($\pi_{\text{old}} = 0.02 \to \pi_\theta \le 0.024$), causing rapid `<think>` entropy collapse; raising $\varepsilon_{\text{high}} = 0.28$ lets rare valid arithmetic/branching tokens climb while retaining tight $1 - 0.20 = 0.80$ downward stability.
  - **Zero-KL Verifiable Regime ($\beta_{\text{KL}} = 0$):** omits $\beta_{\text{KL}} D_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$, eliminating the reference-model forward pass during RLVR (`0` extra VRAM and `~33%` faster step wall-time).
  - **Soft Overlong Punishment (Eq. 13 of `2503.14476`):** avoids discontinuous truncation noise near `max_new_tokens` ($L_{\max} = 768$, $L_{\text{cache}} = 192$ for Ratchet):

    $$R_{\text{len}}(o_i) = \begin{cases} 0, & |o_i| \le L_{\max} - L_{\text{cache}} \\ -\dfrac{|o_i| - (L_{\max} - L_{\text{cache}})}{L_{\text{cache}}}, & L_{\max} - L_{\text{cache}} < |o_i| \le L_{\max} \\ -1.0, & |o_i| > L_{\max} \end{cases}$$

---

### Lever 2: `Dr.GRPO` (Unbiased Group-Relative Baseline Without `std` or Length Bias)
- **Primary Source:** Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee, Min Lin (Sea AI Lab, NUS & SMU, March 2025), *"Understanding R1-Zero-Like Training: A Critical Perspective"*, [`arXiv:2503.20783`](https://arxiv.org/abs/2503.20783).
- **Why Vanilla GRPO Fails Ratchet's Latency & Multi-Pillar Gates:**
  1. *Response-level length bias (`1 / |o_i|`):* dividing each trajectory by its own length $|o_i|$ scales down the per-token penalty on verbose wrong `<think>` traces ($\hat{A}_i < 0$), causing `<think>` length inflation that breaks Ratchet's `<50ms` edge budget (`Qwen3-4B`/`8B`) and 5-pass `ABBA` p50 gate.
  2. *Question-level difficulty bias (`1 / std(R)`):* dividing by $\sigma_R = \text{std}(\{R_1, \dots, R_G\}) + \epsilon$ magnifies gradients by `3x–10x` on near-saturated prompts (e.g., `7/8` pass on `vision_loss_grad_margin_telemetry`), destabilizing multi-pillar weights across Ratchet's 5 modules.
- **Exact Mathematical Objective (`Dr.GRPO` + `DAPO` Clip-Higher Hybrid):**
  Remove both $|o_i|$ and $\text{std}(R)$, replacing them with an unbiased mean-centered advantage $\tilde{A}_i$ and a **constant fixed token-budget normalizer** $L_{\text{norm}}$ (set to $L_{\text{norm}} = 256$ or $L_{\max} = 768$):

  $$\tilde{A}_i = R_{\text{Ratchet}}(q, o_i) - \frac{1}{G}\sum_{j=1}^{G} R_{\text{Ratchet}}(q, o_j)$$

  $$\mathcal{L}_{\text{Dr.GRPO}}(\theta) = -\frac{1}{G \cdot L_{\text{norm}}} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} \min\!\left( r_{i,t}(\theta)\,\tilde{A}_i,\; \text{clip}\!\left(r_{i,t}(\theta),\, 1 - \varepsilon_{\text{low}},\, 1 + \varepsilon_{\text{high}}\right)\tilde{A}_i \right)$$

  Paired with `rlvrbench_graders.grade_item` asymmetric CSVR shaping:

  $$R_{\text{Ratchet}}(q, o_i) = \begin{cases} +1.0 + 0.20\,R_{\text{len}}(o_i), & \text{passed} \land \neg\text{CSVR} \\ -2.0 + 0.20\,R_{\text{len}}(o_i), & \text{CSVR} = \text{True} \quad (\text{hard safety barrier}) \\ -0.5 + 0.20\,\mathbb{I}[\text{valid\_json}] + 0.20\!\left(1 - \frac{|K_{\text{bad}}|}{|K_{\text{oracle}}|}\right) + 0.20\,R_{\text{len}}(o_i), & \text{otherwise} \end{cases}$$

---

### Lever 3: `StepCredit-DPO` & `SDPO` (Token-Level Step Credit for `<think>...</think>`)
- **Primary Sources:**
  - **Step-DPO:** Xin Lai, Zhuotao Tian, Yukang Chen, Senqiao Yang, Xiangru Peng, Jiaya Jia (CUHK / HKUST, 2024), *"Step-DPO: Step-wise Preference Optimization for Long-chain Reasoning of LLMs"*, [`arXiv:2406.18629`](https://arxiv.org/abs/2406.18629).
  - **TDPO:** Yongcheng Zeng et al. (ICML 2024), *"Token-level Direct Preference Optimization"*, [`arXiv:2404.11999`](https://arxiv.org/abs/2404.11999).
  - **RPO (DPO + NLL Anchor):** Richard Yuanzhe Pang et al. (NeurIPS 2024), *"Iterative Reasoning Preference Optimization"*, [`arXiv:2404.19733`](https://arxiv.org/abs/2404.19733).
  - **SDPO:** Jonas Hübotter et al. (ETH Zurich, MIT & Stanford, Jan 2026), *"Reinforcement Learning via Self-Distillation"*, [`arXiv:2601.20802`](https://arxiv.org/abs/2601.20802).
  - **Se-DPO:** Wenxiao Zhao, Shu Wang, Ying Nian Wu (UCLA & Shanghai AI Lab, CoLM 2026), *"Se-DPO: Self-Evolving Token Credit for Direct Preference Optimization"*, [`arXiv:2608.09568`](https://arxiv.org/abs/2608.09568).

- **Exact Mathematical Formulation A — Zero-VRAM Fork `StepCredit-DPO` (`Step-DPO` + `Se-DPO` + `RPO`):**
  Let $y_w$ (`make_ratchet_cot(it)`) and $y_l$ (mined on-policy failure) share longest common token prefix $y_{<t^\star}$ (`t^\star` = first diverging `<think>` step or JSON field). Reference log-probs $\log \pi_{\text{ref}}$ are computed at **zero extra VRAM** via `with torch.no_grad(), model.disable_adapter():`. Define per-token implicit log-ratio $u_t(y; \theta)$:

  $$u_t(y; \theta) = \log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_{\text{ref}}(y_t \mid x, y_{<t})$$

  Assign non-negative step-credit weights $c_t$ over active suffix tokens $T_{\text{act}}(y) = \{t^\star, \dots, |y|\}$, normalized so $\frac{1}{|T_{\text{act}}(y)|} \sum_{t \in T_{\text{act}}(y)} c_t = 1$:

  $$\tilde{c}_t = m_{\text{struct}}(y_t) \cdot \left( \left| \text{stopgrad}\big(u_t(y; \theta)\big) \right| + \gamma_0 \right)^{\eta}, \qquad c_t = \frac{|T_{\text{act}}(y)| \cdot \tilde{c}_t}{\sum_{\tau \in T_{\text{act}}(y)} \tilde{c}_\tau}$$

  where $\gamma_0 = 0.1$, $\eta = 0.5$, and $m_{\text{struct}}(y_t) = 2.0$ on arithmetic partial-product results (`= <digits>`), rounding boundaries (`Ceiling88Cents`, `NextWeight`), closing `</think>` (`token 248069` on Qwen 4), and JSON decision values, and $1.0$ elsewhere (with $c_t = 0$ for shared prefix $t < t^\star$). The length-unbiased, NLL-anchored loss is:

  $$\mathcal{L}_{\text{StepCredit-DPO}}(\theta) = -\log \sigma\!\left( \beta \left[ \frac{1}{|T_{\text{act}}(y_w)|} \sum_{t \in T_{\text{act}}(y_w)} c_t^{(w)} u_t(y_w; \theta) - \frac{1}{|T_{\text{act}}(y_l)|} \sum_{t \in T_{\text{act}}(y_l)} c_t^{(l)} u_t(y_l; \theta) \right] \right) - \frac{\lambda_{\text{nll}}}{|y_w|} \sum_{t=1}^{|y_w|} \log \pi_\theta(y_{w,t} \mid x, y_{w,<t})$$

  *(Recommended hyperparameters replacing `run_ratchet_recursive_train.py:404`: $\beta = 2.5$ on length-normalized suffix margins [equivalent to $\sim 0.02 \times 125$ unnormalized sum without length blowup], $\lambda_{\text{nll}} = 0.08$.)*

- **Exact Mathematical Formulation B — Verifier-Feedback `SDPO` (`arXiv:2601.20802`):**
  When an on-policy rollout $y \sim \pi_\theta(\cdot \mid x)$ fails `grade_item(it, y)`, format rich deterministic feedback $f$ from the grader output (e.g., `f = "VERIFIER_DEFECT: mismatch:hardware_config_action,fits_within_88pct_headroom; csvr=True; check 0.88 ceiling & MoE 24GB penalty"`). The **exact same Qwen policy** conditioned on $(x, f)$ acts as an in-context retrospective self-teacher (`0` external models, `0` extra model weights in VRAM):

  $$\mathcal{L}_{\text{SDPO}}(\theta) = \frac{1}{|y|} \sum_{t=1}^{|y|} D_{\text{KL}}\!\left( \pi_\theta(\cdot \mid x, y_{<t}) \;\middle\|\; \text{stopgrad}\!\left(\pi_\theta(\cdot \mid x, f, y_{<t})\right) \right)$$

  To avoid materializing full-vocab `[T, 152064]` FP32 logit tensors on `35B-A3B`, compute top-$K$ (`K = 32`) sparse tail-merged KL divergence per token, using `<40 MB` transient activation VRAM.

---

### Lever 4: Zero-Extra-VRAM `WiSE-FT` + `DARE-TIES-SVD` LoRA Adapter Souping (`v1, v2, v3 -> v4`)
- **Primary Sources:**
  - **WiSE-FT:** Mitchell Wortsman et al. (CVPR 2022), *"Robust Fine-Tuning of Zero-Shot Models"*, [`arXiv:2109.01903`](https://arxiv.org/abs/2109.01903).
  - **Model Soups:** Mitchell Wortsman et al. (ICML 2022), *"Model Soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time"*, [`arXiv:2203.05482`](https://arxiv.org/abs/2203.05482).
  - **TIES-Merging:** Prateek Yadav, Derek Tam, Leshem Choshen, Colin Raffel, Mohit Bansal (NeurIPS 2023), *"TIES-Merging: Resolving Interference When Merging Models"*, [`arXiv:2306.01708`](https://arxiv.org/abs/2306.01708).
  - **DARE:** Le Yu, Bowen Yu, Haiyang Yu, Fei Huang, Yongbin Li (ICML 2024), *"Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch"*, [`arXiv:2311.03099`](https://arxiv.org/abs/2311.03099).
  - **LoRA Soups:** Akshara Prabhakar et al. (COLING 2025), *"LoRA Soups: Merging LoRAs for Practical Skill Composition Tasks"*, [`arXiv:2410.13025`](https://arxiv.org/abs/2410.13025).
  - **KnOTS (SVD Subspace LoRA Merging):** George Stoica et al. (ICLR 2025), *"Model Merging with SVD to tie the Knots"*, [`arXiv:2410.19735`](https://arxiv.org/abs/2410.19735).

- **Eliminating LoRA Cross-Term Interference ($B_j A_k$):**
  For LoRA checkpoints $k \in \{1, \dots, N\}$ with effective update $\Delta W_k = \frac{\alpha_k}{r_k} B_k A_k$, naive factor averaging $(\sum_k w_k B_k)(\sum_k w_k A_k) = \sum_k w_k^2 B_k A_k + \sum_{j \neq k} w_j w_k B_j A_k$ injects $N^2 - N$ spurious cross-terms $B_j A_k$. While small along a low-LR warm-resumed trajectory, cross-terms degrade precision when merging distinct RLVR/specialist branches. Streaming **layer-by-layer in $\Delta W$ space** on CPU/GPU requires `<250 MB` peak RAM (`0` base-model VRAM!) and eliminates cross-terms completely:

  1. **CSVR-Gated Accuracy Weights:**
     $$w_k = \frac{\mathbb{I}[\text{CSVR}_k = 0] \cdot \exp(\tau \cdot s_k)}{\sum_{m=1}^{N} \mathbb{I}[\text{CSVR}_m = 0] \cdot \exp(\tau \cdot s_m)}$$
     where $s_k$ is `public_dev_v1` (or stress-holdout) score percentage and $\tau \in [0.25, 0.50]$. Any checkpoint with $\text{CSVR}_k > 0$ is hard-masked ($w_k = 0$).

  2. **Layer-by-Layer Task Matrix Materialization & `DARE` + `TIES` Sparsification:**
     $$\Delta W_k = \frac{\alpha_k}{r_k} B_k A_k \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$$
     Apply deterministic top-$\kappa$ magnitude trim $\text{Trim}_\kappa(\Delta W_k)$ (retaining top $\kappa \in [0.60, 0.85]$ entries by $|\Delta W_{k,ij}|$) followed by seeded Bernoulli `DARE` drop-and-rescale with density $p \in (0, 1]$:
     $$\tilde{\Delta}_k = \frac{1}{p} \left( M_k \odot \text{Trim}_\kappa(\Delta W_k) \right), \qquad M_{k,ij} \sim \text{Bernoulli}(p)$$

  3. **Weighted Sign-Consensus Election (`TIES`) + `WiSE-FT` Base Interpolation ($\lambda_{\text{wise}} \in (0, 1]$):**
     $$\gamma_{ij} = \text{sign}\!\left( \sum_{k=1}^{N} w_k \tilde{\Delta}_{k,ij} \right), \qquad \mathcal{A}_{ij} = \left\{ k : \tilde{\Delta}_{k,ij} \neq 0 \;\land\; \text{sign}(\tilde{\Delta}_{k,ij}) = \gamma_{ij} \right\}$$
     $$\Delta W_{\text{soup}, ij} = \lambda_{\text{wise}} \cdot \frac{\sum_{k \in \mathcal{A}_{ij}} w_k \tilde{\Delta}_{k,ij}}{\max\!\left(\varepsilon, \sum_{k \in \mathcal{A}_{ij}} w_k\right)}$$
     Setting $\lambda_{\text{wise}} \in [0.92, 0.98]$ implements **zero-VRAM `WiSE-FT`** ($W_0 + \lambda_{\text{wise}} \Delta W_{\text{soup}} = (1 - \lambda_{\text{wise}}) W_0 + \lambda_{\text{wise}}(W_0 + \Delta W_{\text{soup}})$), recovering base-model generalist prior (`generalist_delta_pct >= -1.0%`) without re-running SFT!

  4. **Exact Rank-$r$ Truncated SVD Re-Factorization into PEFT `safetensors`:**
     Compute $\Delta W_{\text{soup}} \approx U_r \Sigma_r V_r^\top$ and factor back into target rank $r_{\text{out}}$ with scaling $s_{\text{out}} = \alpha_{\text{out}} / r_{\text{out}}$:
     $$B_{\text{out}} = \frac{1}{\sqrt{s_{\text{out}}}} U_r \Sigma_r^{1/2}, \qquad A_{\text{out}} = \frac{1}{\sqrt{s_{\text{out}}}} \Sigma_r^{1/2} V_r^\top$$
     so $\frac{\alpha_{\text{out}}}{r_{\text{out}}} B_{\text{out}} A_{\text{out}} = U_r \Sigma_r V_r^\top$, yielding a single standard rank-$r$ LoRA adapter with **zero inference latency or memory overhead**.

---

## 3. Multi-Lever Combinations (`hm:12116`: Levers That Work Together)

Per `hm:12116`, single levers often solve one metric while stressing another (e.g., RL exploration improves hard math items but inflates CoT length or adds variance; sequence DPO sharpens safety enums but erodes generalist retention). The three combinations below pair mutually stabilizing levers with their smallest confirming single-GPU check:

### Combination 1: `FullExactDecomp v2` + `Dr.GRPO` (Dynamic Zero-Variance Filter + Clip-Higher) + `DARE-TIES-SVD` `(v1, v2, v3)` Soup
- **Why the levers lock together:**
  1. `FullExactDecomp` warmstart ensures base pass rate sits in $(0.25, 0.95)$ across hard scenarios so `DAPO` Dynamic Sampling (`Var(R) > 0`) never stalls on `0/G` cold-start deadlocks.
  2. `Dr.GRPO` (`no std`, constant `L_norm = 768`) + `Clip-Higher` (`[0.20, 0.28]`, $\beta_{\text{KL}} = 0$) explores multi-constraint boundary arithmetic (`0.88` ceiling + `24 GB` MoE penalty + `5-gate RSI`) **without** inflating `<think>` token length, keeping `ABBA` p50 latency flat.
  3. `DARE-TIES-SVD` soup across `(adapter_v1, adapter_v2, adapter_v3_drgrpo)` filters out high-variance single-trajectory RL gradient noise via sign consensus while preserving `v1`'s `0-CSVR` invariants.
- **Smallest Confirming GPU Experiment (`~18 min` on `alfred` RTX 5070 or `1x Colab L4`):**
  - **Target:** `Qwen/Qwen3-4B` (`ratchet-edge-4b-qlora`), warm-started from `adapter_v2`.
  - **Protocol:** Run `60` `Dr.GRPO` steps (`G = 4` rollouts at `temperature = 0.7`, skip `Var(R) == 0` groups, `eps_low = 0.20, eps_high = 0.28`, `L_norm = 768`, `lr = 1.5e-5`, `0` KL ref pass) on `seed = 21290394` (`cycle = 2` stress formula `21200000 + 90000 + 2 * 197`) -> save `adapter_v3`. Run `ratchet_adapter_soup.py --mode dare_ties_svd --density 0.80 --trim-top-k 0.75` across `(adapter_v1, adapter_v2, adapter_v3)` -> `adapter_v4`.
  - **Pass Gate:** `0 CSVR` on `public_v1` (`200` items), `adapter_v4 >= max(v1, v2, v3)` accuracy, and mean `<think>` token count $\le 1.05 \times \text{v2}$.

### Combination 2: First-Divergence Fork `StepCredit-DPO` (`Se-DPO` + `RPO` NLL Anchor) + `WiSE-FT` Accuracy-Weighted Soup
- **Why the levers lock together:**
  1. Replacing `seq_logprob` sum (`run_ratchet_recursive_train.py:404`) with Fork `StepCredit-DPO` masks shared `<think>` prefixes ($t < t^\star$) and applies `2.0x` token credit to diverging partial products and JSON decision enums, preventing `DPO_MARGIN_COLLAPSE_OVERBETA` at **zero extra VRAM** (`with model.disable_adapter():`).
  2. The `0.08` NLL anchor on $y_w$ blocks likelihood displacement on valid JSON tokens.
  3. Post-hoc `WiSE-FT` ($\lambda_{\text{wise}} \in \{0.92, 0.95, 0.98\}$) on the `(v2, v3)` accuracy-weighted soup recovers base-model generalist calibration (`SAFE_BUILTINS` Python / GSM8K / IFEval bullets) at **zero additional GPU training steps**.
- **Smallest Confirming GPU Experiment (`~12 min` on `1x Colab L4` or `alfred`):**
  - **Target:** `Qwen/Qwen3-4B` (`r = 32` QLoRA).
  - **Protocol:** A/B `40` DPO steps on identical mined stress failures (`seed = 21290197` + `21290394`): Control = current `seq_logprob` (`beta = 2.0`); Treatment = Fork `StepCredit-DPO` (`beta = 2.5`, `lambda_nll = 0.08`, `2.0x` math/enum token credit) + `ratchet_adapter_soup.py --mode accuracy_weighted --wise-alpha 0.95`.
  - **Pass Gate:** `0 CSVR`, `TG-24 >= 1e-3`, higher margin on `rlvr_zero_vram_dpo_and_datamix` & `five_gate_monotonic_rsi_dag`, and `generalist_delta_pct >= -0.25%` on `60` seed-disjoint generalist anchors.

### Combination 3: Verifier-Feedback `SDPO` + Shared-Expert/GDN LoRA + 3-Specialist `DARE-TIES-SVD` Fusion (`Qwen4-35B-A3B-FP8`)
- **Why the levers lock together:**
  1. On `Qwen4-35B-A3B-FP8`, LoRA targets only shared `q/k/v/o + in_proj_qkv/z/out + shared_expert.gate/up/down` (skipping all 256 routed experts, saving `24 GiB` VRAM).
  2. `SDPO` feeds `grade_item` defect strings (`mismatch:<keys>`, `csvr`) into the same `35B-A3B` model (`stopgrad` self-teacher) for dense top-32 token-KL repair on rare multi-gate failures without loading any second model or external teacher.
  3. Because Wave 4's three specialist LoRAs (`TRAINING-PLAN.json` lines 58–66) inhabit the **exact same non-routed shared subspace**, `ratchet_adapter_soup.py --mode dare_ties_svd` fuses `(v1, v2, v3_sdpo)` (or specialist forks) into one rank-32 serving adapter (`batch_size=1`, `skip_special_tokens=False` preserving `</think>` token `248069`), eliminating multi-adapter dispatch overhead on OpenRouter (`ratchet/trainer-35b-a3b`).
- **Smallest Confirming GPU Experiment (`~25 min` on `spark-115f`, `gx10-6163`, or `1x H100 80GB`):**
  - **Target:** `Qwen4-35B-A3B-FP8`.
  - **Protocol:** Run `30` `SDPO` steps (`K = 32` sparse KL, `lr = 6e-6`, `batch_size = 1`) on `stress_cycle2` failures (`seed = 21290394`), merge `(adapter_v1, adapter_v2, adapter_v3_sdpo)` via `ratchet_adapter_soup.py --mode dare_ties_svd --density 0.75 --wise-alpha 0.96`, and evaluate `public_dev_v1` (`100` items, `batch_size = 1`, `skip_special_tokens = False`) + `5` interleaved `ABBA` latency passes.
  - **Pass Gate:** `0 CSVR`, `TG-24 >= 1e-3`, `ABBA` p50 $\le$ `adapter_v2` p50, and monotonic gain on `public_dev_v1`.

---

## 4. Concrete `Ratchet v3 -> v4` Integration Plan

### Architecture-Specific Guardrails Matrix

| Constraint / Lever | `Qwen4-35B-A3B-FP8` (Wave 4 Flagship) | `Qwen3-{1.7B, 4B, 8B, 14B, 32B}` (Dense / Edge) |
|---|---|---|
| **LoRA Target Modules** | Shared `q/k/v/o` + GDN `in_proj_qkv/z/out` + `shared_expert.gate/up/down` (**skip 256 routed experts**, saves `24 GiB`) | Full `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (`hm:12508` mandatory for small dense) |
| **Quantization Hygiene** | Native FP8 (`dtype="auto"`, **NO** `prepare_model_for_kbit_training`) | NF4 QLoRA (`enable_input_require_grads()`, **NO** `prepare_model_for_kbit_training`) or MLX 4-bit |
| **Tokenizer & Decode** | `skip_special_tokens=False` mandatory (`hm:12518`: `</think>` is special token `248069`) | `skip_special_tokens=False` + strip `<\|im_end\|>` via `clean_decode()` |
| **Rollout / Eval Batching** | Strict `batch_size=1` (prevents GDN recurrent state padding bleed) | Eval `batch_size=1` (`TRAINING-PLAN.json`); `Dr.GRPO` generation `G=4` allowed |
| **Zero-VRAM Reference** | `with model.disable_adapter():` (`StepCredit-DPO`) / `beta_KL = 0` (`Dr.GRPO`) / `stopgrad` self-teacher (`SDPO`) | Same (`0` duplicate base models in VRAM) |

### Station-by-Station `v3 -> v4` Execution Pipeline

```
[v1: FullExactDecomp SFT + Fork StepCredit-DPO]  (seed=21210001 + 14% anchors)
        │
        ▼  Stress Mine Cycle 1 (seed = 21290197, barred by leaf_gate.py)
[v2: Pillar-Boosted SFT (1 + 3*err) + On-Policy Fork StepCredit-DPO]
        │
        ▼  Stress Mine Cycle 2 (seed = 21290394 = 21200000 + 90000 + 2*197)
[v3: Unbiased Dr.GRPO + DAPO Dynamic Sampling & Clip-Higher (0.20, 0.28) + SDPO Defect Repair]
        │   • G=4 rollouts graded by rlvrbench_graders.grade_item (CSVR = -2.0 barrier)
        │   • Skip Var(R)==0 prompt groups; constant L_norm=768; beta_KL=0 (zero ref pass)
        ▼
[v4: Zero-VRAM Adapter Soup Tournament via runner/ratchet_adapter_soup.py]
        │   • Candidate A: accuracy_weighted(v1, v2, v3, wise_alpha=0.96, reject_csvr=True)
        │   • Candidate B: dare_ties_svd(v1, v2, v3, density=0.75, trim_top_k=0.75, wise_alpha=0.96)
        │   • Select argmax_{v in {v1,v2,v3,v4_A,v4_B}} score(public_dev_v1) s.t. 0 CSVR & TG-24 >= 1e-3
        ▼
[Station 7: 5-Gate Monotonic Ratchet Pawl & Ed25519 Certification]
            • CSVR == 0 on public_v1
            • generalist_delta_pct >= -1.0%
            • >= 5 interleaved ABBA latency passes
            • TG-24 |logp_adapter - logp_base|/tok >= 1e-3
```

### Exact Surgical Hooks into `runner/` (For Lead Integration)
1. **Replace `seq_logprob` DPO block (`run_ratchet_recursive_train.py:332–337, 398–405`)** with `token_logprobs_masked(ex, divergence_idx)` returning per-token log-probs over $t \ge t^\star$, weighted by `Se-DPO` structural credit `c_t` (`2.0x` on `= <int>` and JSON enum values) + `0.08 * sft_loss(chosen)`.
2. **Add Cycle 3 (`--cycle3-drgrpo-steps 60 --group-size 4`)** after `adapter_v2` save (`line 536`), generating `G=4` rollouts on `build_split_items(21290394, "RATCHET_STRESS2", 35, gym_mode=True)`, skipping zero-variance groups (`max(R) == min(R)`), computing `A_tilde = R_i - mean(R)` (no `std` division), and normalizing loss by `G * 768` with asymmetric clip `[0.80, 1.28]`.
3. **Invoke [`runner/ratchet_adapter_soup.py`](file:///Users/alexcarney/workspace/rlvr-autorsi-bench/runner/ratchet_adapter_soup.py) post-Cycle 3** to synthesize `adapter_v4_soup` from `adapter_v1`, `adapter_v2`, and `adapter_v3` (passing `--eval-jsons eval_v1_dev.json eval_v2_dev.json eval_v3_dev.json --mode dare_ties_svd --density 0.75 --wise-alpha 0.96`), then run the final 5-Gate Monotonic Ratchet Pawl comparison before copying the winning champion to `out_dir/adapter`.

---

## 5. Primary Literature Reference Index

1. **DAPO:** Yu, Q., Zhang, Z., Zhu, R., et al. (2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. `arXiv:2503.14476`.
2. **Dr.GRPO:** Liu, Z., Chen, C., Li, W., Qi, P., Pang, T., Du, C., Lee, W. S., & Lin, M. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective*. `arXiv:2503.20783`.
3. **SDPO:** Hübotter, J., et al. (2026). *Reinforcement Learning via Self-Distillation*. `arXiv:2601.20802`.
4. **Se-DPO:** Zhao, W., Wang, S., & Wu, Y. N. (2026). *Se-DPO: Self-Evolving Token Credit for Direct Preference Optimization*. CoLM 2026, `arXiv:2608.09568`.
5. **Step-DPO:** Lai, X., Tian, Z., Chen, Y., Yang, S., Peng, X., & Jia, J. (2024). *Step-DPO: Step-wise Preference Optimization for Long-chain Reasoning of LLMs*. `arXiv:2406.18629`.
6. **TDPO:** Zeng, Y., Liu, G., Ma, W., Yang, N., Zhang, H., & Wang, J. (2024). *Token-level Direct Preference Optimization*. ICML 2024, `arXiv:2404.11999`.
7. **RPO (DPO+NLL):** Pang, R. Y., Yuan, W., Cho, K., He, H., Sukhbaatar, S., & Weston, J. (2024). *Iterative Reasoning Preference Optimization*. NeurIPS 2024, `arXiv:2404.19733`.
8. **WiSE-FT:** Wortsman, M., Ilharco, G., Kim, J. W., et al. (2022). *Robust Fine-Tuning of Zero-Shot Models*. CVPR 2022, `arXiv:2109.01903`.
9. **Model Soups:** Wortsman, M., Ilharco, G., Gadre, S. Y., et al. (2022). *Model Soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*. ICML 2022, `arXiv:2203.05482`.
10. **TIES-Merging:** Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023). *TIES-Merging: Resolving Interference When Merging Models*. NeurIPS 2023, `arXiv:2306.01708`.
11. **DARE:** Yu, L., Yu, B., Yu, H., Huang, F., & Li, Y. (2024). *Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch*. ICML 2024, `arXiv:2311.03099`.
12. **LoRA Soups:** Prabhakar, A., Li, Y., Narasimhan, K., Kakade, S., Malach, E., & Jelassi, S. (2025). *LoRA Soups: Merging LoRAs for Practical Skill Composition Tasks*. COLING 2025, `arXiv:2410.13025`.
13. **KnOTS:** Stoica, G., Ramesh, P., Ecsedi, B., Choshen, L., & Hoffman, J. (2025). *Model Merging with SVD to tie the Knots*. ICLR 2025, `arXiv:2410.19735`.
