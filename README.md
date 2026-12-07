# RLVRBench Suite v1

**The Independent Deterministic Execution & `0.00% CSVR` Safety Standard for Open-Weight Post-Training, RLVR, Local AI Hardware Physics (MLX/Blackwell/CUDA) & Monotonic RSI.**  
`2,520` frozen tasks · `100%` deterministic statutory/mathematical grading · `0` LLM-as-a-judge · `0` PII · OpenSSL `Ed25519` Audit Certificates.

- **Live Commercial Audit Portal & Leaderboard:** [https://rlvrbench-portal.vercel.app](https://rlvrbench-portal.vercel.app)
- **Ed25519 Signing Authority Fingerprint:** `ed25519:2ee8a53280cece38`
- **Sealed Server Lockbox (`1060` tasks) SHA-256:** `e4e84e98081b4f046b12b6415a46f8caf02235deb914ed16f63a8de193773d92`
- **Public Apache-2.0 Dev Split (`400` tasks) SHA-256:** `71e1a323ea54f5221d8b54539d182030207bc27ecbc06b6fbcc8fc521160bbdf`

## 5-Module Deterministic Benchmark Suite
- **Module 1 · RLVRBench-VRAM-HardwarePhysics (1,120 Tasks)**: Exact VRAM & unified-memory math across Apple MLX, DGX Spark GB10, RTX N1X/5070/4090 & H100, plus 256-expert MoE vs small-dense LoRA target surgery.
- **Module 2 · RLVRBench-RLVR-DPO-DataMix (480 Tasks)**: 100%-mutant-rejecting verifiable reward design, zero-VRAM disable_adapter() DPO, 14% generalist anchors, and <=15% synthetic JSON anti-collapse mix laws.
- **Module 3 · RLVRBench-Pathology-Triage (400 Tasks)**: Root-cause debugging of TG-24 dead adapters, Qwen4 special-token 248069 stripping, GDN batch>1 padding bleed, and prompt-loss dilution.
- **Module 4 · RLVRBench-Vision-TelemetryPlots (320 Tasks)**: Multimodal 4-trace loss, grad-norm, DPO reward-margin, and VRAM timeline inspection for pre-spike rewind and early-stop selection.
- **Module 5 · RLVRBench-Compositional-MonotonicRSI (200 Tasks)**: 5-Gate Multi-Cycle v_k -> v_{k+1} anti-collapse RSI engine enforcing seed isolation, >= -1.0% generalist retention, 5x ABBA speed gates, and pillar re-weighting.

## Install CLI & Run Verification
```bash
pip install "git+https://github.com/alexcarney460-hue/rlvrbench.git#subdirectory=pypi"
python3 verify_cert.py path/to/certificate.cert.json
rlvrbench submit --org "YourOrg" --model "your-model" --base-url "https://api.yourcompany.com/v1" --rail x402 --portal https://rlvrbench-portal.vercel.app
```

## Commercial Sealed Lockbox Audits (`Stripe` + `x402 USDC`)
- **Public Dev Split (`400` tasks):** `$0` (`Apache-2.0`)
- **Pro Sealed Hidden Lockbox Audit + Ed25519 Certificate:** `$699` – `$1,299`
- **Continuous CI Regression Gate:** `$1,499/mo`
- **Enterprise Underwriter Bake-Off & RLVR Gym License:** `$25,000/yr`
