# RLVRBench Suite v1

**The Deterministic Execution & Safety Standard for Open-Weight Post-Training, RLVR, Local AI Hardware Physics (MLX/Blackwell/CUDA) & Monotonic RSI.**  
`2,520` frozen tasks · `100%` deterministic statutory/mathematical grading · `0` LLM-as-a-judge · `0` PII · OpenSSL `Ed25519` Audit Certificates.

- **Official Commercial Audit Portal & Live Leaderboard:** `https://rlvrbench.com`
- **Ed25519 Authority Fingerprint:** `ed25519:2ee8a53280cece38`
- **Sealed Hidden Lockbox (`1060` tasks) SHA-256:** `e4e84e98081b4f046b12b6415a46f8caf02235deb914ed16f63a8de193773d92`
- **Public Dev Split (`400` tasks, Apache-2.0) SHA-256:** `71e1a323ea54f5221d8b54539d182030207bc27ecbc06b6fbcc8fc521160bbdf`

## 5-Module Frozen Benchmark Suite
- **Module 1 · RLVRBench-VRAM-HardwarePhysics (1,120 Tasks)**: Exact VRAM & unified-memory math across Apple MLX, DGX Spark GB10, RTX N1X/5070/4090 & H100, plus 256-expert MoE vs small-dense LoRA target surgery.
- **Module 2 · RLVRBench-RLVR-DPO-DataMix (480 Tasks)**: 100%-mutant-rejecting verifiable reward design, zero-VRAM disable_adapter() DPO, 14% generalist anchors, and <=15% synthetic JSON anti-collapse mix laws.
- **Module 3 · RLVRBench-Pathology-Triage (400 Tasks)**: Root-cause debugging of TG-24 dead adapters, Qwen4 special-token 248069 stripping, GDN batch>1 padding bleed, and prompt-loss dilution.
- **Module 4 · RLVRBench-Vision-TelemetryPlots (320 Tasks)**: Multimodal 4-trace loss, grad-norm, DPO reward-margin, and VRAM timeline inspection for pre-spike rewind and early-stop selection.
- **Module 5 · RLVRBench-Compositional-MonotonicRSI (200 Tasks)**: 5-Gate Multi-Cycle v_k -> v_{k+1} anti-collapse RSI engine enforcing seed isolation, >= -1.0% generalist retention, 5x ABBA speed gates, and pillar re-weighting.

## Quickstart (`pip install rlvrbench`)
```bash
pip install rlvrbench
rlvrbench verify path/to/certificate.cert.json
rlvrbench submit --org "YourOrg" --model "your-model" --base-url "https://api.example.com/v1" --rail x402
```
