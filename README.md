# indic-slm

A ~100.1M-parameter dense Llama 3-style Small Language Model (SLM) built from scratch in pure PyTorch for English + Hinglish (Romanized Hindi).

Workflow: Plan -> Document -> Understand -> Execute -> Verify. Every module is written manually from first principles (no black-box agentic frameworks) so every architectural choice, tensor shape, and training trade-off is documented and explainable.

## Goals

- Build a modern decoder-only Transformer from scratch in pure PyTorch.
- Train a custom 32K Byte-Level BPE tokenizer balanced on English + Hinglish.
- Pre-train on Kaggle Free Tier (2x NVIDIA T4, FP16 mixed precision) using resumable DDP checkpoints.
- Post-train with Supervised Fine-Tuning (SFT) and Direct Preference Optimization (DPO).
- Export native LlamaForCausalLM weights (model.safetensors) to Hugging Face so anyone can load the model without trust_remote_code=True.

## Model Specifications (v1)

| Hyperparameter | Value | Notes |
| :--- | :--- | :--- |
| Architecture | Dense Llama 3-style | Pre-Norm Decoder-Only |
| Total Parameters | 100,092,672 (~100.1M) | Weight-tied embeddings & lm_head |
| Vocab Size (V) | 32,000 | Custom Byte-Level BPE (EN + Hinglish) |
| Hidden Dim (d_model) | 768 | Residual stream width |
| Layers (L) | 12 | Identical Transformer blocks |
| Query / KV Heads | 12 / 4 | Grouped-Query Attention (3:1 ratio) |
| Head Dim (d_head) | 64 | 768 / 12 |
| FFN Dim (d_ffn) | 2,048 | Bias-free SwiGLU (~8/3 * d_model) |
| Context Length (T) | 1,024 | Standard RoPE (theta = 10,000) |
| Normalization | RMSNorm | FP32 internal variance for FP16 safety |
| Attention | PyTorch SDPA + KV-Cache | is_causal=True during training |

## Repository Structure

indic-slm/  
├── configs/  
├── docs/  
├── notebooks/  
├── src/  
│   ├── data/  
│   ├── model/  
│   ├── training/  
│   ├── eval/  
│   └── export/  
├── tests/  
├── requirements.txt  
├── .gitignore  
└── README.md  

## Hybrid Compute Workflow

- Local (HP Victus - GTX 1650 4 GB): Source of truth for code, unit tests, tokenizer training, and ~5M smoke tests.
- Remote (Kaggle - 2x T4 16 GB): Thin compute runner that clones this repo, runs DDP + FP16 mixed precision training, and saves rolling checkpoints within the 12-hour session and 20 GB disk limits.

## Engineering Docs (Google Drive: indic-slm)

- 00_development_log: Chronological build log & simple-word "Why X over Y" journal
- 01_project_rfc: Scope, non-goals, compute constraints & roadmap
- 02_tokenizer_design: Byte-Level BPE, 32K vocab trade-off & special tokens
- 03_architecture_spec: Layer-by-layer math, tensor shapes & exact parameter count

## Roadmap

- [x] Phase 1: Project RFC & Repo Foundations (requirements.txt, .gitignore, README.md)
- [ ] Phase 2: Custom 32K Byte-Level BPE Tokenizer (src/data/train_tokenizer.py)
- [ ] Phase 3: Pure PyTorch Llama 3-Style Model (src/model/) + Unit Tests
- [ ] Phase 4: Local Smoke Test (~5M config on GTX 1650)
- [ ] Phase 5: Distributed Pre-Training on Kaggle (2x T4, FP16)
- [ ] Phase 6: SFT, DPO & Controlled Ablations
- [ ] Phase 7: Hugging Face Export & Model Card

## Author

Pratik Rathod - AI/ML Engineer  
GitHub: https://github.com/Pratikrathod08  
LinkedIn: https://www.linkedin.com/in/pratik-nareshkumar-rathod  