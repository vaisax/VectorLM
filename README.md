# VectorLM: Continuous Autoregressive Language Models

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

> *A novel language modeling paradigm that predicts continuous vectors instead of discrete tokens, achieving significant computational efficiency gains through semantic bandwidth scaling.*

Implementation based on **"Continuous Autoregressive Language Models"** by Shao et al., 2025 ([arXiv:2510.27688](https://arxiv.org/abs/2510.27688))

---

## What is VectorLM?

Traditional language models predict one token at a time, which is computationally expensive. **VectorLM** introduces a paradigm shift:

- **Compress K tokens → 1 continuous vector** using a robust autoencoder
- **Predict vectors autoregressively** instead of discrete tokens
- **K× faster generation** with comparable performance
- **44% fewer training FLOPs** for equivalent performance

### The Problem

Current LLMs are bottlenecked by sequential token-by-token generation. Each token carries only 15-18 bits of information (log₂(vocab_size)), yet we deploy billion-parameter models to predict them one at a time.

### The Solution

**Increase semantic bandwidth**: Instead of predicting low-information discrete tokens, predict high-information continuous vectors that encode multiple tokens.

```
Traditional LM:  The → cat → sat → on → the → mat  (6 steps)
VectorLM:        [The cat] → [sat on] → [the mat]  (3 steps, K=2)
```

---

## Architecture

### 1. Variational Autoencoder (VAE)

Compresses K tokens into a continuous vector with >99.9% reconstruction accuracy.

**Key Features:**
- Variational regularization for smooth latent space
- KL divergence with clipping to prevent posterior collapse
- Token dropout (15%) and latent dropout (15%) for robustness
- Lightweight: ~75M parameters

**Design:**
```
Encoder: tokens → embeddings → FFN → compress → FFN → μ, σ
Decoder: z → project → FFN → expand → FFN → logits
```

### 2. VectorLM Transformer

Standard Transformer backbone with energy-based generative head.

**Components:**
- **Input Compression**: K token embeddings → single hidden state
- **Transformer Backbone**: Causal self-attention layers
- **Energy-Based Head**: Single-step continuous vector generation

### 3. Energy-Based Generative Head

Generates continuous vectors in a single forward pass (no iterative sampling).

**Architecture:**
- Projects condition (hidden state) and noise
- Residual MLP blocks for progressive refinement
- Direct output to latent space

---

## Installation

```bash
# Clone the repository
git clone https://github.com/vaisax/vectorlm.git
cd vectorlm

# Install dependencies
pip install torch>=2.0.0 numpy tqdm

# Run demo
python vectorlm.py
```

**Requirements:**
- Python 3.8+
- PyTorch 2.0+
- NumPy
- tqdm (for training progress)

---

## What Makes Sense (Demo Output)

When you run the demo with **untrained** models, you'll see:

```
Reconstruction accuracy: 0.00%  ← Expected! Model is random
Latent std: 1.000              ← Posterior = prior (not learned yet)
Brier scores: negative         ← Random predictions
Energy loss: ~137              ← High distance to targets
```

**This is normal!** The demo shows the architecture works (no crashes, correct shapes). After training:
- Reconstruction accuracy → >99.9%
- Latent std → ~0.3
- Brier scores → positive
- Energy loss → near 0

See the training section below to actually train the models.

### Basic Usage

```python
from vectorlm import VariationalAutoencoder, VectorLMTransformer

# 1. Initialize components
autoencoder = VariationalAutoencoder(
    vocab_size=32000,
    embed_dim=512,
    latent_dim=128,
    chunk_size=4,
)

vectorlm = VectorLMTransformer(
    vocab_size=32000,
    hidden_dim=768,
    num_layers=12,
    num_heads=12,
    latent_dim=128,
    chunk_size=4,
)

# 2. Train autoencoder (Stage 1)
token_chunks = torch.randint(0, 32000, (batch_size, chunk_size))
loss, metrics = autoencoder.compute_loss(token_chunks)
loss.backward()

# 3. Train VectorLM (Stage 2)
token_sequences = torch.randint(0, 32000, (batch_size, num_chunks, chunk_size))
z_pred = vectorlm.generate_vectors(token_sequences, num_samples=8)

# Sample target vectors from autoencoder
with torch.no_grad():
    mu, logvar = autoencoder.encode(token_sequences.reshape(-1, chunk_size))
    z_target = autoencoder.reparameterize(mu, logvar)

# Compute energy loss
energy_loss = compute_energy_loss(z_pred, z_target)
energy_loss.backward()

# 4. Generate at inference
with torch.no_grad():
    z_generated = vectorlm.generate_vectors(input_chunks, num_samples=1)
    logits = autoencoder.decode(z_generated)
    tokens = logits.argmax(dim=-1)
```

### Running the Demo

```bash
python vectorlm.py
```

This demonstrates:
- Autoencoder compression and reconstruction
- VectorLM forward pass and vector generation
- Energy loss computation
- BrierLM evaluation

---

## Training Pipeline

### Stage 1: Train Autoencoder

```python
# Train for high-fidelity reconstruction with robust latent space
for epoch in range(epochs):
    for batch in dataloader:
        token_chunks = batch  # [B, K]
        loss, metrics = autoencoder.compute_loss(token_chunks)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Monitor: recon_loss, kl_loss, accuracy
```

**Target:** >99.9% token-level reconstruction accuracy

### Stage 2: Train VectorLM

```python
# Freeze autoencoder, train language model
autoencoder.eval()

for epoch in range(epochs):
    for batch in dataloader:
        token_sequences = batch  # [B, N, K]
        
        # Generate predictions
        z_pred = vectorlm.generate_vectors(
            token_sequences[:, :-1],  # Input (teacher forcing)
            num_samples=8
        )
        
        # Sample targets from autoencoder posterior
        with torch.no_grad():
            targets = token_sequences[:, 1:]  # Next chunks
            mu, logvar = autoencoder.encode(targets.reshape(-1, K))
            z_target = [autoencoder.reparameterize(mu, logvar) 
                       for _ in range(100)]  # Multiple samples
            z_target = torch.stack(z_target, dim=1)
        
        # Energy loss
        loss = compute_energy_loss(z_pred, z_target, alpha=1.0)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

---

## Evaluation: BrierLM

VectorLM uses **BrierLM**, a likelihood-free evaluation metric based on the Brier score.

```python
from vectorlm import compute_brier_score

# Generate two independent samples
with torch.no_grad():
    z1 = vectorlm.generate_vectors(input_chunks, num_samples=1)
    z2 = vectorlm.generate_vectors(input_chunks, num_samples=1)
    
    # Decode to tokens
    tokens1 = autoencoder.decode(z1).argmax(dim=-1)
    tokens2 = autoencoder.decode(z2).argmax(dim=-1)
    
    pred_tokens = torch.stack([tokens1, tokens2], dim=0)

# Compute BrierLM (geometric mean of Brier-1 to Brier-4)
scores = compute_brier_score(pred_tokens, target_tokens)
print(f"BrierLM: {scores['brierlm']:.2f}")
```

**Why BrierLM?**
- Likelihood-free: Works with implicit generative models
- Strictly proper: Uniquely optimized when P = Q
- Highly correlated with perplexity (r = -0.966)
- Evaluates n-gram quality (not just next-token)

---

## ⚡ Performance

Results from the paper on WikiText-103:

| Model | Parameters | Train FLOPs | Infer FLOPs | BrierLM |
|-------|------------|-------------|-------------|---------|
| Transformer-S | 281M | 6.6e20 | 4.4e8 | 6.05 |
| Transformer-M | 465M | 11.9e20 | 7.9e8 | 7.07 |
| **VectorLM-M (K=4)** | 371M | **3.7e20** | **2.9e8** | 5.72 |
| **VectorLM-L (K=4)** | 735M | **7.7e20** | **4.6e8** | 6.58 |

**Key Findings:**
- VectorLM-M achieves comparable performance to Transformer-S with **44% fewer training FLOPs**
- Increasing K from 1→2→4 provides consistent efficiency gains
- Models scale effectively with parameter count

---

## Key Features

### Likelihood-Free Framework

Traditional LMs require explicit probabilities (softmax over vocabulary). VectorLM operates in continuous space:

- **Training**: Energy score (strictly proper scoring rule)
- **Evaluation**: BrierLM (sample-based Brier score)
- **Sampling**: Rejection sampling for temperature control

### Robust Latent Space

The autoencoder creates a smooth, structured latent manifold through:

1. **Variational regularization**: KL(q(z|x) || N(0,I))
2. **KL clipping**: Prevents dimensional collapse
3. **Dropout regularization**: Token (15%) + Latent (15%)

Result: Tolerates prediction errors, enables stable training

### Single-Step Generation

Unlike diffusion models (50-100 steps), the energy-based head generates in **1 forward pass**:

- No iterative refinement needed
- Direct prediction from hidden state + noise
- ~10% of model parameters (lightweight)

---

## Advanced Usage

### Custom Configurations

```python
# Small model (for experimentation)
autoencoder = VariationalAutoencoder(
    vocab_size=32000,
    embed_dim=256,
    latent_dim=64,
    chunk_size=2,
)

vectorlm = VectorLMTransformer(
    vocab_size=32000,
    hidden_dim=512,
    num_layers=6,
    num_heads=8,
    latent_dim=64,
    chunk_size=2,
)

# Large model (for production)
autoencoder = VariationalAutoencoder(
    vocab_size=32000,
    embed_dim=768,
    latent_dim=256,
    chunk_size=8,
)

vectorlm = VectorLMTransformer(
    vocab_size=32000,
    hidden_dim=2048,
    num_layers=24,
    num_heads=16,
    latent_dim=256,
    chunk_size=8,
)
```

### Hyperparameter Guidelines

**Autoencoder:**
- `latent_dim`: 32K to 64K (K = chunk size)
- `kl_weight`: 0.0001 to 0.001
- `kl_floor`: 0.5 (prevents collapse)
- `dropout_token` & `dropout_latent`: 0.10 to 0.20

**VectorLM:**
- `chunk_size`: Start with 4, scale to 8 for larger models
- `num_samples` (training): 8 for efficiency
- `num_samples` (target): 100 for stable gradients

**Energy Loss:**
- `alpha`: 1.0 (strictly proper for α ∈ (0, 2))
- Larger α → emphasizes large errors
- α = 2 → loss of strict properness

---

## Citation

If you use VectorLM in your research, please cite:

```bibtex
@article{shao2025calm,
  title={Continuous Autoregressive Language Models},
  author={Shao, Chenze and Li, Darren and Meng, Fandong and Zhou, Jie},
  journal={arXiv preprint arXiv:2510.27688},
  year={2025}
}
```

---

## Roadmap

- [x] Core architecture implementation
- [x] Energy loss training
- [x] BrierLM evaluation
- [ ] Temperature sampling (batch approximation)
- [ ] Full training scripts with data loading
- [ ] Pre-trained checkpoints
- [ ] Integration with HuggingFace Transformers
- [ ] Support for different tokenizers
- [ ] Distributed training support
- [ ] ONNX export for production

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

<div align="center">

**⭐ Star this repo if you find it useful!**

*VectorLM: Scaling language models through semantic bandwidth*

</div>
