"""
VectorLM: Continuous Autoregressive Language Models
Pulled together from "Continuous Autoregressive Language Models" (Shao et al., 2025) paper.

Basically, this is a fresh take on language modeling where we predict smooth vectors instead of jumping from token to token.
It scales up semantic bandwidth and cuts down on compute like crazy – think fewer steps, more meaning packed in.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple
import math


# ============================================================================
# AUTOENCODER COMPONENTS
# ============================================================================

class VariationalAutoencoder(nn.Module):
    """
    This is our variational autoencoder – squishes K tokens down into a nice continuous vector.
    We've thrown in some KL regularization (with clipping to keep things stable), plus dropout to make it robust.
    Nothing fancy, just the usual VAE tricks to avoid mode collapse and all that jazz.
    """
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        latent_dim: int = 128,
        chunk_size: int = 4,
        dropout_token: float = 0.15,
        dropout_latent: float = 0.15,
        kl_weight: float = 0.001,
        kl_floor: float = 0.5,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.latent_dim = latent_dim
        self.chunk_size = chunk_size
        self.dropout_token = dropout_token
        self.dropout_latent = dropout_latent
        self.kl_weight = kl_weight
        self.kl_floor = kl_floor
        
        # Yeah, shared embedding layer – saves params and keeps things consistent
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Encoder side: first a couple FF layers to mix things up
        self.enc_ffn1 = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),  # Swish activation, feels smoother than ReLU sometimes
            nn.Linear(embed_dim, embed_dim),
        )
        # Then squash the chunk down
        self.enc_compress = nn.Linear(chunk_size * embed_dim, embed_dim)
        # Another FF to refine
        self.enc_ffn2 = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        # Now the variational bits – mu and logvar heads
        self.enc_mu = nn.Linear(embed_dim, latent_dim)
        self.enc_logvar = nn.Linear(embed_dim, latent_dim)
        
        # Decoder: start by expanding from latent
        self.dec_proj = nn.Linear(latent_dim, embed_dim)
        self.dec_ffn1 = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        # Boom, expand back to chunk size
        self.dec_expand = nn.Linear(embed_dim, chunk_size * embed_dim)
        self.dec_ffn2 = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        # Output head, tied to the embedding weights – efficient!
        self.dec_output = nn.Linear(embed_dim, vocab_size, bias=False)
        self.dec_output.weight = self.embedding.weight  # Weight tying, because why not?
        
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Takes a chunk of K tokens and spits out the mean and logvar for the latent space.
        Args:
            x: Token IDs [batch_size, chunk_size]
        Returns:
            mu, logvar: [batch_size, latent_dim]
        """
        batch_size = x.shape[0]
        
        # Dropout on tokens during training – helps with overfitting, or so they say
        if self.training and self.dropout_token > 0:
            mask = torch.rand_like(x, dtype=torch.float) > self.dropout_token
            x = x * mask  # Zero out some tokens randomly
        
        # Embed 'em and run through the first FF
        embeds = self.embedding(x)  # [B, K, D]
        h = self.enc_ffn1(embeds)  # [B, K, D] – mixing the embeddings a bit
        
        # Flatten the chunk and compress it down to a single vector
        h = h.reshape(batch_size, -1)  # [B, K*D]
        h = self.enc_compress(h)  # [B, D] – now it's compact
        h = self.enc_ffn2(h)  # [B, D] – one more pass to polish
        
        # Pull out the params for the posterior
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h)
        
        return mu, logvar
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """The classic reparam trick: sample from N(mu, sigma) without messing up gradients."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std  # z = mu + sigma * epsilon
        else:
            return mu  # Deterministic at test time
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Turns that latent vector back into logits over the vocab for each position in the chunk.
        Args:
            z: Latent vector [batch_size, latent_dim]
        Returns:
            logits: [batch_size, chunk_size, vocab_size]
        """
        batch_size = z.shape[0]
        
        # Dropout on the latent during training – keeps the decoder from memorizing too much
        if self.training and self.dropout_latent > 0:
            z = F.dropout(z, p=self.dropout_latent, training=True)
        
        # Project up to embed dim, FF it, then expand to full chunk
        h = self.dec_proj(z)  # [B, D]
        h = self.dec_ffn1(h)  # [B, D]
        h = self.dec_expand(h)  # [B, K*D]
        h = h.reshape(batch_size, self.chunk_size, self.embed_dim)  # Back to [B, K, D]
        
        # One more FF per position
        h = self.dec_ffn2(h)  # [B, K, D]
        
        # Finally, logits over vocab
        logits = self.dec_output(h)  # [B, K, V]
        
        return logits
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full autoencoder pass: encode, sample, decode.
        Returns:
            logits, mu, logvar, z
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z)
        return logits, mu, logvar, z
    
    def compute_loss(self, x: torch.Tensor) -> Tuple[torch.Tensor, dict]:
        """
        Puts together the VAE loss: recon + weighted KL, with some clipping on KL to prevent collapse.
        Also tracks accuracy and stuff for monitoring.
        Returns:
            total_loss, metrics_dict
        """
        logits, mu, logvar, z = self(x)
        
        # Cross-entropy on the flattened logits vs. targets
        recon_loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            x.reshape(-1),
            reduction='mean'
        )
        
        # KL per dim, clamped so it doesn't go too negative (floor it)
        kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        kl_per_dim = torch.clamp(kl_per_dim, min=self.kl_floor)
        kl_loss = kl_per_dim.mean()
        
        # Weighted sum
        total_loss = recon_loss + self.kl_weight * kl_loss
        
        # Quick accuracy check
        pred_tokens = logits.argmax(dim=-1)
        accuracy = (pred_tokens == x).float().mean()
        
        metrics = {
            'recon_loss': recon_loss.item(),
            'kl_loss': kl_loss.item(),
            'total_loss': total_loss.item(),
            'accuracy': accuracy.item(),
        }
        
        return total_loss, metrics


# ============================================================================
# ENERGY-BASED GENERATIVE HEAD
# ============================================================================

class EnergyGenerativeHead(nn.Module):
    """
    This head generates the next latent vector in one shot using an energy-based setup.
    Trained with an energy score that pushes for diversity and fidelity – no explicit densities needed.
    """
    def __init__(
        self,
        hidden_dim: int,
        latent_dim: int,
        noise_dim: int = 128,
        num_blocks: int = 3,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.noise_dim = noise_dim
        
        # Simple projections for conditioning hidden and injecting noise
        self.cond_proj = nn.Linear(hidden_dim, hidden_dim)
        self.noise_proj = nn.Linear(noise_dim, hidden_dim)
        
        # A stack of residual MLPs – each is a bit beefy with that 4x expansion
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.SiLU(),
                nn.Linear(hidden_dim * 4, hidden_dim),
            )
            for _ in range(num_blocks)
        ])
        
        # Last step: map to the latent space
        self.output_proj = nn.Linear(hidden_dim, latent_dim)
    
    def forward(self, h: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        From the transformer's hidden state + some noise, generate a latent vector.
        Args:
            h: Hidden state [batch_size, hidden_dim]
            noise: Random noise [batch_size, noise_dim], or we'll make some uniform [-0.5, 0.5]
        Returns:
            z: Latent vector [batch_size, latent_dim]
        """
        batch_size = h.shape[0]
        
        # If no noise, grab some random stuff – uniform for variety
        if noise is None:
            noise = torch.rand(batch_size, self.noise_dim, device=h.device) - 0.5
        
        # Project and add 'em together – simple fusion
        h_proj = self.cond_proj(h)
        noise_proj = self.noise_proj(noise)
        x = h_proj + noise_proj
        
        # Run through the residual blocks – each adds to the input
        for block in self.blocks:
            x = x + block(x)  # Residual connection, keeps gradients happy
        
        # Output the latent
        z = self.output_proj(x)
        
        return z


# ============================================================================
# CALM TRANSFORMER
# ============================================================================

class CALMTransformer(nn.Module):
    """
    The main event: Continuous Autoregressive LM with a Transformer core.
    Processes chunks of tokens as compressed vectors, autoregressively predicts the next one.
    """
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        latent_dim: int = 128,
        chunk_size: int = 4,
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.chunk_size = chunk_size
        self.max_seq_len = max_seq_len
        
        # Token embeddings for the input chunks
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        # Compressor for each chunk – turns K embeds into one hidden vec
        self.input_compress = nn.Sequential(
            nn.Linear(hidden_dim * chunk_size, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Pos embeds for the sequence of chunks (not tokens)
        self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)
        
        # Standard Transformer encoder, but causal for autoregression
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='gelu',  # GELU for that Transformer vibe
            batch_first=True,
            norm_first=True,  # Pre-norm, more stable
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Slap on the generative head – num blocks scales with layers, min 1
        self.gen_head = EnergyGenerativeHead(
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_blocks=max(1, num_layers // 4),
        )
        
    def forward(
        self,
        token_chunks: torch.Tensor,
        return_hidden: bool = False,
    ) -> torch.Tensor:
        """
        Runs the input chunks through the model to get hidden states for each chunk position.
        Args:
            token_chunks: [batch_size, num_chunks, chunk_size]
            return_hidden: Nah, we always return hiddens here, but whatever
        Returns:
            hidden states [batch_size, num_chunks, hidden_dim]
        """
        batch_size, num_chunks, chunk_size = token_chunks.shape
        
        # Embed all tokens in the chunk
        embeds = self.token_embedding(token_chunks)  # [B, N, K, D]
        # Flatten and compress per chunk
        embeds = embeds.reshape(batch_size, num_chunks, -1)  # [B, N, K*D]
        h = self.input_compress(embeds)  # [B, N, D]
        
        # Add positions – sequence is over chunks now
        positions = torch.arange(num_chunks, device=token_chunks.device)
        h = h + self.pos_embedding(positions).unsqueeze(0)
        
        # Causal mask so it doesn't peek ahead
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            num_chunks, device=token_chunks.device
        )
        
        # Transformer time – autoregressive magic
        h = self.transformer(h, mask=causal_mask, is_causal=True)
        
        return h
    
    def generate_vectors(
        self,
        token_chunks: torch.Tensor,
        num_samples: int = 1,
    ) -> torch.Tensor:
        """
        From the prefix chunks, predict the next latent vectors – multiple samples for diversity.
        Args:
            token_chunks: [batch_size, num_chunks, chunk_size] – up to current position
            num_samples: How many variants per prediction spot
        Returns:
            z: [batch_size, num_chunks, num_samples, latent_dim]
        """
        h = self(token_chunks)  # Get hiddens [B, N, D]
        batch_size, num_chunks, _ = h.shape
        
        # Loop to generate samples – could vectorize, but this is fine for demo
        z_list = []
        for _ in range(num_samples):
            z = self.gen_head(h.reshape(-1, self.hidden_dim))
            z = z.reshape(batch_size, num_chunks, self.latent_dim)
            z_list.append(z)
        
        z = torch.stack(z_list, dim=2)  # Stack 'em up [B, N, S, L]
        return z


# ============================================================================
# TRAINING UTILITIES
# ============================================================================

def compute_energy_loss(
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """
    Energy-based loss: basically, maximize diversity in preds minus twice the distance to targets.
    It's like a poor man's MMD or something – encourages good samples without densities.
    Args:
        z_pred: Your generated samples [batch_size, num_chunks, N, latent_dim]
        z_target: Real samples from the data [batch_size, num_chunks, M, latent_dim]
        alpha: Power for the norms (L1 or L2 usually)
    Returns:
        Loss scalar – note it's negated score, so minimize this
    """
    # First, diversity: average distance between pairs of your own predictions
    N = z_pred.shape[2]
    if N > 1:
        diversity_sum = 0
        count = 0
        for i in range(N):
            for j in range(i + 1, N):
                dist = torch.norm(z_pred[:, :, i] - z_pred[:, :, j], p=alpha, dim=-1)
                diversity_sum = diversity_sum + dist
                count += 1
        diversity = diversity_sum / count if count > 0 else 0
    else:
        diversity = 0  # No pairs, no diversity term
    
    # Fidelity: average distance from each pred to each target
    fidelity = 0
    M = z_target.shape[2]
    for i in range(N):
        for j in range(M):
            dist = torch.norm(z_pred[:, :, i] - z_target[:, :, j], p=alpha, dim=-1)
            fidelity = fidelity + dist
    fidelity = fidelity / (N * M)
    
    # The energy score formula – higher is better for quality
    energy = diversity - 2 * fidelity
    
    return -energy.mean()  # Flip to loss (minimize negative = maximize energy)


def compute_brier_score(
    pred_tokens: torch.Tensor,
    target_tokens: torch.Tensor,
) -> dict:
    """
    Brier score for eval – measures how well two samples cover the true distribution.
    Lower collision, higher accuracy on n-grams – geometric mean for overall BrierLM.
    Args:
        pred_tokens: Two samples [2, batch_size, num_chunks, chunk_size]
        target_tokens: Ground truth [batch_size, num_chunks, chunk_size]
    Returns:
        Dict of scores, including the BrierLM (times 100 for percentage)
    """
    sample1, sample2 = pred_tokens[0], pred_tokens[1]
    
    # Check n-grams from 1 to 4 (or less if sequence too short)
    scores = {}
    for n in range(1, 5):
        if n > pred_tokens.shape[-1]:
            continue  # Chunk too small for this n
            
        # Accuracy: how often the n-gram matches target exactly
        accuracy1 = (sample1[..., :n] == target_tokens[..., :n]).all(dim=-1).float().mean()
        accuracy2 = (sample2[..., :n] == target_tokens[..., :n]).all(dim=-1).float().mean()
        # Collision: how often the two samples agree on n-gram (bad, means less coverage)
        collision = (sample1[..., :n] == sample2[..., :n]).all(dim=-1).float().mean()
        
        # Brier-n: acc1 + acc2 - collision
        brier_n = accuracy1 + accuracy2 - collision
        scores[f'brier_{n}'] = brier_n.item()
    
    # Geometric mean across n's for the full BrierLM score
    values = [scores[k] for k in sorted(scores.keys())]
    if values:
        brierlm = (torch.tensor(values).prod() ** (1.0 / len(values))).item() * 100
        scores['brierlm'] = brierlm
    
    return scores


# ============================================================================
# SIMPLE DEMO
# ============================================================================

def demo_calm():
    """Just a quick smoke test for all the CALM pieces – prints shapes and metrics."""
    
    print("=" * 70)
    print("CALM: Continuous Autoregressive Language Models - Demo")
    print("=" * 70)
    
    # Some toy hyperparameters – scale down for quick run
    vocab_size = 1000
    chunk_size = 4
    latent_dim = 128
    hidden_dim = 256
    batch_size = 8
    num_chunks = 16
    
    print(f"\nConfiguration:")
    print(f"  Vocabulary size: {vocab_size}")
    print(f"  Chunk size (K): {chunk_size}")
    print(f"  Latent dimension: {latent_dim}")
    print(f"  Hidden dimension: {hidden_dim}")
    
    # 1. Autoencoder Demo
    print(f"\n{'='*70}")
    print("1. Variational Autoencoder Demo")
    print(f"{'='*70}")
    
    autoencoder = VariationalAutoencoder(
        vocab_size=vocab_size,
        latent_dim=latent_dim,
        chunk_size=chunk_size,
    )
    
    # Fake random tokens for testing
    tokens = torch.randint(0, vocab_size, (batch_size, chunk_size))
    print(f"\nInput tokens shape: {tokens.shape}")
    
    # Encode to latents
    mu, logvar = autoencoder.encode(tokens)
    print(f"Latent mu shape: {mu.shape}")
    print(f"Latent std: {torch.exp(0.5 * logvar).mean().item():.3f}")
    
    # Sample and decode
    z = autoencoder.reparameterize(mu, logvar)
    logits = autoencoder.decode(z)
    reconstructed = logits.argmax(dim=-1)
    print(f"Reconstructed tokens shape: {reconstructed.shape}")
    
    accuracy = (reconstructed == tokens).float().mean()
    print(f"Reconstruction accuracy: {accuracy.item():.2%}")
    
    # Loss calc in train mode
    autoencoder.train()
    loss, metrics = autoencoder.compute_loss(tokens)
    print(f"\nAutoencoder Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # 2. CALM Model Demo
    print(f"\n{'='*70}")
    print("2. CALM Transformer Demo")
    print(f"{'='*70}")
    
    calm = CALMTransformer(
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        num_layers=6,  # Smaller for demo
        num_heads=8,
        latent_dim=latent_dim,
        chunk_size=chunk_size,
    )
    
    # Batch of random chunk sequences
    token_chunks = torch.randint(0, vocab_size, (batch_size, num_chunks, chunk_size))
    print(f"\nToken chunks shape: {token_chunks.shape}")
    print(f"Sequence length in tokens: {num_chunks * chunk_size}")
    print(f"Sequence length in vectors: {num_chunks}")
    print(f"Compression ratio: {chunk_size}x")
    
    # Run forward
    hidden = calm(token_chunks)
    print(f"\nHidden states shape: {hidden.shape}")
    
    # Predict next vectors, multiple samples
    num_samples = 8
    z_pred = calm.generate_vectors(token_chunks, num_samples=num_samples)
    print(f"Generated vectors shape: {z_pred.shape}")
    
    # 3. Energy Loss Demo
    print(f"\n{'='*70}")
    print("3. Energy Loss Demo")
    print(f"{'='*70}")
    
    # Make some target latents by encoding the "next" chunks (reshaped)
    autoencoder.eval()
    with torch.no_grad():
        mu_target, logvar_target = autoencoder.encode(
            token_chunks.reshape(-1, chunk_size)
        )
        # Sample a bunch for targets
        z_target_list = []
        for _ in range(100):
            z_t = autoencoder.reparameterize(mu_target, logvar_target)
            z_target_list.append(z_t)
        z_target = torch.stack(z_target_list, dim=1)  # [B*N, M, L]
        z_target = z_target.reshape(batch_size, num_chunks, 100, latent_dim)
    
    print(f"Target samples shape: {z_target.shape}")
    
    # Calc the energy loss
    energy_loss = compute_energy_loss(z_pred, z_target)
    print(f"Energy loss: {energy_loss.item():.4f}")
    
    # 4. Brier Score Demo
    print(f"\n{'='*70}")
    print("4. BrierLM Evaluation Demo")
    print(f"{'='*70}")
    
    # Generate two distinct samples and decode to tokens
    with torch.no_grad():
        z_sample1 = calm.generate_vectors(token_chunks, num_samples=1).squeeze(2)
        z_sample2 = calm.generate_vectors(token_chunks, num_samples=1).squeeze(2)
        
        # Decode via autoencoder
        logits1 = autoencoder.decode(z_sample1.reshape(-1, latent_dim))
        logits2 = autoencoder.decode(z_sample2.reshape(-1, latent_dim))
        
        pred1 = logits1.argmax(dim=-1).reshape(batch_size, num_chunks, chunk_size)
        pred2 = logits2.argmax(dim=-1).reshape(batch_size, num_chunks, chunk_size)
        pred_tokens = torch.stack([pred1, pred2], dim=0)
    
    # Score 'em
    brier_scores = compute_brier_score(pred_tokens, token_chunks)
    print(f"\nBrier Scores:")
    for k, v in brier_scores.items():
        print(f"  {k}: {v:.4f}")
    
    print(f"\n{'='*70}")
    print("Demo Complete!")
    print(f"{'='*70}")
    print("\nKey Insights:")
    print(f"  • Autoencoder compresses {chunk_size} tokens → {latent_dim}D vector")
    print(f"  • CALM processes {chunk_size}x fewer steps than token-by-token")
    print(f"  • Energy loss enables likelihood-free training")
    print(f"  • BrierLM evaluates without explicit probabilities")
    
    # Quick param count
    ae_params = sum(p.numel() for p in autoencoder.parameters())
    calm_params = sum(p.numel() for p in calm.parameters())
    total_params = ae_params + calm_params
    
    print(f"\nModel Size:")
    print(f"  • Autoencoder: {ae_params:,} parameters")
    print(f"  • CALM: {calm_params:,} parameters")
    print(f"  • Total: {total_params:,} parameters")


if __name__ == "__main__":
    demo_calm()
