"""
selfloop — Looped Transformer (~14.5M params)
==============================================
Decoder-only looped transformer with timestep encoding.

A single shared TransformerBlock is applied num_loops times. At each loop
iteration, a learned timestep embedding is added to the residual stream — this
breaks the fixed-point symmetry that otherwise collapses expressivity when the
same block is reapplied (Kevin671 et al. 2410.01405). Combined with the recipe
in Saunshi et al. "Reasoning with Latent Thoughts" (2502.17416), a k-block
looped L times reaches close to a kL-layer non-looped baseline.

This file is READ-ONLY in the autoresearch loop. The only file the agent
modifies is train_loop.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    """Simple LayerNorm with optional bias."""
    def __init__(self, ndim, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        assert d_model % n_head == 0
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.c_attn = nn.Linear(d_model, 3 * d_model, bias=False)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.d_model, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.c_fc = nn.Linear(d_model, 4 * d_model, bias=False)
        self.c_proj = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = F.gelu(x)
        x = self.c_proj(x)
        return x


class TransformerBlock(nn.Module):
    """Single reusable transformer block (pre-norm + residual)."""
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.ln_1 = LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head)
        self.ln_2 = LayerNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class LoopedTransformer(nn.Module):
    """
    Looped Transformer (~14.5M params) with timestep encoding.

    Defaults: vocab_size=32000 (Mistral tokenizer), d_model=384, n_head=6,
    num_loops=16, block_size=1024 → ~14.5M params.
    """
    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 384,
        n_head: int = 6,
        num_loops: int = 16,
        block_size: int = 1024,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_loops = num_loops
        self.block_size = block_size

        self.wte = nn.Embedding(vocab_size, d_model)            # token embeddings
        self.wpe = nn.Embedding(block_size, d_model)            # positional embeddings
        self.timestep_embed = nn.Embedding(num_loops, d_model)  # timestep encoding (key for looped power)

        self.block = TransformerBlock(d_model, n_head)          # SHARED block — looped
        self.ln_f = LayerNorm(d_model)

        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying (saves params)
        self.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        # idx: (B, T) token indices, T <= block_size
        B, T = idx.size()
        assert T <= self.block_size

        # Token + position embeddings
        tok_emb = self.wte(idx)
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        pos_emb = self.wpe(pos)
        x = tok_emb + pos_emb

        # === LOOPED TRANSFORMER CORE ===
        for loop_idx in range(self.num_loops):
            # Timestep encoding (same vector added to every token in the sequence)
            t_emb = self.timestep_embed(torch.tensor(loop_idx, dtype=torch.long, device=idx.device))
            x = x + t_emb.unsqueeze(0).unsqueeze(0)   # broadcast (1,1,d) → (B,T,d)

            x = self.block(x)   # reuse the exact same block weights

        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss
        return logits


# Quick param count check
if __name__ == "__main__":
    model = LoopedTransformer()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoopedTransformer parameters: {n_params:,} (~{n_params/1e6:.1f}M)")
