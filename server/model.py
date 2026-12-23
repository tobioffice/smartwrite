"""A GPT-style Transformer written from scratch in pure PyTorch.

How next-word prediction works:
  1. Tokenize text into integer IDs, e.g. "i want to" -> [412, 87, 9].
  2. Look up each token's vector in an embedding table (token embedding) and add a
     positional embedding so the model knows *where* each token sits in the sentence.
  3. Pass those vectors through several Transformer blocks. Inside each block:
       - Causal self-attention lets every token look back at earlier tokens and decide
         which earlier words matter most for guessing what comes next.
         ("causal" = a word can never peek at future words during training!)
       - A small feed-forward neural network (MLP) processes each position's vector.
  4. After the final block, project each position's vector onto the vocabulary to get
     a score (logit) for every known word/token. Softmax turns scores into probabilities.
     Training minimizes cross-entropy loss between those probabilities and the *actual*
     next token that appeared in the training text.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head

        # One linear layer that computes Query, Key, and Value matrices for all heads.
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # Lower-triangular matrix of 1s: masks out future positions so token t can
        # only attend to positions 0..t.
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(
            1, 1, cfg.block_size, cfg.block_size
        )
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x):
        B, T, C = x.shape  # batch size, sequence length, embedding size
        qkv = self.qkv(x)
        q, k, v = qkv.split(C, dim=2)

        # Reshape to (Batch, Heads, Time, HeadDim) so each head attends independently.
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Dot-product attention: attention score = how much query matches key.
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # Weighted sum of value vectors.
        y = att @ v  # (B, n_head, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # stitch heads back together
        y = self.resid_dropout(self.proj(y))
        return y


class MLP(nn.Module):
    """Position-wise feed-forward network: expand -> GELU -> project back."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=cfg.bias)
        self.gelu = nn.GELU()
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.proj(self.gelu(self.fc(x))))


class Block(nn.Module):
    """One Transformer block: Attention + MLP with residual connections and LayerNorm."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # residual connection 1
        x = x + self.mlp(self.ln2(x))    # residual connection 2
        return x


class TinyGPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # token embeddings
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)  # position embeddings
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)

        # The final layer maps hidden vectors -> vocabulary scores.
        # We TIE its weights to the token embedding table (self.wte.weight):
        # a word's "meaning vector" and its "output classifier vector" are shared.
        # This saves vocab_size * n_embd parameters (~393k!) and helps small models.
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)
        # Scale down residual projections as in GPT-2 so deep stacks start stable.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("mlp.proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def param_breakdown(self):
        """Human-readable parameter count per component (for the web UI / README)."""
        emb = self.wte.weight.numel() + self.wpe.weight.numel()
        attn = sum(b.attn.qkv.weight.numel() + b.attn.proj.weight.numel()
                   + (b.attn.qkv.bias.numel() + b.attn.proj.bias.numel() if self.cfg.bias else 0)
                   for b in self.blocks)
        mlp = sum(b.mlp.fc.weight.numel() + b.mlp.proj.weight.numel()
                  + (b.mlp.fc.bias.numel() + b.mlp.proj.bias.numel() if self.cfg.bias else 0)
                  for b in self.blocks)
        norms = sum(p.numel() for n, p in self.named_parameters() if "ln" in n)
        return {
            "embeddings": emb,
            "attention": attn,
            "mlp": mlp,
            "layernorm": norms,
            "total": self.num_parameters(),
            "note": "Input and output word embeddings are shared (weight tying).",
        }

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"Sequence length {T} exceeds block_size {self.cfg.block_size}"

        pos = torch.arange(T, device=idx.device).unsqueeze(0)  # [0, 1, ..., T-1]
        tok_emb = self.wte(idx)                                # (B, T, n_embd)
        pos_emb = self.wpe(pos)                                # (1, T, n_embd)
        x = self.drop(tok_emb + pos_emb)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy compares predicted scores with the true next token at each step.
            # ignore_index=0 ignores <pad> tokens.
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=0,
            )
        return logits, loss

    def configure_optimizer(self, lr: float, weight_decay: float = 0.1):
        """AdamW with weight decay only on matrices (not biases or LayerNorms)."""
        decay, no_decay = [], []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40, eos_id=3, pad_id=0, unk_id=1, bos_id=2):
        """Autoregressively sample tokens one at a time from the model."""
        self.eval()
        for _ in range(max_new_tokens):
            # Crop context to the last block_size tokens if the story gets long.
            idx_cond = idx[:, -self.cfg.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)

            # Top-k filtering: only sample from the k most likely tokens.
            if top_k is not None and top_k > 0:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits[logits < v[:, [-1]]] = float("-inf")

            # Never generate padding, unknown-word placeholders, or mid-text start markers.
            logits[:, pad_id] = float("-inf")
            logits[:, unk_id] = float("-inf")
            logits[:, bos_id] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)

            if (next_token == eos_id).all():
                break
        return idx
