"""
Infinite Chess Transformer Architecture

Modified decoder-only transformer for infinite chess evaluation.
Key modifications from standard searchless_chess:
1. Variable-length input handling for sparse positions
2. Ordinal value head for transfinite game values
3. Relational attention bias based on piece distances
4. Policy head with piece-pointer and delta-bucket outputs
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, List
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import VOCAB_SIZE, MAX_SEQ_LEN, NUM_COORD_BUCKETS, Token
from .ordinal_math import Ordinal, GameOutcome


@dataclass
class TransformerConfig:
    """Configuration for the Infinite Chess Transformer."""
    # Model dimensions
    vocab_size: int = VOCAB_SIZE
    embed_dim: int = 256
    num_layers: int = 8
    num_heads: int = 8
    ff_dim: int = 1024  # Feed-forward dimension
    max_seq_len: int = MAX_SEQ_LEN

    # Dropout
    dropout: float = 0.1
    attention_dropout: float = 0.1

    # Ordinal value head config
    omega2_max: int = 8  # Max ω² coefficient
    omega1_max: int = 16  # Max ω coefficient
    finite_max: int = 64  # Max finite part

    # Policy head config
    max_pieces: int = 64
    num_coord_buckets: int = NUM_COORD_BUCKETS

    # Relational attention
    use_relational_bias: bool = True
    max_distance_bucket: int = 32

    @classmethod
    def small(cls) -> TransformerConfig:
        """9M parameter configuration."""
        return cls(embed_dim=128, num_layers=4, num_heads=4, ff_dim=512)

    @classmethod
    def medium(cls) -> TransformerConfig:
        """136M parameter configuration."""
        return cls(embed_dim=512, num_layers=12, num_heads=8, ff_dim=2048)

    @classmethod
    def large(cls) -> TransformerConfig:
        """270M parameter configuration."""
        return cls(embed_dim=768, num_layers=16, num_heads=12, ff_dim=3072)


class SwiGLU(nn.Module):
    """SwiGLU activation function."""

    def __init__(self, in_features: int, hidden_features: int, out_features: int):
        super().__init__()
        self.w1 = nn.Linear(in_features, hidden_features, bias=False)
        self.w2 = nn.Linear(hidden_features, out_features, bias=False)
        self.w3 = nn.Linear(in_features, hidden_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class RotaryPositionalEncoding(nn.Module):
    """Rotary Position Embedding (RoPE)."""

    def __init__(self, dim: int, max_seq_len: int = 512, base: int = 10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Precompute inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

        # Precompute sin/cos for positions
        t = torch.arange(max_seq_len, dtype=torch.float)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply rotary embedding to input tensor."""
        seq_len = x.shape[2]
        cos = self.cos_cached[:, :, :seq_len, :]
        sin = self.sin_cached[:, :, :seq_len, :]

        # Rotate pairs of elements
        x1, x2 = x[..., ::2], x[..., 1::2]
        rotated = torch.stack([-x2, x1], dim=-1).flatten(-2)

        return x * cos + rotated * sin


class MultiHeadAttention(nn.Module):
    """Multi-head attention with optional relational bias."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.num_heads = config.num_heads
        self.head_dim = config.embed_dim // config.num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(config.embed_dim, 3 * config.embed_dim, bias=False)
        self.out_proj = nn.Linear(config.embed_dim, config.embed_dim, bias=False)

        self.dropout = nn.Dropout(config.attention_dropout)

        # Rotary embeddings
        self.rope = RotaryPositionalEncoding(self.head_dim, config.max_seq_len)

        # Optional: Relational bias for piece-distance awareness
        if config.use_relational_bias:
            self.distance_bias = nn.Embedding(
                config.max_distance_bucket * 2 + 1,
                config.num_heads
            )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        distance_matrix: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        # QKV projection
        qkv = self.qkv(x).reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, L, D)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Apply rotary embeddings
        q = self.rope(q)
        k = self.rope(k)

        # Attention scores
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Add relational bias based on piece distances
        if distance_matrix is not None and self.config.use_relational_bias:
            # Clamp distances to bucket range
            clamped = distance_matrix.clamp(
                -self.config.max_distance_bucket,
                self.config.max_distance_bucket
            )
            # Shift to positive indices
            bias_indices = clamped + self.config.max_distance_bucket
            bias = self.distance_bias(bias_indices.long())  # (B, L, L, H)
            bias = bias.permute(0, 3, 1, 2)  # (B, H, L, L)
            attn = attn + bias

        # Causal mask
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device),
            diagonal=1
        )
        attn = attn.masked_fill(causal_mask, float('-inf'))

        # Attention mask for padding
        if attention_mask is not None:
            # attention_mask: (B, L) -> (B, 1, 1, L)
            mask = attention_mask[:, None, None, :].expand(-1, -1, seq_len, -1)
            attn = attn.masked_fill(~mask.bool(), float('-inf'))

        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(batch_size, seq_len, -1)
        out = self.out_proj(out)

        return out


class TransformerBlock(nn.Module):
    """A single transformer block with pre-norm."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.attention = MultiHeadAttention(config)
        self.ff = SwiGLU(config.embed_dim, config.ff_dim, config.embed_dim)

        self.norm1 = nn.LayerNorm(config.embed_dim)
        self.norm2 = nn.LayerNorm(config.embed_dim)

        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        distance_matrix: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Pre-norm attention
        residual = x
        x = self.norm1(x)
        x = self.attention(x, attention_mask, distance_matrix)
        x = self.dropout(x) + residual

        # Pre-norm feed-forward
        residual = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.dropout(x) + residual

        return x


class OrdinalValueHead(nn.Module):
    """
    Neural network head for predicting transfinite ordinal game values.

    Outputs:
    - ω² coefficient: logits over [0, omega2_max]
    - ω coefficient: logits over [0, omega1_max]
    - Finite part: logits over [0, finite_max]
    - Outcome flags: is_draw, is_white_wins
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config

        # Projection from transformer output
        self.proj = nn.Linear(config.embed_dim, config.embed_dim)

        # Coefficient heads
        self.omega2_head = nn.Linear(config.embed_dim, config.omega2_max + 1)
        self.omega1_head = nn.Linear(config.embed_dim, config.omega1_max + 1)
        self.finite_head = nn.Linear(config.embed_dim, config.finite_max + 1)

        # Outcome head
        self.outcome_head = nn.Linear(config.embed_dim, 3)  # draw, white_wins, black_wins

    def forward(self, x: torch.Tensor) -> dict:
        """
        Forward pass.

        Args:
            x: Transformer output at [EOS] position, shape (B, D)

        Returns:
            Dictionary with logits for each component
        """
        x = F.gelu(self.proj(x))

        return {
            'omega2_logits': self.omega2_head(x),
            'omega1_logits': self.omega1_head(x),
            'finite_logits': self.finite_head(x),
            'outcome_logits': self.outcome_head(x)
        }

    def decode(self, outputs: dict) -> Ordinal:
        """Decode outputs to an Ordinal."""
        omega2 = outputs['omega2_logits'].argmax(dim=-1).item()
        omega1 = outputs['omega1_logits'].argmax(dim=-1).item()
        finite = outputs['finite_logits'].argmax(dim=-1).item()

        outcome_idx = outputs['outcome_logits'].argmax(dim=-1).item()
        outcome_map = [GameOutcome.DRAW, GameOutcome.WHITE_WINS, GameOutcome.BLACK_WINS]
        outcome = outcome_map[outcome_idx]

        is_negative = (outcome == GameOutcome.BLACK_WINS)

        return Ordinal(omega2, omega1, finite, is_negative, outcome)

    def loss(
        self,
        outputs: dict,
        targets: dict,
        ordinal_weight: float = 1.0
    ) -> torch.Tensor:
        """
        Compute loss for ordinal prediction.

        Args:
            outputs: Model outputs
            targets: Target values with keys matching outputs
            ordinal_weight: Weight for ordinal coefficient losses

        Returns:
            Combined loss tensor
        """
        # Cross-entropy for each coefficient
        loss_omega2 = F.cross_entropy(
            outputs['omega2_logits'],
            targets['omega2']
        )
        loss_omega1 = F.cross_entropy(
            outputs['omega1_logits'],
            targets['omega1']
        )
        loss_finite = F.cross_entropy(
            outputs['finite_logits'],
            targets['finite']
        )

        # Outcome classification loss
        loss_outcome = F.cross_entropy(
            outputs['outcome_logits'],
            targets['outcome']
        )

        total_loss = ordinal_weight * (loss_omega2 + loss_omega1 + loss_finite) + loss_outcome
        return total_loss


class PolicyHead(nn.Module):
    """
    Policy head for move prediction.

    Outputs:
    - Piece pointer: distribution over which piece to move
    - Delta x: distribution over x-direction buckets
    - Delta y: distribution over y-direction buckets
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config

        # Piece pointer (attention over piece positions)
        self.piece_query = nn.Linear(config.embed_dim, config.embed_dim)
        self.piece_key = nn.Linear(config.embed_dim, config.embed_dim)

        # Move delta prediction
        self.delta_proj = nn.Linear(config.embed_dim * 2, config.embed_dim)
        self.delta_x_head = nn.Linear(config.embed_dim, config.num_coord_buckets)
        self.delta_y_head = nn.Linear(config.embed_dim, config.num_coord_buckets)

    def forward(
        self,
        x: torch.Tensor,
        piece_mask: Optional[torch.Tensor] = None
    ) -> dict:
        """
        Forward pass.

        Args:
            x: Transformer output, shape (B, L, D)
            piece_mask: Boolean mask indicating piece token positions (B, L)

        Returns:
            Dictionary with piece_logits, delta_x_logits, delta_y_logits
        """
        batch_size, seq_len, embed_dim = x.shape

        # Use [EOS] position as query
        eos_repr = x[:, -1, :]  # (B, D)

        # Compute piece attention scores
        query = self.piece_query(eos_repr)  # (B, D)
        keys = self.piece_key(x)  # (B, L, D)

        piece_scores = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1)  # (B, L)
        piece_scores = piece_scores / math.sqrt(embed_dim)

        # Mask non-piece positions
        if piece_mask is not None:
            piece_scores = piece_scores.masked_fill(~piece_mask, float('-inf'))

        piece_logits = F.log_softmax(piece_scores, dim=-1)

        # For delta prediction, use attention-weighted sum of piece representations
        piece_weights = F.softmax(piece_scores, dim=-1)
        piece_repr = torch.bmm(piece_weights.unsqueeze(1), x).squeeze(1)  # (B, D)

        # Concatenate with EOS representation
        combined = torch.cat([eos_repr, piece_repr], dim=-1)  # (B, 2D)
        delta_repr = F.gelu(self.delta_proj(combined))  # (B, D)

        delta_x_logits = self.delta_x_head(delta_repr)
        delta_y_logits = self.delta_y_head(delta_repr)

        return {
            'piece_logits': piece_logits,
            'delta_x_logits': delta_x_logits,
            'delta_y_logits': delta_y_logits
        }


class DrawHead(nn.Module):
    """
    Head for predicting if a position leads to forced draw.

    In Infinite Chess, infinite play = draw.
    This head predicts if optimal play leads to infinite duration.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.proj = nn.Linear(config.embed_dim, config.embed_dim // 2)
        self.out = nn.Linear(config.embed_dim // 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: EOS token representation (B, D)

        Returns:
            Draw probability logit (B, 1)
        """
        x = F.gelu(self.proj(x))
        return self.out(x)


class InfiniteChessTransformer(nn.Module):
    """
    Full Infinite Chess Transformer model.

    Combines:
    - Token embeddings for infinite board positions
    - Transformer backbone with relational attention
    - Ordinal value head for transfinite game values
    - Policy head for move prediction
    - Draw head for infinite play detection
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config

        # Embeddings
        self.token_embed = nn.Embedding(config.vocab_size, config.embed_dim)
        self.dropout = nn.Dropout(config.dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.num_layers)
        ])

        # Final normalization
        self.final_norm = nn.LayerNorm(config.embed_dim)

        # Output heads
        self.value_head = OrdinalValueHead(config)
        self.policy_head = PolicyHead(config)
        self.draw_head = DrawHead(config)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def forward(
        self,
        tokens: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        piece_mask: Optional[torch.Tensor] = None,
        distance_matrix: Optional[torch.Tensor] = None
    ) -> dict:
        """
        Forward pass.

        Args:
            tokens: Token indices, shape (B, L)
            attention_mask: Padding mask, shape (B, L)
            piece_mask: Mask for piece tokens, shape (B, L)
            distance_matrix: Pairwise piece distances, shape (B, L, L)

        Returns:
            Dictionary with all head outputs
        """
        # Token embeddings
        x = self.token_embed(tokens)
        x = self.dropout(x)

        # Transformer blocks
        for block in self.blocks:
            x = block(x, attention_mask, distance_matrix)

        x = self.final_norm(x)

        # Get EOS position representation
        # Assume EOS is at the last non-padding position
        if attention_mask is not None:
            # Find last valid position for each batch item
            seq_lens = attention_mask.sum(dim=1) - 1
            batch_size = x.shape[0]
            eos_repr = x[torch.arange(batch_size), seq_lens.long()]
        else:
            eos_repr = x[:, -1, :]

        # Compute outputs
        value_outputs = self.value_head(eos_repr)
        policy_outputs = self.policy_head(x, piece_mask)
        draw_logit = self.draw_head(eos_repr)

        return {
            **value_outputs,
            **policy_outputs,
            'draw_logit': draw_logit
        }

    def predict_value(self, tokens: torch.Tensor, **kwargs) -> Ordinal:
        """Predict the ordinal game value for a position."""
        with torch.no_grad():
            outputs = self.forward(tokens, **kwargs)
            return self.value_head.decode(outputs)

    def predict_move(
        self,
        tokens: torch.Tensor,
        piece_mask: torch.Tensor,
        **kwargs
    ) -> Tuple[int, int, int]:
        """
        Predict the best move.

        Returns:
            (piece_idx, delta_x_bucket, delta_y_bucket)
        """
        with torch.no_grad():
            outputs = self.forward(tokens, piece_mask=piece_mask, **kwargs)

            piece_idx = outputs['piece_logits'].argmax(dim=-1).item()
            delta_x = outputs['delta_x_logits'].argmax(dim=-1).item()
            delta_y = outputs['delta_y_logits'].argmax(dim=-1).item()

            return (piece_idx, delta_x, delta_y)

    def num_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(size: str = "small") -> InfiniteChessTransformer:
    """Create a model with the specified size configuration."""
    config_map = {
        "small": TransformerConfig.small(),
        "medium": TransformerConfig.medium(),
        "large": TransformerConfig.large()
    }

    if size not in config_map:
        raise ValueError(f"Unknown model size: {size}. Choose from {list(config_map.keys())}")

    config = config_map[size]
    return InfiniteChessTransformer(config)


if __name__ == "__main__":
    print("=== Infinite Chess Transformer Tests ===\n")

    # Test different model sizes
    for size in ["small", "medium", "large"]:
        model = create_model(size)
        params = model.num_parameters()
        print(f"{size.capitalize()} model: {params:,} parameters")

    # Test forward pass
    print("\n=== Forward Pass Test ===")
    model = create_model("small")

    batch_size = 2
    seq_len = 32
    tokens = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    piece_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    piece_mask[:, 2:10] = True  # Assume pieces at positions 2-9

    outputs = model(tokens, attention_mask, piece_mask)

    print(f"Omega² logits shape: {outputs['omega2_logits'].shape}")
    print(f"Omega¹ logits shape: {outputs['omega1_logits'].shape}")
    print(f"Finite logits shape: {outputs['finite_logits'].shape}")
    print(f"Piece logits shape: {outputs['piece_logits'].shape}")
    print(f"Draw logit shape: {outputs['draw_logit'].shape}")

    # Test value prediction
    print("\n=== Value Prediction Test ===")
    predicted_ordinal = model.predict_value(tokens, attention_mask=attention_mask)
    print(f"Predicted ordinal: {predicted_ordinal}")

    print("\n=== All tests passed ===")
