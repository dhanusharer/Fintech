"""
src/ml/temporal/transformer_model.py
Compact Hierarchical Temporal Transformer for account-level AML mule risk scoring.

Architecture (designed for NVIDIA RTX 3050 4 GB VRAM & Phase 2A event contracts):
  1. EventEmbeddingLayer: Numeric linear projection + separate per-column categorical
     embeddings (padding_idx=0) + learnable Time2Vec over inter-event delta_t_log1p +
     sinusoidal intra-chunk positional encoding -> d_model=128.
  2. ChunkTemporalEncoder: 3-layer Pre-LN TransformerEncoder (4 heads, d_ff=256,
     dropout=0.15, max_seq_len=256) with padding-aware src_key_padding_mask.
  3. Token GatedMILPooling: Float32-safe gated attention pooling over valid events -> chunk vec.
  4. AccountMILAggregator: Chronological chunk window position encoding + lightweight
     cross-chunk context encoder + gated MIL attention pooling -> single account vector.
  5. AccountClassifierHead: Compact MLP outputting ONE raw account-level logit.
     (Sigmoid output is for research inference display only, not a calibrated probability.)
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple
from pydantic import BaseModel, Field
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


DEFAULT_EMBED_DIMS: Dict[str, int] = {
    "flow_class": 8,
    "txn_type": 4,
    "channel": 16,
    "mcc_code": 16,
    "counterparty_type": 8,
    "part_transaction_type": 4,
    "transaction_sub_type": 4,
    "atm_deposit_channel_code": 4,
}


class TemporalTransformerConfig(BaseModel):
    """Serializable architecture configuration for Phase 2B Hierarchical Temporal Transformer."""

    model_version: str = "hierarchical_temporal_transformer_v0"
    numeric_dim: int = 41
    dt_col_idx: int = 2  # delta_t_log1p_sec index in CORE_NUMERIC_COLS
    categorical_cols: List[str] = Field(
        default_factory=lambda: [
            "flow_class",
            "txn_type",
            "channel",
            "mcc_code",
            "counterparty_type",
            "part_transaction_type",
            "transaction_sub_type",
            "atm_deposit_channel_code",
        ]
    )
    vocab_sizes: Dict[str, int] = Field(default_factory=dict)
    embed_dims: Dict[str, int] = Field(default_factory=lambda: dict(DEFAULT_EMBED_DIMS))
    numeric_proj_dim: int = 64
    time2vec_dim: int = 17  # 1 linear + 16 periodic
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 256
    dropout: float = 0.15
    max_seq_len: int = 256
    token_mil_hidden: int = 64
    use_cross_chunk_context: bool = True
    account_mil_hidden: int = 64
    classifier_hidden: int = 64
    chunk_microbatch_size: int = 16
    use_grad_checkpointing: bool = False


class Time2Vec(nn.Module):
    """Learnable linear + periodic temporal representation over scalar elapsed log-time."""

    def __init__(self, out_dim: int = 17):
        super().__init__()
        if out_dim < 2:
            raise ValueError("Time2Vec out_dim must be >= 2")
        self.out_dim = out_dim
        self.linear_w = nn.Parameter(torch.randn(1, 1) * 0.05)
        self.linear_b = nn.Parameter(torch.zeros(1))
        self.periodic_w = nn.Parameter(torch.randn(1, out_dim - 1) * 0.1)
        self.periodic_b = nn.Parameter(torch.zeros(out_dim - 1))

    def forward(self, dt_scalar: torch.Tensor) -> torch.Tensor:
        # dt_scalar: (B, L, 1)
        lin = dt_scalar * self.linear_w + self.linear_b
        per = torch.sin(dt_scalar * self.periodic_w + self.periodic_b)
        return torch.cat([lin, per], dim=-1)


class SinusoidalPositionalEncoding(nn.Module):
    """Parameter-free sinusoidal positional encoding supporting lengths up to max_len."""

    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, seq_len: int) -> torch.Tensor:
        if seq_len > self.pe.size(1):
            raise ValueError(f"seq_len ({seq_len}) exceeds max_len ({self.pe.size(1)})")
        return self.pe[:, :seq_len, :]


class EventEmbeddingLayer(nn.Module):
    """Embeds continuous, categorical, and inter-event temporal features into d_model."""

    def __init__(self, cfg: TemporalTransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.numeric_proj = nn.Sequential(
            nn.Linear(cfg.numeric_dim, cfg.numeric_proj_dim),
            nn.GELU(),
        )
        self.time2vec = Time2Vec(cfg.time2vec_dim)

        self.cat_embeddings = nn.ModuleList()
        total_cat_dim = 0
        for col in cfg.categorical_cols:
            vsize = int(cfg.vocab_sizes.get(col, 8))
            edim = int(cfg.embed_dims.get(col, 8))
            self.cat_embeddings.append(nn.Embedding(vsize, edim, padding_idx=0))
            total_cat_dim += edim

        in_dim = cfg.numeric_proj_dim + total_cat_dim + cfg.time2vec_dim
        self.pre_norm = nn.LayerNorm(in_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(in_dim, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.LayerNorm(cfg.d_model),
        )
        self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, cfg.max_seq_len)

    def forward(
        self,
        numeric_x: torch.Tensor,
        categorical_x: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Zero out padded numeric slots first to preserve strict padding invariance.
        mask_f = attention_mask.unsqueeze(-1).to(dtype=numeric_x.dtype)
        num_clean = numeric_x * mask_f
        cat_clean = torch.where(attention_mask.unsqueeze(-1), categorical_x, 0)

        num_feat = self.numeric_proj(num_clean)
        dt_scalar = num_clean[:, :, self.cfg.dt_col_idx : self.cfg.dt_col_idx + 1]
        t2v_feat = self.time2vec(dt_scalar)

        cat_feats = [
            emb(cat_clean[:, :, idx].clamp(min=0, max=emb.num_embeddings - 1))
            for idx, emb in enumerate(self.cat_embeddings)
        ]
        fused = torch.cat([num_feat, *cat_feats, t2v_feat], dim=-1)
        x = self.out_proj(self.pre_norm(fused))
        x = x + self.pos_enc(x.size(1)).to(dtype=x.dtype, device=x.device)
        return x * mask_f


class GatedMILPooling(nn.Module):
    """
    Ilse et al. (2018) gated attention pooling computed strictly in float32
    with explicit boolean mask guarding so padded steps contribute zero weight.
    """

    def __init__(self, d_in: int, d_hidden: int, dropout: float = 0.15):
        super().__init__()
        self.attn_v = nn.Linear(d_in, d_hidden)
        self.attn_u = nn.Linear(d_in, d_hidden)
        self.dropout = nn.Dropout(dropout)
        self.attn_w = nn.Linear(d_hidden, 1)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (N, M, D), mask: (N, M) bool (True = valid)
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            x_f = x.float()
            v = torch.tanh(self.attn_v(x_f))
            u = torch.sigmoid(self.attn_u(x_f))
            scores = self.attn_w(self.dropout(v * u)).squeeze(-1)  # (N, M)

            has_valid = mask.any(dim=1, keepdim=True)
            safe_mask = torch.where(has_valid, mask, torch.ones_like(mask))
            scores = scores.masked_fill(~safe_mask, -1e9)
            weights = F.softmax(scores, dim=-1)
            weights = torch.where(has_valid, weights, torch.zeros_like(weights))
            pooled = torch.sum(weights.unsqueeze(-1) * x_f, dim=1)  # (N, D)
        return pooled.to(dtype=x.dtype), weights


class HierarchicalTemporalTransformer(nn.Module):
    """
    Compact Hierarchical Temporal Transformer:
      Account -> K Chronological Overlapping Chunks (<=256 steps) ->
      Chunk TransformerEncoder -> Gated Token Pooling ->
      Chronological Chunk Context + Gated Account MIL Pooling -> Single Account Logit.
    """

    def __init__(self, cfg: TemporalTransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.event_embed = EventEmbeddingLayer(cfg)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.chunk_encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=cfg.n_layers,
            enable_nested_tensor=False,
        )
        self.token_pool = GatedMILPooling(cfg.d_model, cfg.token_mil_hidden, dropout=cfg.dropout)

        # Chronological chunk metadata projection:
        # [rel_chunk_idx, rel_start_in_acct, rel_end_in_acct, log1p_valid_len] -> d_model
        self.chunk_meta_proj = nn.Sequential(
            nn.Linear(4, cfg.d_model),
            nn.GELU(),
        )
        if cfg.use_cross_chunk_context:
            chunk_ctx_layer = nn.TransformerEncoderLayer(
                d_model=cfg.d_model,
                nhead=cfg.n_heads,
                dim_feedforward=cfg.d_ff,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.chunk_context_encoder: Optional[nn.Module] = nn.TransformerEncoder(
                chunk_ctx_layer,
                num_layers=1,
                enable_nested_tensor=False,
            )
        else:
            self.chunk_context_encoder = None

        self.account_pool = GatedMILPooling(cfg.d_model, cfg.account_mil_hidden, dropout=cfg.dropout)
        self.empty_account_emb = nn.Parameter(torch.zeros(1, cfg.d_model))

        self.classifier = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.classifier_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.classifier_hidden, 1),
        )

    def _encode_chunk_block(
        self,
        numeric_x: torch.Tensor,
        categorical_x: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Guard against rare all-False chunk in synthetic edge tests by unmasking pos 0 cleanly,
        # while keeping token_pool mask strictly False so pooled vector stays zero.
        has_valid = attention_mask.any(dim=1, keepdim=True)
        safe_valid_mask = torch.where(has_valid, attention_mask, torch.ones_like(attention_mask))
        src_key_padding_mask = ~safe_valid_mask  # PyTorch Transformer: True = masked padding

        emb = self.event_embed(numeric_x, categorical_x, attention_mask)
        encoded = self.chunk_encoder(emb, src_key_padding_mask=src_key_padding_mask)
        encoded = encoded * attention_mask.unsqueeze(-1).to(dtype=encoded.dtype)
        chunk_vec, token_weights = self.token_pool(encoded, attention_mask)
        return chunk_vec, token_weights

    def encode_chunks(
        self,
        numeric_x: torch.Tensor,
        categorical_x: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode K chunks into (K, d_model) embeddings with optional micro-batch checkpointing."""
        k_total = numeric_x.size(0)
        if k_total == 0:
            return (
                torch.zeros((0, self.cfg.d_model), device=numeric_x.device, dtype=numeric_x.dtype),
                torch.zeros((0, numeric_x.size(1)), device=numeric_x.device, dtype=torch.float32),
            )

        step = max(1, int(self.cfg.chunk_microbatch_size))
        if k_total <= step and not (self.training and self.cfg.use_grad_checkpointing):
            return self._encode_chunk_block(numeric_x, categorical_x, attention_mask)

        vecs: List[torch.Tensor] = []
        weights: List[torch.Tensor] = []
        for start in range(0, k_total, step):
            end = min(k_total, start + step)
            n_sub = numeric_x[start:end]
            c_sub = categorical_x[start:end]
            m_sub = attention_mask[start:end]
            if self.training and self.cfg.use_grad_checkpointing:
                v_sub, w_sub = checkpoint(
                    self._encode_chunk_block, n_sub, c_sub, m_sub, use_reentrant=False
                )
            else:
                v_sub, w_sub = self._encode_chunk_block(n_sub, c_sub, m_sub)
            vecs.append(v_sub)
            weights.append(w_sub)
        return torch.cat(vecs, dim=0), torch.cat(weights, dim=0)

    def pool_account_chunks(
        self,
        chunk_vecs: torch.Tensor,
        chunk_meta: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Pool a single account's K chronological chunks -> (1, d_model) account embedding
        and (K,) chunk attention weights. Handles K == 0 cleanly.
        """
        k = chunk_vecs.size(0)
        if k == 0:
            return self.empty_account_emb, torch.zeros(0, device=chunk_vecs.device, dtype=torch.float32)

        meta_emb = self.chunk_meta_proj(chunk_meta.to(dtype=chunk_vecs.dtype))
        seq = (chunk_vecs + meta_emb).unsqueeze(0)  # (1, K, D)
        if self.chunk_context_encoder is not None and k > 1:
            seq = self.chunk_context_encoder(seq)
        mask = torch.ones((1, k), dtype=torch.bool, device=chunk_vecs.device)
        acct_emb, chunk_weights = self.account_pool(seq, mask)
        return acct_emb, chunk_weights.squeeze(0)

    def forward_accounts(
        self,
        numeric_x: torch.Tensor,
        categorical_x: torch.Tensor,
        attention_mask: torch.Tensor,
        chunk_meta: torch.Tensor,
        account_chunk_counts: Sequence[int],
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """
        Vectorized account-level forward pass over packed chronological chunks.

        Args:
            numeric_x: (K_total, L, D_num)
            categorical_x: (K_total, L, D_cat)
            attention_mask: (K_total, L) bool
            chunk_meta: (K_total, 4) float32 chronological chunk descriptors
            account_chunk_counts: Number of chunks per account in batch (`sum == K_total`).

        Returns:
            account_logits: (N_accounts,) raw logits (one scalar per account).
            chunk_weights_per_account: List of (K_i,) chunk importance weights.
            token_weights_per_account: List of (K_i, L) token importance weights.
        """
        if sum(account_chunk_counts) != numeric_x.size(0):
            raise ValueError(
                f"sum(account_chunk_counts)={sum(account_chunk_counts)} != K_total={numeric_x.size(0)}"
            )

        chunk_vecs, token_weights = self.encode_chunks(numeric_x, categorical_x, attention_mask)

        acct_embs: List[torch.Tensor] = []
        chunk_w_list: List[torch.Tensor] = []
        token_w_list: List[torch.Tensor] = []
        offset = 0
        for count in account_chunk_counts:
            c_vecs = chunk_vecs[offset : offset + count]
            c_meta = chunk_meta[offset : offset + count]
            t_w = token_weights[offset : offset + count]
            offset += count
            a_emb, c_w = self.pool_account_chunks(c_vecs, c_meta)
            acct_embs.append(a_emb)
            chunk_w_list.append(c_w)
            token_w_list.append(t_w)

        if not acct_embs:
            return (
                torch.zeros(0, device=numeric_x.device, dtype=torch.float32),
                [],
                [],
            )

        stacked = torch.cat(acct_embs, dim=0)  # (N_accounts, d_model)
        logits = self.classifier(stacked).squeeze(-1)  # (N_accounts,)
        return logits, chunk_w_list, token_w_list

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_parameters": int(total), "trainable_parameters": int(trainable)}
