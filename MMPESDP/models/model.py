# models/model.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def hash_tokens(tokens: List[str], buckets: int) -> torch.LongTensor:
    # stable-ish hashing across runs: Python hash is salted per process by default,
    # so we use a deterministic hash.
    # Here: simple FNV-1a variant for strings.
    def _h(s: str) -> int:
        h = 2166136261
        for ch in s:
            h ^= ord(ch)
            h = (h * 16777619) & 0xFFFFFFFF
        return h % buckets

    return torch.tensor([_h(t) for t in tokens], dtype=torch.long)


@dataclass(frozen=True)
class ModelConfig:
    vocab_buckets: int = 50000
    embed_dim: int = 128
    hidden_dim: int = 256
    dropout: float = 0.1


class PathEncoder(nn.Module):
    """
    Encode one path (token list) -> vector by mean pooling embedding.
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.emb = nn.Embedding(cfg.vocab_buckets, cfg.embed_dim)
        self.proj = nn.Sequential(
            nn.Linear(cfg.embed_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, token_ids: torch.LongTensor) -> torch.Tensor:
        # token_ids: [T]
        x = self.emb(token_ids)               # [T, E]
        x = x.mean(dim=0, keepdim=True)       # [1, E]
        return self.proj(x)                   # [1, H]


class FunctionDefectModel(nn.Module):
    """
    Encode multiple paths of a function:
      paths -> path vectors -> attention pooling -> function vector -> classifier
    """
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.path_enc = PathEncoder(cfg)
        self.att = nn.Linear(cfg.hidden_dim, 1)
        self.cls = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(self, batch_paths_token_ids: List[List[torch.LongTensor]]) -> torch.Tensor:
        """
        batch_paths_token_ids: batch size B, each is a list of paths, each path is token_ids [T]
        Returns logits: [B]
        """
        logits = []
        for paths in batch_paths_token_ids:
            if not paths:
                # empty: use a zero vector
                func_vec = torch.zeros((1, self.cfg.hidden_dim), device=self.att.weight.device)
            else:
                pv = torch.cat([self.path_enc(p.to(self.att.weight.device)) for p in paths], dim=0)  # [P, H]
                a = self.att(pv).squeeze(-1)  # [P]
                w = torch.softmax(a, dim=0).unsqueeze(-1)  # [P,1]
                func_vec = (pv * w).sum(dim=0, keepdim=True)  # [1,H]
            logit = self.cls(func_vec).squeeze(0).squeeze(-1)  # []
            logits.append(logit)
        return torch.stack(logits, dim=0)