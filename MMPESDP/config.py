# config.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class PathSamplingConfig:
    max_paths_per_func: int = 200
    max_path_len: int = 64
    max_visits_per_node: int = 2  # loop unrolling cap


@dataclass(frozen=True)
class FrontendConfig:
    language: str = "java"  # java/python/c/cpp/javascript/go, etc.
    encoding: str = "utf-8"
    # If None, we'll use tree_sitter_languages packaged grammars.
    # If you want custom grammars, extend ts_adapter.py.
    grammar_hint: Optional[str] = None


@dataclass(frozen=True)
class FeatureConfig:
    max_tokens_per_node: int = 32
    max_tokens_per_path: int = 256
    lowercase: bool = False
    keep_node_types: bool = True  # include node.kind token


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    epochs: int = 10
    batch_size: int = 16
    lr: float = 2e-4
    weight_decay: float = 1e-4

    # hash vocab size for token -> bucket
    vocab_buckets: int = 50000
    embed_dim: int = 128
    hidden_dim: int = 256
    dropout: float = 0.1

    # for imbalanced labels
    pos_weight: Optional[float] = None