# features/path_features.py
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Sequence, Dict, Any

from ir.cfg import CFGNode
from analysis.path_enum import Path
from config import FeatureConfig


_TOKEN_RE = re.compile(r"[A-Za-z_]\w+|==|!=|<=|>=|->|[-+*/%<>(){}\[\];,.:=]|[0-9]+")


@dataclass(frozen=True)
class PathSample:
    """
    Feature-ready representation of one function sample.
    """
    func_id: str
    label: int
    paths_tokens: List[List[str]]  # list of token seq per path
    meta: Dict[str, Any]


def tokenize_node_text(text: str, *, lowercase: bool, max_tokens: int) -> List[str]:
    toks = _TOKEN_RE.findall(text or "")
    if lowercase:
        toks = [t.lower() for t in toks]
    return toks[:max_tokens]


def path_to_tokens(path: Path, cfg_nodes: Sequence[CFGNode], feat_cfg: FeatureConfig) -> List[str]:

    out: List[str] = []
    for n in cfg_nodes:
        if feat_cfg.keep_node_types:
            out.append(f"<{n.kind}>")
        out.extend(tokenize_node_text(n.text, lowercase=feat_cfg.lowercase, max_tokens=feat_cfg.max_tokens_per_node))
        if len(out) >= feat_cfg.max_tokens_per_path:
            break
    return out[:feat_cfg.max_tokens_per_path]


def build_paths_tokens(paths: Sequence[Path], feat_cfg: FeatureConfig) -> List[List[str]]:
    out: List[List[str]] = []
    for p in paths:
        nodes = [n for n in p.nodes if isinstance(n, CFGNode)]
        out.append(path_to_tokens(p, nodes, feat_cfg))
    return out