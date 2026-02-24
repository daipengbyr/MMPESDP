# dataset/builder.py
from __future__ import annotations

import csv
import os
from dataclasses import asdict
from typing import Dict, Any, Iterable, Optional, List

from config import FrontendConfig, PathSamplingConfig, FeatureConfig
from frontend.ts_adapter import TreeSitterAdapter, TSAdapterConfig
from analysis.cfg_builder import build_stmt_cfg_from_ts_function
from analysis.path_enum import enumerate_paths, PathEnumConfig
from features.path_features import build_paths_tokens
from dataset.io import write_jsonl


def load_labels_csv(labels_csv: str) -> Dict[str, int]:

    m: Dict[str, int] = {}
    with open(labels_csv, "r", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            if "id" in row and "label" in row:
                m[row["id"]] = int(row["label"])
            elif "func_id" in row and "label" in row:
                m[row["func_id"]] = int(row["label"])
            elif "file" in row and "func" in row and "label" in row:
                m[f'{row["file"]}::{row["func"]}'] = int(row["label"])
    return m


def build_dataset_jsonl(
    src_root: str,
    labels_csv: str,
    out_jsonl: str,
    *,
    fe_cfg: FrontendConfig,
    ps_cfg: PathSamplingConfig,
    feat_cfg: FeatureConfig,
) -> None:
    labels = load_labels_csv(labels_csv)

    adapter = TreeSitterAdapter(TSAdapterConfig(language=fe_cfg.language, encoding=fe_cfg.encoding))

    rows: List[Dict[str, Any]] = []
    for fu in adapter.iter_functions(src_root):
        func_id = f"{os.path.relpath(fu.file_path, src_root)}::{fu.name}"
        if func_id not in labels:
            # skip unlabeled
            continue
        y = int(labels[func_id])

        # Build CFG from Tree-sitter
        br = build_stmt_cfg_from_ts_function(fu.ts_root, fu.code, fu.language)
        cfg = br.cfg

        # Enumerate bounded paths
        paths = enumerate_paths(
            cfg,
            entry=cfg.get_entry(),
            exits=cfg.get_exits(),
            config=PathEnumConfig(
                max_paths=ps_cfg.max_paths_per_func,
                max_path_len=ps_cfg.max_path_len,
                max_visits_per_node=ps_cfg.max_visits_per_node,
                deterministic=True,
                shuffle_successors=False,
                seed=0,
            ),
        )

        # Convert to tokens
        paths_tokens = build_paths_tokens(paths, feat_cfg)

        rows.append({
            "func_id": func_id,
            "label": y,
            "language": fu.language,
            "paths": paths_tokens,
            "meta": {
                "file": os.path.relpath(fu.file_path, src_root),
                "name": fu.name,
                "n_paths": len(paths_tokens),
            }
        })

    write_jsonl(out_jsonl, rows)