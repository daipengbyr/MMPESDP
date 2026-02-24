# frontend/ts_adapter.py
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterable, Optional, List, Tuple

from .base import FunctionUnit
from .ts_queries import QUERIES


@dataclass
class TSAdapterConfig:
    language: str = "java"
    encoding: str = "utf-8"


class TreeSitterAdapter:
    """
    DTS-independent frontend based on tree_sitter + tree_sitter_languages.

    Notes:
      - We use packaged grammars from tree_sitter_languages for convenience.
      - Function extraction relies on Tree-sitter queries in ts_queries.py.
    """

    def __init__(self, config: TSAdapterConfig):
        self.config = config
        self.language = config.language.lower()

        try:
            from tree_sitter_languages import get_parser  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "Missing dependency: tree_sitter_languages. "
                "Install via: pip install tree_sitter_languages"
            ) from e

        self._parser = get_parser(self.language)

        try:
            from tree_sitter import Query  # type: ignore
        except Exception as e:
            raise RuntimeError("Missing dependency: tree_sitter. Install via: pip install tree_sitter") from e

        q = QUERIES.get(self.language)
        if not q:
            raise ValueError(f"No Tree-sitter query registered for language='{self.language}'")
        self._query = Query(self._parser.language, q)

    def parse_file(self, file_path: str) -> Optional[Any]:
        try:
            with open(file_path, "rb") as f:
                src = f.read()
            return self._parser.parse(src)
        except Exception:
            return None

    def iter_functions(self, root_dir: str) -> Iterable[FunctionUnit]:
        for file_path in _iter_source_files(root_dir, self.language):
            tree = self.parse_file(file_path)
            if tree is None:
                continue

            try:
                with open(file_path, "rb") as f:
                    src_bytes = f.read()
            except Exception:
                continue

            captures = self._query.captures(tree.root_node)
            # captures: List[Tuple[Node, str]]
            # We want (func_node, name_node?) pairs; queries capture @func and @name.
            funcs = _group_function_captures(captures)

            for func_node, name in funcs:
                start_b, end_b = func_node.start_byte, func_node.end_byte
                snippet = src_bytes[start_b:end_b].decode(self.config.encoding, errors="ignore")
                yield FunctionUnit(
                    file_path=file_path,
                    language=self.language,
                    name=name or "<anonymous>",
                    start_byte=start_b,
                    end_byte=end_b,
                    code=snippet,
                    ts_root=func_node,
                )


def _iter_source_files(root_dir: str, language: str) -> Iterable[str]:
    exts = {
        "python": {".py"},
        "java": {".java"},
        "c": {".c", ".h"},
        "cpp": {".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"},
        "javascript": {".js", ".jsx", ".ts", ".tsx"},
        "go": {".go"},
    }.get(language, set())

    for dp, _, files in os.walk(root_dir):
        for fn in files:
            ext = os.path.splitext(fn)[1].lower()
            if exts and ext not in exts:
                continue
            yield os.path.join(dp, fn)


def _group_function_captures(captures: List[Tuple[Any, str]]) -> List[Tuple[Any, Optional[str]]]:
    """
    Heuristic grouping:
      - For each @func capture, try to find a nearby @name capture within the same subtree.
    """
    func_nodes = [n for n, tag in captures if tag == "func"]
    name_nodes = [(n, tag) for n, tag in captures if tag == "name"]

    out: List[Tuple[Any, Optional[str]]] = []
    for fn in func_nodes:
        name = None
        for nn, _ in name_nodes:
            # If name node lies within function node span
            if nn.start_byte >= fn.start_byte and nn.end_byte <= fn.end_byte:
                try:
                    name = nn.text.decode("utf-8", errors="ignore")
                except Exception:
                    name = None
                break
        out.append((fn, name))
    return out