# frontend/base.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Protocol, Any


@dataclass(frozen=True)
class FunctionUnit:
    """
    A function/method extracted from a source file.
    """
    file_path: str
    language: str
    name: str
    start_byte: int
    end_byte: int
    code: str
    # Tree-sitter nodes are dynamic; keep as Any for portability
    ts_root: Any


class Frontend(Protocol):
    def iter_functions(self, root_dir: str) -> Iterable[FunctionUnit]:
        ...

    def parse_file(self, file_path: str) -> Optional[Any]:
        ...