# ir/cfg.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


@dataclass
class CFGNode:
    id: int
    kind: str
    start_byte: int = -1
    end_byte: int = -1
    text: str = ""  # short snippet for feature extraction
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CFGEdge:
    src: int
    dst: int
    label: str = "flow"  # flow/true/false/back/break/continue/exception etc.


class CFG:
    def __init__(self) -> None:
        self.nodes: Dict[int, CFGNode] = {}
        self.edges: List[CFGEdge] = []
        self._succ: Dict[int, List[int]] = {}
        self.entry_id: Optional[int] = None
        self.exit_ids: Set[int] = set()
        self._next_id = 0

    def new_node(self, kind: str, *, start_byte: int = -1, end_byte: int = -1, text: str = "", **meta: Any) -> CFGNode:
        nid = self._next_id
        self._next_id += 1
        n = CFGNode(id=nid, kind=kind, start_byte=start_byte, end_byte=end_byte, text=text, meta=dict(meta))
        self.nodes[nid] = n
        self._succ[nid] = []
        return n

    def add_edge(self, src: CFGNode | int, dst: CFGNode | int, label: str = "flow") -> None:
        s = src.id if isinstance(src, CFGNode) else src
        d = dst.id if isinstance(dst, CFGNode) else dst
        self.edges.append(CFGEdge(src=s, dst=d, label=label))
        self._succ.setdefault(s, []).append(d)

    def set_entry(self, node: CFGNode | int) -> None:
        self.entry_id = node.id if isinstance(node, CFGNode) else node

    def add_exit(self, node: CFGNode | int) -> None:
        self.exit_ids.add(node.id if isinstance(node, CFGNode) else node)

    def successors(self, node: CFGNode | int) -> Iterable[CFGNode]:
        nid = node.id if isinstance(node, CFGNode) else node
        for sid in self._succ.get(nid, []):
            yield self.nodes[sid]

    def successors_ids(self, node_id: int) -> List[int]:
        return list(self._succ.get(node_id, []))

    def get_entry(self) -> CFGNode:
        if self.entry_id is None:
            raise ValueError("CFG entry_id is not set.")
        return self.nodes[self.entry_id]

    def get_exits(self) -> Set[CFGNode]:
        return {self.nodes[i] for i in self.exit_ids}