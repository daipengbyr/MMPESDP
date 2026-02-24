# analysis/path_enum.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Set, Tuple
import random

from ir.cfg import CFG, CFGNode


class SuccessorProvider(Protocol):
    def successors(self, node: Any) -> Iterable[Any]:
        ...


SuccessorFn = Callable[[Any], Iterable[Any]]


@dataclass(frozen=True)
class Path:
    nodes: Tuple[Any, ...]
    terminated_at_exit: bool
    truncated: bool
    stop_reason: str


@dataclass(frozen=True)
class PathEnumConfig:
    max_paths: int = 200
    max_path_len: int = 64
    max_visits_per_node: int = 2

    deterministic: bool = True
    shuffle_successors: bool = False
    seed: int = 0

    dedup: bool = True
    treat_dead_end_as_exit: bool = False

    successor_sort_key: Optional[Callable[[Any], Any]] = None


def enumerate_paths(
    cfg: Optional[SuccessorProvider] = None,
    *,
    entry: Any,
    exits: Set[Any],
    successors_fn: Optional[SuccessorFn] = None,
    config: PathEnumConfig = PathEnumConfig(),
) -> List[Path]:
    if cfg is None and successors_fn is None:
        raise ValueError("Provide either `cfg` or `successors_fn`.")
    if successors_fn is None:
        successors_fn = cfg.successors  # type: ignore[assignment]

    if config.max_paths <= 0:
        return []
    if config.max_path_len <= 0:
        return [Path(nodes=(entry,), terminated_at_exit=(entry in exits), truncated=True, stop_reason="truncated")]

    rng = random.Random(config.seed)
    results: List[Path] = []
    seen: Set[Tuple[Any, ...]] = set()

    path_nodes: List[Any] = [entry]
    visit_count: Dict[Any, int] = {entry: 1}

    def _stable_key(x: Any) -> Any:
        # Prefer node.id if present (CFGNode), else fallback to str
        return getattr(x, "id", str(x))

    def _get_successors(node: Any) -> List[Any]:
        succs = list(successors_fn(node) or [])
        if config.successor_sort_key is not None:
            succs.sort(key=config.successor_sort_key)
        elif config.deterministic:
            succs.sort(key=_stable_key)
        if config.shuffle_successors:
            rng.shuffle(succs)
        return succs

    def _emit(terminated_at_exit: bool, truncated: bool, reason: str) -> None:
        nodes_t = tuple(path_nodes)
        if config.dedup:
            if nodes_t in seen:
                return
            seen.add(nodes_t)
        results.append(Path(nodes=nodes_t, terminated_at_exit=terminated_at_exit, truncated=truncated, stop_reason=reason))

    if entry in exits:
        _emit(True, False, "exit")
        if len(results) >= config.max_paths:
            return results

    stack: List[Tuple[Any, List[Any], int]] = [(entry, _get_successors(entry), 0)]

    while stack and len(results) < config.max_paths:
        node, succs, idx = stack[-1]

        if len(path_nodes) >= config.max_path_len:
            _emit(node in exits, True, "truncated")
            _backtrack(stack, path_nodes, visit_count)
            continue

        if node in exits:
            _emit(True, False, "exit")
            _backtrack(stack, path_nodes, visit_count)
            continue

        if idx >= len(succs):
            if config.treat_dead_end_as_exit:
                _emit(True, False, "dead_end_as_exit")
            else:
                _emit(False, False, "dead_end")
            _backtrack(stack, path_nodes, visit_count)
            continue

        nxt = succs[idx]
        stack[-1] = (node, succs, idx + 1)

        cnt = visit_count.get(nxt, 0)
        if cnt >= config.max_visits_per_node:
            continue

        path_nodes.append(nxt)
        visit_count[nxt] = cnt + 1
        stack.append((nxt, _get_successors(nxt), 0))

    return results


def _backtrack(stack: List[Tuple[Any, List[Any], int]], path_nodes: List[Any], visit_count: Dict[Any, int]) -> None:
    if not stack:
        return
    stack.pop()
    if not path_nodes:
        return
    last = path_nodes.pop()
    c = visit_count.get(last, 0)
    if c <= 1:
        visit_count.pop(last, None)
    else:
        visit_count[last] = c - 1


def paths_as_node_id_tuples(paths: Sequence[Path]) -> List[Tuple[int, ...]]:
    out: List[Tuple[int, ...]] = []
    for p in paths:
        out.append(tuple(int(getattr(n, "id", -1)) for n in p.nodes))
    return out