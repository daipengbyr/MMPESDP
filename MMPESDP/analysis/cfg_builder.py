# analysis/cfg_builder.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple, Dict

from ir.cfg import CFG, CFGNode


@dataclass
class BuildResult:
    cfg: CFG
    # maps ts node -> cfg node id (best-effort)
    node_map: Dict[int, int]


CONTROL_KINDS = {
    "if_statement",
    "while_statement",
    "for_statement",
    "do_statement",
    "switch_statement",
    "return_statement",
    "break_statement",
    "continue_statement",
    "throw_statement",
    "try_statement",
}


def build_stmt_cfg_from_ts_function(ts_func_node: Any, source_code: str, language: str) -> BuildResult:

    cfg = CFG()
    node_map: Dict[int, int] = {}

    body = _find_function_body(ts_func_node)
    entry = cfg.new_node("ENTRY", text="ENTRY")
    cfg.set_entry(entry)

    if body is None:
        # function without body (e.g., interface/abstract)
        exit_n = cfg.new_node("EXIT", text="EXIT")
        cfg.add_edge(entry, exit_n, "flow")
        cfg.add_exit(exit_n)
        return BuildResult(cfg=cfg, node_map=node_map)

    exits: List[CFGNode] = []
    first, last, local_exits = _build_block(cfg, body, source_code)
    cfg.add_edge(entry, first, "flow")
    exits.extend(local_exits)

    # If no explicit returns, connect last to EXIT
    exit_n = cfg.new_node("EXIT", text="EXIT")
    if last is not None:
        cfg.add_edge(last, exit_n, "flow")
    cfg.add_exit(exit_n)

    # Connect all explicit return/throw exits to EXIT
    for x in exits:
        cfg.add_edge(x, exit_n, "ret")

    return BuildResult(cfg=cfg, node_map=node_map)


def _find_function_body(fn_node: Any) -> Optional[Any]:
    # Commonly: fn_node has a child "body" or block.
    # We'll search for a named child that looks like a block.
    for ch in fn_node.named_children:
        if ch.type in ("block", "statement_block", "compound_statement", "suite"):
            return ch
    # Java method bodies: "block"
    # Python: "block"/"suite"
    # If not found, try deeper
    for ch in fn_node.named_children:
        body = _find_first_block(ch)
        if body is not None:
            return body
    return None


def _find_first_block(node: Any) -> Optional[Any]:
    if node.type in ("block", "statement_block", "compound_statement", "suite"):
        return node
    for ch in getattr(node, "named_children", []):
        b = _find_first_block(ch)
        if b is not None:
            return b
    return None


def _build_block(cfg: CFG, block_node: Any, src: str) -> Tuple[CFGNode, Optional[CFGNode], List[CFGNode]]:
    """
    Build CFG for a block of statements.
    Returns (first_node, last_node, exits_to_wire) where exits_to_wire are return-like nodes.
    """
    stmts = _extract_statements(block_node)
    if not stmts:
        nop = cfg.new_node("NOP", text="NOP")
        return nop, nop, []

    first_node: Optional[CFGNode] = None
    prev_last: Optional[CFGNode] = None
    exits: List[CFGNode] = []

    for st in stmts:
        s_first, s_last, s_exits = _build_stmt(cfg, st, src)
        if first_node is None:
            first_node = s_first

        if prev_last is not None:
            cfg.add_edge(prev_last, s_first, "flow")
        prev_last = s_last
        exits.extend(s_exits)

        # If statement is an unconditional terminator (return/throw), break the sequential chain.
        if s_last is None:
            prev_last = None

    # If the last statement terminates, prev_last may be None.
    if first_node is None:
        first_node = cfg.new_node("NOP", text="NOP")
        prev_last = first_node

    return first_node, prev_last, exits


def _build_stmt(cfg: CFG, st_node: Any, src: str) -> Tuple[CFGNode, Optional[CFGNode], List[CFGNode]]:
    t = st_node.type

    if t == "if_statement":
        return _build_if(cfg, st_node, src)

    if t in ("while_statement", "for_statement", "do_statement"):
        return _build_loop(cfg, st_node, src)

    if t in ("return_statement", "throw_statement"):
        n = _stmt_node(cfg, st_node, src, kind=t.upper())
        # return/throw is a terminator: no fallthrough last; collect as exit.
        return n, None, [n]

    if t in ("break_statement", "continue_statement"):
        n = _stmt_node(cfg, st_node, src, kind=t.upper())
        # We handle break/continue wiring in loop builder; here treat as terminator.
        # For blocks outside loops, it becomes dead-end.
        return n, None, []  # not a function exit

    # default: plain statement
    n = _stmt_node(cfg, st_node, src, kind="STMT")
    return n, n, []


def _build_if(cfg: CFG, if_node: Any, src: str) -> Tuple[CFGNode, Optional[CFGNode], List[CFGNode]]:
    cond = _stmt_node(cfg, if_node, src, kind="IF")

    then_block = _find_child_block(if_node, prefer=("consequence", "then", "body"))
    else_block = _find_else_block(if_node)

    then_first, then_last, then_exits = _build_block(cfg, then_block, src) if then_block else (_nop(cfg), _nop(cfg), [])
    else_first, else_last, else_exits = _build_block(cfg, else_block, src) if else_block else (None, None, [])

    cfg.add_edge(cond, then_first, "true")

    join = cfg.new_node("JOIN", text="JOIN")

    # THEN
    if then_last is not None:
        cfg.add_edge(then_last, join, "flow")
    # ELSE
    if else_first is not None:
        cfg.add_edge(cond, else_first, "false")
        if else_last is not None:
            cfg.add_edge(else_last, join, "flow")
    else:
        # no else branch: false goes directly to join
        cfg.add_edge(cond, join, "false")

    return cond, join, then_exits + else_exits


def _build_loop(cfg: CFG, loop_node: Any, src: str) -> Tuple[CFGNode, Optional[CFGNode], List[CFGNode]]:
    head = _stmt_node(cfg, loop_node, src, kind="LOOP")

    body = _find_child_block(loop_node, prefer=("body", "statement", "consequence"))
    body_first, body_last, body_exits = _build_block(cfg, body, src) if body else (_nop(cfg), _nop(cfg), [])

    after = cfg.new_node("AFTER_LOOP", text="AFTER_LOOP")

    # head true -> body, false -> after
    cfg.add_edge(head, body_first, "true")
    cfg.add_edge(head, after, "false")

    # body fallthrough -> back to head
    if body_last is not None:
        cfg.add_edge(body_last, head, "back")


    return head, after, body_exits


def _stmt_node(cfg: CFG, ts_node: Any, src: str, kind: str) -> CFGNode:
    s = _snippet(src, ts_node.start_byte, ts_node.end_byte)
    return cfg.new_node(kind, start_byte=ts_node.start_byte, end_byte=ts_node.end_byte, text=s)


def _snippet(src: str, start_b: int, end_b: int, limit: int = 120) -> str:
    # source_code here is the function snippet already decoded;
    # start/end bytes are still relative to original file in many parsers.
    # For reference, just return a clipped string to avoid huge nodes.
    try:
        s = src[max(0, start_b): min(len(src), end_b)]
    except Exception:
        s = ""
    s = " ".join(s.split())
    return s[:limit]


def _extract_statements(block_node: Any) -> List[Any]:
    # Best-effort: treat each named child as a statement.
    # For many grammars, block's named_children are statements.
    return list(getattr(block_node, "named_children", []))


def _find_child_block(node: Any, prefer: Tuple[str, ...]) -> Optional[Any]:
    # Try to find a block child.
    for ch in node.named_children:
        if ch.type in ("block", "compound_statement", "statement_block", "suite"):
            return ch
    # If not direct, search deeper a bit.
    for ch in node.named_children:
        b = _find_first_block(ch)
        if b is not None:
            return b
    return None


def _find_else_block(if_node: Any) -> Optional[Any]:
    # Many grammars have an 'else_clause' child; we just search for a block under any child.
    for ch in if_node.named_children:
        if "else" in ch.type:
            b = _find_first_block(ch)
            if b is not None:
                return b
    # fallback: second block in children
    blocks = [c for c in if_node.named_children if c.type in ("block", "compound_statement", "statement_block", "suite")]
    if len(blocks) >= 2:
        return blocks[1]
    return None


def _nop(cfg: CFG) -> CFGNode:
    return cfg.new_node("NOP", text="NOP")