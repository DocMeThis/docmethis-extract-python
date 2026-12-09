# Copyright (c) 2026 DocMeThis SAS. All rights reserved.


from __future__ import annotations

import ast
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

    from docmethis_extract_python.static_extraction.models import ProjectRecord

from docmethis_extract_python.static_extraction.models import Complexity, IODetail, IOEffects, iter_functions

__all__ = ["compute_complexity", "compute_project_percentiles", "detect_io"]

# ---------------------------------------------------------------------------
# Constants - detection tables
# ---------------------------------------------------------------------------

_MCCABE_NODES: tuple[type[ast.AST], ...] = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.ExceptHandler,
    ast.match_case,
)

# Exclude bare "http": it is too generic. "http.client" is distinctive enough (stdlib HTTP client).
_PREFIXES_NETWORK: frozenset[str] = frozenset({"requests", "urllib", "socket", "aiohttp", "httpx"})
_NETWORK_TWO_SEGMENT_PREFIXES: frozenset[str] = frozenset({"http.client"})
_READ_ATTRIBUTES: frozenset[str] = frozenset({"read_text", "read_bytes"})
_WRITE_ATTRIBUTES: frozenset[str] = frozenset({"write_text", "write_bytes"})
_MODES_WRITE: frozenset[str] = frozenset({"w", "wb", "a", "ab", "x", "xb", "r+", "w+", "a+"})

# ---------------------------------------------------------------------------
# Traverse a function body
# ---------------------------------------------------------------------------


def _walk_body_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> Iterator[ast.AST]:
    stack: list[ast.AST] = list(node.body)
    while stack:
        current = stack.pop()
        yield current
        if not isinstance(current, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            stack.extend(ast.iter_child_nodes(current))


# ---------------------------------------------------------------------------
# LOC
# ---------------------------------------------------------------------------


def _compute_loc(node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    total = node.end_lineno - node.lineno + 1  # type: ignore[operator]
    if (
        node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    ):
        ds = node.body[0]
        total -= ds.end_lineno - ds.lineno + 1  # type: ignore[operator]
    return total


# ---------------------------------------------------------------------------
# Profondeur d'imbrication
# ---------------------------------------------------------------------------


def _try_subblocks(statement: ast.Try | ast.TryStar) -> list[list[ast.stmt]]:
    blocks: list[list[ast.stmt]] = [statement.body]
    blocks += [handler.body for handler in statement.handlers]
    if statement.orelse:
        blocks.append(statement.orelse)
    if statement.finalbody:
        blocks.append(statement.finalbody)
    return blocks


def _if_blocks(statement: ast.If) -> list[list[ast.stmt]]:
    blocks: list[list[ast.stmt]] = [statement.body]
    orelse = statement.orelse
    while orelse:
        if len(orelse) == 1 and isinstance(orelse[0], ast.If):
            blocks.append(orelse[0].body)
            orelse = orelse[0].orelse
        else:
            blocks.append(orelse)
            break
    return blocks


def _subblocks_of(statement: ast.stmt) -> list[list[ast.stmt]]:
    if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return []
    if isinstance(statement, ast.Match):
        return [case.body for case in statement.cases]
    if isinstance(statement, ast.Try | ast.TryStar):
        return _try_subblocks(statement)
    blocks: list[list[ast.stmt]] = []
    if isinstance(statement, ast.If):
        blocks = _if_blocks(statement)
    elif isinstance(statement, ast.For | ast.AsyncFor | ast.While):
        blocks.append(statement.body)  # type: ignore[union-attr]
        if statement.orelse:  # type: ignore[union-attr]
            blocks.append(statement.orelse)  # type: ignore[union-attr]
    elif isinstance(statement, ast.With | ast.AsyncWith):
        blocks.append(statement.body)
    return blocks


def _max_statement_depth(statements: list[ast.stmt], depth: int) -> int:
    max_reached = depth
    for statement in statements:
        subblocks = _subblocks_of(statement)
        for block in subblocks:
            max_reached = max(max_reached, _max_statement_depth(block, depth + 1))
    return max_reached


# ---------------------------------------------------------------------------
# Cyclomatic complexity
# ---------------------------------------------------------------------------


def compute_complexity(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> Complexity:
    cyclomatic = 1
    branches = 0
    statements = 0

    for n in _walk_body_function(node):
        if isinstance(n, ast.stmt):
            statements += 1
        if isinstance(n, _MCCABE_NODES):
            cyclomatic += 1
        if isinstance(n, ast.BoolOp):
            cyclomatic += len(n.values) - 1
        if isinstance(n, ast.If):
            branches += 1
            if n.orelse and not isinstance(n.orelse[0], ast.If):
                branches += 1
        if isinstance(n, ast.match_case):
            branches += 1

    max_depth = _max_statement_depth(node.body, 0)
    loc = _compute_loc(node)

    return Complexity(
        loc=loc,
        cyclomatic=cyclomatic,
        branches=branches,
        max_depth=max_depth,
        statements=statements,
    )


# ---------------------------------------------------------------------------
# Detect I/O side effects
# ---------------------------------------------------------------------------


class _Accumulator:

    def __init__(self) -> None:
        self._details: list[IODetail] = []
        self._categories: set[str] = set()

    def add(self, pattern: str, line: int, category: str) -> None:
        self._categories.add(category)
        self._details.append(IODetail(pattern=pattern, line=line, category=category))

    def build(self) -> IOEffects:
        return IOEffects(
            reads_files="reads_files" in self._categories,
            writes_files="writes_files" in self._categories,
            network_access="network_access" in self._categories,
            system_calls="system_calls" in self._categories,
            mutates_global="mutates_global" in self._categories,
            has_output="has_output" in self._categories,
            details=self._details,
        )


def _name_call(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        segments: list[str] = [func.attr]
        current: ast.expr = func.value
        while isinstance(current, ast.Attribute):
            segments.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            segments.append(current.id)
        return ".".join(reversed(segments))
    return ""


def _first_segment(identifier_name: str) -> str:
    return identifier_name.split(".", maxsplit=1)[0]


def _first_two_segments(identifier_name: str) -> str:
    return ".".join(identifier_name.split(".")[:2])


def _categorize_call_name(identifier_name: str) -> str | None:
    prefix = _first_segment(identifier_name)
    if prefix in _PREFIXES_NETWORK or _first_two_segments(identifier_name) in _NETWORK_TWO_SEGMENT_PREFIXES:
        return "network_access"
    if prefix == "subprocess":
        return "system_calls"
    if prefix == "os":
        suffix = identifier_name[3:] if identifier_name.startswith("os.") else ""
        if suffix == "system" or suffix.startswith(("exec", "spawn")):
            return "system_calls"
        if suffix in {"rename", "remove", "unlink", "rmdir", "makedirs", "mkdir"}:
            return "writes_files"
    if prefix == "shutil":
        return "writes_files"
    return None


def _extract_mode_open(node: ast.Call) -> str | None:
    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):  # noqa: PLR2004
        return node.args[1].value
    for kw in node.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            return kw.value.value
    return None


def _analyze_open(node: ast.Call, acc: _Accumulator) -> None:
    mode = _extract_mode_open(node)
    if mode is None:
        acc.add("open(...)", node.lineno, "reads_files")
        acc.add("open(...)", node.lineno, "writes_files")
    elif mode in _MODES_WRITE:
        acc.add(f"open(..., {mode!r})", node.lineno, "writes_files")
    else:
        acc.add(f"open(..., {mode!r})", node.lineno, "reads_files")


def _analyze_call(node: ast.Call, acc: _Accumulator) -> None:
    identifier_name = _name_call(node)
    if not identifier_name:
        return
    if identifier_name == "open":
        _analyze_open(node, acc)
        return
    if identifier_name == "print":
        acc.add("print(...)", node.lineno, "has_output")
        return
    if identifier_name.startswith("logging."):
        acc.add(f"{identifier_name}(...)", node.lineno, "has_output")
        return
    if isinstance(node.func, ast.Attribute):
        if node.func.attr in _READ_ATTRIBUTES:
            acc.add(f".{node.func.attr}()", node.lineno, "reads_files")
            return
        if node.func.attr in _WRITE_ATTRIBUTES:
            acc.add(f".{node.func.attr}()", node.lineno, "writes_files")
            return
    category = _categorize_call_name(identifier_name)
    if category is not None:
        acc.add(f"{identifier_name}(...)", node.lineno, category)


def _is_global_mutation(node: ast.Assign) -> bool:
    for target in node.targets:
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Attribute):
            attr = target.value
            if isinstance(attr.value, ast.Name) and attr.value.id in {"os", "sys"} and attr.attr in {"environ", "modules"}:
                return True
    return False


def detect_io(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> IOEffects:
    acc = _Accumulator()
    for n in _walk_body_function(node):
        if isinstance(n, ast.Global):
            for name in n.names:
                acc.add(f"global {name}", n.lineno, "mutates_global")
        elif isinstance(n, ast.Call):
            _analyze_call(n, acc)
        elif isinstance(n, ast.Assign) and _is_global_mutation(n):
            acc.add("mutation os.environ / sys.modules", n.lineno, "mutates_global")
    return acc.build()


# ---------------------------------------------------------------------------
# Project-level percentiles.
# ---------------------------------------------------------------------------


def _percentile(item_value: int, values: list[int]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    count_below = sum(1 for x in values if x < item_value)
    count_equal = sum(1 for x in values if x == item_value)
    rank = count_below + 1 if count_equal == 0 else count_below + (count_equal + 1) / 2
    return (rank - 1) / (n - 1)


def compute_project_percentiles(project_record: ProjectRecord) -> None:
    function_records = [f for f in iter_functions(project_record.modules) if f.complexity is not None]
    if not function_records:
        return

    all_cyclomatic = [f.complexity.cyclomatic for f in function_records]  # type: ignore[union-attr]
    all_loc = [f.complexity.loc for f in function_records]  # type: ignore[union-attr]
    all_depth = [f.complexity.max_depth for f in function_records]  # type: ignore[union-attr]

    for f in function_records:
        c = f.complexity  # type: ignore[union-attr]
        c.cyclomatic_percentile = _percentile(c.cyclomatic, all_cyclomatic)
        c.loc_percentile = _percentile(c.loc, all_loc)
        c.max_depth_percentile = _percentile(c.max_depth, all_depth)
