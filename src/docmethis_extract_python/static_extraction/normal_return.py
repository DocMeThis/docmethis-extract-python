# Copyright (c) 2026 DocMeThis SAS. All rights reserved.


from __future__ import annotations

import ast
from enum import Enum, auto

from docmethis_extract_python.static_extraction.models import NormalReturnStatus, ReturnValueStatus

__all__ = ["infer_normal_return_status", "infer_return_value_status"]


class _Exit(Enum):

    NORMAL = auto()
    RETURN_NONE = auto()
    RETURN_VALUE = auto()
    RETURN_UNKNOWN = auto()
    RAISE = auto()
    BREAK = auto()
    CONTINUE = auto()
    UNKNOWN = auto()


_RETURN_EXITS = frozenset({_Exit.RETURN_NONE, _Exit.RETURN_VALUE, _Exit.RETURN_UNKNOWN})


def infer_normal_return_status(node: ast.FunctionDef | ast.AsyncFunctionDef) -> NormalReturnStatus:
    if node.decorator_list or _contains_yield(node.body):
        return NormalReturnStatus.UNKNOWN

    exits = _block(node.body)
    if _Exit.NORMAL in exits or exits & _RETURN_EXITS:
        return NormalReturnStatus.POSSIBLE
    if _Exit.UNKNOWN in exits or _Exit.BREAK in exits or _Exit.CONTINUE in exits:
        return NormalReturnStatus.UNKNOWN
    return NormalReturnStatus.PROVEN_ABSENT


def infer_return_value_status(node: ast.FunctionDef | ast.AsyncFunctionDef) -> ReturnValueStatus:
    if node.decorator_list or _contains_yield(node.body):
        return ReturnValueStatus.UNKNOWN
    if any(
        isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and statement.value.value is Ellipsis
        for statement in node.body
    ):
        return ReturnValueStatus.UNKNOWN
    exits = _block(node.body)
    if _Exit.RETURN_VALUE in exits:
        return ReturnValueStatus.POSSIBLE
    if exits & {_Exit.RETURN_UNKNOWN, _Exit.UNKNOWN, _Exit.BREAK, _Exit.CONTINUE}:
        return ReturnValueStatus.UNKNOWN
    return ReturnValueStatus.PROVEN_ABSENT


def _return_exits(value: ast.expr | None) -> set[_Exit]:
    if value is None or (isinstance(value, ast.Constant) and value.value is None):
        return {_Exit.RETURN_NONE}
    if isinstance(value, ast.IfExp):
        truth = _constant_truth(value.test)
        if truth is not None:
            return _return_exits(value.body if truth else value.orelse)
        return _return_exits(value.body) | _return_exits(value.orelse)
    if isinstance(value, ast.NamedExpr):
        return _return_exits(value.value)
    known_value = isinstance(
        value,
        ast.Constant
        | ast.List
        | ast.Tuple
        | ast.Set
        | ast.Dict
        | ast.JoinedStr
        | ast.Lambda
        | ast.GeneratorExp
        | ast.ListComp
        | ast.SetComp
        | ast.DictComp,
    ) or (isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.Not))
    return {_Exit.RETURN_VALUE if known_value else _Exit.RETURN_UNKNOWN}


def _block(statements: list[ast.stmt]) -> set[_Exit]:
    exits = {_Exit.NORMAL}
    for statement in statements:
        if _Exit.NORMAL not in exits:
            break
        exits.remove(_Exit.NORMAL)
        exits.update(_statement(statement))
    return exits


def _statement(node: ast.stmt) -> set[_Exit]:  # noqa: C901, PLR0911 - exhaustive AST statement dispatch.
    if isinstance(node, ast.Return):
        return _return_exits(node.value)
    if isinstance(node, ast.Raise):
        return {_Exit.RAISE}
    if isinstance(node, ast.Break):
        return {_Exit.BREAK}
    if isinstance(node, ast.Continue):
        return {_Exit.CONTINUE}
    if isinstance(node, ast.If):
        return _if(node)
    if isinstance(node, ast.While):
        return _while(node)
    if isinstance(node, ast.For | ast.AsyncFor):
        return _for(node)
    if isinstance(node, ast.Try):
        return _try(node)
    if isinstance(node, ast.Match):
        return _match(node)
    if isinstance(node, ast.TryStar | ast.With | ast.AsyncWith):
        return {_Exit.UNKNOWN}
    if isinstance(node, ast.Assert):
        return {_Exit.NORMAL, _Exit.RAISE}
    if isinstance(
        node,
        ast.Pass
        | ast.Expr
        | ast.Assign
        | ast.AnnAssign
        | ast.AugAssign
        | ast.Delete
        | ast.Import
        | ast.ImportFrom
        | ast.Global
        | ast.Nonlocal
        | ast.FunctionDef
        | ast.AsyncFunctionDef
        | ast.ClassDef,
    ):
        return {_Exit.NORMAL}
    return {_Exit.UNKNOWN}


def _if(node: ast.If) -> set[_Exit]:
    truth = _constant_truth(node.test)
    if truth is not None:
        return _block(node.body if truth else node.orelse)
    return _block(node.body) | (_block(node.orelse) if node.orelse else {_Exit.NORMAL})


def _while(node: ast.While) -> set[_Exit]:
    body_exits = _block(node.body)
    test_value = _constant_truth(node.test)
    else_exits = _block(node.orelse) if node.orelse else {_Exit.NORMAL}

    if test_value is False:
        return else_exits

    exits = body_exits & (_RETURN_EXITS | {_Exit.RAISE, _Exit.UNKNOWN, _Exit.BREAK})
    if _Exit.BREAK in exits:
        exits.remove(_Exit.BREAK)
        exits.add(_Exit.NORMAL)
    if test_value is not True:
        exits.update(else_exits)
    return exits


def _for(node: ast.For | ast.AsyncFor) -> set[_Exit]:
    body_exits = _block(node.body)
    exits = _block(node.orelse) if node.orelse else {_Exit.NORMAL}
    exits.update(body_exits & (_RETURN_EXITS | {_Exit.RAISE, _Exit.UNKNOWN}))
    if _Exit.BREAK in body_exits:
        exits.add(_Exit.NORMAL)
    return exits


def _try(node: ast.Try) -> set[_Exit]:
    # ponytail: over-approximate implicit exceptions; refine their reachability if false negatives matter.
    body_exits = _block(node.body) | {_Exit.RAISE}
    exits = body_exits - {_Exit.NORMAL}
    if _Exit.NORMAL in body_exits:
        exits.update(_block(node.orelse) if node.orelse else {_Exit.NORMAL})
    if node.handlers:
        for handler in node.handlers:
            exits.update(_block(handler.body))

    if node.finalbody:
        final_exits = _block(node.finalbody)
        exits = {original if final_exit is _Exit.NORMAL else final_exit for original in exits for final_exit in final_exits}
    return exits


def _match(node: ast.Match) -> set[_Exit]:
    exits: set[_Exit] = set()
    exhaustive = False
    for case in node.cases:
        exits.update(_block(case.body))
        exhaustive = exhaustive or (case.guard is None and _pattern_is_irrefutable(case.pattern))
    if not exhaustive:
        exits.add(_Exit.NORMAL)
    return exits


def _constant_truth(node: ast.expr) -> bool | None:
    if not isinstance(node, ast.Constant) or type(node.value) not in {bool, int, float, str, bytes, type(None)}:
        return None
    return bool(node.value)


class _YieldDetector(ast.NodeVisitor):

    found: bool = False

    def visit_Yield(self, _node: ast.Yield) -> None:
        self.found = True

    def visit_YieldFrom(self, _node: ast.YieldFrom) -> None:
        self.found = True

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.args)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for expression in (*node.decorator_list, *node.bases, *node.keywords):
            self.visit(expression)


def _contains_yield(statements: list[ast.stmt]) -> bool:
    detector = _YieldDetector()
    for statement in statements:
        detector.visit(statement)
    return detector.found


def _pattern_is_irrefutable(pattern: ast.pattern) -> bool:
    if isinstance(pattern, ast.MatchAs):
        return pattern.pattern is None or _pattern_is_irrefutable(pattern.pattern)
    if isinstance(pattern, ast.MatchStar):
        return True
    if isinstance(pattern, ast.MatchOr):
        return any(_pattern_is_irrefutable(child) for child in pattern.patterns)
    return False
