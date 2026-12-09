# Copyright (c) 2026 DocMeThis SAS. All rights reserved.

'Conservative control-flow classification for normal function returns.'

from __future__ import annotations

import ast
from enum import Enum, auto

from docmethis_extract_python.static_extraction.models import NormalReturnStatus, ReturnValueStatus

__all__ = ["infer_normal_return_status", "infer_return_value_status"]


class _Exit(Enum):
    'Structural exit kinds observed while walking one function body.'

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
    'Classify normal completion without inferring opaque call behavior.\n\nDecorated functions, generators, context managers, and unsupported control statements remain unknown rather than being treated\nas non-returning.\n\nParameters\n----------\n\nReturns\n-------\nNormalReturnStatus\n    Returns UNKNOWN when the function is decorated, contains a yield, or has exits marked UNKNOWN, BREAK, or CONTINUE. Returns\n    POSSIBLE when the body has a normal or return exit. Otherwise returns PROVEN_ABSENT.'
    if node.decorator_list or _contains_yield(node.body):
        return NormalReturnStatus.UNKNOWN

    exits = _block(node.body)
    if _Exit.NORMAL in exits or exits & _RETURN_EXITS:
        return NormalReturnStatus.POSSIBLE
    if _Exit.UNKNOWN in exits or _Exit.BREAK in exits or _Exit.CONTINUE in exits:
        return NormalReturnStatus.UNKNOWN
    return NormalReturnStatus.PROVEN_ABSENT


def infer_return_value_status(node: ast.FunctionDef | ast.AsyncFunctionDef) -> ReturnValueStatus:
    'Classify value production using the same reachable exits as normal-return analysis.\n\nParameters\n----------'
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
    'Classify the result of one return expression without inferring opaque calls.\n\nParameters\n----------\n\nvalue : ast.expr | None\n    Expression of a return statement, or None for a bare return.'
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
    'Return the possible exits from a sequential statement block.\n\nParameters\n----------\n\nstatements : list[ast.stmt]\n    Accepts a list of AST statements representing a sequential block. Iterates over the statements while the accumulated exit\n    set still contains the normal exit; for each such statement it removes the normal exit and adds the exits produced by\n    processing that statement. Stops iterating once the normal exit is no longer present. Returns the resulting set of exits.'
    exits = {_Exit.NORMAL}
    for statement in statements:
        if _Exit.NORMAL not in exits:
            break
        exits.remove(_Exit.NORMAL)
        exits.update(_statement(statement))
    return exits


def _statement(node: ast.stmt) -> set[_Exit]:  # noqa: C901, PLR0911 - exhaustive AST statement dispatch.
    'Return conservative exits for one statement.\n\nParameters\n----------'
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
    'Keep both branches unless a literal test establishes which one is reachable.\n\nParameters\n----------\n\nReturns\n-------\nset[_Exit]\n    Exit kinds from the selected branch, or both branches when the test is unknown.'
    truth = _constant_truth(node.test)
    if truth is not None:
        return _block(node.body if truth else node.orelse)
    return _block(node.body) | (_block(node.orelse) if node.orelse else {_Exit.NORMAL})


def _while(node: ast.While) -> set[_Exit]:
    'Handle loops only when a literal test proves they execute at least once.\n\nParameters\n----------'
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
    'Include the zero-iteration/exhaustion path for an unknown iterable.\n\nParameters\n----------\n\nnode : ast.For | ast.AsyncFor\n    Accepts an ast.For or ast.AsyncFor node. Computes exits from the loop body and, if present, the orelse block; when orelse\n    is empty, starts with a normal exit. Adds RETURN, RAISE, and UNKNOWN outcomes found in the body, and adds a normal exit if\n    the body contains a BREAK. Returns the resulting set of exits.'
    body_exits = _block(node.body)
    exits = _block(node.orelse) if node.orelse else {_Exit.NORMAL}
    exits.update(body_exits & (_RETURN_EXITS | {_Exit.RAISE, _Exit.UNKNOWN}))
    if _Exit.BREAK in body_exits:
        exits.add(_Exit.NORMAL)
    return exits


def _try(node: ast.Try) -> set[_Exit]:
    "Keep implicit exceptions reachable through handlers and finally blocks.\n\nParameters\n----------\n\nnode : ast.Try\n    Accepts an ast.Try node and returns the set of exit paths reachable from it, treating the try body as possibly raising and\n    including exits from the orelse block when the body can complete normally, from each handler's body, and from the\n    finalbody. When a finally block exists, each original exit is combined with each final exit, keeping the original exit if\n    the final exit is normal and otherwise using the final exit."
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
    'Include fallthrough unless an unguarded irrefutable case is present.\n\nParameters\n----------\n\nReturns\n-------\nset[_Exit]\n    Returns a set of exits collected from every case body in the match statement; if no case is both unguarded and\n    irrefutable, the set also includes the normal fallthrough exit.'
    exits: set[_Exit] = set()
    exhaustive = False
    for case in node.cases:
        exits.update(_block(case.body))
        exhaustive = exhaustive or (case.guard is None and _pattern_is_irrefutable(case.pattern))
    if not exhaustive:
        exits.add(_Exit.NORMAL)
    return exits


def _constant_truth(node: ast.expr) -> bool | None:
    "Return literal truthiness only for immutable constants.\n\nParameters\n----------\n\nnode : ast.expr\n    Returns the boolean truthiness of the constant's value when node is an ast.Constant whose value is a bool, int, float,\n    str, bytes, or None; otherwise returns None."
    if not isinstance(node, ast.Constant) or type(node.value) not in {bool, int, float, str, bytes, type(None)}:
        return None
    return bool(node.value)


class _YieldDetector(ast.NodeVisitor):
    'Find yields in this function without entering nested scopes.'

    found: bool = False

    def visit_Yield(self, _node: ast.Yield) -> None:
        "Marks the detector as having found a yield expression when visiting an ast.Yield node.\n\nParameters\n----------\n\n_node : ast.Yield\n    Accepts an ast.Yield node as a positional or keyword argument. On invocation, sets the detector's found attribute to\n    True."
        self.found = True

    def visit_YieldFrom(self, _node: ast.YieldFrom) -> None:
        'Sets the found flag to True when a yield-from expression is visited by the AST node visitor.\n\nParameters\n----------\n\n_node : ast.YieldFrom\n    Accepts a positional-or-keyword argument named _node annotated as ast.YieldFrom. The method sets the instance\n    attribute found to True.'
        self.found = True

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        "Visits a function definition's decorators, arguments, and return annotation without traversing its body.\n\nParameters\n----------"
        for decorator in node.decorator_list:
            self.visit(decorator)
        self.visit(node.args)
        if node.returns is not None:
            self.visit(node.returns)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        'Handles async function definitions by delegating to the synchronous FunctionDef visitor.\n\nParameters\n----------'
        self.visit_FunctionDef(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        'Visits the arguments node of a lambda expression to continue detection.\n\nParameters\n----------'
        self.visit(node.args)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        'Visits the decorators, base classes, and keywords of a class definition node.\n\nParameters\n----------'
        for expression in (*node.decorator_list, *node.bases, *node.keywords):
            self.visit(expression)


def _contains_yield(statements: list[ast.stmt]) -> bool:
    'Return whether this function body contains a yield in its own scope.\n\nParameters\n----------\n\nstatements : list[ast.stmt]\n    Takes a list of AST statement nodes and returns a boolean indicating whether those statements contain a yield in their own\n    scope, excluding nested scopes.'
    detector = _YieldDetector()
    for statement in statements:
        detector.visit(statement)
    return detector.found


def _pattern_is_irrefutable(pattern: ast.pattern) -> bool:
    'Recognize the simple irrefutable match patterns used to prove exhaustiveness.\n\nParameters\n----------\n\npattern : ast.pattern\n    Accepts an AST pattern node and determines whether it is an irrefutable match pattern. Returns true for a MatchAs node\n    with no sub-pattern, otherwise recurses into a MatchAs sub-pattern; returns true for a MatchStar node; returns true for a\n    MatchOr node if any of its child patterns is irrefutable; returns false for any other pattern.'
    if isinstance(pattern, ast.MatchAs):
        return pattern.pattern is None or _pattern_is_irrefutable(pattern.pattern)
    if isinstance(pattern, ast.MatchStar):
        return True
    if isinstance(pattern, ast.MatchOr):
        return any(_pattern_is_irrefutable(child) for child in pattern.patterns)
    return False
