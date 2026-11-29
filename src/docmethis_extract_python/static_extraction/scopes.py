# Copyright (c) 2026 DocMeThis SAS. All rights reserved.

"""Walk expressions in their defining namespace without entering deferred bodies."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

__all__ = ["definition_expressions", "scope_bindings", "walk_scope"]


def definition_expressions(node: ast.AST, *, include_annotations: bool = True) -> list[ast.AST]:
    """Select defaults, decorators and eager annotations belonging to the enclosing scope.

    Parameters
    ----------
    node : ast.AST
        Function, lambda or class definition whose header is inspected.
    include_annotations : bool = True
        Whether function annotations participate in definition-time evaluation.

    Returns
    -------
    list[ast.AST]
        Enclosing-scope expressions, or an empty list for unsupported node kinds.

    """
    if isinstance(node, ast.ClassDef):
        return [*node.decorator_list, *node.bases, *(keyword.value for keyword in node.keywords)]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        expressions: list[ast.AST] = [*node.args.defaults, *(value for value in node.args.kw_defaults if value is not None)]
        if not isinstance(node, ast.Lambda):
            expressions.extend(node.decorator_list)
            if include_annotations:
                arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, node.args.vararg, node.args.kwarg]
                expressions.extend(argument.annotation for argument in arguments if argument is not None and argument.annotation)
                if node.returns is not None:
                    expressions.append(node.returns)
        return expressions
    return []


def walk_scope(nodes: Iterable[ast.AST], *, include_annotations: bool = True) -> Iterator[ast.AST]:
    """Visit one namespace, including definition headers but excluding inner bodies.

    Parameters
    ----------
    nodes : Iterable[ast.AST]
        Roots belonging to the namespace being inspected.
    include_annotations : bool = True
        Whether annotations are traversed as enclosing-scope expressions.

    Returns
    -------
    Iterator[ast.AST]
        Iterator over nodes in the inspected scope and supported definition headers.

    """
    pending = list(nodes)
    while pending:
        node = pending.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            pending.extend(definition_expressions(node, include_annotations=include_annotations))
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            pending.append(node.generators[0].iter)
            # Comprehension targets are local, but assignment expressions bind outside it.
            pending.extend(child.target for child in ast.walk(node) if isinstance(child, ast.NamedExpr))
        elif isinstance(node, ast.AnnAssign) and not include_annotations:
            pending.append(node.target)
            if node.value is not None:
                pending.append(node.value)
        else:
            pending.extend(ast.iter_child_nodes(node))


def scope_bindings(nodes: Iterable[ast.AST], *, include_annotations: bool = True) -> dict[str, list[ast.AST]]:
    """Index possible writes so a parameter, import or redefinition cannot masquerade as a type.

    Parameters
    ----------
    nodes : Iterable[ast.AST]
        Scope roots whose potential writes are collected.
    include_annotations : bool = True
        Whether annotation expressions participate in the scope traversal.

    Returns
    -------
    dict[str, list[ast.AST]]
        Names mapped to the statements or targets that may bind them.

    """
    bindings: dict[str, list[ast.AST]] = {}
    for node in walk_scope(nodes, include_annotations=include_annotations):
        names: list[str] = []
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names = [node.id]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.arg)):
            names = [node.arg if isinstance(node, ast.arg) else node.name]
        elif isinstance(node, (ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)):
            names = [node.name]
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.asname or alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name is not None:
            names = [node.name]
        elif isinstance(node, ast.MatchMapping) and node.rest is not None:
            names = [node.rest]
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names = node.names
        for name in names:
            bindings.setdefault(name, []).append(node)
    return bindings
