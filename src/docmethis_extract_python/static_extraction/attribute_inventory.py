# Copyright (c) 2026 DocMeThis SAS. All rights reserved.

"""Conservative local and inherited member inventories for negative existence checks."""

from __future__ import annotations

import ast

from docmethis_extract_python.static_extraction.models import ClassBinding, ClassRecord
from docmethis_extract_python.static_extraction.scopes import definition_expressions, walk_scope

__all__ = ["complete_attribute_inventories", "infer_attribute_inventory", "infer_class_bindings"]

_DYNAMIC_METHODS = frozenset({"__getattr__", "__getattribute__", "__setattr__", "__init_subclass__"})
_DYNAMIC_NAMESPACES = frozenset({"exec", "eval", "locals", "globals", "vars"})
_IMPLICIT_ATTRIBUTES = (
    frozenset(vars(object))
    | frozenset(vars(type))
    | {
        "__dict__",
        "__weakref__",
        "__module__",
        "__doc__",
        "__annotations__",
        "__type_params__",
        "__static_attributes__",
        "__firstlineno__",
    }
)


class _ReceiverMembers(ast.NodeVisitor):
    """Collect possible receiver members while rejecting escaped receivers and dynamic namespaces.

    Parameters
    ----------
    receiver : str | None
        Method receiver name, or None for a static method.
    class_name : str
        Class name whose direct member references belong to this inventory.

    Attributes
    ----------
    receivers : set[str]
        Names treated as references to the receiver or class.
    names : set[str]
        Possible members observed through those names.
    complete : bool
        Whether the inspected statements still permit a closed inventory.

    """

    def __init__(self, receiver: str | None, class_name: str) -> None:
        """Start a closed inventory for one method receiver.

        Parameters
        ----------
        receiver : str | None
            Method receiver name, or None for a static method.
        class_name : str
            Class name to recognize alongside the receiver.

        """
        self.receivers = {class_name} | ({receiver} if receiver is not None else set())
        self.names: set[str] = set()
        self.complete = True

    def visit_Name(self, node: ast.Name) -> None:
        """Mark escaped receivers and dynamic namespace references as incomplete.

        Parameters
        ----------
        node : ast.Name
            Name reference to inspect.

        """
        if node.id in self.receivers or node.id in _DYNAMIC_NAMESPACES:
            self.complete = False

    def visit_Attribute(self, node: ast.Attribute) -> None:
        """Keep references and writes; dictionary and class-object access remain opaque.

        Parameters
        ----------
        node : ast.Attribute
            Attribute access to collect or traverse.

        """
        if isinstance(node.value, ast.Name) and node.value.id in self.receivers:
            if node.attr in {"__dict__", "__class__"}:
                self.complete = False
            else:
                self.names.add(node.attr)
            return
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        """Keep nested functions separate and mark captured receiver access as unknown.

        Parameters
        ----------
        node : ast.FunctionDef | ast.AsyncFunctionDef
            Nested function definition to inspect for captures.

        """
        if any(isinstance(child, ast.Name) and child.id in self.receivers | _DYNAMIC_NAMESPACES for child in ast.walk(node)):
            self.complete = False

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Keep async nested functions in their own scope.

        Parameters
        ----------
        node : ast.AsyncFunctionDef
            Nested async function definition to inspect for captures.

        """
        self.visit_FunctionDef(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Keep nested class receivers separate and mark possible captures as unknown.

        Parameters
        ----------
        node : ast.ClassDef
            Nested class definition to inspect for captures.

        """
        if any(isinstance(child, ast.Name) and child.id in self.receivers | _DYNAMIC_NAMESPACES for child in ast.walk(node)):
            self.complete = False


def _slot_names(value: ast.expr | None) -> set[str] | None:
    """Read literal slot names without evaluating project expressions.

    Parameters
    ----------
    value : ast.expr | None
        Slots expression, or None when no value is available.

    Returns
    -------
    set[str] | None
        Literal slot names, or None for an unsupported expression or slot value.

    """
    if value is None:
        return None
    try:
        slots = ast.literal_eval(value)
    except (ValueError, TypeError, SyntaxError, RecursionError):
        return None
    if isinstance(slots, str):
        return {slots}
    if isinstance(slots, (list, tuple, set, dict)) and all(isinstance(name, str) for name in slots):
        return set(slots)
    return None


def _assignment_names(statement: ast.Assign | ast.AnnAssign | ast.AugAssign) -> set[str] | None:
    """Collect only direct namespace writes, excluding attribute and subscript targets.

    Parameters
    ----------
    statement : ast.Assign | ast.AnnAssign | ast.AugAssign
        Assignment whose targets are inspected.

    Returns
    -------
    set[str] | None
        Directly bound names, or None when a target uses an attribute or subscript.

    """
    targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
    if any(isinstance(child, (ast.Attribute, ast.Subscript)) for target in targets for child in ast.walk(target)):
        return None
    return {
        child.id
        for target in targets
        for child in ast.walk(target)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
    }


def _assignment_inventory(statement: ast.Assign | ast.AnnAssign | ast.AugAssign) -> set[str] | None:
    """Collect class bindings only when values cannot introduce opaque descriptors.

    Parameters
    ----------
    statement : ast.Assign | ast.AnnAssign | ast.AugAssign
        Class assignment or annotation to inspect.

    Returns
    -------
    set[str] | None
        Possible bound members, including literal slots, or None for unsupported targets or values.

    """
    if statement.value is not None:
        try:
            ast.literal_eval(statement.value)
        except (ValueError, TypeError, SyntaxError, RecursionError):
            return None
    bound = _assignment_names(statement)
    if bound is None:
        return None
    if "__slots__" in bound:
        slots = _slot_names(statement.value)
        if slots is None:
            return None
        bound.update(slots)
    return bound


def _dynamic_definition_namespace(node: ast.AST, *, future_annotations: bool) -> bool:
    """Inspect definition-time expressions in the enclosing namespace, not the method receiver scope.

    Parameters
    ----------
    node : ast.AST
        Definition or annotation whose enclosing-scope expressions are inspected.
    future_annotations : bool
        Whether annotations are deferred strings and should be excluded from evaluation effects.

    Returns
    -------
    bool
        Whether the expressions contain an assignment expression or dynamic namespace reference.

    """
    expressions = definition_expressions(node, include_annotations=not future_annotations)
    if isinstance(node, ast.AnnAssign) and not future_annotations:
        expressions.append(node.annotation)
    return any(
        isinstance(child, ast.NamedExpr) or (isinstance(child, ast.Name) and child.id in _DYNAMIC_NAMESPACES)
        for child in walk_scope(expressions, include_annotations=not future_annotations)
    )


def infer_class_bindings(node: ast.ClassDef, *, future_annotations: bool = False) -> list[ClassBinding] | None:
    """Keep namespace replacements separate from the complete list of lexical method definitions.

    Parameters
    ----------
    node : ast.ClassDef
        Class body to inspect without executing its definitions.
    future_annotations : bool = False
        Whether annotations are deferred strings rather than definition-time expressions.

    Returns
    -------
    list[ClassBinding] | None
        Ordered non-method writes, or None when dynamic or unsupported statements prevent a complete sequence.

    """
    bindings: list[ClassBinding] = []
    for statement in node.body:
        if _dynamic_definition_namespace(statement, future_annotations=future_annotations):
            return None
        if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            if isinstance(statement, ast.AnnAssign) and statement.value is None:
                continue
            names = _assignment_names(statement)
            if names is None:
                return None
            opaque = isinstance(statement, ast.AugAssign) or _assignment_inventory(statement) is None
            bindings.extend(ClassBinding(name, statement.lineno, is_opaque=opaque) for name in sorted(names))
        elif isinstance(statement, ast.ClassDef):
            bindings.append(ClassBinding(statement.name, statement.lineno, is_opaque=True))
        elif not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Pass)) and not (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            return None
    return bindings


def _method_inventory(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    class_name: str,
    properties: set[str],
    native_decorators: set[str],
) -> set[str] | None:
    """Reject unknown descriptors and collect member references in one method scope.

    Parameters
    ----------
    node : ast.FunctionDef | ast.AsyncFunctionDef
        Method definition whose decorators and body are inspected.
    class_name : str
        Class name recognized alongside the method receiver.
    properties : set[str]
        Property bindings available to accessor decorators.
    native_decorators : set[str]
        Unshadowed native member decorators available in the enclosing scope.

    Returns
    -------
    set[str] | None
        Method name and possible receiver members, or None for an opaque descriptor or incomplete body.

    """
    if node.name in _DYNAMIC_METHODS:
        return None
    for decorator in node.decorator_list:
        known = isinstance(decorator, ast.Name) and decorator.id in native_decorators
        property_access = (
            isinstance(decorator, ast.Attribute)
            and decorator.attr in {"getter", "setter", "deleter"}
            and isinstance(decorator.value, ast.Name)
            and decorator.value.id in properties
        )
        if not known and not property_access:
            return None
    arguments = node.args.posonlyargs + node.args.args
    static = any(isinstance(decorator, ast.Name) and decorator.id == "staticmethod" for decorator in node.decorator_list)
    visitor = _ReceiverMembers(arguments[0].arg if arguments and not static else None, class_name)
    for child in node.body:
        visitor.visit(child)
    return {node.name, *visitor.names} if visitor.complete else None


def infer_attribute_inventory(
    node: ast.ClassDef, record: ClassRecord, *, module_bound_names: set[str], future_annotations: bool = False
) -> list[str] | None:
    """Return a local member over-approximation only when its supported bindings are complete.

    Parameters
    ----------
    node : ast.ClassDef
        Class AST, never executed or imported.
    record : ClassRecord
        Raw class and instance attribute lists already extracted for this class.
    module_bound_names : set[str]
        Global bindings that can shadow built-in member decorators.
    future_annotations : bool = False
        Whether annotations are deferred strings rather than definition-time expressions.

    Returns
    -------
    list[str] | None
        Sorted possible member names, or None when dynamic or unsupported bindings prevent absence checks.

    """
    if (
        node.decorator_list
        or node.keywords
        or any(_dynamic_definition_namespace(statement, future_annotations=future_annotations) for statement in node.body)
    ):
        return None
    names = set(record.class_attributes) | set(record.instance_attributes)
    class_bindings = set(record.class_attributes)
    properties: set[str] = set()
    for statement in node.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            native_decorators = {"property", "classmethod", "staticmethod"} - module_bound_names - class_bindings
            members = _method_inventory(statement, node.name, properties, native_decorators)
            if members is None:
                return None
            names.update(members)
            class_bindings.add(statement.name)
            if any(isinstance(decorator, ast.Name) and decorator.id == "property" for decorator in statement.decorator_list):
                properties.add(statement.name)
        elif isinstance(statement, ast.ClassDef):
            names.add(statement.name)
            class_bindings.add(statement.name)
        elif isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            bound = _assignment_inventory(statement)
            if bound is None:
                return None
            names.update(bound)
            class_bindings.update(bound)
        elif isinstance(statement, ast.Pass) or (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            continue
        else:
            # ponytail: compound class bodies stay incomplete; add binding analysis if coverage requires it.
            return None
    return sorted(names)


def complete_attribute_inventories(classes: dict[str, ClassRecord]) -> None:
    """Recompute effective inventories from raw local facts and the resolved project MRO.

    Parameters
    ----------
    classes : dict[str, ClassRecord]
        Existing inheritance index, including all project classes regardless of emission filters.

    """
    for record in classes.values():
        record.effective_attribute_inventory = None
        if record.attribute_inventory is None or record.hierarchy is None or not record.hierarchy.mro_list:
            continue
        names = set(_IMPLICIT_ATTRIBUTES)
        for ancestor_name in record.hierarchy.mro_list:
            if ancestor_name == "object":
                continue
            ancestor = classes.get(ancestor_name)
            if ancestor is None or ancestor.attribute_inventory is None:
                break
            names.update(ancestor.attribute_inventory)
        else:
            record.effective_attribute_inventory = sorted(names)
