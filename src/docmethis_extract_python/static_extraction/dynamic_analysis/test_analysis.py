# Copyright (c) 2026 DocMeThis SAS. All rights reserved.


from __future__ import annotations

import ast
import logging
from dataclasses import dataclass, field

from docmethis_extract_python.static_extraction.ast_parser import parse_file_with_lines
from docmethis_extract_python.static_extraction.models import (
    MISSING_VALUE,
    Confidence,
    FunctionRecord,
    ImportRecord,
    ModuleRecord,
    Parameter,
    ParameterType,
    TestCoverage,
    TestReference,
    Visibility,
    iter_functions,
    name_simple,
)

logger = logging.getLogger(__name__)

__all__ = ["link_test_functions"]

# Parameter kinds that do not consume a call argument.
_VARIADIC_KINDS: frozenset[ParameterType] = frozenset({ParameterType.VAR_POSITIONAL, ParameterType.VAR_KEYWORD})
_IMPLICIT_PARAMETERS: frozenset[str] = frozenset({"self", "cls"})


# ---------------------------------------------------------------------------
# Disambiguation helpers
# ---------------------------------------------------------------------------


def _call_argument_count(call_node: ast.Call) -> int | None:
    if any(isinstance(arg, ast.Starred) for arg in call_node.args):
        return None
    if any(kw.arg is None for kw in call_node.keywords):
        return None
    return len(call_node.args) + len(call_node.keywords)


def _effective_parameters(fn: FunctionRecord) -> list[Parameter] | None:
    if fn.signature is None:
        return None
    return [p for p in fn.signature.parameters if p.kind not in _VARIADIC_KINDS and p.name not in _IMPLICIT_PARAMETERS]


def _count_non_variadic_parameters(fn: FunctionRecord) -> int | None:
    params = _effective_parameters(fn)
    return None if params is None else len(params)


def _count_required_parameters(fn: FunctionRecord) -> int | None:
    params = _effective_parameters(fn)
    return None if params is None else sum(p.default_value == MISSING_VALUE for p in params)


def _is_variadic(fn: FunctionRecord) -> bool:
    return fn.signature is not None and any(p.kind in _VARIADIC_KINDS for p in fn.signature.parameters)


def _common_prefix_length(module_a: str, module_b: str) -> int:
    length = 0
    for x, y in zip(module_a.split("."), module_b.split("."), strict=False):
        if x != y:
            break
        length += 1
    return length


def _arity_compatible(fn: FunctionRecord, n_args: int) -> bool:
    required = _count_required_parameters(fn)
    maximum = _count_non_variadic_parameters(fn)
    if required is None or maximum is None:
        return False
    return required <= n_args and (_is_variadic(fn) or n_args <= maximum)


# ---------------------------------------------------------------------------
# Production index
# ---------------------------------------------------------------------------


@dataclass
class _IndexProduction:

    by_full_key: dict[str, FunctionRecord] = field(default_factory=dict)
    # "module_name.qualified_name" -> FunctionRecord

    by_simple_name: dict[str, list[FunctionRecord]] = field(default_factory=dict)
    # Last qualified_name component -> [FunctionRecord].

    @staticmethod
    def _in_module(fn: FunctionRecord, prefix: str) -> bool:
        return fn.parent_module == prefix or fn.parent_module.startswith(prefix + ".")

    @staticmethod
    def _resolve_contextually(
        candidates: list[FunctionRecord],
        analysis_context: str,
        test_module: str,
        n_args: int | None = None,
    ) -> FunctionRecord | None:
        remaining = list(candidates)

        # Criterion 1 - candidate parent_module equals or prefixes test_module.
        filtered = [fn for fn in remaining if fn.parent_module == test_module or test_module.startswith(fn.parent_module + ".")]
        if len(filtered) == 1:
            return filtered[0]
        if filtered:
            remaining = filtered

        # Criterion 2 - arity compatibility (known n_args).
        if n_args is not None:
            filtered = [fn for fn in remaining if _arity_compatible(fn, n_args)]
            if len(filtered) == 1:
                return filtered[0]
            if filtered:
                remaining = filtered

        # Criterion 3 - only public candidate.
        public_candidates = [fn for fn in remaining if fn.visibility == Visibility.PUBLIC]
        if len(public_candidates) == 1:
            return public_candidates[0]
        if public_candidates:
            remaining = public_candidates

        # Criterion 4 - module proximity: longest common prefix.
        max_prefix = max(_common_prefix_length(fn.parent_module, test_module) for fn in remaining)
        filtered = [fn for fn in remaining if _common_prefix_length(fn.parent_module, test_module) == max_prefix]
        if len(filtered) == 1:
            return filtered[0]

        logger.warning(
            "Ambiguous resolution for %r: %d candidates after disambiguation; ignored",
            analysis_context,
            len(filtered),
        )
        return None

    @staticmethod
    def _resolve_unique(
        candidates: list[FunctionRecord],
        analysis_context: str,
        test_module: str = "",
        n_args: int | None = None,
    ) -> FunctionRecord | None:
        if len(candidates) > 1:
            if test_module:
                return _IndexProduction._resolve_contextually(candidates, analysis_context, test_module, n_args)
            logger.warning("Ambiguous resolution for %r: %d candidates; ignored", analysis_context, len(candidates))
            return None
        return candidates[0] if candidates else None

    def find_by_direct_target(
        self,
        target_symbol: str,
        test_module: str = "",
        n_args: int | None = None,
    ) -> FunctionRecord | None:
        if target_symbol in self.by_full_key:
            return self.by_full_key[target_symbol]
        parts = target_symbol.rsplit(".", 1)
        if len(parts) != 2:  # noqa: PLR2004
            return None
        package, identifier_name = parts
        candidates = [fn for fn in self.by_simple_name.get(identifier_name, []) if self._in_module(fn, package)]
        return self._resolve_unique(candidates, target_symbol, test_module, n_args)

    def find_by_unique_simple_name(
        self,
        identifier_name: str,
        test_module: str = "",
        n_args: int | None = None,
    ) -> FunctionRecord | None:
        return self._resolve_unique(self.by_simple_name.get(identifier_name, []), identifier_name, test_module, n_args)

    def find_in_module(
        self,
        module_prefix: str,
        identifier_name: str,
        test_module: str = "",
        n_args: int | None = None,
    ) -> FunctionRecord | None:
        candidates = [fn for fn in self.by_simple_name.get(identifier_name, []) if self._in_module(fn, module_prefix)]
        return self._resolve_unique(candidates, f"{module_prefix}.{identifier_name}", test_module, n_args)

    def find_method(
        self,
        module_prefix: str,
        cls_name: str,
        method_name: str,
        test_module: str = "",
        n_args: int | None = None,
    ) -> FunctionRecord | None:
        key_qname = f"{cls_name}.{method_name}"
        candidates = [
            fn
            for fn in self.by_simple_name.get(method_name, [])
            if fn.qualified_name == key_qname and self._in_module(fn, module_prefix)
        ]
        return self._resolve_unique(candidates, f"{module_prefix}.{key_qname}", test_module, n_args)


def _build_index_production(modules: list[ModuleRecord]) -> _IndexProduction:
    index = _IndexProduction()
    modules_prod = [m for m in modules if not m.is_test and not m.is_stub]
    for fn in iter_functions(modules_prod):
        _indexer_function(fn, fn.parent_module, index)
    return index


def _indexer_function(fn: FunctionRecord, module_name: str, index: _IndexProduction) -> None:
    mapping_key = f"{module_name}.{fn.qualified_name}"
    index.by_full_key[mapping_key] = fn
    index.by_simple_name.setdefault(name_simple(fn.qualified_name), []).append(fn)


# ---------------------------------------------------------------------------
# Alias resolution
# ---------------------------------------------------------------------------


def _build_alias_maps(
    imports: list[ImportRecord],
) -> tuple[dict[str, str], dict[str, str]]:
    direct_aliases: dict[str, str] = {}
    module_aliases: dict[str, str] = {}
    for imp in imports:
        if imp.type_checking_only:
            continue
        if imp.name is None:
            local = imp.alias or imp.module.split(".")[-1]
            module_aliases[local] = imp.module
        else:
            local = imp.alias or imp.name
            direct_aliases[local] = f"{imp.module}.{imp.name}"
    return direct_aliases, module_aliases


# ---------------------------------------------------------------------------
# Collect calls in a test body
# ---------------------------------------------------------------------------


class _CallCollector(ast.NodeVisitor):

    def __init__(self) -> None:
        self.calls: list[ast.Call] = []

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append(node)
        self.generic_visit(node)


# ---------------------------------------------------------------------------
# Test-framework detection
# ---------------------------------------------------------------------------


def _is_unittest_class(node: ast.ClassDef) -> bool:
    return any("TestCase" in ast.unparse(base) for base in node.bases)


def _detect_framework(node: ast.ClassDef | None, imports: list[ImportRecord]) -> str:
    if node is not None and _is_unittest_class(node):
        return "unittest"
    if any(imp.module == "pytest" or imp.module.startswith("pytest.") for imp in imports):
        return "pytest"
    return "unknown"


# ---------------------------------------------------------------------------
# Main visitor
# ---------------------------------------------------------------------------


class _TestLinksVisitor(ast.NodeVisitor):

    def __init__(
        self,
        module_record: ModuleRecord,
        index: _IndexProduction,
    ) -> None:
        self._module = module_record
        self._index = index
        self._direct_aliases, self._module_aliases = _build_alias_maps(module_record.imports)
        self._class_stack: list[tuple[str, str]] = []  # (class_name, framework)
        self.links: list[tuple[str, TestReference]] = []  # (production function key, reference)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        framework = _detect_framework(node, self._module.imports)
        self._class_stack.append((node.name, framework))
        self.generic_visit(node)
        self._class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._process_function_node(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._process_function_node(node)

    def _process_function_node(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if not node.name.startswith("test"):
            self.generic_visit(node)
            return

        if self._class_stack:
            cls_name, framework = self._class_stack[-1]
            test_qname = f"{cls_name}.{node.name}"
        else:
            framework = _detect_framework(None, self._module.imports)
            test_qname = node.name

        collector = _CallCollector()
        for stmt in node.body:
            collector.visit(stmt)

        for call_node in collector.calls:
            fn = self._resolve_call(call_node)
            if fn is None:
                continue
            ref = TestReference(
                test_qualified_name=test_qname,
                test_module=self._module.module_name,
                test_file=self._module.file_path,
                test_line=node.lineno,
                framework=framework,
                call_line=call_node.lineno,
            )
            fn_key = f"{fn.parent_module}.{fn.qualified_name}"
            self.links.append((fn_key, ref))

    def _resolve_call(self, call_node: ast.Call) -> FunctionRecord | None:
        test_module = self._module.module_name
        n_args = _call_argument_count(call_node)
        func = call_node.func
        if isinstance(func, ast.Name):
            return self._resolve_name(func.id, test_module, n_args)
        if isinstance(func, ast.Attribute):
            return self._resolve_attribute(func, test_module, n_args)
        return None

    def _resolve_name(self, identifier_name: str, test_module: str, n_args: int | None) -> FunctionRecord | None:
        if identifier_name in self._direct_aliases:
            return self._index.find_by_direct_target(self._direct_aliases[identifier_name], test_module, n_args)
        return self._index.find_by_unique_simple_name(identifier_name, test_module, n_args)

    def _resolve_attribute(self, attr_node: ast.Attribute, test_module: str, n_args: int | None) -> FunctionRecord | None:
        item_value = attr_node.value
        attr = attr_node.attr

        if isinstance(item_value, ast.Name) and item_value.id in self._module_aliases:
            module = self._module_aliases[item_value.id]
            return self._index.find_in_module(module, attr, test_module, n_args)

        if (
            isinstance(item_value, ast.Attribute)
            and isinstance(item_value.value, ast.Name)
            and item_value.value.id in self._module_aliases
        ):
            module = self._module_aliases[item_value.value.id]
            return self._index.find_method(module, item_value.attr, attr, test_module, n_args)

        return None


# ---------------------------------------------------------------------------
# Enrich FunctionRecords
# ---------------------------------------------------------------------------


def _populate_test_coverage(
    fn: FunctionRecord,
    module_name: str,
    links: dict[str, list[TestReference]],
) -> None:
    fn_key = f"{module_name}.{fn.qualified_name}"
    raw_references = links.get(fn_key, [])

    if not raw_references:
        fn.test_coverage = TestCoverage()
        fn.test_coverage_confidence = Confidence.ABSENT
        return

    seen: set[tuple[str, str]] = set()
    unique_references: list[TestReference] = []
    for ref in raw_references:
        mapping_key = (ref.test_qualified_name, ref.test_module)
        if mapping_key not in seen:
            seen.add(mapping_key)
            unique_references.append(ref)

    fn.test_coverage = TestCoverage(
        test_references=unique_references,
        is_directly_tested=True,
        test_count=len(unique_references),
    )
    fn.test_coverage_confidence = Confidence.INFERRED_HIGH


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def link_test_functions(modules: list[ModuleRecord]) -> None:
    index = _build_index_production(modules)
    links: dict[str, list[TestReference]] = {}

    for module in modules:
        if not module.is_test:
            continue
        outcome = parse_file_with_lines(module.file_path)
        if outcome is None:
            logger.warning("Unable to reparse test file: %s", module.file_path)
            continue
        tree, _ = outcome
        visitor = _TestLinksVisitor(module, index)
        visitor.visit(tree)
        for fn_key, ref in visitor.links:
            links.setdefault(fn_key, []).append(ref)

    modules_prod = [m for m in modules if not m.is_test and not m.is_stub]
    for fn in iter_functions(modules_prod):
        _populate_test_coverage(fn, fn.parent_module, links)
