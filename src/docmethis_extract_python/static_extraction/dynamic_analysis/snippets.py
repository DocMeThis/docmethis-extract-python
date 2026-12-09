# Copyright (c) 2026 DocMeThis SAS. All rights reserved.


from __future__ import annotations

import logging
from typing import Any

from docmethis_extract_python.static_extraction.models import (
    Confidence,
    FunctionRecord,
    ModuleRecord,
    TestCall,
    UsageExample,
    iter_functions,
    name_simple,
)

__all__ = ["generate_examples_from_calls"]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Quality filter
# ---------------------------------------------------------------------------


def _is_simple_value(item_value: object) -> bool:
    if isinstance(item_value, bool | int | float | type(None)):
        return True

    if isinstance(item_value, str):
        # Exclude object reprs ("MyObj(x=1)") and sentinels ("<non_serializable>").
        return not item_value.startswith("<") and "(" not in item_value

    if isinstance(item_value, list):
        return all(_is_simple_value(v) for v in item_value)

    if isinstance(item_value, dict):
        return all(_is_simple_value(k) and _is_simple_value(v) for k, v in item_value.items())

    return False


def _is_eligible_call(invocation: TestCall, exclude_failed_tests: list[str]) -> bool:
    if invocation.test_source in exclude_failed_tests:
        return False

    if invocation.exception is not None:
        return False

    if invocation.result == "<non_serializable>":
        return False

    return all(_is_simple_value(v) for v in invocation.args.values())


# ---------------------------------------------------------------------------
# Snippet-part constructors
# ---------------------------------------------------------------------------


def _generate_setup(fn: FunctionRecord) -> str:
    if fn.parent_class:
        return f"from {fn.parent_module} import {fn.parent_class}"
    name_short = name_simple(fn.qualified_name)
    return f"from {fn.parent_module} import {name_short}"


def _generate_call(name_short: str, args: dict[str, Any]) -> str:
    return f"{name_short}({', '.join(repr(v) for v in args.values())})"


def _format_result(result: object) -> str:
    return repr(result)


def _choose_format(result_str: str) -> str:
    return "doctest" if "\n" not in result_str else "raw"


# ---------------------------------------------------------------------------
# Build a UsageExample
# ---------------------------------------------------------------------------


def _build_example(invocation: TestCall, fn: FunctionRecord, exclude_failed_tests: list[str]) -> UsageExample | None:
    if not _is_eligible_call(invocation, exclude_failed_tests):
        return None

    name_short = name_simple(fn.qualified_name)
    setup = _generate_setup(fn)
    call = _generate_call(name_short, invocation.args)
    result_str = _format_result(invocation.result)
    fmt = _choose_format(result_str)

    return UsageExample(
        function=fn.qualified_name,
        test_source=invocation.test_source,
        setup=setup,
        call=call,
        result=result_str,
        provenance="test",
        confidence="high",
        format=fmt,
        contradiction_suspected=False,
    )


# ---------------------------------------------------------------------------
# Contradiction detection
# ---------------------------------------------------------------------------


def _detect_contradictions(examples: list[UsageExample]) -> None:
    by_call: dict[str, set[str]] = {}
    for example in examples:
        by_call.setdefault(example.call, set()).add(example.result)

    for example in examples:
        if len(by_call.get(example.call, set())) > 1:
            example.contradiction_suspected = True


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _process_function(fn: FunctionRecord, exclude_failed_tests: list[str]) -> None:
    if fn.test_coverage is None or not fn.test_coverage.calls:
        return

    examples: list[UsageExample] = []
    for invocation in fn.test_coverage.calls:
        example = _build_example(invocation, fn, exclude_failed_tests)
        if example is not None:
            examples.append(example)

    if not examples:
        return

    _detect_contradictions(examples)
    fn.examples = examples
    fn.examples_confidence = Confidence.INFERRED_HIGH
    logger.debug("snippets - generated %d example(s) for %s", len(examples), fn.qualified_name)


def generate_examples_from_calls(
    modules: list[ModuleRecord],
    exclude_failed_tests: list[str],
) -> None:
    modules_prod = [m for m in modules if not m.is_test and not m.is_stub]
    for fn in iter_functions(modules_prod):
        _process_function(fn, exclude_failed_tests)
