# Copyright (c) 2026 DocMeThis SAS. All rights reserved.

'Generate example snippets from collected TestCalls (it.9 phase 3).\n\nTransform TestCalls (phase 2) into UsageExamples (doctest or raw format) after\nquality filtering: simple arguments, serializable result, and passing test.\nDetect contradictions (same call, different results).'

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
    'Return True when a value is a simple literal usable in a snippet.\n\nA value is simple when it is a JSON primitive (int, float, bool, None), a string without parentheses/angle brackets (which\nsuggest a complex object repr()), or a homogeneous collection of simple values.\n\nParameters\n----------\n\nitem_value : object\n    The value to check for simple-literal eligibility.'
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
    'Return True when a call can produce a quality example.\n\nConditions:\n- The source test did not fail.\n- The function did not raise an exception.\n- The result is serializable.\n- All arguments are simple literals.\n\nParameters\n----------\n\ninvocation : TestCall\n    The invocation to evaluate for eligibility, containing the test source, exception, result, and arguments.'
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
    'Return the minimal import needed to reproduce the example in isolation.\n\nParameters\n----------'
    if fn.parent_class:
        return f"from {fn.parent_module} import {fn.parent_class}"
    name_short = name_simple(fn.qualified_name)
    return f"from {fn.parent_module} import {name_short}"


def _generate_call(name_short: str, args: dict[str, Any]) -> str:
    'Return the call expression as valid Python source.\n\nParameters\n----------\n\nname_short : str\n    The short name of the callable to appear as the function name in the generated call expression.'
    return f"{name_short}({', '.join(repr(v) for v in args.values())})"


def _format_result(result: object) -> str:
    'Return the return value as valid Python source.\n\nParameters\n----------\n\nresult : object\n    The object to be formatted as a valid Python source representation.\n\nReturns\n-------\nstr\n    A string containing the Python source representation of the input result, produced by repr().'
    return repr(result)


def _choose_format(result_str: str) -> str:
    "Return 'doctest' when the result fits on one line, otherwise 'raw'.\n\nParameters\n----------"
    return "doctest" if "\n" not in result_str else "raw"


# ---------------------------------------------------------------------------
# Build a UsageExample
# ---------------------------------------------------------------------------


def _build_example(invocation: TestCall, fn: FunctionRecord, exclude_failed_tests: list[str]) -> UsageExample | None:
    'Try to build a UsageExample from a TestCall.\n\nReturn None when the call fails the quality filter.\n\nParameters\n----------\n\ninvocation : TestCall\n    The TestCall to convert into a UsageExample.'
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
    'Mark contradiction_suspected=True when identical calls have different results.\n\nParameters\n----------'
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
    "Processes a function's test coverage to generate usage examples, filtering failed tests and detecting contradictions.\n\nParameters\n----------\n\nfn : FunctionRecord\n    The function record to process, whose test coverage calls are used to generate usage examples and whose examples are\n    updated in place."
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
    'Generate UsageExamples from TestCalls and attach them to FunctionRecords.\n\nFor each production FunctionRecord with TestCalls, apply the quality filter\nand generate doctest or raw UsageExamples. Detect contradictions between\nexamples for the same function. Mutate FunctionRecords in place.\n\nParameters\n----------\n\nexclude_failed_tests : list[str]\n    Node ids of failed tests (from ExecutionResult.failing_tests).\n    Calls from those tests are excluded.'
    modules_prod = [m for m in modules if not m.is_test and not m.is_stub]
    for fn in iter_functions(modules_prod):
        _process_function(fn, exclude_failed_tests)
