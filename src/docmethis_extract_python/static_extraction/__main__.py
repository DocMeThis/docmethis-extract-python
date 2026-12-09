# Copyright (c) 2026 DocMeThis SAS. All rights reserved.


from __future__ import annotations

import argparse
import copy
import logging
import sys
from dataclasses import replace
from pathlib import Path

from docmethis_extract_python.static_extraction.ast_analysis import extract_module_record
from docmethis_extract_python.static_extraction.ast_inheritance import analyze_inheritance_project
from docmethis_extract_python.static_extraction.ast_metrics import compute_project_percentiles
from docmethis_extract_python.static_extraction.cache import (
    compute_file_hash,
    is_cache_valid,
    load_cache,
    restore_module_from_cache,
    save_cache,
)
from docmethis_extract_python.static_extraction.callgraph_ast import build_callgraph
from docmethis_extract_python.static_extraction.configuration import (
    ConfigurationDocmethis,
    load_configuration,
)
from docmethis_extract_python.static_extraction.dynamic_analysis.coverage import link_call_functions, map_coverage
from docmethis_extract_python.static_extraction.dynamic_analysis.snippets import generate_examples_from_calls
from docmethis_extract_python.static_extraction.dynamic_analysis.test_analysis import link_test_functions
from docmethis_extract_python.static_extraction.dynamic_analysis.test_runner import execute_tests
from docmethis_extract_python.static_extraction.models import CallgraphEdge, ModuleRecord, ProjectRecord
from docmethis_extract_python.static_extraction.project_metadata import extract_metadata
from docmethis_extract_python.static_extraction.quality_report import QualityReport
from docmethis_extract_python.static_extraction.traversal import (
    classify_imports,
    discover_files,
    is_stub_file,
    is_test_file,
    resolve_module_name,
)
from docmethis_extract_python.static_extraction.type_resolution import propagate_exceptions_via_callgraph
from docmethis_extract_python.time import utc_now_iso

logger = logging.getLogger(__name__)


def analyze_project(
    root: Path,
    configuration: ConfigurationDocmethis | None = None,
    *,
    skip_dynamic: bool = False,
    write_cache: bool = True,
    raw_records: list[ModuleRecord] | None = None,
) -> ProjectRecord:
    root = root.resolve()

    if configuration is None:
        configuration = load_configuration(root)

    metadata = extract_metadata(root)
    files = discover_files(root, configuration)

    cache = load_cache(root, configuration) if not configuration.full_reanalysis else {}
    report = QualityReport()
    modules: list[ModuleRecord] = []

    for source_file in files:
        report.analyzed_files += 1

        if is_cache_valid(source_file, cache):
            mapping_key = source_file.as_posix()
            module = restore_module_from_cache(cache[mapping_key])
            report.files_from_cache += 1
        else:
            module_name = resolve_module_name(source_file, root)
            hash_file = compute_file_hash(source_file)
            module = extract_module_record(
                source_file,
                module_name,
                is_stub=is_stub_file(source_file),
                is_test=is_test_file(source_file, root),
                file_hash=hash_file,
                mixin_max_methods=configuration.mixin_max_methods,
            )
            if module is None:
                report.add_error(source_file, "parse_error", "Unable to parse the file.")
                continue

        report.found_functions += len(module.functions)
        report.found_classes += len(module.classes)
        for class_ in module.classes:
            report.found_functions += len(class_.methods)
        modules.append(module)

    if raw_records is not None:
        raw_records.extend(copy.deepcopy(module) for module in modules)

    if write_cache:
        save_cache(root, modules, configuration)

    timestamp = utc_now_iso()

    project_record = ProjectRecord(
        project_root=root,
        project_name=metadata.identifier_name,
        project_version=metadata.version,
        modules=modules,
        quality_report=report,
        analysis_timestamp=timestamp,
    )
    apply_project_passes(project_record, exception_analysis_depth=configuration.exception_analysis_depth)
    if not skip_dynamic:
        link_test_functions(modules)
        result_tests = execute_tests(root)
        map_coverage(result_tests, modules)
        link_call_functions(result_tests.raw_calls, modules)
        generate_examples_from_calls(modules, result_tests.failing_tests)
    return project_record


def apply_project_passes(project_record: ProjectRecord, *, exception_analysis_depth: int = 2) -> dict[str, list[CallgraphEdge]]:
    compute_project_percentiles(project_record)
    analyze_inheritance_project(project_record)
    callgraph = build_callgraph(project_record)
    propagate_exceptions_via_callgraph(project_record, callgraph, max_depth=exception_analysis_depth)
    classify_imports(project_record)
    return callgraph


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Static analysis of a Python project for docmethis.",
    )
    parser.add_argument(
        "root",
        type=Path,
        help="Path to the project root to analyze.",
    )
    parser.add_argument(
        "--full-reanalysis",
        action="store_true",
        default=False,
        help="Force a full reanalysis and ignore the cache.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        default=False,
        help="Enable detailed logging.",
    )
    return parser


def main() -> None:
    parser = _build_argument_parser()
    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level, format="%(levelname)s: %(message)s")

    root = args.root.resolve()

    if not root.is_dir():
        logger.error("Path %s is not a directory.", root)
        sys.exit(1)

    configuration = load_configuration(root)
    if args.full_reanalysis:
        # Use replace() instead of rebuilding fields: --full-reanalysis overrides
        # one setting while preserving every other [tool.docmethis] field,
        # including fields added after this line was written.
        configuration = replace(configuration, full_reanalysis=True)

    outcome = analyze_project(root, configuration)

    report = outcome.quality_report
    if report is not None:
        sys.stdout.write(report.generate_summary() + "\n")


if __name__ == "__main__":
    main()
