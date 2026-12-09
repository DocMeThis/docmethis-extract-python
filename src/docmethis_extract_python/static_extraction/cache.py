# Copyright (c) 2026 DocMeThis SAS. All rights reserved.


from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from docmethis_extract_python.static_extraction.models import (
    ModuleRecord,
    _convert_for_json,
    deserialize_module_record,
)

if TYPE_CHECKING:
    from pathlib import Path

    from docmethis_extract_python.static_extraction.configuration import ConfigurationDocmethis

logger = logging.getLogger(__name__)

CACHE_FILE_NAME = ".docmethis_cache.json"

# Serialized schema version. Increment when a field or its inference is added,
# removed, or redefined in ModuleRecord/ClassRecord/FunctionRecord. Otherwise an entry written
# by an older version reloads with defaults for new fields (for example,
# has_overloads=False in a pre-it.10 cache) without reporting an error.
CACHE_SCHEMA_VERSION = 11

# ConfigurationDocmethis fields that change a ModuleRecord for identical source.
# They are part of the fingerprint, so changing them must invalidate the cache.
# `exclude_patterns` is absent: it filters analyzed files without changing a file
# record. `full_reanalysis` already bypasses the cache.
# Consistency is checked by test_cache.py::test_cache_fingerprint_covers_extraction_fields.
EXTRACTION_CONFIG_FIELDS: tuple[str, ...] = ("mixin_max_methods",)


def compute_file_hash(source_path: Path) -> str:
    return hashlib.sha256(source_path.read_bytes()).hexdigest()


def cache_fingerprint(configuration: ConfigurationDocmethis) -> dict[str, Any]:
    return {
        "version_schema": CACHE_SCHEMA_VERSION,
        "config": {identifier_name: getattr(configuration, identifier_name) for identifier_name in EXTRACTION_CONFIG_FIELDS},
    }


def load_cache(root_project: Path, configuration: ConfigurationDocmethis) -> dict[str, dict[str, Any]]:
    path_cache = root_project / CACHE_FILE_NAME

    if not path_cache.is_file():
        logger.debug("No cache found in %s - full analysis.", root_project)
        return {}

    try:
        payload = path_cache.read_text(encoding="utf-8")
        data = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError):
        logger.warning("Invalid cache in %s - ignored.", path_cache)
        return {}

    if not isinstance(data, dict):
        logger.warning("Corrupted cache in %s - ignored.", path_cache)
        return {}

    # A cache written before fingerprints were introduced has no key. Treat it as
    # a fingerprint mismatch and reanalyze it.
    expected_fingerprint = cache_fingerprint(configuration)
    if data.get("empreinte") != expected_fingerprint:
        logger.info(
            "Cache for %s has a different fingerprint (%r != %r) - full reanalysis.",
            root_project,
            data.get("empreinte"),
            expected_fingerprint,
        )
        return {}

    modules = data.get("modules", {})
    if not isinstance(modules, dict):
        logger.warning("Corrupted cache in %s - ignored.", path_cache)
        return {}

    logger.info("Cache loaded: %d entry/entries.", len(modules))
    return modules


def save_cache(root_project: Path, modules: list[ModuleRecord], configuration: ConfigurationDocmethis) -> None:
    entries: dict[str, Any] = {}
    for module in modules:
        mapping_key = module.file_path.as_posix()
        entries[mapping_key] = asdict(module)

    cache = {"empreinte": cache_fingerprint(configuration), "modules": entries}

    path_cache = root_project / CACHE_FILE_NAME
    path_cache.write_text(
        json.dumps(cache, default=_convert_for_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info("Cache saved: %d module(s).", len(modules))


def is_cache_valid(source_path: Path, cache: dict[str, dict[str, Any]]) -> bool:
    mapping_key = source_path.as_posix()
    if mapping_key not in cache:
        return False

    current_hash = compute_file_hash(source_path)
    return cache[mapping_key].get("file_hash", "") == current_hash


def restore_module_from_cache(data_cache: dict[str, Any]) -> ModuleRecord:
    record = deserialize_module_record(data_cache)
    record.from_cache = True
    return record
