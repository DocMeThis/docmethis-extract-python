# Copyright (c) 2026 DocMeThis SAS. All rights reserved.


from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass
from importlib.resources import files
from typing import TYPE_CHECKING

from docmethis_extract_python.static_extraction.ast_inheritance import DEFAULT_MIXIN_MAX_METHODS

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)


def _load_default_exclusions() -> tuple[str, ...]:
    resource = files("docmethis_extract_python").joinpath("config", "exclusions.toml")
    return tuple(tomllib.loads(resource.read_text(encoding="utf-8"))["patterns"])


# Default exclusions (DEC-002)
DEFAULT_EXCLUSIONS: tuple[str, ...] = _load_default_exclusions()


@dataclass(frozen=True)
class ConfigurationDocmethis:

    exclude_patterns: tuple[str, ...] = DEFAULT_EXCLUSIONS
    extra_exclude_patterns: tuple[str, ...] = ()
    full_reanalysis: bool = False
    # Method threshold beyond which a *Mixin class is excluded by the heuristic.
    mixin_max_methods: int = DEFAULT_MIXIN_MAX_METHODS
    exception_analysis_depth: int = 2
    exception_documentation_depth: int = 1

    def __post_init__(self) -> None:
        for name in ("exception_analysis_depth", "exception_documentation_depth"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                message = f"{name} must be a non-negative integer."
                raise ValueError(message)
        if self.exception_documentation_depth > self.exception_analysis_depth:
            message = "exception_documentation_depth must not exceed exception_analysis_depth."
            raise ValueError(message)

    @property
    def all_exclusion_patterns(self) -> tuple[str, ...]:
        return self.exclude_patterns + self.extra_exclude_patterns


def load_configuration(root_project: Path) -> ConfigurationDocmethis:
    path_pyproject = root_project / "pyproject.toml"

    if not path_pyproject.is_file():
        logger.debug("No pyproject.toml found in %s - using default configuration.", root_project)
        return ConfigurationDocmethis()

    try:
        with path_pyproject.open("rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError:
        logger.warning("Invalid pyproject.toml in %s - using default configuration.", root_project)
        return ConfigurationDocmethis()

    section = data.get("tool", {}).get("docmethis", {})

    return ConfigurationDocmethis(
        extra_exclude_patterns=tuple(section.get("exclude_patterns", ())),
        mixin_max_methods=_read_mixin_max_methods(section, path_pyproject),
        exception_analysis_depth=section.get("exception_analysis_depth", 2),
        exception_documentation_depth=section.get("exception_documentation_depth", 1),
    )


def _read_mixin_max_methods(section: dict, path_pyproject: Path) -> int:
    raw = section.get("mixin_max_methods", DEFAULT_MIXIN_MAX_METHODS)

    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return raw

    logger.warning(
        "Invalid mixin_max_methods (%r) in %s - applying default threshold %d.",
        raw,
        path_pyproject,
        DEFAULT_MIXIN_MAX_METHODS,
    )
    return DEFAULT_MIXIN_MAX_METHODS
