"""Expand combines, grid and scan in order, then deduplicate resolved configurations."""

import json
from collections.abc import Callable, Iterable
from copy import copy, deepcopy
from itertools import product
from typing import Any

import yaml

from expman.config.schema import (
    COMBINES_KEY,
    DEFAULTS_KEY,
    GRID_KEY,
    SCAN_KEY,
    ConfigError,
)

type _Path = tuple[str, ...]
type _Patch = tuple[_Path, Any]


class _AxisMapping(dict):
    """A whole subtree chosen by an axis supersedes defaults on its parent."""


def _axes(tree: Any, path: _Path, label: str) -> list[tuple[_Path, list]]:
    """Flatten nested mappings into axes, keeping each list of alternatives intact."""
    where = f"{label}.{'.'.join(path)}" if path else label
    if isinstance(tree, list):
        if not tree:
            raise ConfigError(f"{where} needs at least one alternative")
        return [(path, list(tree))]
    if label == GRID_KEY and path and path[-1] == DEFAULTS_KEY:
        raise ConfigError(f"{where} must be a list of defaults names")
    if not isinstance(tree, dict):
        raise ConfigError(f"{where} must be a mapping or a list of alternatives")
    if not tree:
        raise ConfigError(f"{where} must not be empty")
    axes: list[tuple[_Path, list]] = []
    for key, child in tree.items():
        axes.extend(_axes(child, (*path, key), label))
    return axes


def _materialize(
    document: dict, patches: Iterable[_Patch], *, require_mapping_parents: bool = False
) -> dict:
    """Apply ``(path, value)`` patches to a deep copy of the document."""
    result = deepcopy(document)
    for path, value in patches:
        node = result
        for key in path[:-1]:
            child = node.get(key)
            if require_mapping_parents and key in node and not isinstance(child, dict):
                raise ConfigError(
                    f"grid.{'.'.join(path)} requires {key!r} to be a mapping"
                )
            # Detach this branch from any other path pointing at the same YAML alias.
            node[key] = copy(child) if isinstance(child, dict) else {}
            node = node[key]
        node[path[-1]] = deepcopy(
            _AxisMapping(value) if isinstance(value, dict) else value
        )
    return result


def _reject_device_axes(axes: list[tuple[_Path, list]]) -> None:
    for path, _ in axes:
        if path and path[0] == "device":
            raise ConfigError(
                "device is the Batch resource list and cannot be an expansion axis"
            )


def _combine_variants(document: dict, candidates: Any) -> list[dict]:
    """Base documents: each candidate merged over the file, independent of the rest."""
    if not candidates:
        raise ConfigError(f"{COMBINES_KEY} must list at least one candidate")
    variants: list[dict] = []
    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            raise ConfigError(f"{COMBINES_KEY}[{index}] must be a mapping")
        variants.append(merge(document, candidate))
    return variants


def _combinations(axes: list[tuple[_Path, list]]) -> Iterable[tuple[_Patch, ...]]:
    alternatives = [[(path, value) for value in values] for path, values in axes]
    return product(*alternatives)


def _has_field(node: Any, path: _Path) -> bool:
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return False
        node = node[key]
    return True


def _grid_variants(
    document: dict, tree: dict, resolve_defaults: Callable[[dict], dict]
) -> list[dict]:
    """Every combination of the listed values, in declaration order."""
    axes = _axes(tree, (), GRID_KEY)
    _reject_device_axes(axes)
    defaults_axes = [
        (path, values) for path, values in axes if path[-1] == DEFAULTS_KEY
    ]
    fields = [path for path, _ in axes if path[-1] != DEFAULTS_KEY]
    # Check once per defaults selection, before ordinary axes can create missing keys.
    for selection in _combinations(defaults_axes):
        base = (
            _materialize(document, selection, require_mapping_parents=True)
            if selection
            else document
        )
        resolved = resolve_defaults(base)
        for path in fields:
            if not _has_field(resolved, path):
                message = f"grid.{'.'.join(path)} is not present in the experiment file"
                if selection:
                    names = ", ".join(
                        f"{'.'.join(axis)}={name!r}" for axis, name in selection
                    )
                    message += f" with {names}"
                raise ConfigError(message)
    return [_materialize(document, patches) for patches in _combinations(axes)]


def _scan_variants(document: dict, tree: dict) -> list[dict]:
    """A reference point, then one run per remaining value with one axis moved."""
    axes = _axes(tree, (), SCAN_KEY)
    _reject_device_axes(axes)
    # The parameters live in the scan itself. The first value of every axis
    # together is the reference point; each remaining value is tried alone,
    # with the other axes left at theirs.
    reference = [(path, values[0]) for path, values in axes]
    variants = [_materialize(document, reference)]
    for index, (path, values) in enumerate(axes):
        for value in values[1:]:
            patches = list(reference)
            patches[index] = (path, value)
            variants.append(_materialize(document, patches))
    return variants


def deduplicate(variants: Iterable[dict]) -> list[dict]:
    """Drop the configurations that repeat one already produced."""
    unique: list[dict] = []
    seen: set[str] = set()
    for variant in variants:
        try:
            identity = json.dumps(variant, sort_keys=True)
        except TypeError:
            # Dates, binary scalars and sets need their YAML types to remain
            # distinct from ordinary strings after defaults are resolved.
            identity = "yaml:" + yaml.safe_dump(variant, sort_keys=True)
        if identity in seen:
            continue
        seen.add(identity)
        unique.append(variant)
    return unique


def merge(defaults: Any, explicit: Any) -> Any:
    if (
        isinstance(defaults, dict)
        and isinstance(explicit, dict)
        and not isinstance(explicit, _AxisMapping)
    ):
        result = deepcopy(defaults)
        for key, value in explicit.items():
            result[key] = (
                merge(defaults[key], value) if key in defaults else deepcopy(value)
            )
        return result
    return deepcopy(explicit)


def expand(
    document: dict,
    combines: Any,
    grid: Any,
    scan: Any,
    resolve_defaults: Callable[[dict], dict],
) -> list[dict]:
    """Nest the control layers outside in: combines, then grid, then scan."""
    bases = [document] if combines is None else _combine_variants(document, combines)
    variants: list[dict] = []
    for base in bases:
        layer = [base] if grid is None else _grid_variants(base, grid, resolve_defaults)
        for item in layer:
            if scan is None:
                variants.append(item)
            else:
                variants.extend(_scan_variants(item, scan))
    return variants
