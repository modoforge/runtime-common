"""Weight components a model is assembled from, and the options that select them.

A model entry lists under ``components`` the component ids every selection uses and under
``component_options`` one table per slot. ``parameters`` names the option keys that select the
slot; each row of ``choices`` holds one value per parameter, then the component ids the row
stands for. Rows are in order of preference: an unset option takes the value of the first row
that matches the options before it, so the first row of a slot is its default.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


class ComponentSelectionError(ValueError):
    """Option values that no row of a model's slot carries."""


def option_keys(models: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """Return the option keys that select components of ``models``, in declaration order."""
    keys: dict[str, None] = {}
    for model in models:
        for slot in model.get("component_options", {}).values():
            keys.update(dict.fromkeys(slot["parameters"]))
    return tuple(keys)


def option_choices(models: Sequence[Mapping[str, Any]], key: str) -> tuple[Any, ...]:
    """Return every value ``models`` declare for one option key, in declaration order."""
    values: dict[Any, None] = {}
    for model in models:
        for slot in model.get("component_options", {}).values():
            if key in slot["parameters"]:
                index = list(slot["parameters"]).index(key)
                values.update(dict.fromkeys(row[index] for row in slot["choices"] if row[index] is not None))
    return tuple(values)


def resolve_components(model: Mapping[str, Any], options: Mapping[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Return the completed option values of ``model`` and the component ids they select.

    An option that is absent from ``options`` or ``None`` is unset. The ids are those of each
    slot's row, then the model's fixed ``components``.
    """
    values: dict[str, Any] = {}
    selected: list[str] = []
    for slot in model.get("component_options", {}).values():
        rows = list(slot["choices"])
        for index, key in enumerate(slot["parameters"]):
            value = options.get(key)
            if value is None:
                value = rows[0][index]
            matching = [row for row in rows if row[index] == value]
            if not matching:
                given = "".join(f" with {name}={values[name]!r}" for name in slot["parameters"][:index])
                available = list(dict.fromkeys(row[index] for row in rows))
                raise ComponentSelectionError(
                    f"model {model['id']!r} has no {key}={value!r}{given}; available: {available}"
                )
            rows = matching
            values[key] = value
        selected.extend(rows[0][-1])
    return values, (*selected, *model.get("components", ()))


__all__ = ["ComponentSelectionError", "option_choices", "option_keys", "resolve_components"]
