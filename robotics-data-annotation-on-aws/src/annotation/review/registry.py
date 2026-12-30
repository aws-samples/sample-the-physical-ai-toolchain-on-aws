"""Registry for review backends (same pattern as the provider registry)."""
from __future__ import annotations

from typing import Any

_BACKENDS: dict[str, Any] = {}


def register(name: str, factory: Any) -> None:
    _BACKENDS[name] = factory


def get(name: str) -> Any:
    try:
        return _BACKENDS[name]()
    except KeyError as exc:
        raise KeyError(
            f"no review backend '{name}'. available: {list(_BACKENDS)}"
        ) from exc


def available() -> list[str]:
    return list(_BACKENDS)
