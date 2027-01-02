"""Provider registry — select implementations by name from config.

Adding a real model = implement the protocol + register() + reference it in a run config.
No change to the orchestrator, CLI, or infra.
"""
from __future__ import annotations

from typing import Any

# task -> { provider_name -> factory callable returning a provider instance }
_REGISTRY: dict[str, dict[str, Any]] = {
    "segmenter": {},
    "captioner": {},
    "rewarder": {},
}


def register(task: str, name: str, factory: Any) -> None:
    if task not in _REGISTRY:
        raise ValueError(f"unknown task '{task}'; expected one of {list(_REGISTRY)}")
    _REGISTRY[task][name] = factory


def get(task: str, name: str, opts: dict | None = None) -> Any:
    """Build a provider. `opts` (from the run config) are passed to the provider constructor."""
    try:
        factory = _REGISTRY[task][name]
    except KeyError as exc:
        raise KeyError(
            f"no provider '{name}' registered for task '{task}'. "
            f"available: {list(_REGISTRY.get(task, {}))}"
        ) from exc
    return factory(**opts) if opts else factory()


def available(task: str) -> list[str]:
    return list(_REGISTRY.get(task, {}))
