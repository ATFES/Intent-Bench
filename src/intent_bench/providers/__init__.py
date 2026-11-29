"""Auto-discovered ReferenceProviders for Intent-Bench."""

from __future__ import annotations

from functools import cache
from typing import Sequence

from compilerinfra_bench import ProviderRegistry, discover_providers

from ..model import Implementation


@cache
def providers() -> ProviderRegistry:
    return discover_providers(__name__, __path__)


def provider_implementations(tags: Sequence[str] | str) -> dict[str, Implementation]:
    result: dict[str, Implementation] = {}
    for _, claim in providers().claims_for(tags):
        result[claim.implementation] = Implementation(
            claim.implementation,
            claim.prepare,
            claim.description,
        )
    return result
