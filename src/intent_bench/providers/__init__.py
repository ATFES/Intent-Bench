"""Auto-discovered ReferenceProviders for Intent-Bench."""

from __future__ import annotations

from functools import cache, partial
from typing import Sequence

from compilerinfra_bench import ProviderRegistry, discover_providers

from ..model import Implementation

_CAPABILITY_TAGS = frozenset({"pytorch:oracle", "inductor:oracle"})


@cache
def providers() -> ProviderRegistry:
    return discover_providers(__name__, __path__)


def provider_implementations(
    tags: Sequence[str] | str,
    *,
    oracle=None,
) -> dict[str, Implementation]:
    norm_tags = (tags,) if isinstance(tags, str) else tuple(dict.fromkeys(str(t) for t in tags if t))
    result: dict[str, Implementation] = {}
    ordered = sorted(
        providers().claims_for(norm_tags),
        key=lambda pair: 0 if pair[1].tag in _CAPABILITY_TAGS else 1,
    )
    for _, claim in ordered:
        prep = claim.prepare
        if claim.tag in _CAPABILITY_TAGS:
            if oracle is None:
                continue
            prep = partial(prep, oracle=oracle, tags=norm_tags)
        result[claim.implementation] = Implementation(
            claim.implementation,
            prep,
            claim.description,
        )
    return result
