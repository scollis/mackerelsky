from __future__ import annotations

import pytest

from mackerelsky.core.errors import RegistryError
from mackerelsky.core.interfaces import Needs, missing
from mackerelsky.core.registry import Registry


@pytest.fixture
def registry() -> Registry[object]:
    items: Registry[object] = Registry("view")
    items.add("heatmap", 1)
    return items


def test_decorator_registers_and_returns_the_item(registry: Registry[object]) -> None:
    @registry.register("chart")
    class Chart:
        pass

    assert registry.get("chart") is Chart
    assert list(registry) == ["chart", "heatmap"]
    assert len(registry) == 2


def test_name_cannot_be_reused(registry: Registry[object]) -> None:
    with pytest.raises(RegistryError, match="already registered"):
        registry.add("heatmap", 2)


def test_unknown_name_suggests_a_match(registry: Registry[object]) -> None:
    with pytest.raises(RegistryError, match="did you mean 'heatmap'"):
        registry.get("heatmpa")


def test_missing_accepts_any_alternative() -> None:
    needs: Needs = frozenset({"precipitation", frozenset({"frozen_fraction", "type"})})
    assert missing(needs, {"precipitation", "type"}) == []
    assert missing(needs, {"precipitation"}) == ["frozen_fraction or type"]
