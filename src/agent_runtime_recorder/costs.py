from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

from .events import TokenUsage


@dataclass(frozen=True)
class ModelPrice:
    input_per_million: float
    output_per_million: float

    def estimate(self, usage: TokenUsage) -> float:
        return (
            usage.input_tokens * self.input_per_million
            + usage.output_tokens * self.output_per_million
        ) / 1_000_000


class CostTable:
    def __init__(self, prices: Mapping[str, ModelPrice] | None = None) -> None:
        self._prices: Dict[str, ModelPrice] = dict(prices or {})

    def set(self, model: str, input_per_million: float, output_per_million: float) -> None:
        self._prices[model] = ModelPrice(input_per_million, output_per_million)

    def estimate(self, model: str, usage: TokenUsage) -> float:
        price = self._prices.get(model)
        if price is None:
            return 0.0
        return price.estimate(usage)

    def asdict(self) -> Dict[str, Dict[str, float]]:
        return {
            model: {
                "input_per_million": price.input_per_million,
                "output_per_million": price.output_per_million,
            }
            for model, price in self._prices.items()
        }


def cost_table(prices: Mapping[str, Tuple[float, float]]) -> CostTable:
    return CostTable(
        {
            model: ModelPrice(input_per_million=input_cost, output_per_million=output_cost)
            for model, (input_cost, output_cost) in prices.items()
        }
    )
