from copy import deepcopy
from pathlib import Path
from typing import Any
import warnings

from .models import Instance
from .models.instance_models import CostComponents


DEFAULT_COST_COMPONENTS = {
    "kummer": CostComponents(
        total_tardiness=1,
        highest_tardiness=1,
        travel_time=1,
    ),
    "mankowska": CostComponents(
        total_tardiness=1 / 3,
        highest_tardiness=1 / 3,
        travel_time=1 / 3,
    ),
    "Italian": CostComponents(
        total_tardiness=1,
        highest_tardiness=1,
        travel_time=1,
    ),
    "extended": CostComponents(
        total_tardiness=1,
        highest_tardiness=1,
        travel_time=1,
        total_waiting_time=1,
        total_extra_time=1,
        max_idle_time=1,
    ),
}


def normalize_instance(
    data: dict[str, Any],
    *,
    origin: str | None = None,
    name: str | Path | None = None,
) -> Instance:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        normalized = Instance.model_validate(deepcopy(data))

    if origin is not None and normalized.metadata.origin == "oldies":
        normalized.metadata.origin = origin
    if name is not None and normalized.metadata.name in (None, "not-given"):
        normalized.metadata.name = Path(name).stem
    if normalized.metadata.cost_components is None:
        selected_origin = origin or normalized.metadata.origin
        costs = DEFAULT_COST_COMPONENTS.get(selected_origin)
        if costs is None:
            raise ValueError(
                f"Origin {selected_origin!r} has no associated cost components"
            )
        normalized.metadata.cost_components = costs.model_copy(deep=True)

    return Instance.model_validate(
        normalized.model_dump(mode="json", exclude_none=True)
    )
