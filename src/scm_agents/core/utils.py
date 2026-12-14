"""Small helpers used across the package."""

from __future__ import annotations

import importlib
import json
import math
from typing import Any

import pandas as pd


def import_from_path(path: str) -> Any:
    """Import ``"package.module:Attr"`` (or ``"package.module.Attr"``)."""
    if ":" in path:
        module_name, attr = path.split(":", 1)
    else:
        module_name, _, attr = path.rpartition(".")
    module = importlib.import_module(module_name)
    return getattr(module, attr)


def df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """JSON-safe records (dates -> ISO strings, NaN -> None)."""
    if df is None or df.empty:
        return []
    return json.loads(df.to_json(orient="records", date_format="iso"))


def clean_number(value: Any, digits: int = 2) -> Any:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, digits)
    return value
