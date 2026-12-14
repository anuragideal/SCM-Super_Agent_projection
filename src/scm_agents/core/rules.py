"""Anomaly rules: small, configurable, registrable detection units.

A rule looks at the view returned by an agent's data tool (a DataFrame, one row per grain)
and returns :class:`Anomaly` objects. Rules are created from YAML (see ``agents.*.rules``):

.. code-block:: yaml

    rules:
      - name: overstock                 # registered type (or set `type:` / `class_path:`)
        severity: medium
        params: {max_days_of_supply: 120}

Adding a rule = subclass :class:`AnomalyRule`, decorate with ``@register_rule("my_rule")``,
and list it in the config. :class:`ThresholdRule` needs no code at all.
"""

from __future__ import annotations

import operator
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import pandas as pd

from scm_agents.config import RuleConfig
from scm_agents.core.models import Anomaly, Level, Severity
from scm_agents.core.utils import clean_number, import_from_path

_RULES: dict[str, type["AnomalyRule"]] = {}


def register_rule(rule_type: str):
    """Class decorator that makes a rule available by name in the config."""

    def deco(cls: type[AnomalyRule]) -> type[AnomalyRule]:
        cls.rule_type = rule_type
        _RULES[rule_type] = cls
        return cls

    return deco


def registered_rules() -> dict[str, type["AnomalyRule"]]:
    return dict(_RULES)


class AnomalyRule(ABC):
    rule_type: ClassVar[str] = "abstract"
    description: ClassVar[str] = ""
    default_params: ClassVar[dict[str, Any]] = {}
    supported_levels: ClassVar[frozenset[Level]] = frozenset(Level)
    #: view columns copied into ``Anomaly.metrics`` (evidence for the LLM)
    metric_columns: ClassVar[tuple[str, ...]] = ()

    def __init__(self, name: str, severity: Severity | str = Severity.MEDIUM, params: dict[str, Any] | None = None):
        self.name = name
        self.severity = Severity(severity)
        self.params = {**self.default_params, **(params or {})}

    # -- to implement -----------------------------------------------------------
    @abstractmethod
    def condition(self, df: pd.DataFrame) -> pd.Series:
        """Boolean mask of rows that are anomalous."""

    @abstractmethod
    def message(self, row: pd.Series) -> str:
        """One-line, human readable description of the finding."""

    def fallback_reason(self, row: pd.Series) -> tuple[str, str]:
        """(likely root cause, recommended action) used when the LLM is disabled/unavailable."""
        return ("Rule threshold breached", "Review the item-location with the planner.")

    def severity_for(self, row: pd.Series) -> Severity:
        """Override to escalate / de-escalate per row (default: configured severity)."""
        return self.severity

    # -- engine -----------------------------------------------------------------
    def required_columns(self) -> set[str]:
        return set()

    def evaluate(self, df: pd.DataFrame, level: Level, agent: str) -> list[Anomaly]:
        if df.empty or level not in self.supported_levels:
            return []
        missing = self.required_columns() - set(df.columns)
        if missing:
            return []
        mask = self.condition(df).fillna(False).astype(bool)
        out = []
        for _, row in df[mask].iterrows():
            cause, action = self.fallback_reason(row)
            out.append(
                Anomaly(
                    agent=agent,
                    rule=self.name,
                    severity=self.severity_for(row),
                    level=level,
                    item_id=row.get("item_id"),
                    location_id=row.get("location_id"),
                    location_type=row.get("location_type"),
                    message=self.message(row),
                    metrics=self._metrics(row),
                    root_cause=cause,
                    recommended_action=action,
                    reasoned_by="rule",
                )
            )
        return out

    def _metrics(self, row: pd.Series) -> dict[str, Any]:
        cols = self.metric_columns or tuple(c for c in row.index if c not in ("item_id", "location_id", "level"))
        return {c: clean_number(row[c].item() if hasattr(row[c], "item") else row[c]) for c in cols if c in row.index}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, severity={self.severity.value}, params={self.params})"


_OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq, "!=": operator.ne}


@register_rule("threshold")
class ThresholdRule(AnomalyRule):
    """Zero-code rule: ``column <op> value`` with optional ``where: {min_<col>: x, max_<col>: y}`` guards."""

    description = "Generic column threshold"
    default_params = {"column": None, "op": ">", "value": 0, "where": {}, "message": None,
                      "root_cause": None, "action": None}

    def required_columns(self) -> set[str]:
        cols = {self.params["column"]}
        for key in self.params.get("where", {}):
            cols.add(key.split("_", 1)[1])
        return cols

    def condition(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        mask = _OPS[p["op"]](df[p["column"]], p["value"])
        for key, val in (p.get("where") or {}).items():
            bound, col = key.split("_", 1)
            mask &= df[col] >= val if bound == "min" else df[col] <= val
        return mask

    def message(self, row: pd.Series) -> str:
        p = self.params
        tpl = p.get("message") or "{column} = {actual} ({op} {value})"
        return tpl.format(column=p["column"], actual=clean_number(row[p["column"]]), op=p["op"], value=p["value"],
                          **{k: clean_number(v) for k, v in row.items() if isinstance(k, str)})

    def fallback_reason(self, row: pd.Series) -> tuple[str, str]:
        return (self.params.get("root_cause") or f"{self.params['column']} breached configured threshold",
                self.params.get("action") or "Review with the planner.")


def build_rules(configs: list[RuleConfig]) -> list[AnomalyRule]:
    rules: list[AnomalyRule] = []
    for rc in configs:
        if not rc.enabled:
            continue
        if rc.class_path:
            cls = import_from_path(rc.class_path)
        else:
            key = rc.type or rc.name
            if key not in _RULES:
                raise KeyError(f"Unknown rule '{key}'. Registered: {sorted(_RULES)}")
            cls = _RULES[key]
        rules.append(cls(name=rc.name, severity=rc.severity, params=rc.params))
    return rules
