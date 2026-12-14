import pandas as pd
import pytest

from scm_agents.agents.inventory import NegativeOnHandRule, StockoutRule
from scm_agents.config import RuleConfig
from scm_agents.core.models import Level, Severity
from scm_agents.core.rules import AnomalyRule, ThresholdRule, build_rules, register_rule


def _df(**cols):
    base = {"item_id": ["A", "B", "C"], "location_id": ["S1", "S2", "S3"], "location_type": ["store"] * 3}
    base.update(cols)
    return pd.DataFrame(base)


def test_negative_on_hand():
    out = NegativeOnHandRule("negative_on_hand", "critical").evaluate(_df(on_hand=[-3, 0, 5]), Level.ITEM_STORE, "inv")
    assert [a.item_id for a in out] == ["A"]
    assert out[0].severity == Severity.CRITICAL and out[0].metrics["on_hand"] == -3


def test_params_override_defaults():
    df = _df(on_hand=[0, 0, 0], in_transit_qty=[0, 0, 0], avg_daily_demand=[0.2, 1.0, 3.0])
    assert len(StockoutRule("stockout").evaluate(df, Level.ITEM_STORE, "inv")) == 2
    assert len(StockoutRule("stockout", params={"min_daily_demand": 2}).evaluate(df, Level.ITEM_STORE, "inv")) == 1


def test_threshold_rule_zero_code():
    rule = ThresholdRule("low_dos", "low", {"column": "days_of_supply", "op": "<", "value": 3,
                                            "where": {"min_avg_daily_demand": 1}})
    df = _df(days_of_supply=[1, 2, 10], avg_daily_demand=[5, 0.5, 5])
    assert [a.item_id for a in rule.evaluate(df, Level.ITEM_STORE, "inv")] == ["A"]


def test_rule_skips_unsupported_level():
    from scm_agents.agents.inventory import PhantomInventoryRule

    df = _df(on_hand=[50] * 3, hist_avg_daily_demand=[5] * 3, days_since_last_sale=[20] * 3)
    assert PhantomInventoryRule("p").evaluate(df, Level.ITEM_DC, "inv") == []
    assert len(PhantomInventoryRule("p").evaluate(df, Level.ITEM_STORE, "inv")) == 3


def test_build_rules_registry_and_errors():
    @register_rule("always")
    class Always(AnomalyRule):
        def condition(self, df):
            return pd.Series(True, index=df.index)

        def message(self, row):
            return "always"

    rules = build_rules([RuleConfig(name="x", type="always"), RuleConfig(name="always", enabled=False)])
    assert len(rules) == 1 and rules[0].name == "x"
    with pytest.raises(KeyError):
        build_rules([RuleConfig(name="does_not_exist")])
    via_path = build_rules([RuleConfig(name="neg", class_path="scm_agents.agents.inventory:NegativeOnHandRule")])
    assert isinstance(via_path[0], NegativeOnHandRule)
