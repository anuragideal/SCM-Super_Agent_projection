from scm_agents.core.runtime import AgentRuntime
from scm_agents.reporting.html import render_leadership_html
from scm_agents.reporting.snapshot import build_snapshot, executive_summary


async def test_leadership_snapshot_and_html(config, source):
    async with AgentRuntime(config, source=source) as rt:
        snap = await build_snapshot(rt, reason_with_llm=False)
    k = snap["kpis"]
    assert k["item_store_combinations"] == 720 and 0 < k["in_stock_rate"] < 1
    assert k["projected_stockouts"] > 0 and k["projected_stockouts_act_now"] <= k["projected_stockouts"]
    assert len(snap["scorecard"]) == 3 and len(snap["outlook"]) == snap["horizon_days"]
    assert len(snap["top_actions"]) == 10
    assert max(sum(a["rule"] == r for a in snap["top_actions"]) for r in {a["rule"] for a in snap["top_actions"]}) <= 3
    summary = executive_summary(snap)
    page = render_leadership_html(snap, summary)
    assert page.startswith("<!DOCTYPE html>") and "DC scorecard" in page and "901" in page


async def test_leadership_snapshot_has_no_money_figures(config, source):
    async with AgentRuntime(config, source=source) as rt:
        snap = await build_snapshot(rt, reason_with_llm=False)
    assert not [k for k in snap["kpis"] if "cost" in k or "value" in k or "price" in k]
    assert snap["kpis"]["overstock_units_above_60d"] >= 0
    assert "$" not in executive_summary(snap)
