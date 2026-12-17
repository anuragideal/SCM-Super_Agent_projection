import pandas as pd
import pytest

from scm_agents.data.base import parse_dates


def _p(vals):
    return parse_dates(pd.Series(vals, dtype=object), "inventory_snapshot.snapshot_date")


def test_excel_day_first_two_digit_year():
    assert _p(["17/12/26"]).iloc[0] == pd.Timestamp("2026-12-17")


def test_ambiguous_column_is_read_day_first_consistently():
    out = _p(["05/12/26", "17/12/26"])
    assert list(out) == [pd.Timestamp("2026-12-05"), pd.Timestamp("2026-12-17")]


def test_month_first_detected():
    out = _p(["12/05/2026", "12/17/2026"])
    assert list(out) == [pd.Timestamp("2026-12-05"), pd.Timestamp("2026-12-17")]


def test_iso_and_blanks():
    out = _p(["2026-12-17", "", None])
    assert out.iloc[0] == pd.Timestamp("2026-12-17") and out.iloc[1:].isna().all()


def test_dots_and_dashes():
    assert list(_p(["17.12.2026", "17-12-2026"])) == [pd.Timestamp("2026-12-17")] * 2


@pytest.mark.parametrize("vals, msg", [
    (["yesterday"], "can't read 'yesterday'"),
    (["31/02/26"], "not a real date"),
    (["13/12/26", "12/13/26"], "mixes day/month"),
])
def test_clear_errors(vals, msg):
    with pytest.raises(ValueError, match=msg) as e:
        _p(vals)
    assert "inventory_snapshot.snapshot_date" in str(e.value)
