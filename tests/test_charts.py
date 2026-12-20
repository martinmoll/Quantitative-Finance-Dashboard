"""Behaviour tests for the shared chart builders."""

import pandas as pd
import pytest

from components.charts import drawdown_chart, sector_allocation_chart


def test_drawdown_chart_counts_loss_from_start_value():
    rets = pd.Series([-0.10, 0.05], index=["2020-01", "2020-02"])
    fig = drawdown_chart({"Net": rets})
    assert list(fig.data[0].y) == pytest.approx([-0.10, -0.055])


def test_sector_allocation_axis_names_what_is_plotted():
    """The chart plots the share of held names per sector, not portfolio weight."""
    held = pd.DataFrame({"permno": [1, 2, 3], "sector": ["Tech", "Tech", "Energy"],
                         "weight": [0.8, 0.1, 0.1]})
    fig = sector_allocation_chart({"2020-01": held})
    assert fig.layout.yaxis.title.text == "Share of names"


def test_monthly_heatmap_labels_the_month_earned():
    """A December formation-month return is earned over January of the next year."""
    from components.charts import monthly_heatmap
    fig = monthly_heatmap(pd.Series([0.05], index=["2020-12"]))
    assert list(fig.data[0].y) == ["2021"]
    assert list(fig.data[0].x) == ["Jan"]
