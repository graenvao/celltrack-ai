"""Chart styling stays theme-safe: transparent, monochrome, one accent."""
from src.visuals import (ACCENT, lineage_chart, msd_chart, population_chart,
                         speed_chart)


def test_charts_transparent_backgrounds():
    figs = [population_chart([{"frame": 0, "cells": 3}]),
            speed_chart([1.0, 2.0]),
            msd_chart([{"lag_frames": 1, "msd_px2": 4.0}]),
            lineage_chart([], [])]
    for fig in figs:
        assert fig.layout.paper_bgcolor == "rgba(0,0,0,0)"
        assert fig.layout.plot_bgcolor == "rgba(0,0,0,0)"


def test_population_chart_uses_accent():
    fig = population_chart([{"frame": 0, "cells": 3},
                            {"frame": 1, "cells": 4}])
    assert fig.data[0].line.color == ACCENT


def test_lineage_division_child_uses_accent():
    rows = [{"frame": 0, "track_id": 1}, {"frame": 2, "track_id": 1},
            {"frame": 3, "track_id": 2}, {"frame": 5, "track_id": 2}]
    fig = lineage_chart(rows, [{"frame": 3, "parent_id": 1,
                                "child_ids": [2]}])
    colors = [trace.line.color for trace in fig.data]
    assert ACCENT in colors
