import os
import datetime

import numpy as np
import pandas as pd
import pytest

from eeco import costs
from eeco import demandresponse as dr
from eeco import visualization as viz
from eeco.costs import DEMAND, ELECTRIC, ENERGY, GAS

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
skip_all_tests = False

input_dir = "tests/data/input/"


def _span_extents(ax):
    """Helper to get the x extents and labels of the shaded windows on `ax`"""
    from matplotlib.patches import Rectangle

    extents = []
    for patch in ax.patches:
        if isinstance(patch, Rectangle):  # matplotlib >= 3.9
            x0, x1 = patch.get_x(), patch.get_x() + patch.get_width()
        else:  # matplotlib < 3.9 draws a Polygon
            x0, x1 = patch.get_xy()[:, 0].min(), patch.get_xy()[:, 0].max()
        extents.append((float(x0), float(x1), patch.get_label()))
    return extents


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "mask, expected",
    [
        ([True, True, False, True], [(0, 2), (3, 4)]),
        ([False, False], []),
        ([True], [(0, 1)]),
        ([False, True, True, False], [(1, 3)]),
    ],
)
def test_get_contiguous_windows(mask, expected):
    assert viz._get_contiguous_windows(np.array(mask)) == expected


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
def test_plot_tariff_peaks_positions():
    plt = pytest.importorskip("matplotlib.pyplot")
    charge_dict = {
        "electric_energy_0_20240710_20240710_0": np.array([0.1, 0.1, 0, 0, 0.1, 0]),
        "electric_energy_1_20240710_20240710_0": np.array([0, 0, 0.2, 0.2, 0, 0]),
        # higher tier of the same charge, should not be shaded
        "electric_energy_1_20240710_20240710_100": np.array([0, 0, 0.5, 0.5, 0, 0]),
        "electric_demand-monthly_0_20240710_20240710_0": np.full(6, 10.0),
        "gas_energy_0_20240710_20240710_0": np.full(6, 0.3),
    }
    fig, ax = plt.subplots()
    out_fig, out_ax = viz.plot_tariff_peaks(
        fig, ax, charge_dict, utility=ELECTRIC, charge_type=ENERGY
    )
    assert out_fig is fig and out_ax is ax
    assert sorted(_span_extents(ax)) == [
        (0.0, 2.0, "0.1"),
        (2.0, 4.0, "0.2"),
        (4.0, 5.0, "_nolegend_"),
    ]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["0.1", "0.2"]
    plt.close(fig)

    # demand charges match regardless of how they are assessed
    fig, ax = plt.subplots()
    viz.plot_tariff_peaks(fig, ax, charge_dict, charge_type=DEMAND, legend=False)
    assert _span_extents(ax) == [(0.0, 6.0, "10")]
    assert ax.get_legend() is None
    plt.close(fig)


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
def test_plot_tariff_peaks_datetime():
    plt = pytest.importorskip("matplotlib.pyplot")
    import matplotlib.dates as mdates

    rate_data = pd.read_csv(input_dir + "billing_pge.csv")
    start_dt = datetime.datetime(2024, 7, 10)  # summer weekday
    end_dt = datetime.datetime(2024, 7, 11)
    charge_dict = costs.get_charge_dict(start_dt, end_dt, rate_data, resolution="15m")
    _, timesteps = costs.get_timesteps(start_dt, end_dt, resolution="15m")

    fig, axs = plt.subplots(2, 1, sharex=True)
    viz.plot_tariff_peaks(fig, axs, charge_dict, ELECTRIC, DEMAND, datetime=timesteps)
    # both axes are shaded, but only the first carries legend labels
    assert len(axs[0].patches) == len(axs[1].patches) > 0
    assert all(p.get_label() == "_nolegend_" for p in axs[1].patches)

    # the all-day off-peak demand charge overlaps the 12:00 to 18:00 peak window,
    # so the window is shaded at the summed rate and labelled with both names
    label = "off-peak/peak-summer (42.49)"
    peak = [e for e in _span_extents(axs[0]) if e[2] == label]
    assert len(peak) == 1
    x0, x1, _ = peak[0]
    assert x0 == pytest.approx(mdates.date2num(datetime.datetime(2024, 7, 10, 12)))
    assert x1 == pytest.approx(mdates.date2num(datetime.datetime(2024, 7, 10, 18)))
    # the last window ends at the end of the last timestep, not its start
    last = max(e[1] for e in _span_extents(axs[0]))
    assert last == pytest.approx(mdates.date2num(end_dt))
    plt.close(fig)


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
@pytest.mark.parametrize(
    "charge_type, utility, datetime_len, match",
    [
        ("customer", ELECTRIC, None, "not time-varying"),
        (ENERGY, GAS, None, "No gas energy charges"),
        (ENERGY, ELECTRIC, 3, "'datetime' has 3 timesteps"),
    ],
)
def test_plot_tariff_peaks_errors(charge_type, utility, datetime_len, match):
    plt = pytest.importorskip("matplotlib.pyplot")
    charge_dict = {"electric_energy_0_20240710_20240710_0": np.ones(4)}
    timesteps = None
    if datetime_len is not None:
        timesteps = pd.date_range("2024-07-10", periods=datetime_len, freq="15min")
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match=match):
        viz.plot_tariff_peaks(
            fig, ax, charge_dict, utility, charge_type, datetime=timesteps
        )
    plt.close(fig)


def _events():
    """Helper to build two demand response events"""
    events = dr.add_event(
        None,
        "2024-07-10",
        start_hour=16,
        duration_hours=4,
        notification_hours=2,
        baseline_days=["2024-07-08"],
        bid_capacity_kW=100,
        capacity_price=5,
    )
    return dr.add_event(
        events,
        "2024-07-11",
        start_hour=17.5,
        duration_hours=1,
        notification_hours=0,
        baseline_days=["2024-07-08"],
        bid_capacity_kW=100,
        capacity_price=5,
    )


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
def test_plot_dr_events():
    plt = pytest.importorskip("matplotlib.pyplot")
    import matplotlib.dates as mdates

    def num(*args):
        return pytest.approx(mdates.date2num(datetime.datetime(*args)))

    fig, axs = plt.subplots(2, 1, sharex=True)
    out_fig, out_axs = viz.plot_dr_events(fig, axs, _events(), notification=True)
    assert out_fig is fig and out_axs is axs
    assert sorted(_span_extents(axs[0])) == [
        (num(2024, 7, 10, 14), num(2024, 7, 10, 16), "DR notice"),
        (num(2024, 7, 10, 16), num(2024, 7, 10, 20), "DR event"),
        (num(2024, 7, 11, 17, 30), num(2024, 7, 11, 18, 30), "_nolegend_"),
    ]
    # the second axis is shaded the same way but carries no legend labels
    assert len(axs[1].patches) == 3
    assert all(p.get_label() == "_nolegend_" for p in axs[1].patches)
    assert [t.get_text() for t in axs[0].get_legend().get_texts()] == [
        "DR event",
        "DR notice",
    ]
    plt.close(fig)

    # a DataFrame from events_to_dataframe works too, without the notice window
    fig, ax = plt.subplots()
    viz.plot_dr_events(fig, ax, dr.events_to_dataframe(_events()), legend=False)
    assert len(ax.patches) == 2
    assert ax.get_legend() is None
    plt.close(fig)


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
def test_plot_dr_events_tz():
    plt = pytest.importorskip("matplotlib.pyplot")
    import matplotlib.dates as mdates

    fig, ax = plt.subplots()
    viz.plot_dr_events(fig, ax, _events()[:1], tz="America/Los_Angeles")
    x0, x1, _ = _span_extents(ax)[0]
    # 16:00 local (PDT, UTC-7) is 23:00 UTC
    assert x0 == pytest.approx(mdates.date2num(datetime.datetime(2024, 7, 10, 23)))
    assert x1 == pytest.approx(mdates.date2num(datetime.datetime(2024, 7, 11, 3)))
    plt.close(fig)


@pytest.mark.skipif(skip_all_tests, reason="Exclude all tests")
def test_plot_tariff_peaks_events():
    plt = pytest.importorskip("matplotlib.pyplot")

    rate_data = pd.read_csv(input_dir + "billing_pge.csv")
    start_dt = datetime.datetime(2024, 7, 10)
    end_dt = datetime.datetime(2024, 7, 12)
    charge_dict = costs.get_charge_dict(start_dt, end_dt, rate_data, resolution="15m")
    _, timesteps = costs.get_timesteps(start_dt, end_dt, resolution="15m")

    fig, ax = plt.subplots()
    viz.plot_tariff_peaks(
        fig, ax, charge_dict, ELECTRIC, DEMAND, datetime=timesteps, events=_events()
    )
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels[-1] == "DR event"
    assert len(labels) == len(set(labels))
    plt.close(fig)

    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="'datetime' is required"):
        viz.plot_tariff_peaks(fig, ax, charge_dict, events=_events())
    plt.close(fig)


def test_require_matplotlib(monkeypatch):
    monkeypatch.setattr(viz, "matplotlib", None)
    with pytest.raises(ImportError, match="requires matplotlib"):
        viz.plot_dr_events(None, None, [])
