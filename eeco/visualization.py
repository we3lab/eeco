"""Plotting helpers for tariffs and demand response events.

These functions draw on existing `matplotlib` axes, so they can be layered on
top of any timeseries plot (e.g., a consumption profile). `matplotlib` is an
optional dependency of `eeco` and is only needed to call them. `seaborn` is
also imported when installed, for styling plots.
"""

import numpy as np
import pandas as pd

# import the rest of the package so `eeco.visualization` is a single entry point
from . import costs, demandresponse, emissions, metrics, units, utils  # noqa: F401

# optional dependencies, only needed to call the plotting functions
try:
    import matplotlib
except ImportError:  # pragma: no cover
    matplotlib = None

try:
    import seaborn  # noqa: F401
except ImportError:  # pragma: no cover
    seaborn = None


def _require_matplotlib():
    """Raise a helpful error when the optional `matplotlib` dependency is missing

    Raises
    ------
    ImportError
        When `matplotlib` is not installed
    """
    if matplotlib is None:
        raise ImportError(
            "eeco.visualization requires matplotlib. "
            "Install it with `pip install matplotlib`."
        )


def _to_datetime_series(datetime):
    """Convert `datetime` to a `pandas.Series` of timestamps

    Parameters
    ----------
    datetime : pandas.DataFrame, pandas.Series, or numpy.ndarray
        Timestamps, in the same formats accepted by
        :func:`eeco.costs.create_charge_array`

    Returns
    -------
    pandas.Series
        Timestamps with a default integer index
    """
    if isinstance(datetime, pd.DataFrame):
        datetime = datetime[costs.DATETIME]
    return pd.Series(pd.to_datetime(datetime)).reset_index(drop=True)


def _get_tz(datetime):
    """Time zone of `datetime`, or None if it is tz-naive"""
    return _to_datetime_series(datetime).dt.tz


def _get_edges(datetime, n_steps):
    """x positions of the start of each timestep, plus the end of the last one

    Parameters
    ----------
    datetime : pandas.DataFrame, pandas.Series, numpy.ndarray, or None
        Timestamps of the timesteps. None uses integer positions.

    n_steps : int
        Number of timesteps

    Raises
    ------
    ValueError
        When `datetime` does not have `n_steps` timesteps

    Returns
    -------
    list or numpy.ndarray
        `n_steps + 1` x positions
    """
    if datetime is None:
        return np.arange(n_steps + 1)
    datetime = _to_datetime_series(datetime)
    if len(datetime) != n_steps:
        raise ValueError(
            f"'datetime' has {len(datetime)} timesteps "
            f"but the charge arrays have {n_steps}"
        )
    step = datetime.iloc[-1] - datetime.iloc[-2] if n_steps > 1 else pd.Timedelta(0)
    return list(datetime) + [datetime.iloc[-1] + step]


def _get_contiguous_windows(mask):
    """Start (inclusive) and end (exclusive) positions of each run of True in `mask`

    Parameters
    ----------
    mask : numpy.ndarray
        Boolean array

    Returns
    -------
    list of tuple
        `(start, end)` positions of each contiguous run of True values
    """
    padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False]))
    edges = np.flatnonzero(np.diff(padded.astype(int)))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def plot_tariff_peaks(
    fig,
    axs,
    charge_dict,
    utility=costs.ELECTRIC,
    charge_type=costs.ENERGY,
    datetime=None,
    cmap="Oranges",
    alpha=0.3,
    legend=True,
    events=None,
):
    """Shades the background of `axs` with the windows in which each charge is
    assessed (e.g., peak, part-peak, and off-peak periods), so that a timeseries
    such as electricity consumption can be read against the tariff.

    Timesteps are grouped by the total rate of the matching charges at that
    timestep, and each distinct nonzero rate is shaded in its own color, from
    lightest (lowest rate) to darkest (highest rate). Only the base tier (the
    lowest `charge_limit`) of each charge is shaded. Requires `matplotlib`.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure containing `axs`. Returned unmodified so calls can be chained.

    axs : matplotlib.axes.Axes or array-like of matplotlib.axes.Axes
        Axes to shade, e.g. the output of `matplotlib.pyplot.subplots`

    charge_dict : dict of numpy.ndarray
        Dictionary of charge arrays from :func:`eeco.costs.get_charge_dict`,
        with keys of the form
        `utility`_`charge_type`_`name`_`start_date`_`end_date`_`limit`

    utility : str
        Utility of the charges to shade: "electric" (default) or "gas"

    charge_type : str
        Type of the charges to shade: "energy" (default), "demand", or "export".
        Demand charges match both monthly and daily assessment.

    datetime : pandas.DataFrame, pandas.Series, or numpy.ndarray
        Timestamps of the timesteps in `charge_dict`, in the same formats accepted
        by :func:`eeco.costs.create_charge_array`. Default is None, in which
        case windows are drawn at integer timestep positions.

    cmap : str
        Name of the matplotlib colormap used to color the rates. Default "Oranges"

    alpha : float
        Transparency of the shading. Default 0.3

    legend : bool
        Whether to add a legend with one entry per rate. Default True

    events : list of dict or pandas.DataFrame
        Demand response events from :func:`eeco.demandresponse.add_event` or
        :func:`eeco.demandresponse.events_to_dataframe`, drawn on top of the
        charge windows with :func:`plot_dr_events`. Requires `datetime`.
        Default is None, in which case no events are drawn.

    Raises
    ------
    ImportError
        When `matplotlib` is not installed

    ValueError
        When `charge_type` is "customer", when no charges match `utility` and
        `charge_type`, when `datetime` and the charge arrays differ in length,
        or when `events` is given without `datetime`

    Returns
    -------
    tuple
        `fig` and `axs`, with the windows shaded
    """
    _require_matplotlib()
    if charge_type == costs.CUSTOMER:
        raise ValueError("Customer charges are not time-varying and cannot be shaded")

    # keep the base tier (lowest charge limit) of each charge
    base_keys = {}
    for key in charge_dict:
        key_utility, key_type, name, start, end, limit = costs.parse_charge_key(key)
        if key_utility != utility or key_type.split("-")[0] != charge_type:
            continue
        charge_id = (key_type, name, start, end)
        if charge_id not in base_keys or float(limit) < float(
            costs.parse_charge_key(base_keys[charge_id])[-1]
        ):
            base_keys[charge_id] = key
    if not base_keys:
        raise ValueError(f"No {utility} {charge_type} charges found in charge_dict")

    rates = np.sum(
        [np.asarray(charge_dict[k], dtype=float) for k in base_keys.values()], axis=0
    )
    rates = np.round(rates, 10)  # guard against floating point noise when summing
    n_steps = len(rates)

    if events is not None and datetime is None:
        raise ValueError("'datetime' is required to draw 'events'")
    positions = _get_edges(datetime, n_steps)

    axes = np.atleast_1d(axs).ravel()
    levels = np.unique(rates[rates != 0])
    colormap = matplotlib.colormaps[cmap]
    for i, level in enumerate(levels):
        color = colormap(0.3 + 0.6 * i / max(len(levels) - 1, 1))
        names = sorted(
            {
                name
                for (_, name, _, _), key in base_keys.items()
                if np.any(np.asarray(charge_dict[key])[rates == level] != 0)
            }
        )
        label = f"{level:g}"
        if names and not any(name.isdigit() for name in names):
            label = "/".join(names) + f" ({label})"
        windows = _get_contiguous_windows(rates == level)
        for j, ax in enumerate(axes):
            for k, (start, end) in enumerate(windows):
                ax.axvspan(
                    positions[start],
                    positions[end],
                    color=color,
                    alpha=alpha,
                    linewidth=0,
                    label=label if j == 0 and k == 0 else "_nolegend_",
                )

    if events is not None:
        tz = None if datetime is None else _get_tz(datetime)
        plot_dr_events(fig, axs, events, alpha=alpha, legend=False, tz=tz)

    if legend and axes[0].get_legend_handles_labels()[0]:
        axes[0].legend()

    return fig, axs


def plot_dr_events(
    fig,
    axs,
    events,
    color="tab:blue",
    alpha=0.3,
    hatch="//",
    notification=False,
    legend=True,
    tz=None,
):
    """Shades the window of each demand response event on `axs`, so that a
    timeseries such as electricity consumption can be read against the events.

    Each event covers `start_hour` to `start_hour + duration_hours` on its
    `event_date`, in local wall-clock time, matching how
    :mod:`eeco.demandresponse` selects event timesteps. Requires `matplotlib`.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure containing `axs`. Returned unmodified so calls can be chained.

    axs : matplotlib.axes.Axes or array-like of matplotlib.axes.Axes
        Axes to shade, with dates on the x axis

    events : list of dict or pandas.DataFrame
        Events from :func:`eeco.demandresponse.add_event` or
        :func:`eeco.demandresponse.events_to_dataframe`

    color : str
        Color of the event windows. Default "tab:blue"

    alpha : float
        Transparency of the shading. Default 0.3

    hatch : str or None
        matplotlib hatch pattern, so events stay visible over other shading
        such as :func:`plot_tariff_peaks`. Default "//"

    notification : bool
        Whether to also shade the `notification_hours` before each event,
        more lightly. Default False

    legend : bool
        Whether to add a legend entry for the events. Default True

    tz : str, datetime.tzinfo, or None
        Time zone of the x axis. Event times are local wall-clock times, so
        they are localized to `tz` when the plotted timestamps are tz-aware.
        Default None (tz-naive)

    Raises
    ------
    ImportError
        When `matplotlib` is not installed

    Returns
    -------
    tuple
        `fig` and `axs`, with the event windows shaded
    """
    _require_matplotlib()
    events_df = (
        events.copy() if isinstance(events, pd.DataFrame) else pd.DataFrame(events)
    )
    axes = np.atleast_1d(axs).ravel()
    for i, event in enumerate(events_df.itertuples(index=False)):
        event = event._asdict()
        start = demandresponse._window_start(
            event[demandresponse.EVENT_DATE], event[demandresponse.EVENT_START_HOUR]
        )
        end = start + pd.Timedelta(hours=event[demandresponse.EVENT_DURATION])
        notice = start - pd.Timedelta(
            hours=event.get(demandresponse.NOTIFICATION_HOURS, 0) or 0
        )
        if tz is not None:
            start, end, notice = (
                t.tz_localize(tz, ambiguous=True, nonexistent="shift_forward")
                for t in (start, end, notice)
            )
        for j, ax in enumerate(axes):
            first = j == 0 and i == 0
            ax.axvspan(
                start,
                end,
                facecolor=color,
                edgecolor=color,
                alpha=alpha,
                hatch=hatch,
                linewidth=0,
                label="DR event" if first else "_nolegend_",
            )
            if notification and notice < start:
                ax.axvspan(
                    notice,
                    start,
                    color=color,
                    alpha=alpha / 3,
                    linewidth=0,
                    label="DR notice" if first else "_nolegend_",
                )

    if legend and len(events_df) > 0:
        axes[0].legend()

    return fig, axs
