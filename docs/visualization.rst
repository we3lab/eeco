.. contents::

.. _visualization:

*************
visualization
*************

This module draws tariff charge windows and demand response events on existing
`matplotlib` axes, so they can be layered behind a consumption profile.
`matplotlib` is an optional dependency, so install it separately
(``pip install matplotlib``) to use this module.

Plot Charge Windows
===================

:func:`eeco.visualization.plot_tariff_peaks` shades the windows in which each
charge is assessed (e.g., peak, part-peak, and off-peak periods).
Each distinct rate gets its own color, from lightest (lowest rate) to darkest (highest rate).
`axs` can be a single axis or an array of axes (e.g., from ``plt.subplots(2, 1)``),
in which case every axis is shaded.

.. code-block:: python

    import matplotlib.pyplot as plt
    from eeco import costs, visualization

    charge_dict = costs.get_charge_dict(start_date, end_date, rate_data, resolution="15m")
    _, timesteps = costs.get_timesteps(start_date, end_date, resolution="15m")

    fig, ax = plt.subplots()
    ax.plot(timesteps["DateTime"], consumption_data_dict["electric"], label="consumption")
    fig, ax = visualization.plot_tariff_peaks(
        fig, ax, charge_dict, utility="electric", charge_type="energy", datetime=timesteps
    )

Plot Demand Response Events
===========================

:func:`eeco.visualization.plot_dr_events` shades each event from
:func:`eeco.demandresponse.add_event` (or a DataFrame from
:func:`eeco.demandresponse.events_to_dataframe`) with a hatched band,
optionally including its notification period.
Events can also be passed to `plot_tariff_peaks` directly with ``events=``.

.. code-block:: python

    from eeco import demandresponse as dr

    events = dr.add_event(
        None, "2024-07-10", start_hour=16, duration_hours=4, notification_hours=2,
        baseline_days=baseline_days, bid_capacity_kW=100, capacity_price=5,
    )
    fig, ax = visualization.plot_tariff_peaks(
        fig, ax, charge_dict, charge_type="demand", datetime=timesteps, events=events
    )
    # or on their own
    fig, ax = visualization.plot_dr_events(fig, ax, events, notification=True)

Event times are local wall-clock times. If the plotted timestamps are tz-aware,
pass their time zone as ``tz=`` to `plot_dr_events` (`plot_tariff_peaks` does this for you).

.. automodule:: eeco.visualization
   :members:
