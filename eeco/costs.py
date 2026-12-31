"""Functions to calculate costs from electricity consumption data."""

import calendar
import warnings
import cvxpy as cp
import numpy as np
import pandas as pd
import datetime as dt
import pyomo.environ as pyo
from itertools import compress

from .units import u
from . import utils as ut

# Column strings
HOUR_START = "hour_start"
HOUR_END = "hour_end"
MONTH_START = "month_start"
MONTH_END = "month_end"
WEEKDAY_START = "weekday_start"
WEEKDAY_END = "weekday_end"
COST = "cost"
CHARGE = "charge"
CHARGE_METRIC = "charge (metric)"
CHARGE_IMPERIAL = "charge (imperial)"
BASIC_CHARGE_LIMIT = "basic_charge_limit"
BASIC_CHARGE_LIMIT_METRIC = "basic_charge_limit (metric)"
BASIC_CHARGE_LIMIT_IMPERIAL = "basic_charge_limit (imperial)"
UTILITY = "utility"
TYPE = "type"
NAME = "name"
PERIOD = "period"
ASSESSED = "assessed"
MONTHLY = "monthly"
DAILY = "daily"
EFFECTIVE_START_DATE = "effective_start_date"
EFFECTIVE_END_DATE = "effective_end_date"
DATETIME = "DateTime"

# Utility type strings
ELECTRIC = "electric"
GAS = "gas"

# Charge type strings
CUSTOMER = "customer"
ENERGY = "energy"
DEMAND = "demand"
EXPORT = "export"
TOTAL = "total"

# Charge tier strings
PEAK = "peak"
HALF_PEAK = "half_peak"
SUPER_OFF_PEAK = "super_off_peak"
OFF_PEAK = "off_peak"

# Components `calculate_demand_cost` builds, as suffixes on a charge's `varstr`
CHARGE_COMPONENT_SUFFIXES = ("limit", "max", "max_pos")


def get_charge_name(charge, index=None):
    """
    Get a unique row name for each row of charge df.

    Parameters
    ----------
    charge : dict or pandas.Series
        The charge row data containing NAME and PERIOD fields
    index : int, optional
        Index to use if name is empty or None

    Returns
    -------
    str
        A unique name with underscores converted to dashes
    """
    try:
        name = charge[NAME]
    except KeyError:
        name = charge[PERIOD]
        warnings.warn(
            "Please update billing file to use 'name' column rather than 'period'",
            DeprecationWarning,
        )

    # If no name was given, use the index to differentiate
    if not (isinstance(name, str) and name != ""):
        name = str(index) if index is not None else ""

    # Replace underscores with dashes for unique delimiter
    return name.replace("_", "-")


def create_charge_array(
    charge, datetime, effective_start_date, effective_end_date, utility="electric"
):
    """Creates a single charge array based on the given parameters.

    Parameters
    ----------
    charge : pandas.DataFrame
        data for the charge including columns `month_start`, `month_end`,
        `weekday_start`, `weekday_end`, `hour_start`, `hour_end`, and `charge`

    datetime : pandas.DataFrame, pandas.Series, or numpy.ndarray
        If a pandas Series, it must be of type datetime.
        If a DataFrame it must have a column "DateTime" and row for each timestep

    effective_start_date : datetime.datetime
        date on which this charge becomes effective

    effective_end_date : datetime.datetime
        date at which this charge is no longer in effect (i.e., this day is excluded)

    Raises
    ------
    TypeError
        When `datetime` is not pandas.DataFrame, pandas.Series, or numpy.ndarray

    Returns
    -------
    panda.Series
        timeseries of the cost of the charge with irrelevant timesteps zeroed out
    """
    if ut.check_indexed_np_array(datetime):
        datetime = pd.to_datetime(datetime)
    elif isinstance(datetime, pd.DataFrame):
        datetime = datetime[DATETIME]
    if not isinstance(datetime, pd.Series):
        raise TypeError("'datetime' must be of type DataFrame, Series, or array")

    # calculate months, days, and hours
    weekdays = datetime.dt.weekday.values
    months = datetime.dt.month.values
    # Make sure hours are being incremented by XX-minute increments
    hours = (
        datetime.dt.hour.astype(float).values
        + datetime.dt.minute.astype(float).values / 60
    )

    # create an empty charge array
    apply_charge = (
        (months >= charge[MONTH_START])
        & (months <= charge[MONTH_END])
        & (weekdays >= charge[WEEKDAY_START])
        & (weekdays <= charge[WEEKDAY_END])
        & (hours >= charge[HOUR_START])
        & (hours < charge[HOUR_END])
        & (datetime >= effective_start_date).values
        & (datetime < effective_end_date).values
    )

    try:
        charge_array = apply_charge * charge[CHARGE_METRIC]
    except KeyError:
        warnings.warn(
            "Please switch to new 'charge (metric)' and 'charge (imperial)' format. "
            "Current behavior assumes units of therms (imperial) "
            "and converts to cubic meters (metric) when unspecified.",
            DeprecationWarning,
        )
        # if not specified, assume the old format (imperial units)
        if utility == GAS:
            # convert from therms to default units of cubic meters
            charge = charge.copy()
            charge[CHARGE] /= 2.83168  # therm per cubic meter of CH4
        charge_array = apply_charge * charge[CHARGE]
    return charge_array


def add_to_charge_array(charge_dict, key_str, charge_array):
    """Add to an existing charge array, or an array of all zeros if this charge
    array does not exist.

    This functionality is useful for noncontiguous charges that should be saved
    under the same key. For example, partial peak hours from 3-5 and 8-10 PM that
    are billing as a single demand period.

    Modifies `charge_dict` in-place, so nothing is returned.

    Parameters
    ----------
    charge_dict : dict of numpy.ndarray
        Dictionary of arrays with keys of the form
        `utility`_`charge_type`_`name`_`start_date`_`end_date`_`charge_limit`
        and values being the $ per kW (electric demand), kWh (electric energy/export),
        cubic meter / hour (gas demand), cubic meter (gas energy),
        or $ / month (customer)

    key_str : str
        The key for the charge array we'd like to modify of the form
        `utility`_`charge_type`_`name`_`start_date`_`end_date`_`charge_limit`

    charge_array : numpy.ndarray
        Value of the charge to add in $ per kW (electric demand),
        kWh (electric energy/export), cubic meter / hour (gas demand),
        cubic meter (gas energy), or $ / month (customer)
    """
    try:
        old_charge_array = charge_dict[key_str]
    except KeyError:
        old_charge_array = np.zeros(len(charge_array))

    charge_dict[key_str] = old_charge_array + charge_array


def get_timesteps(start_dt, end_dt, resolution="15m"):
    """Number of timesteps in the horizon and the corresponding datetime column.

    Parameters
    ----------
    start_dt : datetime-like
        first timestep to be included in the cost analysis.
        Accepts `datetime.datetime`, `numpy.datetime64`, and ISO-8601 strings

    end_dt : datetime-like
        end timestep of the cost analysis, exclusive.
        The last timestep returned is one `resolution` before `end_dt`.
        Accepts `datetime.datetime`, `numpy.datetime64`, and ISO-8601 strings

    resolution : str
        granularity of each timestep in string form with default value of "15m"

    Returns
    -------
    tuple of (int, pandas.DataFrame)
        the number of timesteps and a single-column DataFrame of their datetimes

    Warns
    -----
    UserWarning
        when the horizon is not a whole multiple of `resolution`, since the
        trailing partial timestep is dropped from the returned timeseries but
        still counted when prorating fixed charges
    """
    start_dt = pd.Timestamp(start_dt)
    end_dt = pd.Timestamp(end_dt)
    res_binsize_minutes = ut.get_freq_binsize_minutes(resolution)

    binsize = pd.Timedelta(minutes=res_binsize_minutes)
    if (end_dt - start_dt) % binsize:
        warnings.warn(
            f"Horizon {start_dt} to {end_dt} is not a whole multiple of the "
            f"'{resolution}' resolution. The partial timestep is dropped, "
            "but the full horizon is still used to prorate fixed charges."
        )

    ntsteps = int((end_dt - start_dt) / binsize)
    datetime = pd.DataFrame(
        pd.date_range(start_dt, periods=ntsteps, freq=binsize),
        columns=[DATETIME],
    )

    return ntsteps, datetime


def get_billing_period_scale_factor(start_dt, end_dt):
    """Fraction of a monthly billing period covered by the analysis horizon.

    The horizon's overlap with each calendar month it touches is summed, so
    horizons spanning several months are handled correctly.

    Parameters
    ----------
    start_dt : datetime-like (see :func:`get_timesteps`)
        first timestep to be included in the cost analysis

    end_dt : datetime-like (see :func:`get_timesteps`)
        end of the cost analysis, exclusive: the horizon runs up to but does
        not include `end_dt`

    Returns
    -------
    float
        the horizon's length as a fraction of a monthly billing period
    """
    horizon_start = pd.Timestamp(start_dt)
    horizon_end = pd.Timestamp(end_dt)

    scale_factor = 0.0
    month_start = horizon_start.normalize().replace(day=1)
    while month_start < horizon_end:
        days_in_month = calendar.monthrange(month_start.year, month_start.month)[1]
        if month_start.month == 12:
            next_month_start = month_start.replace(year=month_start.year + 1, month=1)
        else:
            next_month_start = month_start.replace(month=month_start.month + 1)

        overlap = min(horizon_end, next_month_start) - max(horizon_start, month_start)
        scale_factor += overlap.total_seconds() / (days_in_month * 24 * 60 * 60)
        month_start = next_month_start

    return scale_factor


class ChargeDict(dict):
    """Dictionary of charge arrays that remembers its horizon and billing periods.

    Building a new dictionary from it, e.g. `{**charge_dict}`, gives a plain `dict`
    without them.
    """

    def __init__(self, charges=(), start_dt=None, billing_period_starts=None):
        super().__init__(charges)
        self.start_dt = start_dt
        self.billing_period_starts = billing_period_starts

    def copy(self):
        return ChargeDict(self, self.start_dt, self.billing_period_starts)


def get_charge_dict(
    start_dt,
    end_dt,
    rate_data,
    resolution="15m",
    billing_period_starts=None,
):
    """Creates a dictionary where the values are charge arrays and keys are of the form
    `{utility}_{type}_{name}_{start_date}_{end_date}_{limit}`

    Parameters
    ----------
    start_dt : datetime-like (see :func:`get_timesteps`)
        first timestep to be included in the cost analysis

    end_dt : datetime-like (see :func:`get_timesteps`)
        end of the cost analysis, exclusive: the horizon runs up to but does
        not include `end_dt`

    rate_data : pandas.DataFrame
        tariff data with required columns `utility`, `type`, `basic_charge_limit`,
        `name`, `month_start`, `month_end`, `weekday_start`, `weekday_end`,
        `hour_start`, `hour_end`, and `charge` and optional columns `assessed`
        (default "monthly"), `effective_start_date`, and `effective_end_date`

    resolution : str
        granularity of each timestep in string form with default value of "15m"

    billing_period_starts : list of datetime-like, optional
        Start date of each billing period, ending with the start of the period after
        the last one, e.g. the meter read dates on the bills. Energy charges, and
        demand charges not assessed daily, are split into one charge per period,
        whose keys are the same for every horizon so long as the same list is used.
        By default, the charges are not split.

    Raises
    ------
    ValueError
        When `billing_period_starts` does not cover the whole horizon

    Returns
    -------
    ChargeDict
        dictionary of charge arrays, which also holds `start_dt` and
        `billing_period_starts` for the costing functions
    """
    # datetime.datetime and numpy.datetime64 inputs follow pandas code path
    start_dt = pd.Timestamp(start_dt)
    end_dt = pd.Timestamp(end_dt)

    period_starts = None
    if billing_period_starts is not None:
        period_starts = sorted(pd.Timestamp(day) for day in billing_period_starts)
        if (
            not period_starts
            or period_starts[0] > start_dt
            or period_starts[-1] < end_dt
        ):
            raise ValueError(
                "billing_period_starts must cover the horizon from "
                f"{start_dt} to {end_dt}, including the start of the next period"
            )

    charge_dict = ChargeDict({}, start_dt, period_starts)

    # Get the number of timesteps in a day (according to charge resolution)
    ntsteps, datetime = get_timesteps(start_dt, end_dt, resolution)

    for utility in [GAS, ELECTRIC]:
        for charge_type in [CUSTOMER, ENERGY, DEMAND, EXPORT]:
            charges = rate_data.loc[
                (rate_data[UTILITY] == utility) & (rate_data[TYPE] == charge_type),
                :,
            ]
            # if there are no charges of this type skip to the next iteration
            if charges.empty:
                continue

            try:
                effective_starts = pd.to_datetime(charges[EFFECTIVE_START_DATE])
                effective_ends = pd.to_datetime(charges[EFFECTIVE_END_DATE])
                has_effective_dates = True
            except KeyError:
                has_effective_dates = False
                # repeat start datetime for every charge
                effective_starts = pd.Series([start_dt]).repeat(len(charges))
                effective_ends = pd.Series([end_dt - dt.timedelta(days=1)]).repeat(
                    len(charges)
                )

            # numpy.unique does not work on datetimes so this is a workaround
            starts_ends = []
            for start, end in zip(effective_starts, effective_ends):
                if (start, end) not in starts_ends:
                    starts_ends.append((start, end))

            for start, end in starts_ends:
                # effective_end_date is meant to be inclusive, so add a day
                new_end = end + dt.timedelta(days=1)
                periods = [(start, new_end)]
                if billing_period_starts is not None and charge_type in [
                    ENERGY,
                    DEMAND,
                ]:
                    periods = list(zip(period_starts, period_starts[1:]))
                    if has_effective_dates:
                        periods = [
                            (max(first, start), min(last, new_end))
                            for first, last in periods
                            if first < new_end and last > start
                        ]
                effective_charges = charges.loc[
                    (effective_starts == start).values & (effective_ends == end).values,
                    :,
                ]
                try:
                    charge_limits = effective_charges[BASIC_CHARGE_LIMIT_METRIC]
                except KeyError:
                    charge_limits = effective_charges[BASIC_CHARGE_LIMIT]
                    warnings.warn(
                        "Please switch to new 'basic_charge_limit (metric)' "
                        "and 'basic_charge_limit (imperial)' format. "
                        "Current behavior assumes units of therms (imperial) "
                        "and converts to cubic meters (metric) when unspecified.",
                        DeprecationWarning,
                    )
                    if utility == GAS:
                        # convert from therms to default units of cubic meters
                        charge_limits *= 2.83168  # cubic meters per therm of CH4
                for limit in np.unique(charge_limits):
                    if np.isnan(limit):
                        limit_charges = effective_charges.loc[
                            np.isnan(charge_limits), :
                        ]
                        limit = 0
                    else:
                        limit_charges = effective_charges.loc[charge_limits == limit, :]
                    for i, idx in enumerate(limit_charges.index):
                        charge = limit_charges.loc[idx, :]
                        name = get_charge_name(charge, i)

                        try:
                            assessed = charge[ASSESSED]
                            if pd.isna(assessed):
                                assessed = MONTHLY
                        except KeyError:
                            assessed = MONTHLY

                        if charge_type == CUSTOMER:
                            try:
                                charge_array = np.array([charge[CHARGE_METRIC]])
                            except KeyError:
                                charge_array = np.array([charge[CHARGE]])
                                warnings.warn(
                                    "Please switch to new 'charge (metric)' "
                                    "and 'charge (imperial)' format. Current behavior "
                                    "assumes units of therms (imperial) and converts "
                                    "to cubic meters (metric) when unspecified.",
                                    DeprecationWarning,
                                )
                            key_str = default_varstr_alias_func(
                                utility,
                                charge_type,
                                name,
                                start.strftime("%Y%m%d"),
                                end.strftime("%Y%m%d"),
                                str(int(limit)),
                            )
                            add_to_charge_array(charge_dict, key_str, charge_array)
                        # TODO: implicit dependency on `default_varstr_alias_func`
                        # which we should brainstorm how to remove
                        elif charge_type == DEMAND and assessed == DAILY:
                            # calendar days, even if start isn't midnight
                            for new_start in pd.date_range(
                                start.normalize(), new_end, inclusive="left"
                            ):
                                charge_array = create_charge_array(
                                    charge,
                                    datetime,
                                    new_start,
                                    new_start + dt.timedelta(days=1),
                                    utility=utility,
                                )
                                key_str = default_varstr_alias_func(
                                    utility,
                                    charge_type + "-" + assessed,
                                    name,
                                    new_start.strftime("%Y%m%d"),
                                    new_start.strftime("%Y%m%d"),
                                    str(int(limit)),
                                )
                                add_to_charge_array(charge_dict, key_str, charge_array)
                        else:
                            full_charge_type = charge_type
                            if charge_type == DEMAND:
                                full_charge_type += "-" + assessed
                            for new_start, period_end in periods:
                                charge_array = create_charge_array(
                                    charge,
                                    datetime,
                                    new_start,
                                    period_end,
                                    utility=utility,
                                )
                                key_str = default_varstr_alias_func(
                                    utility,
                                    full_charge_type,
                                    name,
                                    new_start.strftime("%Y%m%d"),
                                    (period_end - dt.timedelta(days=1)).strftime(
                                        "%Y%m%d"
                                    ),
                                    str(int(limit)),
                                )
                                add_to_charge_array(charge_dict, key_str, charge_array)

    return charge_dict


def get_charge_df(
    start_dt,
    end_dt,
    rate_data,
    resolution="15m",
    keep_fixed_charges=True,
    scale_fixed_charges=True,
    scale_demand_charges=False,
):
    """Creates a dictionary where the values are charge arrays and keys are of the form
    `{utility}_{type}_{name}_{start_date}_{end_date}_{limit}`

    Parameters
    ----------
    start_dt : datetime-like (see :func:`get_timesteps`)
        first timestep to be included in the cost analysis

    end_dt : datetime-like (see :func:`get_timesteps`)
        end of the cost analysis, exclusive: the horizon runs up to but does
        not include `end_dt`

    rate_data : pandas.DataFrame
        tariff data with required columns `utility`, `type`, `basic_charge_limit`,
        `name`, `month_start`, `month_end`, `weekday_start`, `weekday_end`,
        `hour_start`, `hour_end`, and `charge` and optional columns `assessed`
        (default "monthly"), `effective_start_date`, and `effective_end_date`

    resolution : str
        granularity of each timestep in string form with default value of "15m"

    keep_fixed_charges : bool
        Whether to discard fixed (i.e., customer) charges or keep them.
        Default is True, which returns fixed (and all other) charges.

    scale_fixed_charges : bool
        If True, fixed charges will be divided amongst all time steps and scaled
        by the horizon's fraction of a billing period. If False, they will not be
        scaled but included in the first timestep only. Default is True.

    scale_demand_charges : bool

    Returns
    -------
    pandas.DataFrame
        DataFrame of charge arrays
    """
    # get the datetime array and charge dictionary
    ntsteps, datetime = get_timesteps(start_dt, end_dt, resolution)
    charge_dict = get_charge_dict(
        start_dt,
        end_dt,
        rate_data,
        resolution=resolution,
    )
    if scale_fixed_charges or scale_demand_charges:
        scale_factor = get_billing_period_scale_factor(start_dt, end_dt)
    else:
        scale_factor = 1.0

    # find the value of the fixed charge
    fixed_charge_dict = {
        key: value
        for key, value in charge_dict.items()
        if any(
            k in key for k in [f"{utility}_{CUSTOMER}" for utility in [ELECTRIC, GAS]]
        )
    }

    if keep_fixed_charges:
        # replace the fixed charge in charge_dict with its time-averaged value
        for key, value in fixed_charge_dict.items():
            if scale_fixed_charges:
                arr = np.ones(ntsteps) * value[0] * scale_factor / ntsteps
            else:  # or put the whole charge in first entry with trailing zeros
                arr = np.zeros(ntsteps)
                arr[0] = value[0]

            charge_dict[key] = arr
    else:
        # remove fixed charges from the charge_dict
        for key in fixed_charge_dict.keys():
            del charge_dict[key]

    if scale_demand_charges:
        # TODO: implicit dependency on `default_varstr_alias_func`
        # which we should brainstorm how to remove
        demand_charge_dict = {
            key: value
            for key, value in charge_dict.items()
            if (DEMAND in key) and (DAILY not in key)
        }
        for key, value in demand_charge_dict.items():
            charge_dict[key] = value * scale_factor

    charge_df = pd.DataFrame(charge_dict)
    charge_df = pd.concat([datetime, charge_df], axis=1)
    # remove all zero columns
    charge_df = charge_df.loc[:, (charge_df != 0).any(axis=0)]
    return charge_df


def get_charge_window(charge_array, model=None):
    """Timesteps at which a charge is actually assessed and nonzero.

    Parameters
    ----------
    charge_array : numpy.ndarray
        Array of charges in $/kWh, $/kW, $/therm, or $/m3

    model : pyomo.environ.Model
        The model object associated with the problem. Default is None, in which
        case positions into `charge_array` are returned rather than index values.

    Returns
    -------
    list
        Positions into `charge_array` where the charge is nonzero, or the
        corresponding `model._var_index` values when a Pyomo `model` is given
    """
    positions = np.nonzero(np.asarray(charge_array, dtype=float))[0]
    if model is None or not hasattr(model, "_var_index"):
        return [int(position) for position in positions]
    return [model._var_index[position] for position in positions]


def get_prev_demand_dict(
    charge_dict,
    usage_data,
    start_dt=None,
    billing_period_starts=None,
    prev_dict=None,
):
    """Compute a new or updated previous max demand charge dict for use in costing.

    For each charge in charge_dict, resets the tracked maximum to zero at the
    start of the relevant timeframe. Then accumulates the running maximum.

    Parameters
    ----------
    charge_dict : dict
        Maps charge key strings to charge arrays (numpy arrays or cp.Expression).

    usage_data : numpy.ndarray
        Array of consumption values for the current timestep window.

    start_dt : datetime-like (see :func:`get_timesteps`), optional
        Start datetime of the current optimization window.
        Defaults to the one `charge_dict` was created with.

    billing_period_starts : list, optional
        List of datetimes marking the start of each billing period.
        Defaults to the one `charge_dict` was created with.

    prev_dict : dict, optional
        Existing previous-max dict to update. Defaults to empty dict.

    Returns
    -------
    dict
        Mapping of charge key to {"demand": running peak demand,
        "cost": running max of usage within the tier * charge}
    """
    if start_dt is None:
        start_dt = charge_dict.start_dt
    if billing_period_starts is None:
        billing_period_starts = charge_dict.billing_period_starts
    prev_dict = dict(prev_dict or {})
    usage_data = np.asarray(usage_data, dtype=float)
    for charge_name, charge_array in charge_dict.items():
        entry = prev_dict.get(charge_name) or {DEMAND: 0.0, COST: 0.0}
        if start_dt in billing_period_starts or (
            DAILY in charge_name.split("_")[1] and pd.Timestamp(start_dt).hour == 0
        ):
            entry = {DEMAND: 0.0, COST: 0.0}
        charge_array = np.asarray(charge_array, dtype=float)
        active = get_charge_window(charge_array)
        window_demand = float(np.max(usage_data[active])) if active else 0.0
        # only the demand between this tier's limit and the next is billed here
        key_substr, limit = charge_name.rsplit("_", 1)
        limit = float(limit)
        next_limit = get_next_limit(key_substr, limit, charge_dict.keys())
        tier_usage = np.clip(usage_data, limit, next_limit) - limit
        prev_dict[charge_name] = {
            DEMAND: max(entry[DEMAND], window_demand),
            COST: max(entry[COST], float(np.max(tier_usage * charge_array))),
        }
    return prev_dict


def get_billing_period_mask(charge_dict, key, n_steps, resolution="15m"):
    """Finds the timesteps in the billing period that a charge belongs to.

    This is the whole billing period, even if the charge is only in effect for part
    of it, since consumption from the whole period counts towards tiered charges.

    Parameters
    ----------
    charge_dict : dict
        Charge arrays from :func:`get_charge_dict`

    key : str
        Key of the charge in `charge_dict`

    n_steps : int
        Number of timesteps in the horizon

    resolution : str
        granularity of each timestep in string form with default value of "15m"

    Returns
    -------
    numpy.ndarray
        Boolean array, True for timesteps in the billing period. All True if
        `charge_dict` has no billing periods.
    """
    in_period = np.ones(n_steps, dtype=bool)
    period_starts = getattr(charge_dict, "billing_period_starts", None)
    if period_starts is None:
        return in_period

    charge_start = pd.Timestamp(parse_charge_key(key)[3])
    timesteps = pd.date_range(
        charge_dict.start_dt,
        periods=n_steps,
        freq=pd.Timedelta(minutes=ut.get_freq_binsize_minutes(resolution)),
    )
    for first, last in zip(period_starts, period_starts[1:]):
        # keys only hold the date
        if first.normalize() <= charge_start < last.normalize():
            in_period = np.asarray((timesteps >= first) & (timesteps < last))
    return in_period


def get_prev_consumption_dict(
    charge_dict, usage_data_dict, resolution="15m", prev_dict=None
):
    """Compute a new or updated previous consumption dict for use in costing.

    Adds the consumption in each billing period to the energy charges of that period.

    Parameters
    ----------
    charge_dict : dict
        Charge arrays from :func:`get_charge_dict` for the current window

    usage_data_dict : dict
        Imported electricity (kW) and gas (cubic meters / hour) in the current
        window as numpy arrays, with keys "electric" and "gas"

    resolution : str
        granularity of each timestep in string form with default value of "15m"

    prev_dict : dict, optional
        Existing previous consumption dict to update. Defaults to empty dict.

    Returns
    -------
    dict
        Mapping of energy charge key to consumption in kWh or cubic meters
    """
    prev_dict = dict(prev_dict or {})
    n_per_hour = int(60 / ut.get_freq_binsize_minutes(resolution))
    for key in charge_dict:
        utility, charge_type = parse_charge_key(key)[:2]
        if charge_type != ENERGY:
            continue
        usage = np.asarray(usage_data_dict[utility], dtype=float)
        in_period = get_billing_period_mask(charge_dict, key, len(usage), resolution)
        prev_dict[key] = (
            prev_dict.get(key, 0.0) + float(usage[in_period].sum()) / n_per_hour
        )
    return prev_dict


def get_charge_records(model):
    """Handles on the Pyomo components built for each charge.

    Keyed the same way as `prev_demand_dict` by the original
    `charge_dict` key, so a caller never has to rebuild a variable name that
    `varstr_alias_func` may have changed.

    Parameters
    ----------
    model : pyomo.environ.Model
        A model that `calculate_cost` has already built costs on

    Raises
    ------
    ValueError
        When no charges have been recorded on `model`

    Returns
    -------
    dict
        Keyed by `charge_dict` key. Each entry holds the `varstr` and
        `charge_type` strings alongside the `limit`, `max`, and `max_pos`
        components named in `CHARGE_COMPONENT_SUFFIXES`, which are None for
        charges that built none
    """
    if not hasattr(model, "_eeco_charges"):
        raise ValueError(
            "No charges recorded on this model. Call calculate_cost or "
            "calculate_itemized_cost with a Pyomo model first."
        )
    return dict(model._eeco_charges)


def default_varstr_alias_func(
    utility, charge_type, name, start_date, end_date, charge_limit
):
    """Default function for creating the variable name strings for each charge
    in the tariff sheet. Can be overwritten in the function call to `calculate_cost`
    to customize variable names.

    Parameters
    ----------
    utility : str
        Name of the utility ('electric' or 'gas')

    charge_type : str
        Name of the `charge_type` ('demand', 'energy', or 'customer')

    name : str
        The name of the period for this charge (e.g., 'all-day' or 'on-peak')

    start_date : str
        The inclusive start date for this charge

    end_date : str
        The exclusive end date for this charge

    charge_limit : str
        The consumption limit for this tier of charges converted to a string

    Returns
    -------
    str
        Variable name of the form
        `utility`_`charge_type`_`name`_`start_date`_`end_date`_`charge_limit`
    """
    return f"{utility}_{charge_type}_{name}_{start_date}_{end_date}_{charge_limit}"


def parse_charge_key(key):
    """Splits a charge key into its fields, inverting `default_varstr_alias_func`.

    Parameters
    ----------
    key : str
        Charge key of the form
        `utility`_`charge_type`_`name`_`start_date`_`end_date`_`charge_limit`

    Raises
    ------
    ValueError
        When `key` has fewer than six underscore-separated fields

    Returns
    -------
    tuple of str
        `utility`, `charge_type`, `name`, `start_date`, `end_date`, `charge_limit`
    """
    parts = key.split("_")
    if len(parts) < 6:
        raise ValueError(f"Invalid charge key format: {key}")
    # read from both ends, since `name` may itself contain underscores
    return (*parts[:2], "_".join(parts[2:-3]), *parts[-3:])


def get_next_limit(key_substr, current_limit, keys):
    """Finds the next charge limit for the charge represented by `key`

    Parameters
    ----------
    key_substr : str
        The beginnging of the key for which we want to get the next limit
        (i.e., `{utility}_{type}_{name}_{start_date}_{end_date}`)

    current_limit : int
        The limit for the current tier

    keys : list of str
        List of all the keys in the charge dictionary

    Returns
    -------
    float
        limit in the tier after `key`, which is `inf` if there is no higher tier
    """
    matching_keys = [key_substr in key for key in keys]
    limits = sorted(
        [float(parse_charge_key(key)[-1]) for key in compress(keys, matching_keys)]
    )
    try:
        matching_idx = limits.index(current_limit)
        return limits[matching_idx + 1]
    except IndexError:
        return float("inf")


def calculate_demand_cost(
    charge_array,
    consumption_data,
    limit=0,
    next_limit=float("inf"),
    prev_demand=0,
    prev_demand_cost=0,
    consumption_estimate=0,
    scale_factor=1,
    model=None,
    varstr="",
):
    """Calculates the cost of given demand charges for the given billing rate structure,
    utility, and consumption information

    Parameters
    ----------
    charge_array : array
        Array of charge cost (in $/kW)

    consumption_data : numpy.ndarray, cvxpy.Expression, or pyomo.environ.Var
        Baseline electrical or gas usage data as an optimization variable object

    limit : float
        The total consumption, or limit, that this charge came into effect.
        Default is 0

    next_limit : float
        The total consumption, or limit, that the next charge comes into effect.
        Default is float('inf') indicating that there is no higher tier

    prev_demand : float
        The previous maximum demand for this charge during the same billing period.
        Only used for optimizing on a horizon shorter than the billing period,
        so the default is 0

    prev_demand_cost : float
        The previous cost for this demand charge during the same billing period.
        Only used for optimizing on a horizon shorter than the billing period,
        so the default is 0

    consumption_estimate : float, array
        Estimate of the total consumption from baseline data in kW, therms/hr OR m3/hr.
        Only used when `consumption_data` is cvxpy.Expression or pyomo.environ.Var
        for convex relaxation of tiered charges, while numpy.ndarray `consumption_data`
        will use actual consumption and ignore the estimate.

    scale_factor : float
        Optional factor for scaling demand charges relative to energy charges
        when the optimization/simulation period is not a full billing cycle.
        Applied to monthly charges where end_date - start_date > 1 day.
        Default is 1.

    model : pyomo.Model
        The model object associated with the problem.
        Only used in the case of Pyomo, so `None` by default.

    varstr : str
        Name of the variable to be created if using a Pyomo `model`

    Returns
    -------
    (cvxpy.Expression, pyomo.environ.Var, or float), pyomo.Model
        tuple with the first entry being a float,
        cvxpy Expression, or pyomo Var representing demand charge costs
        in USD for the given `charge_array` and `consumption_data`
        and the second entry being the pyomo model object (or None)
    """

    if isinstance(prev_demand, cp.Expression):  # for cp.Parameter
        consumption_max = None  # evaluate later for parameterized prev_demand
    elif ut.check_nonindexed_python_type(consumption_estimate):
        consumption_max = max(float(consumption_estimate), prev_demand)
    else:
        consumption_max = max(max(consumption_estimate), prev_demand)

    if ut.check_indexed_np_array(consumption_data):
        if np.any(consumption_data < 0):
            warnings.warn(
                "Demand calculation includes negative values. Pass in "
                "positive values or run calculate_cost with a decomposition_type",
                UserWarning,
            )
        if (np.max(consumption_data) >= limit) or (
            (prev_demand >= limit) and (prev_demand <= next_limit)
        ):
            if np.max(consumption_data) >= next_limit:
                demand_charged, model = ut.multiply(next_limit - limit, charge_array)
            else:
                demand_charged, model = ut.multiply(
                    consumption_data - limit, charge_array
                )
        else:  # ignore if current and previous maxima outside of charge limit
            demand_charged = np.array([0])
    elif ut.check_indexed_pyomo_type(consumption_data):
        if consumption_max >= limit:
            if consumption_max <= next_limit:
                model.add_component(
                    varstr + "_limit",
                    pyo.Var(
                        consumption_data.index_set(), initialize=0, bounds=(None, None)
                    ),
                )
                var = model.find_component(varstr + "_limit")

                def const_rule(model, t):
                    return var[t] == consumption_data[t] - limit

                constraint = pyo.Constraint(
                    consumption_data.index_set(), rule=const_rule
                )
                model.add_component(varstr + "_limit_constraint", constraint)

                demand_charged, model = ut.multiply(
                    var,
                    charge_array,
                    model=model,
                    varstr=varstr + "_multiply",
                )
            else:
                demand_charged, model = ut.multiply(
                    next_limit - limit,
                    charge_array,
                    model=model,
                    varstr=varstr + "_multiply",
                )
        else:
            demand_charged = np.array([0])
    elif ut.check_cvx_type(consumption_data):
        _use_param = consumption_max is None  # True when prev_demand is a cp.Parameter
        if _use_param or consumption_max >= limit:
            if not _use_param and consumption_max > next_limit:
                demand_charged, model = ut.multiply(
                    next_limit - limit,
                    charge_array,
                    model=model,
                    varstr=varstr + "_multiply",
                )
            else:
                demand_charged, model = ut.multiply(
                    consumption_data - limit,
                    charge_array,
                    model=model,
                    varstr=varstr + "_multiply",
                )
        else:
            demand_charged = np.array([0])
    else:
        raise ValueError(
            "consumption_data must be of type numpy.ndarray, "
            "cvxpy.Expression, or pyomo.environ.Var"
        )

    if model is None:
        # Skip unassessed timesteps, then clamp back the >= 0 they provided
        window = (
            []
            if isinstance(charge_array, cp.Expression)
            else get_charge_window(charge_array)
        )
        if window and get_charge_array_length(demand_charged) == len(charge_array):
            demand_charged = demand_charged[window]
        max_raw, _ = ut.max(demand_charged)
        max_var, _ = ut.max_pos(max_raw)
        max_pos_val, max_pos_model = ut.max_pos(max_var - prev_demand_cost)
        return max_pos_val * scale_factor, max_pos_model
    else:
        # Clamp at zero so demand below the tier limit isn't calculated as a credit.
        max_raw, model = ut.max(
            demand_charged,
            model=model,
            varstr=varstr + "_max_raw",
            index_set=get_charge_window(charge_array, model),
        )
        max_var, model = ut.max_pos(max_raw, model=model, varstr=varstr + "_max")
        max_pos_val, max_pos_model = ut.max_pos(
            max_var - prev_demand_cost, model=model, varstr=varstr + "_max_pos"
        )
        return max_pos_val * scale_factor, max_pos_model


def calculate_energy_cost(
    charge_array,
    consumption_data,
    n_per_hour,
    limit=0,
    next_limit=float("inf"),
    prev_consumption=0,
    consumption_estimate=0,
    model=None,
    varstr="",
    in_period=None,
):
    """Calculates the cost of given energy charges for the given billing rate
    structure, utility, and consumption information.

    Parameters
    ----------
    charge_array : numpy.ndarray
        Array of the charges in $/kWh for electric and $/cubic meter for gas

    consumption_data : numpy.ndarray cvxpy.Expression, or pyomo.environ.Var
        Baseline electrical or gas usage data as an optimization variable object

    n_per_hour : int
        Divisor for the indexed consumption data elements,
        based on the timeseries resolution

    limit : float
        The total consumption, or limit, that this charge came into effect.
        Default is 0

    next_limit : float
        The total consumption, or limit, that the next charge comes into effect.
        Default is float('inf') indicating that there is no higher tier

    prev_consumption : float
        Consumption from within this billing period but outside the horizon window
        (e.g., previously in the month). Necessary for moving-horizon optimization.
        Default is 0

    consumption_estimate : float, array
        Estimate of the total monthly energy consumption from baseline data
        in kWh, therms OR cubic meters.
        Only used when `consumption_data` is cvxpy.Expression or pyomo.environ.Var
        for convex relaxation of tiered charges, while numpy.ndarray `consumption_data`
        will use actual consumption and ignore the estimate.

    model : pyomo.Model
        The model object associated with the problem.
        Only used in the case of Pyomo, so `None` by default.

    varstr : str
        Name of the variable to be created if using a Pyomo `model`

    in_period : numpy.ndarray, optional
        Boolean array of the timesteps whose consumption counts towards `limit`
        (see :func:`get_billing_period_mask`). Default is None, meaning all of them.

    Raises
    ------
    ValueError
        When invalid `utility`, `charge_type`, or `assessed`
        is provided in `charge_arrays`

    Returns
    -------
    (cvxpy.Expression, pyomo.environ.Var, or float), pyomo.Model
        tuple with the first entry being a float,
        cvxpy Expression, or pyomo Var representing energy charge costs
        in USD for the given `charge_array` and `consumption_data`
        and the second entry being the pyomo model object (or None)
    """
    cost = 0
    if hasattr(consumption_data, "shape"):
        n_steps = consumption_data.shape[0]
    else:  # Pyomo does not support shape attribute
        n_steps = len(consumption_data)

    if ut.check_indexed_np_array(consumption_data):
        if np.any(consumption_data < 0):
            warnings.warn(
                "Energy calculation includes negative values. Pass in "
                "positive values or run calculate_cost with a decomposition_type",
                UserWarning,
            )

        energy = prev_consumption
        # set the flag if we are starting with previous consumption that lands us
        # within the current tier of charge limits
        within_limit_flag = energy >= float(limit) and energy < float(next_limit)
        for i in range(n_steps):
            if in_period is not None and not in_period[i]:
                continue
            energy += consumption_data[i] / n_per_hour
            # only add to charges if already within correct charge limits
            if within_limit_flag:
                # went over next charge limit on this iteration
                # set flag to false to avoid overcounting after this iteration
                if energy >= float(next_limit):
                    within_limit_flag = False
                    cost += (
                        max(
                            float(next_limit)
                            + consumption_data[i] / n_per_hour
                            - energy,
                            0,
                        )
                        * charge_array[i]
                    )
                else:
                    cost += consumption_data[i] / n_per_hour * charge_array[i]
            # went over existing charge limit on this iteration
            elif energy >= float(limit) and energy < float(next_limit):
                within_limit_flag = True
                cost += max(energy - float(limit), 0) * charge_array[i]

    elif ut.check_indexed_pyomo_type(consumption_data) or ut.check_cvx_type(
        consumption_data
    ):
        # private copy of charge array to avoid carrying over zeroed tiered charges
        charge_array = np.array(charge_array, copy=True)
        tier_active = not np.isinf(next_limit) or (not np.isinf(limit) and limit > 0)

        if tier_active:
            if (
                np.isinf(next_limit)
                and charge_array.size > 0
                and np.all(charge_array == charge_array[0])
            ):
                # A flat top tier can skip the relaxation
                rate = float(charge_array[0])
                total_expr, model = ut.sum(
                    consumption_data, model=model, varstr=varstr + "_sum"
                )
                over_limit, model = ut.max_pos(
                    total_expr / n_per_hour + prev_consumption - limit,
                    model=model,
                    varstr=varstr + "_over_limit",
                )
                return rate * over_limit, model

            # Convex approximation: `consumption_estimate` fixes this tier's
            # timestep window up front, zeroing `charge_array` outside it.
            # Scalar estimates are assumed to be split evenly.
            if ut.check_nonindexed_python_type(consumption_estimate):
                consumption_per_timestep = consumption_estimate / n_steps
                consumption_estimate = np.ones(n_steps) * consumption_per_timestep
            else:
                consumption_estimate = np.asarray(consumption_estimate, dtype=float)
                if consumption_estimate.shape != (n_steps,):
                    raise ValueError(
                        "consumption_estimate must be a scalar or a 1-D array of "
                        f"length {n_steps} (one value per timestep); got shape "
                        f"{consumption_estimate.shape}."
                    )

            if in_period is not None:
                consumption_estimate = consumption_estimate * in_period
            cumulative_consumption = np.cumsum(consumption_estimate) + prev_consumption
            total_consumption = cumulative_consumption[-1]

            start_idx = np.argmax(cumulative_consumption > float(limit))
            # if not found argmax returns 0, but whole charge array should be zeroed
            if (start_idx == 0) and (total_consumption <= float(limit)):
                charge_array[:] = 0
            else:
                charge_array[:start_idx] = 0  # 0 for charge array before start index
            end_idx = np.argmax(cumulative_consumption > float(next_limit))
            # before applying end_idx ensure (1) that next limit exists
            # and (2) that it is higher than total consumption
            if not (np.isinf(next_limit) or (total_consumption <= float(next_limit))):
                charge_array[end_idx:] = 0  # 0 for charge array after end index

        charge_expr, model = ut.multiply(
            consumption_data, charge_array, model=model, varstr=varstr + "_multiply"
        )
        sum_result, model = ut.sum(charge_expr, model=model, varstr=varstr + "_sum")
        cost, model = ut.max_pos(
            sum_result / n_per_hour,
            model=model,
            varstr=varstr,
        )
    else:
        raise ValueError(
            "consumption_data must be of type numpy.ndarray, "
            "cvxpy.Expression, or pyomo.environ.Var"
        )
    return cost, model


def calculate_export_revenue(
    charge_array, consumption_data, n_per_hour, model=None, varstr=""
):
    """Calculates the export revenues for the given billing rate structure,
    utility, and consumption information.

    Only flat rates for exports are supported (in $ / kWh).
    Returns positive revenue values that should be subtracted from total cost.

    Parameters
    ----------
    charge_array : numpy.ndarray
        array with price per kWh sold back to the grid

    consumption_data : numpy.ndarray, cvxpy.Expression, or pyomo.environ.Var
        Magnitude of exported electrical or gas usage data
        as an optimization variable object.
        Should be positive values.

    n_per_hour : int
        Divisor for the indexed consumption data elements,
        based on the timeseries resolution

    model : pyomo.Model
        The model object associated with the problem.
        Only used in the case of Pyomo, so `None` by default.

    varstr : str
        Name of the variable to be created if using a Pyomo `model`

    Raises
    ------
    ValueError
        When invalid `utility`, `charge_type`, or `assessed`
        is provided in `charge_arrays`

    Returns
    -------
    (cvxpy.Expression, pyomo.environ.Var, or float), pyomo.Model
        tuple with the first entry being a float,
        cvxpy Expression, or pyomo Var representing export revenues
        in USD for the given `charge_array` and `export_data`
        and the second entry being the pyomo model object (or None)
    """
    if ut.check_indexed_np_array(consumption_data):
        if np.any(consumption_data < 0):
            warnings.warn(
                "Export revenue calculation includes negative values. Pass in "
                "positive values or run calculate_cost with a decomposition_type",
                UserWarning,
            )
        return np.sum(consumption_data * charge_array) / n_per_hour, model

    elif ut.check_indexed_pyomo_type(consumption_data) or ut.check_cvx_type(
        consumption_data
    ):
        cost_expr, model = ut.multiply(
            consumption_data,
            charge_array,
            model=model,
            varstr=varstr + "_multiply",
        )
        export_revenue, model = ut.sum(cost_expr, model=model, varstr=varstr + "_sum")

        return export_revenue / n_per_hour, model
    else:
        raise ValueError(
            "consumption_data must be of type numpy.ndarray, "
            "cvxpy.Expression, or pyomo.environ.Var"
        )


def get_conversion_factors(electric_consumption_units, gas_consumption_units):
    """Calculate conversion factors for electric and gas utilities.

    Parameters
    ----------
    electric_consumption_units : pint.Unit
        Units for the electricity consumption data
    gas_consumption_units : pint.Unit
        Units for the gas consumption data

    Returns
    -------
    dict
        Dictionary with conversion factors for each utility type
    """
    conversion_factors = {}
    conversion_factors[ELECTRIC] = (1 * electric_consumption_units).to(u.kW).magnitude
    conversion_factors[GAS] = (
        (1 * gas_consumption_units).to(u.meter**3 / u.hour).magnitude
    )
    return conversion_factors


def check_linear_decomposition_dict(charge_dict):
    """Warn if charges break the conditions under which a linear split is exact.

    With `decomposition_type="linear"`, importing and exporting in the same
    timestep is only suboptimal when export charge <= energy charge and energy and
    demand charges are non-negative. Only numpy charge arrays are checked.

    Parameters
    ----------
    charge_dict : dict
        Charge dictionary as passed to `calculate_cost`
    """
    energy_sums = {}
    export_sums = {}
    for key, charge_array in charge_dict.items():
        if not ut.check_indexed_np_array(charge_array):
            continue
        utility, full_charge_type, _, _, _, limit_str = parse_charge_key(key)
        charge_type = full_charge_type.replace(DAILY, "").replace(MONTHLY, "")
        charge_type = charge_type.replace("-", "")

        if charge_type in (ENERGY, DEMAND) and np.any(charge_array < 0):
            warnings.warn(
                f"Negative {utility} {charge_type} charge in '{key}' with "
                "decomposition_type='linear'. The LP split may import and "
                "export simultaneously.",
                UserWarning,
            )
        if charge_type == ENERGY and int(limit_str) == 0:
            energy_sums[utility] = energy_sums.get(utility, 0) + charge_array
        elif charge_type == EXPORT:
            export_sums[utility] = export_sums.get(utility, 0) + charge_array

    # only utilities with both an energy and an export charge can have arbitrage
    for utility, export_charge in export_sums.items():
        energy_charge = energy_sums.get(utility)
        if (
            energy_charge is not None
            and np.shape(energy_charge) == np.shape(export_charge)
            and np.any(export_charge > energy_charge)
        ):
            warnings.warn(
                f"{utility} export charge exceeds energy charge in at least one "
                "timestep with decomposition_type='linear'. The LP split may "
                "import and export simultaneously (arbitrage).",
                UserWarning,
            )


def check_import_export_dict(consumption_data_dict):
    """Raise if user-provided imports and exports are both nonzero in a timestep.

    Only utilities already given as ``{"imports": ..., "exports": ...}`` with
    numeric array values are checked; symbolic (cvxpy/pyomo) values are skipped.

    Parameters
    ----------
    consumption_data_dict : dict
        Consumption data as passed to `calculate_cost`

    Raises
    ------
    ValueError
        If any timestep has both imports and exports greater than zero
    """
    for utility, data in consumption_data_dict.items():
        if not (isinstance(data, dict) and "imports" in data and "exports" in data):
            continue
        imports, exports = data["imports"], data["exports"]
        # with no decomposition, imports and exports alias the same net series
        if imports is exports:
            continue
        if not (
            isinstance(imports, (np.ndarray, list, tuple))
            and isinstance(exports, (np.ndarray, list, tuple))
        ):
            continue
        imports, exports = np.asarray(imports), np.asarray(exports)
        if imports.shape != exports.shape:
            continue
        ut.check_simultaneous_import_export(
            imports, exports, varstr=utility, raise_error=True
        )


def get_converted_consumption_data(
    consumption_data_dict, conversion_factors, decomposition_type, model=None, big_m=1e6
):
    """Ensure consumption_data_dict has imports/exports structure
    with proper unit conversion.

    Parameters
    ----------
    consumption_data_dict : dict
        Dictionary with utility keys and consumption data values
    conversion_factors : dict
        Dictionary with conversion factors for each utility type
    decomposition_type : {"absolute_value", "binary_big_M", "linear", None}
        Type of decomposition to apply
    model : pyomo.Model, optional
        Pyomo model object for optimization variables

    Returns
    -------
    tuple
        - consumption_data_dict with imports/exports structure
        - pyomo ConcreteModel, list of cvxpy constraints, or None
    """
    cvxpy_constraints = []
    for utility in consumption_data_dict.keys():
        conversion_factor = conversion_factors[utility]

        # Check if this utility already has imports/exports structure
        if (
            isinstance(consumption_data_dict[utility], dict)
            and "imports" in consumption_data_dict[utility]
            and "exports" in consumption_data_dict[utility]
        ):
            # Apply conversion if conversion factor is nonzero
            if conversion_factor != 1.0:
                # Apply conversion if not already done
                imports_varstr = utility + "_imports_converted"
                if model is None or not hasattr(model, imports_varstr):
                    consumption_data_dict[utility]["imports"], model = ut.multiply(
                        consumption_data_dict[utility]["imports"],
                        conversion_factor,
                        model=model,
                        varstr=imports_varstr,
                    )
                    consumption_data_dict[utility]["exports"], model = ut.multiply(
                        consumption_data_dict[utility]["exports"],
                        conversion_factor,
                        model=model,
                        varstr=utility + "_exports_converted",
                    )
            continue
        else:  # create imports/exports
            # Convert if not already done
            converted_varstr = utility + "_converted"
            if model is None or not hasattr(model, converted_varstr):
                converted_consumption, model = ut.multiply(
                    consumption_data_dict[utility],
                    conversion_factor,
                    model=model,
                    varstr=converted_varstr,
                )

            if decomposition_type in ut.DECOMPOSITION_TYPES:
                # Decompose consumption data into positive and negative components
                # with constraint that total = positive - negative
                # (where negative is stored as positive magnitude)
                pos_name, neg_name = ut.get_decomposed_var_names(utility)

                # Decompose if not already done
                if model is None or not hasattr(model, pos_name):
                    imports, exports, decomp_objects = ut.decompose_consumption(
                        converted_consumption,
                        model=model,
                        varstr=utility,
                        decomposition_type=decomposition_type,
                        big_m=big_m,
                    )
                    # cvxpy returns constraints to collect. Pyomo returns the model
                    if isinstance(decomp_objects, list):
                        cvxpy_constraints.extend(decomp_objects)
                    else:
                        model = decomp_objects

                consumption_data_dict[utility] = {
                    "imports": imports,
                    "exports": exports,
                }
            elif decomposition_type is None:
                # force conversion of numpy data to avoid incorrect cost computation
                is_np = isinstance(converted_consumption, np.ndarray)
                if is_np:
                    if np.any(converted_consumption < 0):
                        warnings.warn(
                            "Consumption profile includes negative values and will be "
                            "automatically clipped to positive to ensure valid bill "
                            "calculation. This likely means the optimization problem "
                            "was malformed. Please re-run `calculate_cost` "
                            "with a decomposition_type",
                            UserWarning,
                        )
                    consumption_data_dict[utility] = {
                        "imports": (np.maximum(converted_consumption, 0)),
                        "exports": (np.maximum(-converted_consumption, 0)),
                    }
                else:
                    consumption_data_dict[utility] = {
                        "imports": converted_consumption,
                        "exports": converted_consumption,
                    }
            else:
                raise NotImplementedError(
                    f"Decomposition type '{decomposition_type}' not supported"
                )

    if model is not None:
        return consumption_data_dict, model
    return consumption_data_dict, cvxpy_constraints or None


def get_charge_array_length(charge_array):
    """Number of timesteps in a charge array for np and cvxpy objects.

    Parameters
    ----------
    charge_array : numpy.ndarray or cvxpy.Expression
        array of charges per timestep

    Returns
    -------
    int
        number of timesteps in `charge_array`
    """
    if isinstance(charge_array, cp.Expression):
        return charge_array.size
    return len(charge_array)


def get_charge_array_duration(key):
    """Parse a charge array key to determine the duration of the charge period in days.

    Parameters
    ----------
    key : str
        Charge key of form `utility_charge_type_name_start_date_end_date_charge_limit`
        where start_date and end_date are in YYYYMMDD or YYYY-MM-DD format

    Returns
    -------
    int
        Duration of the charge period in days

    Raises
    ------
    ValueError
        If the key format is invalid or dates cannot be parsed
    """
    _, _, _, start_date_str, end_date_str, _ = parse_charge_key(key)

    # Allow 2 date formats
    date_formats = ["%Y%m%d", "%Y-%m-%d"]

    for date_format in date_formats:
        try:
            start_date = dt.datetime.strptime(start_date_str, date_format)
            end_date = dt.datetime.strptime(end_date_str, date_format)
            return (end_date - start_date).days + 1
        except ValueError:
            continue

    raise ValueError(
        f"Invalid date format in charge key {key}:"
        f"cannot parse dates '{start_date_str}' and '{end_date_str}'"
    )


def calculate_cost(
    charge_dict,
    consumption_data_dict,
    electric_consumption_units=u.kW,
    gas_consumption_units=u.meters**3 / u.hour,
    resolution="15m",
    prev_demand_dict=None,
    prev_consumption_dict=None,
    consumption_estimate=0,
    desired_utility=None,
    desired_charge_type=None,
    demand_scale_factor=1,
    fixed_scale_factor=1,
    model=None,
    decomposition_type=None,
    big_m=1e6,
    varstr_alias_func=default_varstr_alias_func,
):
    """Calculates the cost of given charges (demand or energy) for the given
    billing rate structure, utility, and consumption information as a
    cvxpy expression or numpy array

    Parameters
    ----------
    charge_dict : dict
        dictionary of arrays with keys of the form
        `utility`_`charge_type`_`name`_`start_date`_`end_date`_`charge_limit`
        and values being the $ per kW (electric demand), kWh (electric energy/export),
        cubic meter / hour (gas demand), cubic meter (gas energy),
        or $ / month (customer)

    consumption_data_dict : dict
        Baseline electrical and gas usage data as an optimization variable object
        with keys "electric" and "gas". Supports two formats:

        Default format:
            Values are cumulative consumption data
            Example: {"electric": np.array([]), "gas": np.array([])}

        Extended format for imports/exports:
            Values are dictionaries with decomposed "imports" and "exports" keys
            Example: {"electric": {"imports": np.array([]), "exports": np.array([])}}

        Values must be of type numpy.ndarray, cvxpy.Expression, or pyomo.environ.Var.

    electric_consumption_units : pint.Unit
        Units for the electricity consumption data. Default is kW

    gas_consumption_units : pint.Unit
        Units for the natural gas consumption data. Default is cubic meters / hour

    resolution : str
        String of the form `[int][str]` giving the temporal resolution
        on which charges are assessed, the `str` portion corresponds to
        numpy.timedelta64 types for example '15m' specifying demand charges
        that are applied to 15-minute intervals of electricity consumption

    prev_demand_dict : dict
        Nested dictionary previous maximmum demand charges with an entry of the form
        {"cost" : float, "demand" : float} for each charge.
        Default is None, which results in an a prev_demand and prev_demand_cost
        of zero for all charges.

    prev_consumption_dict : dict
        Dictionary of previous total energy consumption with a key for each charge
        to be used when starting the cost calculation partway into a billing period
        (e.g., while using a moving horizon that is shorter than a month).
        Default is None, resulting in an a prev_consumption of zero for all charges.

    consumption_estimate : float, array, dict
        Estimate of the total monthly demand or energy consumption from baseline data.
        Only used when `consumption_data` is cvxpy.Expression or pyomo.environ.Var
        for convex relaxation of tiered charges, while numpy.ndarray `consumption_data`
        will use actual consumption and ignore the estimate. If consumption estimate is
        a float, int, it is assumed to carry units of kWh, therms OR m3. If consumption
        estimate is array-like it is assumed to carry units of kW, therms/hr OR m3/hr.
        If consumption estimate is a dict, it should have keys matching the charge dict.

    desired_charge_type : list or str
        Name of desired charge type for itemized costs.
        Either 'customer', 'energy', 'demand', 'export', or a list of charge types.
        Default is None, meaning that all costs will be summed together.

    desired_utility : list or str
        Name of desired utility for itemized costs.
        Either 'electric', 'gas', or a list of utilities (e.g., ['electric', 'gas']).
        Default is None, meaning that all costs will be summed together.

    demand_scale_factor : float
        Optional factor for scaling demand charges relative to energy charges
        when the optimization/simulation period is not a full billing cycle.
        Applied to monthly charges where end_date - start_date > 1 day.
        Default is 1

    fixed_scale_factor : float
        Optional factor for scaling fixed (customer) charges relative to energy
        charges when the optimization/simulation period is not a full billing
        cycle. Applied to the whole customer charge, which is otherwise billed
        in full regardless of horizon length. Default is 1

    model : pyomo.Model
        The model object associated with the problem.
        Only used in the case of Pyomo, so `None` by default.

    decomposition_type : {"absolute_value", "binary_big_M", "linear", None}
        Type of decomposition to use for consumption data.
        - "absolute_value": Uses max(x, 0) constraints. Creates nonlinear problem
          for Pyomo due to abs() constraint.
        - "binary_big_M": Uses binary indicator with Big-M constraints.
          Creates a MILP (mixed-integer linear program) for Pyomo or CVXPY.
        - "linear": Plain LP split into non-negative imports and exports for
          Pyomo or CVXPY. Exact only when export charge <= energy charge and
          energy/demand charges are non-negative (warns otherwise).
        - None (default): No decomposition, treats all consumption as imports

    varstr_alias_func : function
        Function to generate variable name for pyomo,
        should take in a 6 inputs and generate a string output.
        The function will receive following six inputs:

        - utility: str
        - charge_type: str
        - name: str
        - start_date: str
        - end_date: str
        - charge_limit: str

        Examples of functions:
            f_no_dates=lambda utility,
            charge_type, name,
            start_date, end_date,
            charge_limit:
            f"{utility}_{charge_type}_{name}_{charge_limit}"

    Raises
    ------
    ValueError
        When invalid `utility`, `charge_type`, or `assessed`
        is provided in `charge_arrays`

    Returns
    -------
    tuple
        - First entry: float, cvxpy Expression, or pyomo Var representing energy
          charge costs in USD for the given `charge_array` and `consumption_data`
        - Second entry: pyomo ConcreteModel (pyomo path), list of cvxpy constraints
          from decomposition (cvxpy + decomposition_type path), or None otherwise

    Raises
    ------
    ValueError
        If numeric `imports` and `exports` in `consumption_data_dict` are both
        positive in the same timestep

    Warns
    -----
    UserWarning
        When `decomposition_type="linear"` and an export charge exceeds the
        energy charge, since the LP split may then import and export
        simultaneously
    """
    cost = 0
    n_per_hour = int(60 / ut.get_freq_binsize_minutes(resolution))

    if consumption_estimate is None:
        consumption_estimate = 0

    conversion_factors = get_conversion_factors(
        electric_consumption_units, gas_consumption_units
    )

    check_import_export_dict(consumption_data_dict)

    if decomposition_type == "linear":
        check_linear_decomposition_dict(charge_dict)

    consumption_data_dict, model_objects = get_converted_consumption_data(
        consumption_data_dict,
        conversion_factors,
        decomposition_type,
        model,
        big_m=big_m,
    )

    for key, charge_array in charge_dict.items():
        utility, full_charge_type, name, eff_start, eff_end, limit_str = (
            parse_charge_key(key)
        )
        varstr = ut.sanitize_varstr(
            varstr_alias_func(
                utility, full_charge_type, name, eff_start, eff_end, limit_str
            )  # noqa: E501
        )

        # TODO: create a list of valid `assessed` periods to loop through
        if DAILY in full_charge_type:
            charge_type = full_charge_type.replace(DAILY, "").replace("-", "")
            assessed = DAILY
        elif MONTHLY in full_charge_type:
            charge_type = full_charge_type.replace(MONTHLY, "").replace("-", "")
            assessed = MONTHLY
        else:
            charge_type = full_charge_type
            assessed = MONTHLY

        # if we want itemized costs skip irrelvant portions of the bill
        if (desired_utility and utility not in desired_utility) or (
            desired_charge_type and charge_type not in desired_charge_type
        ):
            continue

        charge_limit = int(limit_str)
        key_substr = "_".join([utility, full_charge_type, name, eff_start, eff_end])
        next_limit = get_next_limit(key_substr, charge_limit, charge_dict.keys())

        # Only apply demand_scale_factor if charge is assessed monthly
        effective_scale_factor = demand_scale_factor if assessed is MONTHLY else 1

        if charge_type == DEMAND:
            if prev_demand_dict is not None and not (
                # a new day has no previous demand yet
                assessed == DAILY
                and key not in prev_demand_dict
            ):
                prev_demand = prev_demand_dict[key][DEMAND]
                prev_demand_cost = prev_demand_dict[key][COST]
            else:
                prev_demand = 0
                prev_demand_cost = 0

            num_tsteps = get_charge_array_length(charge_array)
            if ut.check_nonindexed_python_type(consumption_estimate):
                # convert single kWh to the equivalent kW per timestep
                demand_consumption_estimate = (
                    consumption_estimate * n_per_hour / num_tsteps
                )
            elif isinstance(consumption_estimate, (dict)):
                demand_consumption_estimate = consumption_estimate[utility]
                if ut.check_nonindexed_python_type(demand_consumption_estimate):
                    demand_consumption_estimate = (
                        demand_consumption_estimate * n_per_hour / num_tsteps
                    )
            else:
                demand_consumption_estimate = consumption_estimate

            new_cost, model = calculate_demand_cost(
                charge_array,
                consumption_data_dict[utility]["imports"],
                limit=charge_limit,
                next_limit=next_limit,
                prev_demand=prev_demand,
                prev_demand_cost=prev_demand_cost,
                consumption_estimate=demand_consumption_estimate,
                scale_factor=effective_scale_factor,
                model=model,
                varstr=varstr,
            )
            cost += new_cost
        elif charge_type == ENERGY:
            if prev_consumption_dict is not None:
                prev_consumption = prev_consumption_dict[key]
            else:
                prev_consumption = 0

            if ut.check_nonindexed_python_type(consumption_estimate):
                # assumed to be kWh or therms/m3 per month
                energy_consumption_estimate = consumption_estimate
            elif isinstance(consumption_estimate, (dict)):
                energy_consumption_estimate = consumption_estimate[utility]
                if not isinstance(
                    energy_consumption_estimate, (float, int)
                ):  # array-like
                    energy_consumption_estimate = (
                        energy_consumption_estimate / n_per_hour
                    )
            else:
                energy_consumption_estimate = consumption_estimate / n_per_hour

            new_cost, model = calculate_energy_cost(
                charge_array,
                consumption_data_dict[utility]["imports"],
                n_per_hour,
                limit=charge_limit,
                next_limit=next_limit,
                prev_consumption=prev_consumption,
                consumption_estimate=energy_consumption_estimate,
                model=model,
                varstr=varstr,
                in_period=get_billing_period_mask(
                    charge_dict, key, len(charge_array), resolution
                ),
            )
            cost += new_cost
        elif charge_type == EXPORT:
            new_cost, model = calculate_export_revenue(
                charge_array,
                consumption_data_dict[utility]["exports"],
                n_per_hour,
                model=model,
                varstr=varstr,
            )
            cost -= new_cost
        elif charge_type == CUSTOMER:
            cost += charge_array.sum() * fixed_scale_factor
        else:
            raise ValueError("Invalid charge_type: " + charge_type)

        if model is not None:
            # Accumulate across calculate_itemized_cost's repeated calls
            if not hasattr(model, "_eeco_charges"):
                model._eeco_charges = {}
            # Components are None when a saturated or zeroed tier built none
            record = {"varstr": varstr, "charge_type": charge_type}
            for suffix in CHARGE_COMPONENT_SUFFIXES:
                record[suffix] = model.find_component(varstr + "_" + suffix)
            model._eeco_charges[key] = record

    return cost, model_objects


def build_pyomo_costing(
    charge_dict,
    consumption_data_dict,
    model,
    electric_consumption_units=u.kW,
    gas_consumption_units=u.meters**3 / u.hour,
    resolution="15m",
    prev_demand_dict=None,
    prev_consumption_dict=None,
    consumption_estimate=0,
    desired_utility=None,
    desired_charge_type=None,
    demand_scale_factor=1,
    additional_objective_terms=None,
    decomposition_type=None,
    varstr_alias_func=default_varstr_alias_func,
):
    """
    Wrapper for `calculate_cost` to build the cost components into a Pyomo model.
    An objective function will be created in `model.objective`.

    Parameters
    ----------
    charge_dict : dict
        dictionary of arrays with keys of the form
        `utility`_`charge_type`_`name`_`start_date`_`end_date`_`charge_limit`
        and values being the $ per kW (electric demand), kWh (electric energy/export),
        cubic meter / hour (gas demand), cubic meter (gas energy),
        or $ / month (customer)

    consumption_data_dict : dict
        Baseline electrical and gas usage data as an optimization variable object
        with keys "electric" and "gas". Values of the dictionary must be of type
        numpy.ndarray, cvxpy.Expression, or pyomo.environ.Var

    model : pyomo.Model
        The model object associated with the problem.

    electric_consumption_units : pint.Unit
        Units for the electricity consumption data. Default is kW

    gas_consumption_units : pint.Unit
        Units for the natural gas consumption data. Default is cubic meters / hour

    resolution : str
        String of the form `[int][str]` giving the temporal resolution
        on which charges are assessed, the `str` portion corresponds to
        numpy.timedelta64 types for example '15m' specifying demand charges
        that are applied to 15-minute intervals of electricity consumption

    prev_demand_dict : dict
        Nested dictionary previous maximmum demand charges with an entry of the form
        {"cost" : float, "demand" : float} for each charge.
        Default is None, which results in an a prev_demand and prev_demand_cost
        of zero for all charges.

    prev_consumption_dict : dict
        Dictionary of previous total energy consumption with a key for each charge
        to be used when starting the cost calculation partway into a billing period
        (e.g., while using a moving horizon that is shorter than a month).
        Default is None, resulting in an a prev_consumption of zero for all charges.

    consumption_estimate : float
        Estimate of the total monthly demand or energy consumption from baseline data.
        Only used when `consumption_data` is cvxpy.Expression or pyomo.environ.Var
        for convex relaxation of tiered charges, while numpy.ndarray `consumption_data`
        will use actual consumption and ignore the estimate.

    desired_charge_type : list or str
        Name of desired charge type for itemized costs.
        Either 'customer', 'energy', 'demand', 'export', or a list of charge types.
        Default is None, meaning that all costs will be summed together.

    desired_utility : list or str
        Name of desired utility for itemized costs.
        Either 'electric', 'gas', or a list of utilities (e.g., ['electric', 'gas']).
        Default is None, meaning that all costs will be summed together.

    demand_scale_factor : float
        Optional factor for scaling demand charges relative to energy charges
        when the optimization/simulation period is not a full billing cycle.
        Applied to monthly charges where end_date - start_date > 1 day.
        Default is 1

    additional_objective_terms : pyomo.Expression, list
        Additional terms to be added to the objective function.
        Can be a single pyomo Expression or a list of pyomo Expressions.
        Only used in the case of Pyomo, so `None` by default.

    decomposition_type : {"absolute_value", "binary_big_M", "linear", None}
        Type of decomposition to use for consumption data.
        - "absolute_value": Uses max(x, 0) constraints. Creates nonlinear problem
          for Pyomo due to abs() constraint.
        - "binary_big_M": Uses binary indicator with Big-M constraints.
          Creates a MILP (mixed-integer linear program) for Pyomo or CVXPY.
        - "linear": Plain LP split into non-negative imports and exports for
          Pyomo or CVXPY. Exact only when export charge <= energy charge and
          energy/demand charges are non-negative (warns otherwise).
        - None (default): No decomposition, treats all consumption as imports

    varstr_alias_func: function
        Function to generate variable name for pyomo,
        should take in a 6 inputs and generate a string output.
        The function will receive following six inputs:

        - utility: str
        - charge_type: str
        - name: str
        - start_date: str
        - end_date: str
        - charge_limit: str

        Examples of functions:
            f_no_dates=lambda utility,
            charge_type, name,
            start_date, end_date,
            charge_limit:
            f"{utility}_{charge_type}_{name}_{charge_limit}"

    Raises
    ------
    ValueError
        When invalid `utility`, `charge_type`, or `assessed`
        is provided in `charge_arrays`

    Returns
    -------
    pyomo.Model
        The model object associated with the problem with costing components added.

    Warns
    -----
    UserWarning
        When `decomposition_type="linear"` and an export charge exceeds the
        energy charge, since the LP split may then import and export
        simultaneously
    """
    model.electricity_cost, model = calculate_cost(
        charge_dict=charge_dict,
        consumption_data_dict=consumption_data_dict,
        electric_consumption_units=electric_consumption_units,
        gas_consumption_units=gas_consumption_units,
        resolution=resolution,
        prev_demand_dict=prev_demand_dict,
        prev_consumption_dict=prev_consumption_dict,
        consumption_estimate=consumption_estimate,
        desired_utility=desired_utility,
        desired_charge_type=desired_charge_type,
        demand_scale_factor=demand_scale_factor,
        model=model,
        decomposition_type=decomposition_type,
        varstr_alias_func=varstr_alias_func,
    )

    model.objective = pyo.Objective(expr=model.electricity_cost, sense=pyo.minimize)
    if additional_objective_terms is not None:
        for term in additional_objective_terms:
            model.objective.expr += term
    return model


def calculate_itemized_cost(
    charge_dict,
    consumption_data_dict,
    electric_consumption_units=u.kW,
    gas_consumption_units=u.meters**3 / u.hour,
    resolution="15m",
    prev_demand_dict=None,
    prev_consumption_dict=None,
    consumption_estimate=0,
    desired_utility=None,
    demand_scale_factor=1,
    fixed_scale_factor=1,
    model=None,
    decomposition_type="linear",
    big_m=1e6,
    by_charge_key=False,
    varstr_alias_func=default_varstr_alias_func,
):
    """Calculates itemized costs as a nested dictionary

    Parameters
    ----------
    charge_dict : dict
        dictionary of arrays with keys of the form
        `utility`_`charge_type`_`name`_`start_date`_`end_date`_`charge_limit`
        and values being the $ per kW (electric demand), kWh (electric energy/export),
        cubic meter / hour (gas demand), cubic meter (gas energy),
        or $ / month (customer)

    consumption_data_dict : dict
        Baseline electrical and gas usage data as an optimization variable object
        with keys "electric" and "gas". Values of the dictionary must be of type
        numpy.ndarray, cvxpy.Expression, or pyomo.environ.Var
        Positive values represent energy imports (consumption from the grid)
        Negative values represent energy exports (generation sent to the grid)

    electric_consumption_units : pint.Unit
        Units for the electricity consumption data. Default is kW

    gas_consumption_units : pint.Unit
        Units for the natural gas consumption data. Default is cubic meters / hour

    resolution : str
        String of the form `[int][str]` giving the temporal resolution
        on which charges are assessed, the `str` portion corresponds to
        numpy.timedelta64 types for example '15m' specifying demand charges
        that are applied to 15-minute intervals of electricity consumption

    prev_demand_dict : dict
        Nested dictionary previous maximmum demand charges with an entry of the form
        {"cost" : float, "demand" : float} for each charge.
        Default is None, which results in an a prev_demand and prev_demand_cost
        of zero for all charges.

    prev_consumption_dict : dict
        Dictionary of previous total energy consumption with a key for each charge
        to be used when starting the cost calculation partway into a billing period
        (e.g., while using a moving horizon that is shorter than a month).
        Default is None, resulting in an a prev_consumption of zero for all charges.

    consumption_estimate : float
        Estimate of the total monthly demand or energy consumption from baseline data.
        Only used when `consumption_data` is cvxpy.Expression for convex relaxation
        of tiered charges, while numpy.ndarray `consumption_data` will use actual
        consumption and ignore the estimate.

    demand_scale_factor : float
        Optional factor for scaling demand charges relative to energy charges
        when the optimization/simulation period is not a full billing cycle.
        Applied to monthly charges where end_date - start_date > 1 day.
        Default is 1

    fixed_scale_factor : float
        Optional factor for scaling fixed (customer) charges relative to energy
        charges when the optimization/simulation period is not a full billing
        cycle. Applied to the whole customer charge, which is otherwise billed
        in full regardless of horizon length. Default is 1

    model : pyomo.Model
        The model object associated with the problem.
        Only used in the case of Pyomo, so `None` by default.

    decomposition_type : {"absolute_value", "binary_big_M", "linear", None}
        Type of decomposition to use for consumption data.
        - "absolute_value": Linear problem using absolute value
        - "binary_big_M": Uses binary indicator with Big-M constraints.
          Creates a MILP (mixed-integer linear program) for Pyomo or CVXPY.
        - "linear": Plain LP split into non-negative imports and exports for
          Pyomo or CVXPY. Exact only when export charge <= energy charge and
          energy/demand charges are non-negative (warns otherwise).
        - None (default): No decomposition, treats all consumption as imports

    by_charge_key : bool
        Whether to further itemize the results by charge key. Default is False.

    Returns
    -------
    dict
        {

            "electric": {

                "customer": `float` or dict (key -> cost) if by_charge_key

                "energy": `float` or dict (key -> cost) if by_charge_key

                "demand": `float` or dict (key -> cost) if by_charge_key

                "export": `float` or dict (key -> cost) if by_charge_key

                "total": `float` or dict (key -> cost) if by_charge_key

            }

            "gas": {

                "customer": `float` or dict (key -> cost) if by_charge_key

                "energy": `float` or dict (key -> cost) if by_charge_key

                "demand": `float` or dict (key -> cost) if by_charge_key

                "export": `float` or dict (key -> cost) if by_charge_key

                "total": `float` or dict (key -> cost) if by_charge_key

            }

            "total": `float` or dict (key -> cost) if by_charge_key

        }

    model_objects : pyomo ConcreteModel, list of cvxpy constraints, or None
        Same as the second return value of `calculate_cost`.

    Warns
    -----
    UserWarning
        When `decomposition_type="linear"` and an export charge exceeds the
        energy charge, since the LP split may then import and export
        simultaneously
    """
    conversion_factors = get_conversion_factors(
        electric_consumption_units, gas_consumption_units
    )

    if decomposition_type == "linear":
        check_linear_decomposition_dict(charge_dict)

    consumption_data_dict, model_objects = get_converted_consumption_data(
        consumption_data_dict,
        conversion_factors,
        decomposition_type,
        model,
        big_m=big_m,
    )

    results_dict = {}
    utilities = [ELECTRIC, GAS] if desired_utility is None else [desired_utility]
    charge_types = [CUSTOMER, ENERGY, DEMAND, EXPORT]
    charge_items = list(charge_dict.items()) if by_charge_key else [(None, charge_dict)]

    for utility in utilities:
        results_dict[utility] = {}
        for charge_type in charge_types:
            if by_charge_key:
                results_dict[utility][charge_type] = {}

            for charge_key, charges in charge_items:
                charge_input = charges
                if charge_key is not None:
                    charge_input = ChargeDict(
                        {charge_key: charges},
                        getattr(charge_dict, "start_dt", None),
                        getattr(charge_dict, "billing_period_starts", None),
                    )
                cost, _ = calculate_cost(
                    charge_input,
                    consumption_data_dict,
                    resolution=resolution,
                    prev_demand_dict=prev_demand_dict,
                    prev_consumption_dict=prev_consumption_dict,
                    consumption_estimate=consumption_estimate,
                    desired_utility=utility,
                    desired_charge_type=charge_type,
                    demand_scale_factor=demand_scale_factor,
                    fixed_scale_factor=fixed_scale_factor,
                    model=model,
                    varstr_alias_func=varstr_alias_func,
                )
                if by_charge_key:
                    results_dict[utility][charge_type][charge_key] = cost
                else:
                    results_dict[utility][charge_type] = cost

        if by_charge_key:
            results_dict[utility][TOTAL] = {}
            for charge_type in charge_types:
                for charge_key, cost in results_dict[utility][charge_type].items():
                    results_dict[utility][TOTAL][charge_key] = (
                        results_dict[utility][TOTAL].get(charge_key, 0) + cost
                    )
        else:
            results_dict[utility][TOTAL] = sum(
                results_dict[utility][charge_type] for charge_type in charge_types
            )

    if by_charge_key:
        results_dict[TOTAL] = {}
        for utility in utilities:
            for charge_key, cost in results_dict[utility][TOTAL].items():
                results_dict[TOTAL][charge_key] = (
                    results_dict[TOTAL].get(charge_key, 0) + cost
                )
    else:
        results_dict[TOTAL] = sum(results_dict[utility][TOTAL] for utility in utilities)

    return results_dict, model_objects


def detect_charge_periods(
    rate_data, charge_type, month, weekday, resolution_minutes=30
):
    """Categorize charges into charge periods
    (peak, half-peak, off-peak, super-off-peak)
    for a particular month, weekday and charge_type.

    Parameters
    ----------
    rate_data : pandas.DataFrame
        Tariff data with required columns
    charge_type : str
        Type of charge (ENERGY or DEMAND)
    month : int
        Month (1-12)
    weekday : int
        Weekday (0-6)
    resolution_minutes : int
        Time resolution in minutes for checking full day coverage. Default 30

    Returns
    -------
    tuple with:
        - period_categories: dict with period classifications for each row index:
          - PEAK: highest charge periods
          - HALF_PEAK: periods adjacent to peak
          - OFF_PEAK: average charge periods
          - SUPER_OFF_PEAK: below average charge periods
        - base_charge: the most frequent charge value
        - has_overlapping: the most frequent charge value
    """

    # Get charge columns for the tariff csv
    if CHARGE_METRIC in rate_data.columns:
        charge_col = CHARGE_METRIC  # if csv includes metric and imperial
    else:
        charge_col = CHARGE  # if csv units are unspecified

    # Get rows for this month, weekday, and type
    electric_mask = rate_data[UTILITY] == ELECTRIC
    type_mask = rate_data[TYPE] == charge_type
    month_weekday_mask = (
        (rate_data[MONTH_START] <= month)
        & (rate_data[MONTH_END] >= month)
        & (rate_data[WEEKDAY_START] <= weekday)
        & (rate_data[WEEKDAY_END] >= weekday)
        & electric_mask
        & type_mask
    )
    day_type_rows = rate_data[month_weekday_mask]

    if day_type_rows.empty:
        return {}, None, False

    # Check for any overlapping charges
    has_overlapping = False
    time_slots = np.arange(0, 24, resolution_minutes / 60)
    if len(day_type_rows) > 1:
        # Check for overlap using same time slots
        coverage = np.zeros_like(time_slots, dtype=int)
        for _, row in day_type_rows.iterrows():
            start, end = row[HOUR_START], row[HOUR_END]
            covered = (time_slots >= start) & (time_slots < end)
            coverage += covered.astype(int)
            if np.any(coverage > 1):
                has_overlapping = True
                break

    # Calculate average charge (most frequently occurring)
    avg_charge = 0.0
    charge_hours = {}
    for _, row in day_type_rows.iterrows():
        charge_val = row[charge_col]
        hours = row[HOUR_END] - row[HOUR_START]
        charge_hours[charge_val] = charge_hours.get(charge_val, 0) + hours
    if charge_hours:
        avg_charge = max(charge_hours.items(), key=lambda x: x[1])[0]

    # Get unique charge values and their frequencies
    charge_values = day_type_rows[charge_col].values
    unique_charges, counts = np.unique(charge_values, return_counts=True)

    # Sort charges in descending order by charge value
    sorted_indices = np.argsort(unique_charges)[::-1]
    unique_charges = unique_charges[sorted_indices]
    counts = counts[sorted_indices]

    # Classify periods
    period_categories = {}
    for idx in day_type_rows.index:
        charge_value = rate_data.loc[idx, charge_col]
        if has_overlapping:  # Overlapping charges
            # Check if this is a 24-hour charge (off-peak charge)
            hour_span = rate_data.loc[idx, HOUR_END] - rate_data.loc[idx, HOUR_START]
            if hour_span == 24:
                period_categories[idx] = OFF_PEAK
            else:  # This is an additional charge on top of the base
                non_24h_charges = [
                    rate_data.loc[other_idx, charge_col]
                    for other_idx in day_type_rows.index
                    if not np.isclose(
                        rate_data.loc[other_idx, HOUR_END]
                        - rate_data.loc[other_idx, HOUR_START],
                        24,
                    )
                ]
                if non_24h_charges:  # if peaks exist, PEAK is max
                    max_non_24h = max(non_24h_charges)
                    period_categories[idx] = (
                        PEAK if np.isclose(charge_value, max_non_24h) else HALF_PEAK
                    )
                else:
                    period_categories[idx] = HALF_PEAK
        else:  # Non-overlapping charges
            if charge_value > avg_charge:
                # Above "average" includes peak and half-peak
                if charge_value == unique_charges[0]:  # Maximum
                    period_categories[idx] = PEAK
                else:
                    period_categories[idx] = HALF_PEAK
            elif charge_value < avg_charge:
                # Below "average" includes super off-peak
                period_categories[idx] = SUPER_OFF_PEAK
            else:
                period_categories[idx] = OFF_PEAK

    return period_categories, avg_charge, has_overlapping


def parametrize_rate_data(
    rate_data,
    percent_change_dict={},
    shift_peak_hours_before=0,
    shift_peak_hours_after=0,
    variant_name=None,
):
    """Parametrize rate data by charge periods
    (peak, half-peak, off-peak, super-off-peak) or exact charge keys.
    Applies scaling and window shifting to create
    alternative rate structures.

    Parameters
    ----------
    rate_data : pandas.DataFrame
        Tariff data with required columns
    percent_change_dict : dict, optional
        Dictionary for charge scaling. Can be one of three formats:

        Format 1 - Nested dictionary with structure for charge scaling:

            {

                'demand': {

                    'peak': float,
                    'half_peak': float,
                    'off_peak': float,
                    'super_off_peak': float

                },

                'energy': {

                    'peak': float,
                    'half_peak': float,
                    'off_peak': float,
                    'super_off_peak': float

                }

            }

        Format 2 - Dictionary with exact charge key prefixes based on csv:

            {

                'electric_demand_peak-summer': float,
                'electric_energy_0': float,
                'electric_demand_all-day': float,
                ...

            }

        Format 3 - Global scaling for all charges of each type:

            {

                'demand': float,  # scales all demand charges
                'energy': float,   # scales all energy charges

            }

        If None, all ratios default to 1.0

    shift_peak_hours_before : float, optional
        Hours to shift peak window start
        (negative=earlier, positive=later).
        Must be multiple of 0.25 hours. Default 0

    shift_peak_hours_after : float, optional
        Hours to shift peak window end
        (negative=earlier, positive=later).
        Must be multiple of 0.25 hours. Default 0

    variant_name : str, optional
        Name for this variant. Default None

    Returns
    -------
    pandas.DataFrame
        Updated rate_data dataframe with
        parametrized charges and windows

    Raises
    ------
    ValueError
        If percent_change_dict contains both period-based scaling and individual charge
        scaling for the same charge type
    UserWarning
        If percent_change_dict contains exact charge keys that are not found in the data
    """
    variant_data = rate_data.copy(deep=True)  # deep copy required for variants
    variant_data[HOUR_START] = variant_data[HOUR_START].astype(float)
    variant_data[HOUR_END] = variant_data[HOUR_END].astype(float)

    charge_cols = (
        [CHARGE_METRIC, CHARGE_IMPERIAL]
        if CHARGE_METRIC in variant_data.columns
        else [CHARGE]
    )

    # Determine which format percent_change_dict was passed in
    has_exact_keys = len(percent_change_dict) > 0 and any(
        isinstance(k, str) and ("electric_" in k or "gas_" in k)
        for k in percent_change_dict.keys()
    )

    has_global_scaling = len(percent_change_dict) > 0 and any(
        k in [DEMAND, ENERGY] and isinstance(v, (int, float))
        for k, v in percent_change_dict.items()
    )

    has_period_scaling = len(percent_change_dict) > 0 and any(
        isinstance(v, dict) and k in [DEMAND, ENERGY]
        for k, v in percent_change_dict.items()
    )

    # Check for conflicts between period/global scaling and exact keys
    if has_exact_keys and (has_period_scaling or has_global_scaling):
        raise ValueError(
            "percent_change_dict cannot contain both exact charge keys"
            " and global/period-based scaling"
        )

    # Cache original charges and track processed/shifted rows
    original_charges = {
        col: variant_data[col].copy()
        for col in charge_cols
        if col in variant_data.columns
    }
    processed_rows = set()
    missing_keys = set()
    shifted_rows = {ENERGY: set(), DEMAND: set()}

    # Process each month, weekday, charge_type
    for charge_type in [ENERGY, DEMAND]:
        if (
            has_global_scaling
            and charge_type in percent_change_dict
            and isinstance(percent_change_dict[charge_type], (int, float))
        ):
            # Format 3: Global scaling for all charges of this type
            scale_factor = percent_change_dict[charge_type]
            charge_ratios = {
                PEAK: scale_factor,
                HALF_PEAK: scale_factor,
                OFF_PEAK: scale_factor,
                SUPER_OFF_PEAK: scale_factor,
            }
        # Format 2: Exact charge keys
        elif has_exact_keys:
            charge_ratios = percent_change_dict
        # Format 1: Period-based scaling
        elif has_period_scaling and charge_type in percent_change_dict:
            charge_ratios = percent_change_dict[charge_type]
        else:  # No scaling - window shifting only
            charge_ratios = {
                PEAK: 1.0,
                HALF_PEAK: 1.0,
                OFF_PEAK: 1.0,
                SUPER_OFF_PEAK: 1.0,
            }

        # Loop through each combination of month & weekday
        for month in range(1, 13):
            for weekday in range(7):
                period_categories, base_charge, has_overlapping = detect_charge_periods(
                    variant_data, charge_type, month, weekday, 30
                )

                if not period_categories:  # No charges for this month/weekday combo
                    continue

                # SCALING LOGIC
                ratio = 1.0  # default if no scaling
                for row_idx, period in period_categories.items():
                    if row_idx in processed_rows:  # Skip if already processed
                        continue

                    row = variant_data.loc[row_idx]

                    if has_exact_keys:  # Format 2: Exact charge key matching
                        row_name = get_charge_name(row, row_idx)
                        for key_prefix, key_ratio in charge_ratios.items():
                            if key_prefix.startswith(
                                f"{row[UTILITY]}_{row[TYPE]}_{row_name}"
                            ):
                                ratio = key_ratio
                                # Remove dashes in the df when key is found
                                variant_data.loc[row_idx, NAME] = row_name
                                break
                        else:
                            missing_keys.add(f"{row[UTILITY]}_{row[TYPE]}_{row_name}")
                    elif charge_ratios:  # Format 1: Period-based approach
                        ratio = charge_ratios[period]

                    for col in charge_cols:
                        if col in variant_data.columns:
                            current_charge = original_charges[col][row_idx]
                            if has_overlapping:  # Scale each charge independently
                                variant_data.loc[row_idx, col] = current_charge * ratio
                            else:  # Scale relative to average charge
                                if np.isclose(
                                    current_charge, base_charge
                                ):  # If average
                                    variant_data.loc[row_idx, col] = (
                                        current_charge * ratio
                                    )
                                elif current_charge > base_charge:  # If peak period
                                    adder = current_charge - base_charge
                                    variant_data.loc[row_idx, col] = (
                                        base_charge + adder * ratio
                                    )
                                else:  # If super off-peak period (below average)
                                    discount = base_charge - current_charge
                                    variant_data.loc[row_idx, col] = (
                                        base_charge - discount * (1 / ratio)
                                    )
                    processed_rows.add(row_idx)

                # WINDOW SHIFTING LOGIC
                if shift_peak_hours_before != 0 or shift_peak_hours_after != 0:
                    peak_period_indices = [
                        idx
                        for idx, period in period_categories.items()
                        if period == PEAK
                    ]

                    if peak_period_indices:
                        peak_period_idx = peak_period_indices[
                            0
                        ]  # Assuming one peak period
                        if (
                            peak_period_idx not in shifted_rows[charge_type]
                        ):  # Not yet shifted
                            peak_period = variant_data.loc[peak_period_idx]
                            orig_peak_start, orig_peak_end = (
                                peak_period[HOUR_START],
                                peak_period[HOUR_END],
                            )
                            new_peak_start = max(
                                0, orig_peak_start + shift_peak_hours_before
                            )
                            new_peak_end = min(
                                24, orig_peak_end + shift_peak_hours_after
                            )
                            if (
                                new_peak_start >= new_peak_end
                            ):  # Invalid window with zero duration
                                variant_data = variant_data.drop(
                                    peak_period_idx
                                )  # Drop the row
                                warnings.warn(
                                    f"Peak window was shifted to zero width for"
                                    f"{charge_type} in month {month} weekday {weekday}",
                                    UserWarning,
                                )
                            else:
                                variant_data.loc[peak_period_idx, HOUR_START] = (
                                    new_peak_start
                                )
                                variant_data.loc[peak_period_idx, HOUR_END] = (
                                    new_peak_end
                                )
                                shifted_rows[charge_type].add(peak_period_idx)

                                # Shift half-peaks, assuming they are adjacent to peak
                                half_peak_indices = [
                                    idx
                                    for idx, period in period_categories.items()
                                    if period == HALF_PEAK
                                ]
                                for idx in half_peak_indices:
                                    if idx not in shifted_rows[charge_type]:
                                        row = variant_data.loc[idx]
                                        if np.isclose(row[HOUR_END], orig_peak_start):
                                            variant_data.loc[idx, HOUR_END] = (
                                                new_peak_start
                                            )
                                            shifted_rows[charge_type].add(idx)
                                        elif np.isclose(row[HOUR_START], orig_peak_end):
                                            variant_data.loc[idx, HOUR_START] = (
                                                new_peak_end
                                            )
                                            shifted_rows[charge_type].add(idx)

                                # Handle adjacent periods
                                if not has_overlapping:
                                    # Find all non-peak periods that might be affected
                                    non_peak_indices = [
                                        idx
                                        for idx, period in period_categories.items()
                                        if period != PEAK
                                    ]

                                    for idx in non_peak_indices:
                                        if idx not in shifted_rows[charge_type]:
                                            row = variant_data.loc[idx]
                                            period_start, period_end = (
                                                row[HOUR_START],
                                                row[HOUR_END],
                                            )
                                            if (
                                                period_start < new_peak_end
                                                and period_end > new_peak_start
                                            ):
                                                # Period starts before peak: truncate it
                                                if period_start < new_peak_start:
                                                    variant_data.loc[idx, HOUR_END] = (
                                                        new_peak_start
                                                    )
                                                # Period ends after peak: adjust start
                                                elif period_end > new_peak_end:
                                                    variant_data.loc[
                                                        idx, HOUR_START
                                                    ] = new_peak_end
                                                # Period is within peak: remove it
                                                else:
                                                    variant_data = variant_data.drop(
                                                        idx
                                                    )

                                                shifted_rows[charge_type].add(idx)

    if missing_keys and has_exact_keys:
        warnings.warn(
            f"The following charge keys were not found in percent_change_dict and "
            f"will use default ratio of 1.0: {sorted(list(missing_keys))}",
            UserWarning,
        )

    return variant_data


def parametrize_charge_dict(start_dt, end_dt, rate_data, variants=None):
    """Takes in an existing charge_dict and varies it parametrically to create
    alternative rate structures. Calls parametrize_rate_data to parametrize the
    billing csv file, then calls it on the dates specified.

    Parameters
    ----------
    start_dt : datetime-like (see :func:`get_timesteps`)
        first timestep to be included in the cost analysis

    end_dt : datetime-like (see :func:`get_timesteps`)
        end of the cost analysis, exclusive: the horizon runs up to but does
        not include `end_dt`

    rate_data : pandas.DataFrame
        tariff data with required columns

    variants : list[dict]
        List of dictionaries containing variation parameters with keys:
        - percent_change_dict: dict for charge scaling (see parametrize_rate_data)
        - shift_peak_hours_before: float to shift peak start, in hours
        - `shift_peak_hours_after` (float) : shift peak end, in hours
        - `variant_name` (str, optional) : variant name

    Returns
    -------
    dict
        dictionary of charge_dicts with different variations

    Raises
    ------
    UserWarning
        If global scaling overrides individual ratios in any variant
        (inherited from parametrize_rate_data)
    """

    # Initialize charge dicts for given start/end dates
    charge_dicts = {"original": get_charge_dict(start_dt, end_dt, rate_data)}

    if variants is None:
        return charge_dicts

    for i, variant in enumerate(variants):
        variant_key = variant.get("variant_name", f"variant_{i}")  # Default to index
        variant_data = parametrize_rate_data(rate_data.copy(deep=True), **variant)
        charge_dicts[variant_key] = get_charge_dict(start_dt, end_dt, variant_data)

    return charge_dicts
